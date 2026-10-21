"""
PMD-025 Stage 1 -- hourly kommun occupancy, inter-kommun flows and event log for one
weekday of the DYNAMO synthetic population of Sweden.

Swedish counterpart of the compute half of Siesta's municipality_ratio_video.py (no code is
imported from it). Every person sits either in their home kommun (census_tract_ID[:4]) or,
while the current time falls in one of their weekday presence windows (schedule_1..3,
"HH:MM-HH:MM", possibly wrapping midnight), in the kommun of their destination building
(building_id -> buildings.parquet .kommun). Occupancy at hour h is measured at h:30.
Commuting time is not modelled (people "teleport" at window edges).

Nobody leaves Sweden, so every person is in exactly one of the 290 kommuner at every hour
and sum(occupants) == population size is asserted per hour.

Outputs (in --out-dir):
  kommun_hourly_occupancy.parquet  [kommun, hour, residents, occupants, pct_change]
  kommun_hourly_flows.parquet      [hour_from, hour_to, origin_kommun, dest_kommun, category, count]
                                   (FLOW_FLOOR already applied -> safe to share)
  event_log.json                   event texts by hour + "current"/"next" text per hour

Usage:
  .venv/bin/python scripts/visualisation/dynamo_hourly_occupancy.py [--population ...]
      [--buildings ...] [--schedules ...] [--out-dir ...]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / 'data/dynamo-full-2020-v0.2.1-joint'
DEFAULT_POP = RELEASE / 'output/dynamo_full_population.parquet'
DEFAULT_BUILDINGS = RELEASE / 'tables/buildings.parquet'
DEFAULT_SCHEDULES = RELEASE / 'tables/schedules.parquet'
DEFAULT_OUT = RELEASE / 'output/video'

# Privacy floor: a kommun->kommun flow of fewer than FLOW_FLOOR people is never written out.
FLOW_FLOOR = 50

SCHOOL_LEVELS = ('preschool', 'compulsory', 'upper_secondary', 'higher')
UNIVERSITY = 'higher'
SECTOR_LABELS = {
    'ms_01': 'Primary',
    'ms_02': 'Manufacturing & energy',
    'ms_03': 'Construction',
    'ms_04': 'Trade, transport & hospitality',
    'ms_05': 'Public admin, education & health',
    'ms_06': 'Other services',
    'NA': 'Unspecified industry',
}
SHIFT_ORDER = ['early', 'day', 'evening', 'night']
FLOW_CATEGORIES = ['education', 'work']  # education = university only; school is not drawn
N_WINDOWS = 3


def parse_window_column(col: pl.Series):
    """'HH:MM-HH:MM' strings (or null) -> (ini, end) int16 minute arrays, -1 where null.
    Parsed once per distinct string (there are ~20), then mapped back."""
    uniq = [u for u in col.unique().to_list() if u is not None]
    lut = {}
    for u in uniq:
        a, b = u.split('-')
        ha, ma = (int(x) for x in a.split(':'))
        hb, mb = (int(x) for x in b.split(':'))
        assert 0 <= ha < 24 and 0 <= hb <= 24 and 0 <= ma < 60 and 0 <= mb < 60, u
        lut[u] = (ha * 60 + ma, hb * 60 + mb)
    ini = col.replace_strict({k: v[0] for k, v in lut.items()}, default=-1, return_dtype=pl.Int16).to_numpy()
    end = col.replace_strict({k: v[1] for k, v in lut.items()}, default=-1, return_dtype=pl.Int16).to_numpy()
    return ini, end, lut


def covered(mid, ini, end):
    """Port of the Italian covered(): window [ini, end) in minutes, wrapping midnight when
    end < ini. Null windows are encoded as ini == end == -1 and are never covered."""
    valid = ini >= 0
    wrap = end < ini
    normal = (~wrap) & (ini <= mid) & (mid < end)
    wrapped = wrap & ((mid >= ini) | (mid < end))
    return valid & (normal | wrapped)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--population', type=Path, default=DEFAULT_POP)
    ap.add_argument('--buildings', type=Path, default=DEFAULT_BUILDINGS)
    ap.add_argument('--schedules', type=Path, default=DEFAULT_SCHEDULES)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # --- load -----------------------------------------------------------------------------
    win_cols = [f'schedule_{i}' for i in range(1, N_WINDOWS + 1)]
    pop = pl.read_parquet(args.population, columns=[
        'census_tract_ID', 'activity_detail', 'od_key', 'building_id', 'schedule_type', *win_cols,
    ])
    n = pop.height
    print(f'population: {n:,} rows ({time.time() - t0:.1f}s)')

    # Cross-check the per-person window strings against schedules.parquet (keyed by schedule_type).
    sched = pl.read_parquet(args.schedules, columns=['schedule_type', *win_cols])
    combos = pop.select('schedule_type', *win_cols).unique()
    chk = combos.join(sched, on='schedule_type', how='left', suffix='_tbl')
    mism = chk.filter(~pl.all_horizontal([pl.col(c).eq_missing(pl.col(f'{c}_tbl')) for c in win_cols]))
    assert mism.height == 0, f'schedule strings disagree with schedules.parquet:\n{mism}'
    assert chk['schedule_type'].is_in(sched['schedule_type'].implode()).all()
    print(f'schedule strings cross-checked against schedules.parquet: {combos.height} distinct '
          f'schedule_type combos, 0 mismatches')

    # home kommun, destination kommun
    pop = pop.with_columns(pl.col('census_tract_ID').str.slice(0, 4).alias('home_kommun'))
    blds = pl.read_parquet(args.buildings, columns=['building_id', 'kommun'])
    assert blds['building_id'].n_unique() == blds.height, 'building_id not unique in buildings'
    pop = pop.join(blds.rename({'kommun': 'away_kommun'}), on='building_id', how='left', maintain_order='left')
    assert pop.height == n
    n_unresolved = pop.filter(pl.col('building_id').is_not_null() & pl.col('away_kommun').is_null()).height
    assert n_unresolved == 0, f'{n_unresolved} building_ids do not resolve to a kommun'
    has_dest = pop['building_id'].is_not_null().to_numpy()
    # null building_id <=> od_key none <=> schedule_type home (verified, asserted)
    assert (has_dest == (pop['od_key'] != 'none').to_numpy()).all()
    assert (has_dest == (pop['schedule_type'] != 'home').to_numpy()).all()

    kommuner = sorted(pop['home_kommun'].unique().to_list())
    n_k = len(kommuner)
    k_lut = {k: i for i, k in enumerate(kommuner)}
    away_set = set(pop['away_kommun'].drop_nulls().unique().to_list())
    assert away_set <= set(kommuner), f'destination kommuner without residents: {away_set - set(kommuner)}'
    home_idx = pop['home_kommun'].replace_strict(k_lut, return_dtype=pl.Int16).to_numpy()
    away_idx = pop['away_kommun'].replace_strict(k_lut, default=-1, return_dtype=pl.Int16).to_numpy()
    print(f'kommuner with residents: {n_k}; destination kommuner: {len(away_set)}; '
          f'people with a destination: {has_dest.sum():,}; at home all day: {(~has_dest).sum():,}')

    # --- schedule windows -----------------------------------------------------------------
    windows = []
    all_lut = {}
    for c in win_cols:
        ini, end, lut = parse_window_column(pop[c])
        windows.append((ini, end))
        all_lut.update(lut)
        # people with no destination must not have any window
        assert not ((ini >= 0) & ~has_dest).any(), f'{c}: window without destination'
    wrap_windows = sorted(k for k, (a, b) in all_lut.items() if b < a)
    n_people_wrap = int(sum(((ini >= 0) & (end < ini)).sum() for ini, end in windows))
    print(f'distinct windows: {len(all_lut)} -> {sorted(all_lut)}')
    print(f'windows wrapping midnight: {len(wrap_windows)} distinct {wrap_windows}; '
          f'{n_people_wrap:,} person-windows')
    per_col_nonnull = {c: int((w[0] >= 0).sum()) for c, w in zip(win_cols, windows)}
    print(f'non-null windows per column: {per_col_nonnull}')

    # --- static per-person categories -----------------------------------------------------
    act = pop['activity_detail'].to_numpy()
    is_school_any = np.isin(act, SCHOOL_LEVELS)
    is_uni = act == UNIVERSITY
    non_uni_school = is_school_any & ~is_uni  # counted in occupancy, not drawn as lines
    flow_cat = np.where(is_uni, 0, 1).astype(np.int8)  # 0 education (university), 1 work

    # event groups: School (one bucket, all levels) + (sector, shift) for workers
    stype = pop['schedule_type']
    shift = stype.str.extract(r'^work_ms_\d\d_(early|day|evening|night)(?:_we)?$', 1)
    work_types = stype.filter(stype.str.starts_with('work_')).unique().to_list()
    bad_work = [t for t in work_types if shift.filter(stype == t).null_count() > 0]
    assert not bad_work, f'unrecognised work schedule_type pattern: {bad_work}'
    other_types = sorted(set(stype.unique().to_list()) - set(work_types))
    print(f'schedule_type values: {stype.n_unique()} ({len(work_types)} work_*, others: {other_types})')
    sector_of = stype.str.extract(r'^work_(ms_\d\d)_', 1)
    group_key = (pl.when(pl.Series(is_school_any)).then(pl.lit('School'))
                 .otherwise(sector_of + pl.lit('|') + shift))
    gk = pop.select(group_key.alias('g'))['g']
    group_names = sorted(g for g in gk.unique().to_list() if g is not None)
    g_lut = {g: i for i, g in enumerate(group_names)}
    group_idx = gk.replace_strict(g_lut, default=-1, return_dtype=pl.Int16).to_numpy()
    n_groups = len(group_names)
    print(f'event groups: {n_groups}: {group_names}')

    sector_counts = pop.group_by('activity_detail').len().sort('activity_detail')
    del pop, gk, stype, shift, sector_of

    residents = np.bincount(home_idx, minlength=n_k).astype(np.int64)
    assert (residents > 0).all()

    # --- hourly loop (streamed: only previous + current hour kept per person) -------------
    def away_at(h):
        mid = h * 60 + 30
        a = np.zeros(n, dtype=bool)
        for ini, end in windows:
            a |= covered(mid, ini, end)
        return a & has_dest

    def flows_between(idx_a, idx_b):
        moved = (idx_a != idx_b) & ~non_uni_school
        o = idx_a[moved].astype(np.int64)
        d = idx_b[moved].astype(np.int64)
        c = flow_cat[moved].astype(np.int64)
        combo = (o * n_k + d) * 2 + c
        cnt = np.bincount(combo, minlength=n_k * n_k * 2)
        total_moved = int(moved.sum())
        nz = np.nonzero(cnt)[0]
        keep = nz[cnt[nz] >= FLOW_FLOOR]
        return keep, cnt[keep], total_moved, len(nz)

    occupancy = np.zeros((24, n_k), dtype=np.int64)
    started = np.zeros((24, n_groups), dtype=np.int64)
    ended = np.zeros((24, n_groups), dtype=np.int64)
    away_count = np.zeros(24, dtype=np.int64)
    flow_rows = []
    flow_stats = []

    away_prev = away_at(23)
    idx_prev = np.where(away_prev, away_idx, home_idx)
    for h in range(24):
        away_now = away_at(h)
        idx_now = np.where(away_now, away_idx, home_idx)
        occ = np.bincount(idx_now, minlength=n_k)
        assert occ.sum() == n, f'conservation violated at hour {h}: {occ.sum():,} != {n:,}'
        occupancy[h] = occ
        away_count[h] = away_now.sum()

        gs = away_now & ~away_prev
        ge = ~away_now & away_prev
        started[h] = np.bincount(group_idx[gs & (group_idx >= 0)], minlength=n_groups)
        ended[h] = np.bincount(group_idx[ge & (group_idx >= 0)], minlength=n_groups)

        # flows for the transition (h-1) -> h
        hf = (h - 1) % 24
        keep, cnt, total_moved, n_pairs = flows_between(idx_prev, idx_now)
        cat = keep % 2
        rest = keep // 2
        dest = rest % n_k
        orig = rest // n_k
        for oi, di, ci, c in zip(orig, dest, cat, cnt):
            flow_rows.append((hf, h, kommuner[oi], kommuner[di], FLOW_CATEGORIES[ci], int(c)))
        flow_stats.append((hf, h, len(keep), int(cnt.sum()) if len(keep) else 0, total_moved, n_pairs,
                           int(cnt.max()) if len(keep) else 0))
        away_prev, idx_prev = away_now, idx_now
    print(f'conservation: sum(occupants) == {n:,} at all 24 hours (asserted)')

    # --- outputs ---------------------------------------------------------------------------
    pct = (occupancy - residents[None, :]) / residents[None, :] * 100.0
    occ_df = pl.DataFrame({
        'kommun': kommuner * 24,
        'hour': np.repeat(np.arange(24), n_k).astype(np.int8),
        'residents': np.tile(residents, 24),
        'occupants': occupancy.ravel(),
        'pct_change': pct.ravel(),
    })
    assert occ_df.height == 290 * 24 == n_k * 24
    occ_df.write_parquet(args.out_dir / 'kommun_hourly_occupancy.parquet')

    flows_df = pl.DataFrame(flow_rows, schema={
        'hour_from': pl.Int8, 'hour_to': pl.Int8, 'origin_kommun': pl.Utf8,
        'dest_kommun': pl.Utf8, 'category': pl.Utf8, 'count': pl.Int64,
    }, orient='row').sort('hour_from', 'origin_kommun', 'dest_kommun', 'category')
    assert flows_df.height == 0 or flows_df['count'].min() >= FLOW_FLOOR
    flows_df.write_parquet(args.out_dir / 'kommun_hourly_flows.parquet')

    event_hours, event_texts, cur, nxt, events_by_hour = compute_events(group_names, started, ended)
    with open(args.out_dir / 'event_log.json', 'w') as fh:
        json.dump({
            'event_hours': event_hours,
            'event_texts': event_texts,
            'current_text_by_hour': cur,
            'next_text_by_hour': nxt,
            'events_by_hour': {str(k): v for k, v in events_by_hour.items()},
            'flow_floor': FLOW_FLOOR,
            'n_people': n,
        }, fh, indent=1, ensure_ascii=False)

    # --- verification report ---------------------------------------------------------------
    print('\nactivity_detail counts:')
    for a, c in sector_counts.iter_rows():
        print(f'  {a:18s} {c:>10,}')
    print('\npeople away from home by hour (measured at h:30):')
    print('  ' + ' '.join(f'{h:02d}:{away_count[h] / 1e6:.2f}M' for h in range(24)))
    print(f'away at 03:30: {away_count[3]:,}')
    for h in (3, 10, 15):
        p = pct[h]
        print(f'pct_change at {h:02d}:30  min {p.min():+.1f}%  median {np.median(p):+.1f}%  max {p.max():+.1f}%')
    order = np.argsort(pct[10])
    print('lowest 5 at 10:30: ' + ', '.join(f'{kommuner[i]} {pct[10, i]:+.1f}% (res {residents[i]:,})' for i in order[:5]))
    print('highest 5 at 10:30: ' + ', '.join(f'{kommuner[i]} {pct[10, i]:+.1f}% (res {residents[i]:,})' for i in order[::-1][:5]))
    for k in ('0180', '1480', '1280', '0380', '0580', '1880', '2480'):
        if k in k_lut:
            i = k_lut[k]
            print(f'  {k}: res {residents[i]:,}  03:30 {pct[3, i]:+.1f}%  10:30 {pct[10, i]:+.1f}%  15:30 {pct[15, i]:+.1f}%')
    print('\nflows per transition (above floor / people in them / people moved excl. school / all OD-cat pairs / max):')
    for s in flow_stats:
        if s[4]:
            print(f'  {s[0]:02d}->{s[1]:02d}: {s[2]:5d} flows, {s[3]:>9,} of {s[4]:>9,} movers, {s[5]:6d} pairs, max {s[6]:,}')
    if flows_df.height:
        top = flows_df.sort('count', descending=True).head(5)
        print('largest flows:')
        for r in top.iter_rows(named=True):
            print(f"  {r['hour_from']:02d}->{r['hour_to']:02d} {r['origin_kommun']}->{r['dest_kommun']} {r['category']} {r['count']:,}")
    print(f'total flows above floor: {flows_df.height:,}')
    print('\nevent log:')
    for t in event_texts:
        print('  ' + t)
    print(f'\ndone in {time.time() - t0:.1f}s -> {args.out_dir}')


def compute_events(group_names, started, ended):
    """Like the Italian compute_events_ateco: one start event at argmax(started) and one end
    event at argmax(ended) per group, groups being School + (sector, shift)."""
    events_by_hour = {}
    for gi, g in enumerate(group_names):
        if started[:, gi].sum() == 0:
            continue
        events_by_hour.setdefault(int(np.argmax(started[:, gi])), []).append(('start', g))
        events_by_hour.setdefault(int(np.argmax(ended[:, gi])), []).append(('end', g))
    all_sectors = sorted({g.split('|')[0] for g in group_names if g != 'School'})

    def phrase(kind, groups):
        parts = []
        if 'School' in groups:
            parts.append('School starts' if kind == 'start' else 'School ends')
        by_shift = {}
        for g in groups:
            if g != 'School':
                sec, sh = g.split('|')
                by_shift.setdefault(sh, []).append(sec)
        for sh in SHIFT_ORDER:
            if sh not in by_shift:
                continue
            secs = sorted(by_shift[sh])
            if secs == all_sectors:
                who = 'all sectors'
            elif len(secs) == 1:
                who = SECTOR_LABELS[secs[0]]
            else:
                who = f'{SECTOR_LABELS[secs[0]]} +{len(secs) - 1} more'
            verb = 'start their day' if kind == 'start' else 'end for the day'
            parts.append(f'{sh.capitalize()}-shift workers {verb} ({who})')
        return ' · '.join(parts)

    event_hours = sorted(events_by_hour)
    event_texts = []
    for h in event_hours:
        starts = [g for k, g in events_by_hour[h] if k == 'start']
        ends = [g for k, g in events_by_hour[h] if k == 'end']
        segs = [s for s in (phrase('start', starts) if starts else '', phrase('end', ends) if ends else '') if s]
        event_texts.append(f'[{h:02d}:00] ' + ' · '.join(segs))
    n_ev = len(event_texts)
    cur_idx = []
    for h in range(24):
        idxs = [i for i, eh in enumerate(event_hours) if eh <= h]
        cur_idx.append(idxs[-1] if idxs else n_ev - 1)
    cur = [event_texts[i] for i in cur_idx]
    nxt = [event_texts[(i + 1) % n_ev] for i in cur_idx]
    return event_hours, event_texts, cur, nxt, events_by_hour


if __name__ == '__main__':
    main()
