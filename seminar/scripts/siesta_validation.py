#!/usr/bin/env python3
"""SIESTA (Italy): every ground-truth table against the synthetic population.

One comparison per table the pipeline read (the Dynamo full-report layout, applied to SIESTA):

  hard  census_tracts   residents by sex x 16 age classes, per tract       (Stage 1, C x_t = b_t)
  hard  dwellings       dwellings by size 1..6+, per tract                  (Stage 1, C x_t = b_t)
  soft  household_mix   P(household_conf | macroregion), solver target      (Stage 1, annealing)
  soft  household_type  P(household_type | household_conf), national        (Stage 2, one draw per household)
  soft  age             P(age | municipality, sex, age class)               (Stage 2, POSAS 2021 pyramid)
  soft  condition       P(condition | municipality, sex, age band)          (Stage 2, ISTAT labour 2022)
  soft  sector          P(sector | municipality, sex), employed             (Stage 2, ISTAT labour 2022)
  soft  od              P(destination | origin, activity)                   (Stage 2, ISTAT commuting 2011 -> 2022)
  soft  building        P(building | destination, activity) ~ capacity      (Stage 2, local units, schools)
  soft  schedule        P(shift | schedule type) = uniform                  (Stage 2, shift templates)

For every comparison, with n_g agents in conditioning group g, truth p_gc and synthetic count s_gc:
  r, rho      Pearson / Spearman over the (g, c) pairs of p_gc and s_gc / n_g
  TV          (1/2) sum_gc |s_gc - n_g p_gc| / sum_g n_g : the share of agents in the "wrong" category
  TV floor    the same TV for a population drawn exactly from p (s_gc ~ Binomial(n_g, p_gc)): what sampling alone gives
  exact       (hard tables) share of tracts whose every count matches

Reads ../Siesta/SiestaWP14/data (pop_parquet/*.parquet and preprocessed_data/), writes
assets/validation/validation.json (the deck's #Data source) and one PNG per comparison.

  ../Siesta/SiestaWP14/.venv/bin/python -I scripts/siesta_validation.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

HERE = Path(__file__).resolve().parent
SEM = HERE.parent
OUT = SEM / 'assets' / 'validation'
SIESTA = SEM.parents[1] / 'Siesta' / 'SiestaWP14' / 'data'
POP = SIESTA / 'pop_parquet'
PRE = SIESTA / 'preprocessed_data'

AGE_EDGES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]       # settings.istat_age_class_integer_ranges
SIZE_LABELS = ['1', '2', '3', '4', '5', '6+']
RNG = np.random.default_rng(20261129)
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, file=sys.stderr, flush=True)


def age_class(col='age'):
    """Integer age -> 1..16 (16 = 75+)."""
    e = pl.lit(1)
    for k, lo in enumerate(AGE_EDGES[1:], start=2):
        e = pl.when(pl.col(col) >= lo).then(pl.lit(k)).otherwise(e)
    return e.cast(pl.Int8)


def pc_band():
    a = pl.col('age')
    return (pl.when(a < 19).then(pl.lit('Y01-18')).when(a < 25).then(pl.lit('Y19-24'))
            .when(a < 50).then(pl.lit('Y25-49')).when(a < 65).then(pl.lit('Y50-64')).otherwise(pl.lit('Y_GE65')))


# --------------------------------------------------------------------------------------------- aggregate the population
def aggregate():
    bld = pl.read_parquet(PRE / 'buildings.parquet', columns=['building_id', 'PROCOM 2022']).rename({'PROCOM 2022': 'dest'})
    parts = {k: [] for k in ('tract', 'dw', 'conf', 'age', 'cond', 'sector', 'od', 'bld', 'sched', 'n')}
    files = sorted(POP.glob('*_synth_pop.parquet'))
    for i, f in enumerate(files):
        df = pl.read_parquet(f).with_columns(
            pl.col('SEZ21_ID').str.zfill(13).alias('tract'),
            pl.col('SEZ21_ID').str.zfill(13).str.slice(0, 6).alias('procom'),
            age_class().alias('acls'),
            pl.when(pl.col('sex') == 0).then(pl.lit('M')).otherwise(pl.lit('F')).alias('sx'))
        parts['n'].append(df.height)
        parts['tract'].append(df.group_by('tract', 'sx', 'acls').len())
        hh = (df.with_columns((pl.col('sx') + pl.col('acls').cast(pl.Utf8).str.zfill(2)).alias('tok'))
                .group_by('tract', 'dwelling_id')
                .agg(pl.col('tok').sort().str.join(',').alias('conf'), pl.len().alias('size'),
                     pl.col('household_type').first()))
        parts['dw'].append(hh.group_by('tract', 'size').len())
        parts['conf'].append(hh.group_by('tract', 'conf', 'household_type').len())
        parts['age'].append(df.group_by('procom', 'sx', 'acls', 'age').len())
        parts['cond'].append(df.with_columns(pc_band().alias('band'))
                             .group_by('procom', 'sex', 'band', 'professional_condition').len())
        emp = df.filter(pl.col('professional_condition') == 'employed')
        parts['sector'].append(emp.group_by('procom', 'sex', 'activity_type').len())
        act = df.filter(pl.col('activity_type') != 'unemployed').join(bld, on='building_id', how='left')
        parts['od'].append(act.group_by('procom', 'activity_type', 'dest').len())
        parts['bld'].append(act.group_by('dest', 'activity_type', 'building_id').len())
        parts['sched'].append(emp.group_by('SCHEDULE_TYPE', 'schedule', 'we_schedule').len())
        if i % 10 == 0:
            log(f'{i + 1}/{len(files)} {f.name} {df.height:,}')
    keys = {'tract': ['tract', 'sx', 'acls'], 'dw': ['tract', 'size'], 'conf': ['tract', 'conf', 'household_type'],
            'age': ['procom', 'sx', 'acls', 'age'], 'cond': ['procom', 'sex', 'band', 'professional_condition'],
            'sector': ['procom', 'sex', 'activity_type'], 'od': ['procom', 'activity_type', 'dest'],
            'bld': ['dest', 'activity_type', 'building_id'], 'sched': ['SCHEDULE_TYPE', 'schedule', 'we_schedule']}
    agg = {k: pl.concat(parts[k]).group_by(keys[k]).agg(pl.col('len').sum().alias('s')) for k in keys}
    agg['n_agents'] = sum(parts['n'])
    agg['n_files'] = len(files)
    return agg


# ------------------------------------------------------------------------------------------------------------ metrics
def compare(df, group, truth='p', synth='s', name=''):
    """df: one row per (group, category) with truth probability p and synthetic count s (0 where none)."""
    df = df.with_columns(pl.col(synth).fill_null(0), pl.col(truth).fill_nan(0.0).fill_null(0.0))
    empty = df.group_by(group).agg((pl.col(truth).sum() == 0).alias('_empty')).filter(pl.col('_empty')).height
    df = df.with_columns(pl.col(synth).sum().over(group).alias('n_g'))
    df = df.filter(pl.col('n_g') > 0).with_columns((pl.col(synth) / pl.col('n_g')).alias('q'),
                                                   (pl.col(truth) * pl.col('n_g')).alias('e'))
    p, q, s, e, n = (df[c].to_numpy() for c in (truth, 'q', synth, 'e', 'n_g'))
    N = df.group_by(group).agg(pl.col('n_g').first())['n_g'].sum()
    tv = 0.5 * np.abs(s - e).sum() / N
    sim = RNG.binomial(n.astype(np.int64), np.clip(p, 0, 1))
    tv0 = 0.5 * np.abs(sim - e).sum() / N
    out = {'name': name, 'pairs': int(df.height), 'groups': int(df.select(pl.struct(group).n_unique()).item()),
           'agents': int(N), 'r': float(np.corrcoef(p, q)[0, 1]), 'rho': float(stats.spearmanr(p, q).statistic),
           'tv': float(tv), 'tv_floor': float(tv0), 'outside': float(s[p == 0].sum() / N), 'groups_no_truth': int(empty)}
    log(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items() if k != 'name'})
    return out, df


# ------------------------------------------------------------------------------------------------------------ figures
INK, BLUE, RED, GOLD, MUTED, PAPER = '#173753', '#1D70A2', '#DC143C', '#FFC857', '#5B6E80', '#F5F7FA'


def fig_scatter(df, path, xlab, ylab, title, x='p', y='q', log=True, vmin=1e-6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 13, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlecolor': INK})
    a, b = df[x].to_numpy().astype(float), df[y].to_numpy().astype(float)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=200)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor('#FBFCFD')
    if log:
        a, b = np.clip(a, vmin, None), np.clip(b, vmin, None)
        lo, hi = vmin, max(a.max(), b.max()) * 1.3
        gs = np.logspace(np.log10(lo), np.log10(hi), 70)
        h = ax.hist2d(a, b, bins=[gs, gs], cmap='Blues', norm=LogNorm(), cmin=1)
        ax.set_xscale('log'); ax.set_yscale('log')
    else:
        lo, hi = 0, max(a.max(), b.max()) * 1.05
        h = ax.hist2d(a, b, bins=70, range=[[lo, hi], [lo, hi]], cmap='Blues', norm=LogNorm(), cmin=1)
    ax.plot([lo, hi], [lo, hi], color=RED, lw=1.2, ls='--')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title, fontsize=14, loc='left', fontweight='bold')
    cb = fig.colorbar(h[3], ax=ax, pad=0.02); cb.set_label('pairs per cell', color=MUTED); cb.outline.set_visible(False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path, facecolor=PAPER); plt.close(fig)


def fig_bars(labels, truth, synth, path, title, ylab='share'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 13})
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=200)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor('#FBFCFD')
    ax.bar(x - 0.2, truth, 0.4, color=BLUE, label='ground truth')
    ax.bar(x + 0.2, synth, 0.4, color=RED, label='synthetic')
    ax.set_xticks(x, labels, rotation=0); ax.set_ylabel(ylab, color=INK)
    ax.set_title(title, fontsize=14, loc='left', fontweight='bold', color=INK); ax.legend(frameon=False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path, facecolor=PAPER); plt.close(fig)


# --------------------------------------------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    agg = aggregate()
    log('aggregated', agg['n_agents'])
    res, figs = {}, {}

    # --- hard 1: residents by sex x age class, per tract
    ct = pl.read_parquet(PRE / 'census_tracts_preprocessed.parquet').with_columns(
        pl.col('census_tract_ID').str.zfill(13).alias('tract'))
    cols = [f'{s}{k:02d}' for s in 'MF' for k in range(1, 17)]
    truth = ct.unpivot(index=['tract', 'status', 'macroregional_ID'], on=cols, variable_name='cell', value_name='t')
    syn = agg['tract'].with_columns((pl.col('sx') + pl.col('acls').cast(pl.Utf8).str.zfill(2)).alias('cell')).select('tract', 'cell', 's')
    m = truth.join(syn, on=['tract', 'cell'], how='full', coalesce=True).with_columns(pl.col('t').fill_null(0), pl.col('s').fill_null(0))
    m = m.with_columns(pl.col('status').fill_null('not in census'))
    per = m.group_by('tract', 'status').agg((pl.col('s') == pl.col('t')).all().alias('exact'),
                                            pl.col('t').sum().alias('T'), pl.col('s').sum().alias('S'))
    by_status = (per.group_by('status').agg(pl.len().alias('tracts'), pl.col('exact').mean().alias('exact'),
                                            pl.col('T').sum().alias('residents'), pl.col('S').sum().alias('agents'))
                    .sort('tracts', descending=True))
    v = per.filter(pl.col('status') == 'valid')
    t_, s_ = m['t'].to_numpy(), m['s'].to_numpy()
    res['census'] = {
        'tracts': per.height, 'tracts_valid': v.height, 'exact_valid': float(v['exact'].mean()),
        'exact_all': float(per['exact'].mean()), 'cells': m.height,
        'residents': int(m['t'].sum()), 'agents': int(m['s'].sum()),
        'rel_total': float(m['s'].sum() / m['t'].sum() - 1), 'r_cells': float(np.corrcoef(t_, s_)[0, 1]),
        'abs_err_share': float(np.abs(s_ - t_).sum() / t_.sum()),
        'by_status': by_status.to_dicts()}
    log('census', {k: v_ for k, v_ in res['census'].items() if k != 'by_status'})
    fig_scatter(m.rename({'t': 'x', 's': 'y'}), OUT / 'census_cells.png', 'census count (tract × sex × age class)',
                'synthetic count', 'Residents per tract and cell', x='x', y='y', log=True, vmin=0.5)

    # --- hard 2: dwellings by size, per tract
    dtruth = ct.unpivot(index=['tract', 'status'], on=SIZE_LABELS, variable_name='size_label', value_name='t')
    dsyn = agg['dw'].with_columns(pl.when(pl.col('size') >= 6).then(pl.lit('6+')).otherwise(pl.col('size').cast(pl.Utf8)).alias('size_label')) \
        .group_by('tract', 'size_label').agg(pl.col('s').sum())
    dm = dtruth.join(dsyn, on=['tract', 'size_label'], how='full', coalesce=True).with_columns(
        pl.col('t').fill_null(0), pl.col('s').fill_null(0), pl.col('status').fill_null('not in census'))
    dper = dm.group_by('tract', 'status').agg((pl.col('s') == pl.col('t')).all().alias('exact'))
    nat = dm.group_by('size_label').agg(pl.col('t').sum(), pl.col('s').sum()).sort('size_label')
    res['dwellings'] = {
        'exact_valid': float(dper.filter(pl.col('status') == 'valid')['exact'].mean()),
        'exact_all': float(dper['exact'].mean()),
        'households_census': int(dm['t'].sum()), 'households_synth': int(dm['s'].sum()),
        'rel_total': float(dm['s'].sum() / dm['t'].sum() - 1),
        'by_size': [{'size': r['size_label'], 'census': r['t'], 'synthetic': r['s'],
                     'share_census': r['t'] / nat['t'].sum(), 'share_synth': r['s'] / nat['s'].sum()} for r in nat.to_dicts()]}
    log('dwellings', {k: v_ for k, v_ in res['dwellings'].items() if k != 'by_size'})
    fig_bars(nat['size_label'].to_list(), (nat['t'] / nat['t'].sum()).to_numpy(), (nat['s'] / nat['s'].sum()).to_numpy(),
             OUT / 'dwellings_size.png', 'Households by size, Italy')

    # --- soft: household mix per macroregion (solver target, and the raw microdata)
    macro = ct.select('tract', pl.col('macroregional_ID').cast(pl.Int64).alias('macro'))
    sconf = agg['conf'].join(macro, on='tract', how='left').group_by('macro', 'conf').agg(pl.col('s').sum())
    for key, path in (('household_mix', PRE / 'household_config_siesta.csv'),
                      ('household_mix_raw', PRE / 'household_configuration_distribution.parquet')):
        tgt = (pl.read_csv(path, schema_overrides={'size_label': pl.Utf8}) if path.suffix == '.csv' else pl.read_parquet(path))
        tgt = tgt.select(pl.col('macroregional_id').cast(pl.Int64).alias('macro'), pl.col('household_conf').alias('conf'),
                         pl.col('prob_given_macroregion').alias('p'))
        j = tgt.join(sconf, on=['macro', 'conf'], how='full', coalesce=True)
        out, d = compare(j, ['macro'], name=key)
        out['types_target'] = int(tgt.height); out['types_used'] = int(d.filter(pl.col('s') > 0).height)
        res[key] = out
        if key == 'household_mix':
            fig_scatter(d, OUT / 'household_mix.png', 'target share $H_r$ (per macroregion)', 'synthetic share',
                        'Household configurations, 5 macroregions')

    # --- soft: household type | household_conf (national)
    ht = pl.read_parquet(PRE / 'household_type_given_conf.parquet').select(
        pl.col('household_conf').alias('conf'), pl.col('household_type').cast(pl.Int32), pl.col('prob_given_conf').alias('p'))
    sht = agg['conf'].group_by('conf', 'household_type').agg(pl.col('s').sum())
    sht = sht.filter(pl.col('conf').is_in(ht['conf'].unique().implode()))        # confs absent from the table drew from the marginal
    j = ht.join(sht, on=['conf', 'household_type'], how='full', coalesce=True)
    res['household_type'], d = compare(j, ['conf'], name='household_type')
    res['household_type']['fallback_households'] = int(agg['conf'].filter(~pl.col('conf').is_in(ht['conf'].unique().implode()))['s'].sum())
    fig_scatter(d, OUT / 'household_type.png', 'P(type | composition), microdata', 'synthetic share',
                'Household type given composition')

    # --- soft: integer age within the class | municipality, sex
    pyr = pl.read_parquet(PRE / 'age_pyramid_by_municipality.parquet').with_columns(age_class().alias('acls'))
    pyr = pyr.with_columns((pl.col('count') / pl.col('count').sum().over('procom', 'sex', 'acls')).alias('p')).rename({'sex': 'sx'})
    sa = agg['age'].with_columns(pl.col('age').cast(pl.Int32))
    j = pyr.select('procom', 'sx', 'acls', 'age', 'p').join(
        sa.select('procom', 'sx', 'acls').unique(), on=['procom', 'sx', 'acls'], how='inner').join(
        sa, on=['procom', 'sx', 'acls', 'age'], how='full', coalesce=True)
    res['age'], d = compare(j, ['procom', 'sx', 'acls'], name='age')
    fig_scatter(d, OUT / 'age.png', 'P(age | municipality, sex, class), POSAS 2021', 'synthetic share',
                'Single-year age inside the class')

    # --- soft: professional condition | municipality, sex, band
    pc = pl.read_parquet(PRE / 'professional_condition.parquet').unpivot(
        index=['procom', 'sex', 'AGE_NOCLASS'], on=['p_employed', 'p_unemployed', 'p_student'], variable_name='c', value_name='p')
    pc = pc.with_columns(pl.col('c').str.replace('p_', ''), pl.col('sex').cast(pl.Int32)).rename(
        {'AGE_NOCLASS': 'band', 'c': 'professional_condition'})
    sc = agg['cond'].with_columns(pl.col('sex').cast(pl.Int32))
    j = pc.join(sc.select('procom', 'sex', 'band').unique(), on=['procom', 'sex', 'band']).join(
        sc, on=['procom', 'sex', 'band', 'professional_condition'], how='full', coalesce=True)
    res['condition'], d = compare(j, ['procom', 'sex', 'band'], name='condition')
    fig_scatter(d, OUT / 'condition.png', 'P(condition | municipality, sex, age band)', 'synthetic share',
                'Employed, unemployed, student')

    # --- soft: sector | municipality, sex (employed)
    ws = pl.read_parquet(PRE / 'working_status.parquet').unpivot(
        index=['procom', 'sex'], on=[f'ms_0{k}' for k in range(1, 7)], variable_name='activity_type', value_name='p'
    ).with_columns(pl.col('sex').cast(pl.Int32))
    ss = agg['sector'].with_columns(pl.col('sex').cast(pl.Int32))
    j = ws.join(ss.select('procom', 'sex').unique(), on=['procom', 'sex']).join(
        ss, on=['procom', 'sex', 'activity_type'], how='full', coalesce=True)
    res['sector'], d = compare(j, ['procom', 'sex'], name='sector')
    fig_scatter(d, OUT / 'sector.png', 'P(sector | municipality, sex)', 'synthetic share', 'Six macro-sectors, workers')

    # --- soft: destination | origin, activity
    od = pl.read_parquet(PRE / 'origin_destination_data_by_activity.parquet').rename(
        {'origin PROCOM 2022': 'procom', 'destination PROCOM 2022': 'dest', 'probability': 'p'})
    so = agg['od']
    j = od.join(so.select('procom', 'activity_type').unique(), on=['procom', 'activity_type']).join(
        so, on=['procom', 'activity_type', 'dest'], how='full', coalesce=True)
    res['od'], d = compare(j, ['procom', 'activity_type'], name='od')
    res['od']['self_share_truth'] = float((d.filter(pl.col('procom') == pl.col('dest'))['e'].sum()) / d['e'].sum())
    res['od']['self_share_synth'] = float((d.filter(pl.col('procom') == pl.col('dest'))['s'].sum()) / d['s'].sum())
    fig_scatter(d, OUT / 'od.png', 'P(destination | origin, activity), commuting', 'synthetic share',
                'Destination municipality')

    # --- soft: building | destination, activity, proportional to capacity
    b = pl.read_parquet(PRE / 'buildings.parquet', columns=['building_id', 'PROCOM 2022', 'activity_type', 'capacity']).rename(
        {'PROCOM 2022': 'dest'})
    b = b.with_columns((pl.col('capacity') / pl.col('capacity').sum().over('dest', 'activity_type')).alias('p'))
    sb = agg['bld']
    j = b.select('dest', 'activity_type', 'building_id', 'p').join(sb.select('dest', 'activity_type').unique(), on=['dest', 'activity_type']).join(
        sb, on=['dest', 'activity_type', 'building_id'], how='full', coalesce=True)
    res['building'], d = compare(j, ['dest', 'activity_type'], name='building')
    occ = b.join(sb.group_by('building_id').agg(pl.col('s').sum()), on='building_id', how='left').with_columns(pl.col('s').fill_null(0))
    res['building']['over_capacity_share'] = float((occ['s'] > occ['capacity']).mean())
    res['building']['buildings'] = int(b.height)
    fig_scatter(d, OUT / 'building.png', 'capacity share in (destination, activity)', 'synthetic share',
                'Workplace or school building')

    # --- soft: shift | schedule type (uniform)
    sch = pl.read_csv(PRE / 'schedules.csv')
    card = sch.select('SCHEDULE_TYPE', pl.sum_horizontal([pl.col(f'schedule_{k}').is_not_null() for k in (1, 2, 3)]).alias('k'))
    s1 = agg['sched'].group_by('SCHEDULE_TYPE', 'schedule').agg(pl.col('s').sum()).filter(pl.col('schedule').is_not_null())
    grid = card.with_columns(pl.int_ranges(1, pl.col('k') + 1).alias('schedule')).explode('schedule').with_columns(
        (1.0 / pl.col('k')).alias('p'), pl.col('schedule').cast(pl.Int32))
    j = grid.select('SCHEDULE_TYPE', 'schedule', 'p').join(s1.select('SCHEDULE_TYPE').unique(), on='SCHEDULE_TYPE').join(
        s1.with_columns(pl.col('schedule').cast(pl.Int32)), on=['SCHEDULE_TYPE', 'schedule'], how='full', coalesce=True)
    res['schedule'], d = compare(j, ['SCHEDULE_TYPE'], name='schedule')

    res['n_agents'] = agg['n_agents']; res['n_files'] = agg['n_files']
    # the deck's summary table, one row per ground-truth table
    rows = [
        ['Census tracts', 'hard', 'residents, sex × age class, per tract', f"{res['census']['exact_valid']:.2%} tracts exact", '—', '—'],
        ['Census tracts', 'hard', 'dwellings by size, per tract', f"{res['dwellings']['exact_valid']:.2%} tracts exact", '—', '—'],
    ]
    lab = {'household_mix': ('Microdata (2001)', 'household mix | macroregion'),
           'household_type': ('Microdata (2001)', 'household type | composition'),
           'age': ('POSAS 2021', 'age | municipality, sex, class'),
           'condition': ('Labour 2022', 'condition | municipality, sex, band'),
           'sector': ('Labour 2022', 'sector | municipality, sex'),
           'od': ('Commuting 2011', 'destination | origin, activity'),
           'building': ('Local units, schools', 'building | destination, activity'),
           'schedule': ('Shift templates', 'shift | schedule type')}
    for k, (src, what) in lab.items():
        r = res[k]
        rows.append([src, 'soft', what, f"r = {r['r']:.3f}", f"{r['tv']:.2%}", f"{r['tv_floor']:.2%}"])
    res['table'] = {'columns': ['source', 'link', 'what is compared', 'agreement', 'TV', 'TV if drawn exactly'], 'rows': rows}
    (OUT / 'validation.json').write_text(json.dumps(res, indent=1, default=float))
    log('wrote', OUT / 'validation.json')


if __name__ == '__main__':
    main()
