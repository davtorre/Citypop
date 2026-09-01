#!/usr/bin/env python3
"""PMD-008 -- sector (working status) assignment for the DYNAMO synthetic
population.

Reads PMD-007's completed activity-assignment deliverable
(dynamo_activity_assignment.parquet), restricts to `activity == "employed"`
agents only (5,335,456 of 10,359,388 -- everyone else is out of scope for
this brief, see Non-goals), and assigns a `sector` (SCB macro-sector,
CODEBOOK.md block B2: ms_01..ms_06 or "NA" for "employed, industry code
missing") using working_status.parquet (deso- and kommun-level sector x
age_band x sex counts, employed-only by construction) as the source of
truth.

No deterministic pre-filter this time (unlike PMD-007's age-based
codebook rule) -- CODEBOOK.md gives no rule that fully determines sector,
it's a genuine labor-market outcome spread across all 7 categories. Same
5-tier deso -> kommun -> national -> uniform ladder as PMD-006/PMD-007,
just against working_status.parquet's own 15-bin age_band edges (starts at
15-19, not the 18-bin professional_condition/age_sex set) and a 7-way
categorical Tier 5.

Pure postprocessing: does not touch prototype_dynamo.c, the Makefile, or
any existing prototypes/data/*.parquet file in place.

Run with scripts/report_generation/.venv activated (polars only, no new
deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/assign_sector.py --seed 42

See briefs/PMD-008.md for the full spec. Sort-before-shuffle discipline
(PMD-006 S0) applies to every per-group pool here too.
"""
import argparse
import logging
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ACTIVITY_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_activity_assignment.parquet"
DEFAULT_WORKING_STATUS_PARQUET = (
    REPO_ROOT / "data" / "dynamo-ab-2020-v0.1.0" / "tables" / "working_status.parquet"
)
DEFAULT_OUTPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_sector_assignment.parquet"

SECTOR_VALUES = ("ms_01", "ms_02", "ms_03", "ms_04", "ms_05", "ms_06", "NA")

log = logging.getLogger("assign_sector")


# ── age_band edge parsing -- observed labels, not agegroup's or PMD-007's ──
# ── 18-bin set. ─────────────────────────────────────────────────────────────

_BAND_RE = re.compile(r"^(\d+)-(\d+)$")
_OPEN_ENDED_RE = re.compile(r"^(\d+)\+$")


def parse_age_band_edges(labels):
    """Parses working_status.parquet's own 15 age_band labels (e.g. "15-19"
    -> (15, 19), "85+" -> (85, inf)) into {label: (lo, hi)}. This table
    starts one bin later than professional_condition/age_sex's 18-bin set
    (PMD-007's own edges) -- re-derived here from scratch, not reused."""
    edges = {}
    for label in labels:
        m = _BAND_RE.match(label)
        if m:
            edges[label] = (int(m.group(1)), int(m.group(2)))
            continue
        m = _OPEN_ENDED_RE.match(label)
        if m:
            edges[label] = (int(m.group(1)), float("inf"))
            continue
        raise ValueError(f"age_band label {label!r} doesn't match either 'lo-hi' or 'lo+' pattern")
    return edges


def age_band_of_age_expr(edges):
    """Vectorized age -> age_band bucketing, built as a pl.when/then chain
    over the parsed edges (same pattern as PMD-006/PMD-007)."""
    expr = pl.lit(None, dtype=pl.Utf8)
    for label, (lo, hi) in sorted(edges.items(), key=lambda kv: kv[1][0], reverse=True):
        cond = (pl.col("age") >= lo) if hi == float("inf") else ((pl.col("age") >= lo) & (pl.col("age") <= hi))
        expr = pl.when(cond).then(pl.lit(label)).otherwise(expr)
    return expr


# ── Tier 1-5 core: pure numpy/python, no polars/IO -- unit-tested directly ──
# ── in test_assign_sector.py. ────────────────────────────────────────────────

def _exact_then_bootstrap(rng, demand_n, pairs, exact_tier, bootstrap_tier):
    """Same shared core as PMD-006/PMD-007's _exact_then_bootstrap: pairs
    `demand_n` slots against `pairs` (list[(sector, count)], already sorted
    by the caller -- sort-before-shuffle) exact without-replacement up to
    min(demand, supply), then i.i.d. bootstrap (weighted by the same pairs)
    for any excess. "NA" is treated as an ordinary category value
    throughout -- never coerced to a null, see build_pair_maps."""
    values = [None] * demand_n
    tiers = [None] * demand_n
    if demand_n == 0:
        return values, tiers, 0, 0

    order = rng.permutation(demand_n)
    supply_n = sum(c for _, c in pairs)

    if pairs:
        vals = np.array([v for v, _ in pairs], dtype=object)
        counts = np.array([c for _, c in pairs], dtype=np.int64)
        pool = np.repeat(vals, counts)
        rng.shuffle(pool)
    else:
        pool = np.array([], dtype=object)

    n_exact = min(demand_n, supply_n)
    for k in range(n_exact):
        row = order[k]
        values[row] = pool[k]
        tiers[row] = exact_tier

    remaining = demand_n - n_exact
    if remaining > 0 and supply_n > 0:
        remaining_rows = order[n_exact:demand_n]
        vals = np.array([v for v, _ in pairs], dtype=object)
        weights = np.array([c for _, c in pairs], dtype=np.float64)
        weights = weights / weights.sum()
        draws = rng.choice(vals, size=remaining, p=weights)
        for row, v in zip(remaining_rows, draws):
            values[row] = v
            tiers[row] = bootstrap_tier

    return values, tiers, n_exact, supply_n


def assign_sectors_for_group(rng, demand_n, deso_pairs, kommun_pairs, national_pairs,
                              group_label=None):
    """Assigns sector + assignment_tier to `demand_n` employed agents of one
    (census_tract_ID, age_band, sex) group, per PMD-008 S4's five-tier
    ladder.

    deso_pairs / kommun_pairs / national_pairs: list[(sector, count)],
      already sorted by the caller. Each may be empty.
    group_label: for log messages only (Tier 5 warning).

    Returns (sectors, tiers), both length demand_n. Widening never skips a
    level with any supply at all: deso partial supply never escapes to
    kommun; only a genuinely-zero deso group does. Unlike every prior
    brief, Tier 4 is expected to fire on real data here (PMD-008 S2: 41
    groups / 206 people stuck even at kommun level) -- not a purely
    defensive branch.
    """
    if demand_n == 0:
        return [], []

    deso_supply_n = sum(c for _, c in deso_pairs)
    if deso_supply_n > 0:
        sectors, tiers, _, _ = _exact_then_bootstrap(
            rng, demand_n, deso_pairs, "deso_exact", "deso_bootstrap"
        )
        return sectors, tiers

    kommun_supply_n = sum(c for _, c in kommun_pairs)
    if kommun_supply_n > 0:
        sectors, tiers, _, _ = _exact_then_bootstrap(
            rng, demand_n, kommun_pairs, "kommun_exact", "kommun_bootstrap"
        )
        return sectors, tiers

    if national_pairs:
        vals = np.array([v for v, _ in national_pairs], dtype=object)
        weights = np.array([c for _, c in national_pairs], dtype=np.float64)
        weights = weights / weights.sum()
        draws = rng.choice(vals, size=demand_n, p=weights)
        return list(draws), ["national_bootstrap"] * demand_n

    # Tier 5 -- last resort. 7-way categorical draw over SECTOR_VALUES, its
    # own domain -- not copied from PMD-006's numeric range or PMD-007's
    # 3-way activity wording.
    draws = rng.choice(SECTOR_VALUES, size=demand_n)
    log.warning(
        "Tier 5 (uniform_fallback) triggered for group=%r: %d agent(s) got "
        "sector ~ Uniform{%s} -- zero supply at deso, kommun, and "
        "national-pooled level.", group_label, demand_n, ", ".join(SECTOR_VALUES),
    )
    return list(draws), ["uniform_fallback"] * demand_n


# ── I/O / orchestration ──────────────────────────────────────────────────

def build_pair_maps(ws_df):
    """working_status.parquet -> (deso_pairs, kommun_pairs, national_pairs),
    each {key: [(sector, count), ...]} sorted by sector -- sort-before-
    shuffle discipline. "NA" flows through group_by/sort/iter_rows exactly
    like any other string category -- polars has no implicit "NA" -> null
    coercion for Utf8 columns, verified in test_assign_sector.py."""
    deso = ws_df.filter(pl.col("geo_level") == "deso")
    kommun = ws_df.filter(pl.col("geo_level") == "kommun")

    deso_grouped = deso.group_by(["geo_id", "age_band", "sex", "sector"]).agg(
        pl.col("count").sum().alias("count")
    ).sort(["geo_id", "age_band", "sex", "sector"])
    deso_pairs = {}
    for row in deso_grouped.iter_rows(named=True):
        key = (row["geo_id"], row["age_band"], row["sex"])
        deso_pairs.setdefault(key, []).append((row["sector"], row["count"]))

    kommun_grouped = kommun.group_by(["geo_id", "age_band", "sex", "sector"]).agg(
        pl.col("count").sum().alias("count")
    ).sort(["geo_id", "age_band", "sex", "sector"])
    kommun_pairs = {}
    for row in kommun_grouped.iter_rows(named=True):
        key = (row["geo_id"], row["age_band"], row["sex"])
        kommun_pairs.setdefault(key, []).append((row["sector"], row["count"]))

    national_grouped = kommun.group_by(["age_band", "sex", "sector"]).agg(
        pl.col("count").sum().alias("count")
    ).sort(["age_band", "sex", "sector"])
    national_pairs = {}
    for row in national_grouped.iter_rows(named=True):
        key = (row["age_band"], row["sex"])
        national_pairs.setdefault(key, []).append((row["sector"], row["count"]))

    return deso_pairs, kommun_pairs, national_pairs


def verify_section2_numbers(demand, deso_pairs, kommun_pairs, national_pairs):
    """Re-derives PMD-008 S2's numbers against the full real PMD-007
    output."""
    total_people = int(demand["demand"].sum())
    n_groups = demand.height

    deso_supply, kommun_supply = [], []
    for row in demand.iter_rows(named=True):
        d_key = (row["census_tract_ID"], row["age_band"], row["sex"])
        k_key = (row["census_tract_ID"][:4], row["age_band"], row["sex"])
        deso_supply.append(sum(c for _, c in deso_pairs.get(d_key, [])))
        kommun_supply.append(sum(c for _, c in kommun_pairs.get(k_key, [])))
    demand = demand.with_columns(
        pl.Series("deso_supply", deso_supply, dtype=pl.Int64),
        pl.Series("kommun_supply", kommun_supply, dtype=pl.Int64),
    )

    zero = demand.filter(pl.col("deso_supply") == 0)
    shortfall = demand.filter(pl.col("demand") > pl.col("deso_supply")).with_columns(
        (pl.col("demand") - pl.col("deso_supply")).alias("gap")
    )
    total_shortfall = int(shortfall["gap"].sum()) if shortfall.height else 0
    zero_people = int(zero["demand"].sum()) if zero.height else 0

    unrescued = zero.filter(pl.col("kommun_supply") == 0)
    unrescued_people = int(unrescued["demand"].sum()) if unrescued.height else 0

    deso_tracts_present = {k[0] for k in deso_pairs}
    demand_tracts = set(demand["census_tract_ID"].unique().to_list())
    fully_missing = sorted(demand_tracts - deso_tracts_present)

    national_bucket_coverage = len(national_pairs)

    return dict(
        total_people=total_people,
        n_groups=n_groups,
        n_zero_supply=zero.height,
        zero_supply_people=zero_people,
        total_shortfall=total_shortfall,
        n_unrescued_by_kommun=unrescued.height,
        unrescued_people=unrescued_people,
        n_fully_missing_desos=len(fully_missing),
        fully_missing_desos=fully_missing,
        national_bucket_coverage=national_bucket_coverage,
    )


def run(args):
    t0 = time.time()
    activity_df = pl.read_parquet(args.activity_input)
    log.info("Loaded %d agents from %s", activity_df.height, args.activity_input)

    employed = activity_df.filter(pl.col("activity") == "employed")
    log.info("Restricted to activity == 'employed': %d of %d agents.",
              employed.height, activity_df.height)

    ws_df = pl.read_parquet(args.working_status_parquet)
    # "NA" survival check -- guards against any accidental null-coercion
    # upstream of this point (e.g. a schema override gone wrong).
    if ws_df.filter(pl.col("sector") == "NA").height == 0:
        raise ValueError("working_status.parquet has zero literal 'NA' sector rows -- "
                          "expected ~6,382; something coerced it away before this check.")
    if ws_df["sector"].null_count() != 0:
        raise ValueError(f"working_status.parquet has {ws_df['sector'].null_count()} actual "
                          f"nulls in 'sector' -- expected 0 (per PMD-008 S1).")

    bands = sorted(ws_df["age_band"].unique().to_list())
    edges = parse_age_band_edges(bands)
    log.info("age_band edges derived from working_status.parquet itself: %d bins (%s .. %s).",
              len(bands), bands[0], bands[-1])

    employed = employed.with_columns(age_band_of_age_expr(edges).alias("age_band"))
    if employed.filter(pl.col("age_band").is_null()).height:
        bad = employed.filter(pl.col("age_band").is_null())["age"].unique().to_list()
        raise ValueError(f"employed agents with no matching age_band bucket (age < 15?): {bad}")

    deso_pairs, kommun_pairs, national_pairs = build_pair_maps(ws_df)

    demand = employed.group_by(["census_tract_ID", "age_band", "sex"]).len().rename({"len": "demand"})
    verified = verify_section2_numbers(demand, deso_pairs, kommun_pairs, national_pairs)
    log.info(
        "S2 re-verification: n_groups=%d total_people=%d zero_supply=%d (%.2f%%, %d people) "
        "total_shortfall=%d (%.1f%%) unrescued_by_kommun=%d (%d people) "
        "fully_missing_desos=%d national_bucket_coverage=%d/%d",
        verified["n_groups"], verified["total_people"], verified["n_zero_supply"],
        100.0 * verified["n_zero_supply"] / verified["n_groups"], verified["zero_supply_people"],
        verified["total_shortfall"], 100.0 * verified["total_shortfall"] / verified["total_people"],
        verified["n_unrescued_by_kommun"], verified["unrescued_people"],
        verified["n_fully_missing_desos"], verified["national_bucket_coverage"], len(bands) * 2,
    )
    log.info("Fully-missing desos: %s", verified["fully_missing_desos"])
    if verified["n_unrescued_by_kommun"] == 0:
        log.warning(
            "COUNTEREXAMPLE to PMD-008 S2's '41 groups stuck even at kommun level': found 0 -- "
            "Tier 4 will NOT fire this run, contrary to the brief's expectation. Flagged, not "
            "silently accepted as 'better than expected'.",
        )
    if verified["national_bucket_coverage"] < len(bands) * 2:
        log.warning(
            "COUNTEREXAMPLE to PMD-008 S2's '30/30 national buckets populated': only %d/%d.",
            verified["national_bucket_coverage"], len(bands) * 2,
        )

    rng = np.random.default_rng(args.seed)

    tier_counts = {
        "deso_exact": 0, "deso_bootstrap": 0, "kommun_exact": 0, "kommun_bootstrap": 0,
        "national_bootstrap": 0, "uniform_fallback": 0,
    }
    out_tracts, out_sexes, out_ages, out_sectors, out_tiers = [], [], [], [], []

    demand_sorted = employed.group_by(["census_tract_ID", "age_band", "sex"]).agg(
        pl.col("age").alias("ages")
    ).sort(["census_tract_ID", "age_band", "sex"])
    for row in demand_sorted.iter_rows(named=True):
        tract_id, age_band, sex, ages = row["census_tract_ID"], row["age_band"], row["sex"], row["ages"]
        demand_n = len(ages)
        kommun_id = tract_id[:4]
        d_pairs = deso_pairs.get((tract_id, age_band, sex), [])
        k_pairs = kommun_pairs.get((kommun_id, age_band, sex), [])
        n_pairs = national_pairs.get((age_band, sex), [])
        sectors, tiers = assign_sectors_for_group(
            rng, demand_n, d_pairs, k_pairs, n_pairs, group_label=(tract_id, age_band, sex),
        )
        for t in tiers:
            tier_counts[t] += 1
        out_tracts.extend([tract_id] * demand_n)
        out_sexes.extend([sex] * demand_n)
        out_ages.extend(ages)
        out_sectors.extend(sectors)
        out_tiers.extend(tiers)

    result = pl.DataFrame({
        "census_tract_ID": out_tracts, "sex": out_sexes,
        "age": pl.Series(out_ages, dtype=pl.Int64),
        "sector": out_sectors, "assignment_tier": out_tiers,
    })

    # sector-domain sanity: every emitted value must be one of the 7
    # declared categories, and "NA" must have survived as a literal string.
    bad_values = set(result["sector"].unique().to_list()) - set(SECTOR_VALUES)
    if bad_values:
        raise ValueError(f"emitted sector value(s) outside the 7-category domain: {bad_values}")
    if result.filter(pl.col("sector") == "NA").height == 0:
        raise ValueError("output has zero 'NA' sector rows -- expected some, given the source "
                          "distribution; something coerced it away in this pipeline.")
    if result["sector"].null_count() != 0:
        raise ValueError(f"output has {result['sector'].null_count()} actual nulls in 'sector' -- "
                          f"'NA' must never become a real null.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(args.output)

    elapsed = time.time() - t0
    summary = dict(
        seed=args.seed,
        total_rows=result.height,
        tier_counts=tier_counts,
        verified_section2=verified,
        output_path=str(args.output),
        elapsed_s=round(elapsed, 1),
    )
    print_run_summary(summary)
    return summary


def print_run_summary(summary):
    print("\n=== PMD-008 run summary ===")
    print(f"seed: {summary['seed']}")
    print(f"total rows written: {summary['total_rows']:,}")
    print(f"output: {summary['output_path']}")
    print(f"elapsed: {summary['elapsed_s']}s")
    print("tier counts:")
    for tier, n in summary["tier_counts"].items():
        pct = 100.0 * n / summary["total_rows"] if summary["total_rows"] else 0.0
        print(f"  {tier}: {n:,} ({pct:.4f}%)")
    v = summary["verified_section2"]
    print("S2 re-verified numbers:")
    print(f"  distinct groups: {v['n_groups']:,}, total people: {v['total_people']:,}")
    print(f"  deso zero-supply groups: {v['n_zero_supply']} ({v['zero_supply_people']:,} people)")
    print(f"  total shortfall: {v['total_shortfall']:,}")
    print(f"  unrescued by kommun: {v['n_unrescued_by_kommun']} groups "
          f"({v['unrescued_people']:,} people) -- this is where Tier 4 is expected to fire")
    print(f"  fully-missing desos: {v['n_fully_missing_desos']} {v['fully_missing_desos']}")
    print(f"  national-pool bucket coverage: {v['national_bucket_coverage']}/30")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducibility (mirrors PMD-005/006/007's --seed "
                         "convention). Defaults to a time-derived seed if omitted -- either way, "
                         "the resolved value is recorded in the run summary.")
    p.add_argument("--activity-input", type=Path, default=DEFAULT_ACTIVITY_INPUT,
                    help="PMD-007's dynamo_activity_assignment.parquet path")
    p.add_argument("--working-status-parquet", type=Path, default=DEFAULT_WORKING_STATUS_PARQUET,
                    help="working_status.parquet path")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                    help="output parquet path")
    args = p.parse_args(argv)
    if args.seed is None:
        args.seed = int(time.time())
    return args


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
