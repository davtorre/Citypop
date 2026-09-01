#!/usr/bin/env python3
"""PMD-006 -- single-year age assignment for the DYNAMO synthetic population.

Reads PMD-005's completed family_type-assignment deliverable
(dynamo_family_type_assignment.parquet -- one row per household, keyed by
census_tract_ID/household_conf) and assigns a single-year age (0-105) to
every individual agent implied by every household's household_conf tokens,
using age_pyramid.parquet (deso- and kommun-level single-year age x sex
counts) as the source of truth.

Pure postprocessing: does not touch prototype_dynamo.c, the Makefile, or
any existing prototypes/data/*.parquet file in place. Output goes to a new
parquet file, keyed by (census_tract_ID, agegroup, sex) -- not joined back
onto individual households (PMD-006 Non-goals; that join is a separate
future brief).

Run with scripts/report_generation/.venv activated (polars only, no new
deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/assign_age.py --seed 42

See briefs/PMD-006.md for the full spec. S0 flags a reproducibility bug
PMD-005 hit and fixed (polars group_by().agg() row order is not seed-stable
across process runs) -- the sort-before-shuffle discipline that fix
requires is applied to every per-group pool here (deso/kommun/national),
not just one, from the start.
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_HOUSEHOLD_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_family_type_assignment.parquet"
DEFAULT_AGE_PYRAMID_PARQUET = REPO_ROOT / "data" / "dynamo-ab-2020-v0.1.0" / "tables" / "age_pyramid.parquet"
DEFAULT_OUTPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_age_assignment.parquet"

# Same agegroup cutoffs preprocess_dynamo.py's AGE_BAND_TO_GROUP used for the
# 5-yr age_sex bands (child <15, youth 15-24, adult 25-64, senior >=65).
# The senior upper bound is filled in from age_pyramid's own observed max at
# runtime (PMD-006 S4 Tier 5: "cap the open-ended top at age_pyramid's
# observed max of 105, don't invent a different ceiling") -- 105 here is
# just the expected value to sanity-check against, not a hardcoded ceiling.
AGEGROUP_LOWER = {"child": 0, "youth": 15, "adult": 25, "senior": 65}
AGEGROUP_FIXED_UPPER = {"child": 14, "youth": 24, "adult": 64}  # senior filled in at runtime
EXPECTED_SENIOR_MAX = 105

log = logging.getLogger("assign_age")


# ── Tier 1-5 core: pure numpy/python, no polars/IO -- unit-tested directly ──
# ── in test_assign_age.py. ──────────────────────────────────────────────────

def _exact_then_bootstrap(rng, demand_n, pairs, exact_tier, bootstrap_tier):
    """Pairs `demand_n` slots against `pairs` (list[(age, count)], already
    sorted by the caller -- sort-before-shuffle, PMD-006 S0): exact
    without-replacement up to min(demand, supply), then i.i.d. bootstrap
    (weighted by the same pairs) for any excess. Returns (values, tiers,
    n_exact, supply_n), both length demand_n in the same row order the
    caller's group is in (see the `order` permutation below) -- shared core
    for Tier 1/2 (deso) and Tier 3's own exact+bootstrap step (kommun), one
    geography level up, per PMD-006 S4."""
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


def assign_ages_for_group(rng, demand_n, deso_pairs, kommun_pairs, national_pairs,
                           agegroup, agegroup_range, group_label=None):
    """Assigns age + assignment_tier to `demand_n` agents of one
    (census_tract_ID, agegroup, sex) group, per PMD-006 S4's five-tier
    procedure.

    deso_pairs / kommun_pairs / national_pairs: list[(age, count)], already
      sorted by the caller (sort-before-shuffle, S0). Each may be empty.
    agegroup_range: (lo, hi) inclusive integer bounds for this agegroup --
      Tier 5's uniform-draw range.
    group_label: for log messages only (Tier 5 warning).

    Returns (ages, tiers), both length demand_n. Widening never skips a
    level with any supply at all (S4/Non-goals): deso partial supply never
    escapes to kommun; only a genuinely-zero deso group does.
    """
    if demand_n == 0:
        return [], []

    deso_supply_n = sum(c for _, c in deso_pairs)
    if deso_supply_n > 0:
        ages, tiers, _, _ = _exact_then_bootstrap(
            rng, demand_n, deso_pairs, "deso_exact", "deso_bootstrap"
        )
        return ages, tiers

    # Tier 3 -- deso has zero supply for this group: fall back one
    # geography level, same exact+bootstrap two-step against kommun.
    kommun_supply_n = sum(c for _, c in kommun_pairs)
    if kommun_supply_n > 0:
        ages, tiers, _, _ = _exact_then_bootstrap(
            rng, demand_n, kommun_pairs, "kommun_exact", "kommun_bootstrap"
        )
        return ages, tiers

    # Tier 4 -- kommun is also empty for this (agegroup, sex) nationally:
    # bootstrap from the self-derived national pool.
    if national_pairs:
        vals = np.array([v for v, _ in national_pairs], dtype=object)
        weights = np.array([c for _, c in national_pairs], dtype=np.float64)
        weights = weights / weights.sum()
        draws = rng.choice(vals, size=demand_n, p=weights)
        return list(draws), ["national_bootstrap"] * demand_n

    # Tier 5 -- last resort. Should never trigger given PMD-006 S2's
    # numbers, but must exist and must not silently drop/crash.
    lo, hi = agegroup_range
    draws = rng.integers(lo, hi + 1, size=demand_n)
    log.warning(
        "Tier 5 (uniform_fallback) triggered for group=%r (agegroup=%r): "
        "%d agent(s) got age ~ Uniform[%d, %d] -- zero supply at deso, kommun, "
        "and national-pooled level.", group_label, agegroup, demand_n, lo, hi,
    )
    return list(draws), ["uniform_fallback"] * demand_n


# ── I/O / orchestration ──────────────────────────────────────────────────

def agegroup_of_age_expr(agegroup_upper):
    """Vectorized age -> agegroup bucketing (child/youth/adult/senior),
    same cutoffs as preprocess_dynamo.py's AGE_BAND_TO_GROUP. Built as a
    pl.when/then chain (928K rows in age_pyramid -- worth vectorizing
    rather than map_elements)."""
    expr = pl.lit(None, dtype=pl.Utf8)
    for group, lo in sorted(AGEGROUP_LOWER.items(), key=lambda kv: kv[1], reverse=True):
        hi = agegroup_upper[group]
        expr = pl.when((pl.col("age") >= lo) & (pl.col("age") <= hi)).then(pl.lit(group)).otherwise(expr)
    return expr


def build_demand(households):
    """household_conf per-household counts -> (census_tract_ID, agegroup,
    sex, demand) people counts. Parses each *unique* household_conf once
    (691-ish distinct strings) rather than exploding all 5.57M households
    into individual token rows -- PMD-006 S2's explicit efficiency note."""
    tract_conf = households.group_by(["census_tract_ID", "household_conf"]).len() \
        .rename({"len": "n_households"})

    confs = tract_conf["household_conf"].unique().to_list()
    token_rows = []
    for conf in confs:
        counts = {}
        for tok in conf.split("|"):
            agegroup, sex = tok.rsplit("_", 1)
            counts[(agegroup, sex)] = counts.get((agegroup, sex), 0) + 1
        for (agegroup, sex), n in counts.items():
            token_rows.append((conf, agegroup, sex, n))
    conf_tokens = pl.DataFrame(
        token_rows, schema=["household_conf", "agegroup", "sex", "token_count"], orient="row"
    )

    demand = (
        tract_conf.join(conf_tokens, on="household_conf", how="left")
        .with_columns((pl.col("n_households") * pl.col("token_count")).alias("people"))
        .group_by(["census_tract_ID", "agegroup", "sex"])
        .agg(pl.col("people").sum().alias("demand"))
    )
    return demand


def build_pair_maps(age_pyramid_df, agegroup_upper):
    """age_pyramid.parquet -> (deso_pairs, kommun_pairs, national_pairs).

    deso_pairs: {(geo_id, agegroup, sex): [(age, count), ...]}, sorted by
      age -- Tier 1/2 pool.
    kommun_pairs: {(kommun_id, agegroup, sex): [(age, count), ...]}, sorted
      by age -- Tier 3 pool.
    national_pairs: {(agegroup, sex): [(age, count), ...]}, sorted by age --
      Tier 4 pool, self-derived by summing every kommun-level row (this
      table has no literal 'national' geo_level, same trick as PMD-005's
      family-size-pooled fallback).

    Every list is sorted by age before being handed to the caller -- S0's
    sort-before-shuffle discipline, applied to all three pools, not just
    one: group_by().agg() row order is not seed-stable across process runs,
    so leaving pool order to incidental group_by enumeration would make
    "same --seed -> same output" depend on more than the seed.
    """
    df = age_pyramid_df.with_columns(agegroup_of_age_expr(agegroup_upper).alias("agegroup"))
    if df.filter(pl.col("agegroup").is_null()).height:
        bad_ages = df.filter(pl.col("agegroup").is_null())["age"].unique().to_list()
        raise ValueError(f"age_pyramid.parquet has age value(s) outside every agegroup range: {bad_ages}")

    deso = df.filter(pl.col("geo_level") == "deso")
    kommun = df.filter(pl.col("geo_level") == "kommun")

    deso_grouped = deso.group_by(["geo_id", "agegroup", "sex", "age"]).agg(
        pl.col("count").sum().alias("count")
    ).sort(["geo_id", "agegroup", "sex", "age"])
    deso_pairs = {}
    for row in deso_grouped.iter_rows(named=True):
        key = (row["geo_id"], row["agegroup"], row["sex"])
        deso_pairs.setdefault(key, []).append((row["age"], row["count"]))

    kommun_grouped = kommun.group_by(["geo_id", "agegroup", "sex", "age"]).agg(
        pl.col("count").sum().alias("count")
    ).sort(["geo_id", "agegroup", "sex", "age"])
    kommun_pairs = {}
    for row in kommun_grouped.iter_rows(named=True):
        key = (row["geo_id"], row["agegroup"], row["sex"])
        kommun_pairs.setdefault(key, []).append((row["age"], row["count"]))

    national_grouped = kommun.group_by(["agegroup", "sex", "age"]).agg(
        pl.col("count").sum().alias("count")
    ).sort(["agegroup", "sex", "age"])
    national_pairs = {}
    for row in national_grouped.iter_rows(named=True):
        key = (row["agegroup"], row["sex"])
        national_pairs.setdefault(key, []).append((row["age"], row["count"]))

    return deso_pairs, kommun_pairs, national_pairs


def verify_section2_numbers(demand, deso_pairs, kommun_pairs, national_pairs):
    """Re-derives PMD-006 S2's numbers against the full data: demand total,
    deso zero/partial-supply counts and their person-level split, the
    fully-missing desos, kommun-rescue completeness, national-pool bucket
    coverage. Does not take S2's numbers on faith."""
    total_people = int(demand["demand"].sum())
    n_groups = demand.height

    deso_supply = []
    for row in demand.iter_rows(named=True):
        key = (row["census_tract_ID"], row["agegroup"], row["sex"])
        deso_supply.append(sum(c for _, c in deso_pairs.get(key, [])))
    demand = demand.with_columns(pl.Series("deso_supply", deso_supply, dtype=pl.Int64))

    zero = demand.filter(pl.col("deso_supply") == 0)
    partial = demand.filter((pl.col("deso_supply") > 0) & (pl.col("deso_supply") < pl.col("demand")))
    shortfall = demand.filter(pl.col("demand") > pl.col("deso_supply")).with_columns(
        (pl.col("demand") - pl.col("deso_supply")).alias("gap")
    )
    total_shortfall = int(shortfall["gap"].sum()) if shortfall.height else 0
    partial_gap = int(partial.with_columns((pl.col("demand") - pl.col("deso_supply")).alias("gap"))["gap"].sum()) \
        if partial.height else 0
    zero_people = int(zero["demand"].sum()) if zero.height else 0

    # kommun-rescue completeness for every zero-deso-supply group.
    unrescued = []
    for row in zero.iter_rows(named=True):
        kommun_id = row["census_tract_ID"][:4]
        key = (kommun_id, row["agegroup"], row["sex"])
        if sum(c for _, c in kommun_pairs.get(key, [])) == 0:
            unrescued.append(row["census_tract_ID"])

    # fully-missing desos: demand tracts with zero rows at all at deso level
    # (not just suppressed cells) -- distinct from a tract that has *some*
    # deso rows but zero for this particular (agegroup, sex).
    deso_tracts_present = {k[0] for k in deso_pairs}
    demand_tracts = set(demand["census_tract_ID"].unique().to_list())
    fully_missing = sorted(demand_tracts - deso_tracts_present)

    national_bucket_coverage = len(national_pairs)

    return dict(
        total_people=total_people,
        n_groups=n_groups,
        n_zero_supply=zero.height,
        n_shortfall=shortfall.height,
        total_shortfall=total_shortfall,
        partial_shortfall=partial_gap,
        zero_supply_people=zero_people,
        n_unrescued_by_kommun=len(unrescued),
        unrescued_tracts=unrescued,
        fully_missing_desos=fully_missing,
        national_bucket_coverage=national_bucket_coverage,
    )


def run(args):
    t0 = time.time()
    households = pl.read_parquet(args.household_input)
    log.info("Loaded %d households from %s", households.height, args.household_input)

    demand = build_demand(households)
    log.info("Built demand: %d (census_tract_ID, agegroup, sex) groups, %d people total.",
              demand.height, int(demand["demand"].sum()))

    age_pyramid_df = pl.read_parquet(args.age_pyramid_parquet)
    observed_max = int(age_pyramid_df["age"].max())
    if observed_max != EXPECTED_SENIOR_MAX:
        log.warning(
            "age_pyramid.parquet's observed max age is %d, not the expected %d -- using the "
            "observed value for Tier 5's senior upper bound regardless (PMD-006 S4).",
            observed_max, EXPECTED_SENIOR_MAX,
        )
    agegroup_upper = dict(AGEGROUP_FIXED_UPPER, senior=observed_max)
    agegroup_ranges = {g: (AGEGROUP_LOWER[g], agegroup_upper[g]) for g in AGEGROUP_LOWER}

    deso_pairs, kommun_pairs, national_pairs = build_pair_maps(age_pyramid_df, agegroup_upper)

    verified = verify_section2_numbers(demand, deso_pairs, kommun_pairs, national_pairs)
    log.info(
        "S2 re-verification: total_people=%d n_groups=%d zero_supply=%d (%.1f%%) "
        "total_shortfall=%d (%.1f%%) partial_shortfall=%d zero_supply_people=%d "
        "unrescued_by_kommun=%d fully_missing_desos=%s national_bucket_coverage=%d/8",
        verified["total_people"], verified["n_groups"], verified["n_zero_supply"],
        100.0 * verified["n_zero_supply"] / verified["n_groups"],
        verified["total_shortfall"], 100.0 * verified["total_shortfall"] / verified["total_people"],
        verified["partial_shortfall"], verified["zero_supply_people"],
        verified["n_unrescued_by_kommun"], verified["fully_missing_desos"],
        verified["national_bucket_coverage"],
    )
    if verified["n_unrescued_by_kommun"] > 0:
        log.warning(
            "COUNTEREXAMPLE to PMD-006 S2's 'kommun fallback fully rescues all zero-deso "
            "groups': %d group(s) not rescued: %s -- these fall through to Tier 4/5, flagged "
            "explicitly per the brief's checklist.",
            verified["n_unrescued_by_kommun"], verified["unrescued_tracts"][:20],
        )
    if verified["national_bucket_coverage"] < 8:
        log.warning(
            "COUNTEREXAMPLE to PMD-006 S2's 'national pool has all 8 buckets populated': only "
            "%d/8 covered -- some (agegroup, sex) combination(s) will hit Tier 5.",
            verified["national_bucket_coverage"],
        )

    rng = np.random.default_rng(args.seed)

    tier_counts = {
        "deso_exact": 0, "deso_bootstrap": 0, "kommun_exact": 0, "kommun_bootstrap": 0,
        "national_bootstrap": 0, "uniform_fallback": 0,
    }
    out_tracts, out_agegroups, out_sexes, out_ages, out_tiers = [], [], [], [], []

    demand_sorted = demand.sort(["census_tract_ID", "agegroup", "sex"])
    for row in demand_sorted.iter_rows(named=True):
        tract_id, agegroup, sex, demand_n = (
            row["census_tract_ID"], row["agegroup"], row["sex"], row["demand"]
        )
        kommun_id = tract_id[:4]
        d_pairs = deso_pairs.get((tract_id, agegroup, sex), [])
        k_pairs = kommun_pairs.get((kommun_id, agegroup, sex), [])
        n_pairs = national_pairs.get((agegroup, sex), [])
        ages, tiers = assign_ages_for_group(
            rng, demand_n, d_pairs, k_pairs, n_pairs, agegroup,
            agegroup_ranges[agegroup], group_label=(tract_id, agegroup, sex),
        )
        for t in tiers:
            tier_counts[t] += 1
        out_tracts.extend([tract_id] * demand_n)
        out_agegroups.extend([agegroup] * demand_n)
        out_sexes.extend([sex] * demand_n)
        out_ages.extend(ages)
        out_tiers.extend(tiers)

    result = pl.DataFrame({
        "census_tract_ID": out_tracts,
        "agegroup": out_agegroups,
        "sex": out_sexes,
        "age": pl.Series(out_ages, dtype=pl.Int64),
        "assignment_tier": out_tiers,
    })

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
    print("\n=== PMD-006 run summary ===")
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
    print(f"  total people (demand): {v['total_people']:,}")
    print(f"  distinct (census_tract_ID, agegroup, sex) groups: {v['n_groups']:,}")
    print(f"  deso groups with supply < demand: {v['n_shortfall']} "
          f"({100.0 * v['n_shortfall'] / v['n_groups']:.1f}%)")
    print(f"  deso groups with zero supply: {v['n_zero_supply']} "
          f"({100.0 * v['n_zero_supply'] / v['n_groups']:.1f}%)")
    print(f"  total deso shortfall: {v['total_shortfall']:,} "
          f"({100.0 * v['total_shortfall'] / v['total_people']:.1f}% of all people)")
    # total_shortfall can be legitimately 0 (e.g. v0.1.1's unsuppressed tables) -- guard
    # against ZeroDivisionError rather than assume a v0.1.0-style nonzero shortfall always exists.
    partial_pct = (100.0 * v["partial_shortfall"] / v["total_shortfall"]
                   if v["total_shortfall"] else 0.0)
    print(f"    partial-supply share of shortfall: {v['partial_shortfall']:,} "
          f"({partial_pct:.1f}%)")
    print(f"    zero-supply share of shortfall (= of total demand): {v['zero_supply_people']:,} "
          f"({100.0 * v['zero_supply_people'] / v['total_people']:.4f}% of total demand)")
    print(f"  fully-missing desos (no deso rows at all): {v['fully_missing_desos']}")
    print(f"  zero-deso groups NOT rescued by kommun: {v['n_unrescued_by_kommun']}")
    print(f"  national-pool (agegroup, sex) bucket coverage: {v['national_bucket_coverage']}/8")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducibility (mirrors prototype_dynamo.c's --seed "
                         "convention, same as PMD-005's assign_family_type.py). Defaults to a "
                         "time-derived seed if omitted -- either way, the resolved value is "
                         "recorded in the run summary.")
    p.add_argument("--household-input", type=Path, default=DEFAULT_HOUSEHOLD_INPUT,
                    help="PMD-005's dynamo_family_type_assignment.parquet path")
    p.add_argument("--age-pyramid-parquet", type=Path, default=DEFAULT_AGE_PYRAMID_PARQUET,
                    help="age_pyramid.parquet path")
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
