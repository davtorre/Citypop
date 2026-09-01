#!/usr/bin/env python3
"""PMD-007 -- activity (professional condition) assignment for the DYNAMO
synthetic population.

Reads PMD-006's completed age-assignment deliverable
(dynamo_age_assignment.parquet -- one row per agent, with census_tract_ID/
agegroup/sex/age) and assigns an `activity` (SCB professional_condition:
employed / unemployed / student) to every agent, using
professional_condition.parquet (deso- and kommun-level activity x age_band
x sex counts) as the source of truth.

Two-part procedure, not a single ladder end to end (see CODEBOOK.md's B1
`activity` definition):

  Step 0 -- deterministic codebook rule, no resampling: age 0 is always
  "unemployed" (SCB's infant catch-all), ages 1-18 are always "student"
  (preschool + school, no other condition needed). These ages are already
  fully determined by age alone -- resampling them would risk contradicting
  a known fact, not reconstruct an unknown one.

  Ladder (age >= 19 only) -- same deso -> kommun -> national -> uniform
  five-tier shape as PMD-006's age ladder, just categorical (activity) in
  place of numeric (age), against professional_condition.parquet's 5-yr
  age_band x sex grain instead of age_pyramid's single-year age.

Pure postprocessing: does not touch prototype_dynamo.c, the Makefile, or
any existing prototypes/data/*.parquet file in place.

Run with scripts/report_generation/.venv activated (polars only, no new
deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/assign_activity.py --seed 42

See briefs/PMD-007.md for the full spec. Sort-before-shuffle discipline
(PMD-006 S0, itself fixing a bug PMD-005 hit) applies to every per-group
pool here too -- baked in from the start, not rediscovered a third time.
"""
import argparse
import logging
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_AGE_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_age_assignment.parquet"
DEFAULT_PROFESSIONAL_CONDITION_PARQUET = (
    REPO_ROOT / "data" / "dynamo-ab-2020-v0.1.0" / "tables" / "professional_condition.parquet"
)
DEFAULT_AGE_SEX_PARQUET = REPO_ROOT / "data" / "dynamo-ab-2020-v0.1.0" / "tables" / "age_sex.parquet"
DEFAULT_OUTPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_activity_assignment.parquet"

ACTIVITY_VALUES = ("employed", "unemployed", "student")

log = logging.getLogger("assign_activity")


# ── Step 0: deterministic codebook rule (CODEBOOK.md B1) ────────────────────

def codebook_rule_activity(age):
    """age -> forced activity, or None if this age falls through to the
    ladder (age >= 19). Not a statistical regularity -- this is how the
    register variable was constructed (CODEBOOK.md B1): age 0 is always
    "unemployed" (SCB's infant catch-all, no clean job-seeker flag), ages
    1-18 are always "student" (preschool 1-6 + school 7-18)."""
    if age == 0:
        return "unemployed"
    if 1 <= age <= 18:
        return "student"
    return None


# ── age_band edge parsing -- observed labels, not agegroup's cutoffs ───────

_BAND_RE = re.compile(r"^(\d+)-(\d+)$")
_OPEN_ENDED_RE = re.compile(r"^(\d+)\+$")


def parse_age_band_edges(labels):
    """Parses professional_condition.parquet's own 18 age_band labels (e.g.
    "5-9" -> (5, 9), "85+" -> (85, inf)) into {label: (lo, hi)} -- PMD-007
    S1: these edges must come from the table itself, not agegroup's
    child/youth/adult/senior cutoffs (an unrelated partition of the same
    age axis)."""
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
    over the parsed edges (highest lo first, matching PMD-006's
    agegroup_of_age_expr pattern)."""
    expr = pl.lit(None, dtype=pl.Utf8)
    for label, (lo, hi) in sorted(edges.items(), key=lambda kv: kv[1][0], reverse=True):
        cond = (pl.col("age") >= lo) if hi == float("inf") else ((pl.col("age") >= lo) & (pl.col("age") <= hi))
        expr = pl.when(cond).then(pl.lit(label)).otherwise(expr)
    return expr


# ── Tier 1-5 core: pure numpy/python, no polars/IO -- unit-tested directly ──
# ── in test_assign_activity.py. ─────────────────────────────────────────────

def _exact_then_bootstrap(rng, demand_n, pairs, exact_tier, bootstrap_tier):
    """Same shared core as PMD-006's assign_age._exact_then_bootstrap:
    pairs `demand_n` slots against `pairs` (list[(activity, count)],
    already sorted by the caller -- sort-before-shuffle) exact
    without-replacement up to min(demand, supply), then i.i.d. bootstrap
    (weighted by the same pairs) for any excess."""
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


def assign_activities_for_group(rng, demand_n, deso_pairs, kommun_pairs, national_pairs,
                                 group_label=None):
    """Assigns activity + assignment_tier to `demand_n` age>=19 agents of
    one (census_tract_ID, age_band, sex) group, per PMD-007 S5's ladder
    (Step 0's deterministic rule is applied by the caller before this is
    ever called -- this function only ever sees ladder-eligible demand).

    deso_pairs / kommun_pairs / national_pairs: list[(activity, count)],
      already sorted by the caller (sort-before-shuffle). Each may be
      empty.
    group_label: for log messages only (Tier 5 warning).

    Returns (activities, tiers), both length demand_n. Widening never skips
    a level with any supply at all: deso partial supply never escapes to
    kommun; only a genuinely-zero deso group does (Non-goals).
    """
    if demand_n == 0:
        return [], []

    deso_supply_n = sum(c for _, c in deso_pairs)
    if deso_supply_n > 0:
        activities, tiers, _, _ = _exact_then_bootstrap(
            rng, demand_n, deso_pairs, "deso_exact", "deso_bootstrap"
        )
        return activities, tiers

    # Tier 3 -- deso has zero supply for this group: fall back one
    # geography level, same exact+bootstrap two-step against kommun.
    kommun_supply_n = sum(c for _, c in kommun_pairs)
    if kommun_supply_n > 0:
        activities, tiers, _, _ = _exact_then_bootstrap(
            rng, demand_n, kommun_pairs, "kommun_exact", "kommun_bootstrap"
        )
        return activities, tiers

    # Tier 4 -- kommun is also empty for this (age_band, sex) nationally:
    # bootstrap from the self-derived national pool.
    if national_pairs:
        vals = np.array([v for v, _ in national_pairs], dtype=object)
        weights = np.array([c for _, c in national_pairs], dtype=np.float64)
        weights = weights / weights.sum()
        draws = rng.choice(vals, size=demand_n, p=weights)
        return list(draws), ["national_bootstrap"] * demand_n

    # Tier 5 -- last resort. `activity` is categorical, not numeric (unlike
    # PMD-006's age Tier 5): a uniform draw over the 3 activity values, not
    # a numeric range. Should never trigger given PMD-007 S3's numbers, but
    # must exist and must not silently drop/crash.
    draws = rng.choice(ACTIVITY_VALUES, size=demand_n)
    log.warning(
        "Tier 5 (uniform_fallback) triggered for group=%r: %d agent(s) got "
        "activity ~ Uniform{employed, unemployed, student} -- zero supply at "
        "deso, kommun, and national-pooled level.", group_label, demand_n,
    )
    return list(draws), ["uniform_fallback"] * demand_n


# ── I/O / orchestration ──────────────────────────────────────────────────

def build_pair_maps(pc_df, edges):
    """professional_condition.parquet -> (deso_pairs, kommun_pairs,
    national_pairs), each {key: [(activity, count), ...]} sorted by
    activity -- sort-before-shuffle discipline applied to all three pools
    (PMD-006 S0's fix, baked in from the start rather than rediscovered)."""
    deso = pc_df.filter(pl.col("geo_level") == "deso")
    kommun = pc_df.filter(pl.col("geo_level") == "kommun")

    deso_grouped = deso.group_by(["geo_id", "age_band", "sex", "activity"]).agg(
        pl.col("count").sum().alias("count")
    ).sort(["geo_id", "age_band", "sex", "activity"])
    deso_pairs = {}
    for row in deso_grouped.iter_rows(named=True):
        key = (row["geo_id"], row["age_band"], row["sex"])
        deso_pairs.setdefault(key, []).append((row["activity"], row["count"]))

    kommun_grouped = kommun.group_by(["geo_id", "age_band", "sex", "activity"]).agg(
        pl.col("count").sum().alias("count")
    ).sort(["geo_id", "age_band", "sex", "activity"])
    kommun_pairs = {}
    for row in kommun_grouped.iter_rows(named=True):
        key = (row["geo_id"], row["age_band"], row["sex"])
        kommun_pairs.setdefault(key, []).append((row["activity"], row["count"]))

    # National pool restricted to the 15 ladder-relevant bands (age >= 19) --
    # the 3 child-only bands (0-4, 5-9, 10-14) are entirely covered by
    # Step 0's deterministic rule and never reach the ladder, so pooling
    # them nationally would just be dead weight.
    ladder_bands = {label for label, (lo, hi) in edges.items() if hi >= 19}
    national_grouped = kommun.filter(pl.col("age_band").is_in(ladder_bands)).group_by(
        ["age_band", "sex", "activity"]
    ).agg(pl.col("count").sum().alias("count")).sort(["age_band", "sex", "activity"])
    national_pairs = {}
    for row in national_grouped.iter_rows(named=True):
        key = (row["age_band"], row["sex"])
        national_pairs.setdefault(key, []).append((row["activity"], row["count"]))

    return deso_pairs, kommun_pairs, national_pairs


def verify_prefilter(age_df):
    """Re-derives PMD-007 S2's pre-filter counts and both corroborating
    checks against the full data, including the deso-level check S2 says
    wasn't done this session."""
    total = age_df.height
    n_age0 = age_df.filter(pl.col("age") == 0).height
    n_age1_18 = age_df.filter((pl.col("age") >= 1) & (pl.col("age") <= 18)).height
    n_ladder = age_df.filter(pl.col("age") >= 19).height
    return dict(
        total=total, n_age0=n_age0, n_age1_18=n_age1_18, n_ladder=n_ladder,
        bypass_total=n_age0 + n_age1_18,
        bypass_pct=100.0 * (n_age0 + n_age1_18) / total if total else 0.0,
    )


def verify_prefilter_corroboration(pc_df):
    """Both corroborating checks from PMD-007 S2, at BOTH geo levels (S2
    only checked kommun; deso is the counterexample-worth-flagging gap this
    brief explicitly calls out). Returns a dict; any nonzero
    employed/unemployed in the two purely-scholastic bands (5-9, 10-14) at
    either level is a counterexample, not something to silently absorb."""
    results = {}
    for level in ("kommun", "deso"):
        sub = pc_df.filter(pl.col("geo_level") == level)
        band_totals = {}
        for band in ("5-9", "10-14"):
            g = sub.filter(pl.col("age_band") == band).group_by("activity").agg(
                pl.col("count").sum().alias("count")
            )
            by_activity = dict(zip(g["activity"].to_list(), g["count"].to_list()))
            band_totals[band] = by_activity
        results[level] = band_totals
    return results


def run(args):
    t0 = time.time()
    age_df = pl.read_parquet(args.age_input)
    log.info("Loaded %d agents from %s", age_df.height, args.age_input)

    prefilter_stats = verify_prefilter(age_df)
    log.info(
        "S2 pre-filter re-verification: age==0 -> %d, 1<=age<=18 -> %d, bypass_total=%d "
        "(%.1f%%), ladder-eligible (age>=19)=%d",
        prefilter_stats["n_age0"], prefilter_stats["n_age1_18"], prefilter_stats["bypass_total"],
        prefilter_stats["bypass_pct"], prefilter_stats["n_ladder"],
    )

    pc_df = pl.read_parquet(args.professional_condition_parquet)
    corroboration = verify_prefilter_corroboration(pc_df)
    log.info("S2 corroboration (5-9 / 10-14 bands, both geo levels): %s", corroboration)
    counterexamples = []
    for level, bands in corroboration.items():
        for band, by_activity in bands.items():
            non_student = {k: v for k, v in by_activity.items() if k != "student" and v}
            if non_student:
                counterexamples.append((level, band, non_student))
    if counterexamples:
        log.warning(
            "COUNTEREXAMPLE to PMD-007 S2's 'age_band 5-9/10-14 are exactly 100%% student': "
            "%s -- flagged explicitly, pre-filter NOT overridden.", counterexamples,
        )
    else:
        # No format args here (unlike the warning branch above) -- logging
        # only applies %-substitution when args is non-empty, so a literal
        # single '%' (not '%%') is what actually prints "100%".
        log.info("No counterexample: age_band 5-9/10-14 are exactly 100% student at both "
                  "kommun and deso level (deso re-checked, not just kommun as S2's own session did).")

    age_sex_df = pl.read_parquet(args.age_sex_parquet) if args.age_sex_parquet.exists() else None
    pc_bands = sorted(pc_df["age_band"].unique().to_list())
    if age_sex_df is not None:
        age_sex_bands = sorted(age_sex_df["age_band"].unique().to_list())
        if pc_bands != age_sex_bands:
            log.warning(
                "COUNTEREXAMPLE to PMD-007 S1's 'observed edges match age_sex.parquet's own "
                "bands': professional_condition=%s vs age_sex=%s -- using professional_condition's "
                "own bands regardless (S1 mandate), flagged rather than silently reconciled.",
                pc_bands, age_sex_bands,
            )
        else:
            log.info("age_band edges cross-checked against age_sex.parquet: identical (%d bands).",
                      len(pc_bands))

    edges = parse_age_band_edges(pc_bands)

    # Step 0: deterministic codebook rule -- no resampling.
    codebook_rows = age_df.filter(pl.col("age") <= 18).with_columns(
        pl.when(pl.col("age") == 0).then(pl.lit("unemployed")).otherwise(pl.lit("student")).alias("activity"),
        pl.lit("codebook_rule").alias("assignment_tier"),
    ).select("census_tract_ID", "sex", "age", "activity", "assignment_tier")

    # Ladder: age >= 19 only.
    ladder_df = age_df.filter(pl.col("age") >= 19).with_columns(
        age_band_of_age_expr(edges).alias("age_band")
    )
    if ladder_df.filter(pl.col("age_band").is_null()).height:
        bad = ladder_df.filter(pl.col("age_band").is_null())["age"].unique().to_list()
        raise ValueError(f"ladder-eligible ages with no matching age_band bucket: {bad}")

    deso_pairs, kommun_pairs, national_pairs = build_pair_maps(pc_df, edges)

    demand = ladder_df.group_by(["census_tract_ID", "age_band", "sex"]).len().rename({"len": "demand"})
    verified = verify_section3_numbers(demand, deso_pairs, kommun_pairs, national_pairs)
    log.info(
        "S3 re-verification (ladder-eligible only): n_groups=%d total_people=%d "
        "zero_supply=%d (%.2f%%, %d people) total_shortfall=%d partial_share=%d "
        "unrescued_by_kommun=%d fully_missing_desos=%d",
        verified["n_groups"], verified["total_people"], verified["n_zero_supply"],
        100.0 * verified["n_zero_supply"] / verified["n_groups"], verified["zero_supply_people"],
        verified["total_shortfall"], verified["partial_shortfall"],
        verified["n_unrescued_by_kommun"], verified["n_fully_missing_desos"],
    )
    if verified["n_unrescued_by_kommun"] > 0:
        log.warning(
            "COUNTEREXAMPLE to PMD-007 S3's 'kommun fallback rescues all zero-deso groups': "
            "%d not rescued -- falls through to Tier 4/5, flagged explicitly.",
            verified["n_unrescued_by_kommun"],
        )
    n_ladder_buckets = sum(1 for lo, hi in edges.values() if hi >= 19) * 2  # x2 sexes
    if verified["national_bucket_coverage"] < n_ladder_buckets:
        log.warning(
            "COUNTEREXAMPLE to PMD-007 S3's 'national buckets fully populated': only %d/%d "
            "(age_band, sex) combinations covered -- some will hit Tier 5.",
            verified["national_bucket_coverage"], n_ladder_buckets,
        )
    else:
        log.info("National-pool bucket coverage: %d/%d -- no counterexample.",
                  verified["national_bucket_coverage"], n_ladder_buckets)

    rng = np.random.default_rng(args.seed)

    tier_counts = {
        "codebook_rule": codebook_rows.height, "deso_exact": 0, "deso_bootstrap": 0,
        "kommun_exact": 0, "kommun_bootstrap": 0, "national_bootstrap": 0, "uniform_fallback": 0,
    }
    out_tracts, out_sexes, out_ages, out_activities, out_tiers = [], [], [], [], []

    demand_sorted = ladder_df.group_by(["census_tract_ID", "age_band", "sex"]).agg(
        pl.col("age").alias("ages")
    ).sort(["census_tract_ID", "age_band", "sex"])
    for row in demand_sorted.iter_rows(named=True):
        tract_id, age_band, sex, ages = row["census_tract_ID"], row["age_band"], row["sex"], row["ages"]
        demand_n = len(ages)
        kommun_id = tract_id[:4]
        d_pairs = deso_pairs.get((tract_id, age_band, sex), [])
        k_pairs = kommun_pairs.get((kommun_id, age_band, sex), [])
        n_pairs = national_pairs.get((age_band, sex), [])
        activities, tiers = assign_activities_for_group(
            rng, demand_n, d_pairs, k_pairs, n_pairs, group_label=(tract_id, age_band, sex),
        )
        for t in tiers:
            tier_counts[t] += 1
        out_tracts.extend([tract_id] * demand_n)
        out_sexes.extend([sex] * demand_n)
        out_ages.extend(ages)
        out_activities.extend(activities)
        out_tiers.extend(tiers)

    ladder_result = pl.DataFrame({
        "census_tract_ID": out_tracts, "sex": out_sexes,
        "age": pl.Series(out_ages, dtype=pl.Int64),
        "activity": out_activities, "assignment_tier": out_tiers,
    })

    result = pl.concat([codebook_rows, ladder_result])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(args.output)

    elapsed = time.time() - t0
    summary = dict(
        seed=args.seed,
        total_rows=result.height,
        tier_counts=tier_counts,
        prefilter_stats=prefilter_stats,
        corroboration=corroboration,
        counterexamples=counterexamples,
        verified_section3=verified,
        output_path=str(args.output),
        elapsed_s=round(elapsed, 1),
    )
    print_run_summary(summary)
    return summary


def verify_section3_numbers(demand, deso_pairs, kommun_pairs, national_pairs):
    """Re-derives PMD-007 S3's numbers against the full data (ladder-
    eligible population only)."""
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
    partial = demand.filter((pl.col("deso_supply") > 0) & (pl.col("deso_supply") < pl.col("demand")))
    shortfall = demand.filter(pl.col("demand") > pl.col("deso_supply")).with_columns(
        (pl.col("demand") - pl.col("deso_supply")).alias("gap")
    )
    total_shortfall = int(shortfall["gap"].sum()) if shortfall.height else 0
    partial_gap = int(partial.with_columns((pl.col("demand") - pl.col("deso_supply")).alias("gap"))["gap"].sum()) \
        if partial.height else 0
    zero_people = int(zero["demand"].sum()) if zero.height else 0

    unrescued = zero.filter(pl.col("kommun_supply") == 0)

    deso_tracts_present = {k[0] for k in deso_pairs}
    demand_tracts = set(demand["census_tract_ID"].unique().to_list())
    fully_missing = sorted(demand_tracts - deso_tracts_present)

    # National-pool bucket coverage: how many of the 15 ladder-relevant
    # age_band x 2 sexes = 30 possible (age_band, sex) combinations have a
    # non-empty national_pairs entry -- independent of what's actually
    # demanded this run, since it's the backstop for whatever the ladder
    # might need, not just what it happened to need here.
    national_bucket_coverage = len(national_pairs)

    return dict(
        total_people=total_people,
        n_groups=n_groups,
        n_zero_supply=zero.height,
        zero_supply_people=zero_people,
        total_shortfall=total_shortfall,
        partial_shortfall=partial_gap,
        n_unrescued_by_kommun=unrescued.height,
        n_fully_missing_desos=len(fully_missing),
        fully_missing_desos=fully_missing,
        national_bucket_coverage=national_bucket_coverage,
    )


def print_run_summary(summary):
    print("\n=== PMD-007 run summary ===")
    print(f"seed: {summary['seed']}")
    print(f"total rows written: {summary['total_rows']:,}")
    print(f"output: {summary['output_path']}")
    print(f"elapsed: {summary['elapsed_s']}s")
    print("tier counts:")
    for tier, n in summary["tier_counts"].items():
        pct = 100.0 * n / summary["total_rows"] if summary["total_rows"] else 0.0
        print(f"  {tier}: {n:,} ({pct:.4f}%)")
    p = summary["prefilter_stats"]
    print("S2 pre-filter re-verified numbers:")
    print(f"  age==0 -> unemployed: {p['n_age0']:,}")
    print(f"  1<=age<=18 -> student: {p['n_age1_18']:,}")
    print(f"  bypass total: {p['bypass_total']:,} ({p['bypass_pct']:.1f}% of population)")
    print(f"  ladder-eligible (age>=19): {p['n_ladder']:,}")
    print(f"  corroboration (5-9/10-14 bands, kommun+deso): {summary['corroboration']}")
    print(f"  counterexamples found: {summary['counterexamples'] or 'none'}")
    v = summary["verified_section3"]
    print("S3 re-verified numbers (ladder-eligible only):")
    print(f"  distinct groups: {v['n_groups']:,}, total people: {v['total_people']:,}")
    print(f"  deso zero-supply groups: {v['n_zero_supply']} ({v['zero_supply_people']:,} people)")
    print(f"  total shortfall: {v['total_shortfall']:,} (partial-supply share: {v['partial_shortfall']:,})")
    print(f"  unrescued by kommun: {v['n_unrescued_by_kommun']}")
    print(f"  fully-missing desos: {v['n_fully_missing_desos']} {v['fully_missing_desos']}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducibility (mirrors PMD-005/006's --seed convention). "
                         "Defaults to a time-derived seed if omitted -- either way, the resolved "
                         "value is recorded in the run summary.")
    p.add_argument("--age-input", type=Path, default=DEFAULT_AGE_INPUT,
                    help="PMD-006's dynamo_age_assignment.parquet path")
    p.add_argument("--professional-condition-parquet", type=Path,
                    default=DEFAULT_PROFESSIONAL_CONDITION_PARQUET,
                    help="professional_condition.parquet path")
    p.add_argument("--age-sex-parquet", type=Path, default=DEFAULT_AGE_SEX_PARQUET,
                    help="age_sex.parquet path, used only for the S1 age_band cross-check")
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
