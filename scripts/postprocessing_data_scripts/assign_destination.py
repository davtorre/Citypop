#!/usr/bin/env python3
"""PMD-012 -- derive `activity_detail`/`od_key` and assign a destination
building to every relevant agent in dynamo_full_population.parquet.

Two jobs, in order:

  Section 2 -- `activity_detail` derivation. Pure function of
      (activity, sector, age), all already on the population table post
      PMD-011/PMD-014 -- deterministic, no resampling, no ladder (same
      status as PMD-007's own codebook pre-filter). `od_key` is a derived
      key on top of it (`unknown_industry` -> `none`, everything else
      unchanged) used only for the joins below and by PMD-013.

  Section 3 -- destination geography. For every agent with `od_key not in
      {"none"}`, a three-rung ladder against od_by_activity.parquet
      (deso exact/bootstrap -> kommun fallback -> national-pooled
      fallback, defensive). Unlike PMD-005-PMD-009's household-level
      ladders, this is an ordinary weighted-with-replacement multinomial
      draw against a count distribution, not a finite pool being
      exhausted -- no align()/bootstrap-padding distinction needed.

  Section 4 -- destination building. Capacity-weighted draw (with
      replacement, no hard cap -- PMD-012 S4 explicitly defers a real
      capacity constraint to a future brief) within the dest_geo_id chosen
      in Section 3, against buildings.parquet filtered to the matching
      category/subtype-or-sector. PMD-012's own text doesn't anticipate
      building-level supply gaps at the exact dest_geo_id -- found some
      empirically while scoping this brief (small: 0-47 desos per sector
      out of ~5,500-6,100 with OD flow, 0 gaps at kommun level for any
      od_key) -- handled with a two-tier defensive fallback
      (deso -> kommun -> national) mirroring this whole codebase's
      existing "escalate only when a pool is genuinely empty" philosophy,
      not a new mechanism. Tracked in its own `building_tier` column
      (not in PMD-012's original column list, added for the same
      traceability every other ladder stage in this pipeline gets).

Depends on PMD-011's output (dynamo_full_population.parquet, rebuilt
against the deep v0.1.1 checkpoint) with PMD-014's reconcile fix already
applied. Pure postprocessing: does not touch prototype_dynamo.c, the
Makefile, or re-run PMD-005-PMD-009's own assignment logic.

Run with scripts/report_generation/.venv activated (polars only, no new
deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/assign_destination.py --seed 42

See briefs/PMD-012.md for the full spec.
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_POPULATION_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_full_population.parquet"
DEFAULT_OD_BY_ACTIVITY_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "od_by_activity.parquet"
)
DEFAULT_BUILDINGS_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "buildings.parquet"
)
DEFAULT_OUTPUT = DEFAULT_POPULATION_INPUT  # updated in place, PMD-012 S5

SECTOR_KEYS = ("ms_01", "ms_02", "ms_03", "ms_04", "ms_05", "ms_06")
SCHOOL_LEVELS = ("preschool", "compulsory", "upper_secondary", "higher")

log = logging.getLogger("assign_destination")


# ── Section 2: activity_detail / od_key (deterministic) ───────────────────

def activity_detail_expr():
    """PMD-012 S2's table, as a vectorized polars expression. Age-band
    cutoffs (preschool 1-5, compulsory 6-15, upper_secondary 16-19,
    higher 20+) are the explicit, user-confirmed assumption documented in
    the brief -- not adjusted here."""
    sector_is_category = pl.col("sector").is_in(list(SECTOR_KEYS))
    return (
        pl.when((pl.col("activity") == "employed") & sector_is_category)
        .then(pl.col("sector"))
        .when((pl.col("activity") == "employed") & (pl.col("sector") == "NA"))
        .then(pl.lit("unknown_industry"))
        .when((pl.col("activity") == "student") & pl.col("age").is_between(1, 5))
        .then(pl.lit("preschool"))
        .when((pl.col("activity") == "student") & pl.col("age").is_between(6, 15))
        .then(pl.lit("compulsory"))
        .when((pl.col("activity") == "student") & pl.col("age").is_between(16, 19))
        .then(pl.lit("upper_secondary"))
        .when((pl.col("activity") == "student") & (pl.col("age") >= 20))
        .then(pl.lit("higher"))
        .when(pl.col("activity") == "unemployed")
        .then(pl.lit("none"))
        .otherwise(None)
        .alias("activity_detail")
    )


def od_key_expr():
    return (
        pl.when(pl.col("activity_detail") == "unknown_industry")
        .then(pl.lit("none"))
        .otherwise(pl.col("activity_detail"))
        .alias("od_key")
    )


def verify_activity_detail_coverage(pop):
    """S2's required validation: 100% coverage (no nulls), and the
    age==0-and-student contradiction check PMD-007's own codebook
    invariant demands stay at 0 (PMD-014 fixed reconcile_full_population.py
    so this now holds -- re-verify rather than trust)."""
    n_null = pop.filter(pl.col("activity_detail").is_null()).height
    if n_null:
        breakdown = (
            pop.filter(pl.col("activity_detail").is_null())
            .group_by(["activity", "age"]).len().sort("len", descending=True)
        )
        raise AssertionError(
            f"activity_detail has {n_null} null row(s) -- 100% coverage required (PMD-012 S2). "
            f"Breakdown by (activity, age): {breakdown.head(10).to_dicts()}"
        )
    n_contradiction = pop.filter((pl.col("age") == 0) & (pl.col("activity") == "student")).height
    if n_contradiction:
        raise AssertionError(
            f"age==0 & activity=='student': {n_contradiction} row(s) -- contradicts PMD-007's own "
            f"codebook invariant (PMD-012 S2 explicit stop condition). Do not pick a level for "
            f"these rows -- this needs the same PMD-014-style fix upstream, not a workaround here."
        )
    log.info("S2 coverage OK: activity_detail 100%% filled, 0 age==0-and-student contradictions.")


def verify_od_reconciliation(pop, od_df):
    """S2's required national reconciliation: activity_detail's own school-
    level counts vs od_by_activity's kommun-level per-level trip totals.
    Not expected to match exactly (trip totals vs. headcount census), but
    must stay within roughly 2x -- otherwise the cutoffs need revisiting,
    per the brief."""
    pop_counts = (
        pop.filter(pl.col("activity_detail").is_in(SCHOOL_LEVELS))
        .group_by("activity_detail").len().rename({"activity_detail": "level", "len": "pop_count"})
    )
    od_counts = (
        od_df.filter((pl.col("geo_level") == "kommun") & pl.col("activity").is_in(SCHOOL_LEVELS))
        .group_by("activity").agg(pl.col("count").sum())
        .rename({"activity": "level", "count": "od_count"})
    )
    merged = pop_counts.join(od_counts, on="level", how="full", coalesce=True).sort("level")
    rows = merged.to_dicts()
    for row in rows:
        pop_c, od_c = row["pop_count"], row["od_count"]
        if not pop_c or not od_c:
            raise AssertionError(f"S2 reconciliation: level {row['level']!r} missing from one side "
                                  f"entirely -- {row}")
        ratio = max(pop_c, od_c) / min(pop_c, od_c)
        if ratio > 2.0:
            raise AssertionError(
                f"S2 reconciliation FAILED: level {row['level']!r} pop_count={pop_c:,} "
                f"od_count={od_c:,} (ratio {ratio:.2f}x) -- off by more than 2x, per the brief "
                f"this means the age cutoffs need revisiting, not pushing through."
            )
    log.info("S2 reconciliation OK (within 2x for every school level): %s", rows)
    return rows


# ── Section 3: destination geo (deso -> kommun -> national ladder) ────────

def build_od_pools(od_df):
    """Returns (deso_pools, kommun_pools, national_pools), each a dict
    keyed by the group tuple -> sorted (dest_geo_id, count) polars
    DataFrame (sort-before-shuffle discipline, same as every prior brief
    -- group_by/partition_by row order isn't guaranteed seed-stable across
    process runs)."""
    deso_df = od_df.filter(pl.col("geo_level") == "deso").sort(["origin_geo_id", "activity", "dest_geo_id"])
    deso_pools = deso_df.partition_by(["origin_geo_id", "activity"], maintain_order=True, as_dict=True)

    kommun_df = od_df.filter(pl.col("geo_level") == "kommun").sort(["origin_geo_id", "activity", "dest_geo_id"])
    kommun_pools = kommun_df.partition_by(["origin_geo_id", "activity"], maintain_order=True, as_dict=True)

    national_df = (
        kommun_df.group_by(["dest_geo_id", "activity"]).agg(pl.col("count").sum())
        .sort(["activity", "dest_geo_id"])
    )
    national_pools = national_df.partition_by(["activity"], maintain_order=True, as_dict=True)

    return deso_pools, kommun_pools, national_pools


def sample_weighted(rng, ids, weights, n):
    w = np.asarray(weights, dtype=np.float64)
    p = w / w.sum()
    idx = rng.choice(len(ids), size=n, replace=True, p=p)
    return ids[idx]


def assign_destination_geo(rng, demand, deso_pools, kommun_pools, national_pools):
    """demand: DataFrame with columns [_row_id, census_tract_ID, kommun_id, od_key].
    Returns a DataFrame [_row_id, dest_geo_id, activity_detail_tier]."""
    demand_sorted = demand.sort(["census_tract_ID", "od_key", "_row_id"])
    groups = demand_sorted.partition_by(["census_tract_ID", "od_key"], maintain_order=True, as_dict=True)

    row_ids_out, dest_out, tier_out = [], [], []
    tier_counts = {"deso_od": 0, "kommun_od": 0, "national_od_fallback": 0}
    for key in sorted(groups.keys()):
        tract, od_key = key
        g = groups[key]
        n = g.height
        row_ids = g["_row_id"].to_numpy()

        pool = deso_pools.get((tract, od_key))
        if pool is not None and pool.height:
            tier = "deso_od"
        else:
            kommun_id = tract[:4]
            pool = kommun_pools.get((kommun_id, od_key))
            if pool is not None and pool.height:
                tier = "kommun_od"
            else:
                pool = national_pools.get((od_key,))
                if pool is None or not pool.height:
                    raise AssertionError(
                        f"S3: od_key {od_key!r} has zero rows even in the national-pooled fallback "
                        f"-- od_by_activity's own activity marginal should cover all 11 values."
                    )
                tier = "national_od_fallback"

        dest_ids = sample_weighted(rng, pool["dest_geo_id"].to_numpy(), pool["count"].to_numpy(), n)
        row_ids_out.append(row_ids)
        dest_out.append(dest_ids)
        tier_out.append(np.full(n, tier))
        tier_counts[tier] += n

    result = pl.DataFrame({
        "_row_id": np.concatenate(row_ids_out),
        "dest_geo_id": np.concatenate(dest_out),
        "activity_detail_tier": np.concatenate(tier_out),
    })
    return result, tier_counts


# ── Section 4: destination building (capacity-weighted draw) ──────────────

def build_building_pools(buildings_df):
    """Returns (deso_pools, kommun_pools, national_pools) keyed by
    (supply_key, geo_id) / (supply_key,) -> sorted (building_id, capacity)
    DataFrame. supply_key unifies local_unit's `sector` and school's
    `subtype` into the same od_key-shaped vocabulary."""
    relevant = buildings_df.filter(pl.col("category").is_in(["local_unit", "school"])).with_columns(
        pl.when(pl.col("category") == "local_unit").then(pl.col("sector")).otherwise(pl.col("subtype"))
        .alias("supply_key")
    )

    deso_df = relevant.filter(pl.col("deso").is_not_null()).sort(["supply_key", "deso", "building_id"])
    deso_pools = deso_df.partition_by(["supply_key", "deso"], maintain_order=True, as_dict=True)

    kommun_df = relevant.sort(["supply_key", "kommun", "building_id"])
    kommun_pools = kommun_df.partition_by(["supply_key", "kommun"], maintain_order=True, as_dict=True)

    national_df = relevant.sort(["supply_key", "building_id"])
    national_pools = national_df.partition_by(["supply_key"], maintain_order=True, as_dict=True)

    return deso_pools, kommun_pools, national_pools


def assign_buildings(rng, dest_assignment, deso_b_pools, kommun_b_pools, national_b_pools):
    """dest_assignment: DataFrame [_row_id, od_key, dest_geo_id, activity_detail_tier].
    Returns [_row_id, building_id, building_tier]."""
    d = dest_assignment.sort(["dest_geo_id", "od_key", "activity_detail_tier", "_row_id"])
    groups = d.partition_by(["dest_geo_id", "od_key", "activity_detail_tier"], maintain_order=True, as_dict=True)

    row_ids_out, building_out, tier_out = [], [], []
    tier_counts = {"exact_geo": 0, "kommun_fallback": 0, "national_fallback": 0}
    for key in sorted(groups.keys()):
        dest_geo_id, od_key, geo_tier = key
        g = groups[key]
        n = g.height
        row_ids = g["_row_id"].to_numpy()
        is_deso_level = (geo_tier == "deso_od")

        pool = (deso_b_pools if is_deso_level else kommun_b_pools).get((od_key, dest_geo_id))
        if pool is not None and pool.height:
            b_tier = "exact_geo"
        elif is_deso_level:
            # deso-level destination with zero matching building supply at that exact deso
            # (a real, small gap found empirically while scoping this brief -- see module
            # docstring) -- escalate to the deso's own containing kommun, same "escalate
            # only when genuinely empty" principle as every other ladder in this codebase.
            kommun_of_dest = dest_geo_id[:4]
            pool = kommun_b_pools.get((od_key, kommun_of_dest))
            if pool is not None and pool.height:
                b_tier = "kommun_fallback"
            else:
                pool = national_b_pools.get((od_key,))
                b_tier = "national_fallback"
        else:
            # kommun-level destination (from S3's kommun_od/national_od_fallback rungs)
            # with zero matching supply even at kommun level -- not observed on real data
            # (kommun-level building supply covers 100% of every od_key), but defensive.
            pool = national_b_pools.get((od_key,))
            b_tier = "national_fallback"

        if pool is None or not pool.height:
            raise AssertionError(
                f"S4: od_key {od_key!r} has zero matching building supply even in the national "
                f"fallback -- buildings.parquet's own category/subtype-or-sector coverage should "
                f"be complete for all 10 non-'none' od_key values."
            )

        building_ids = sample_weighted(rng, pool["building_id"].to_numpy(), pool["capacity"].to_numpy(), n)
        row_ids_out.append(row_ids)
        building_out.append(building_ids)
        tier_out.append(np.full(n, b_tier))
        tier_counts[b_tier] += n

    result = pl.DataFrame({
        "_row_id": np.concatenate(row_ids_out),
        "building_id": np.concatenate(building_out),
        "building_tier": np.concatenate(tier_out),
    })
    return result, tier_counts


def oversubscription_report(final_pop, buildings_df, top_n=20):
    assigned_counts = (
        final_pop.filter(pl.col("building_id").is_not_null())
        .group_by("building_id").len().rename({"len": "assigned_count"})
    )
    joined = assigned_counts.join(
        buildings_df.select("building_id", "capacity"), on="building_id", how="left"
    ).with_columns((pl.col("assigned_count") / pl.col("capacity")).alias("ratio"))
    return joined.sort("ratio", descending=True).head(top_n)


def check_null_deso_buildings_kommun_completeness(buildings_df):
    null_deso = buildings_df.filter(pl.col("deso").is_null())
    null_both = null_deso.filter(pl.col("kommun").is_null())
    return null_deso.height, buildings_df.height, null_both.height


def run(args):
    t0 = time.time()

    pop = pl.read_parquet(args.population_input)
    # Idempotency guard: --output overwrites the same path --population-input reads from by
    # default (S5's "in place" convention), so re-running this script against its own prior
    # output must not fail -- drop this script's own columns if already present rather than
    # collide with them on the final join. Also strips any stale "_right"-suffixed leftovers
    # (polars' own default collision behavior is to silently suffix rather than raise, which
    # is exactly how this got missed once already while developing this script -- belt and
    # braces: this guard removes both the plain names and that suffix variant).
    pmd012_cols = ["activity_detail", "od_key", "dest_geo_id", "activity_detail_tier",
                   "building_id", "building_tier"]
    to_drop = [c for c in pop.columns if c in pmd012_cols or c in {f"{x}_right" for x in pmd012_cols}]
    if to_drop:
        log.info("Input already carries PMD-012 (or stale duplicate) columns %s -- dropping and "
                  "recomputing rather than colliding on the final join.", to_drop)
        pop = pop.drop(to_drop)
    log.info("Loaded %d agents from %s", pop.height, args.population_input)

    od_df = pl.read_parquet(args.od_by_activity_parquet)
    buildings_df = pl.read_parquet(args.buildings_parquet)
    log.info("Loaded od_by_activity (%d rows), buildings (%d rows).", od_df.height, buildings_df.height)

    # ── Section 2 ──
    pop = pop.with_columns(activity_detail_expr())
    pop = pop.with_columns(od_key_expr())
    verify_activity_detail_coverage(pop)
    reconciliation_rows = verify_od_reconciliation(pop, od_df)

    null_deso_n, buildings_total, null_both_n = check_null_deso_buildings_kommun_completeness(buildings_df)
    log.info("Null-deso buildings: %d/%d (%.2f%%), of which also null-kommun: %d",
              null_deso_n, buildings_total, 100.0 * null_deso_n / buildings_total, null_both_n)
    if null_both_n:
        raise AssertionError(
            f"S4 prerequisite FAILED: {null_both_n} building(s) have both null deso AND null "
            f"kommun -- the kommun-level fallback in S4 would be unreachable for them."
        )

    # ── Section 3 ──
    pop = pop.with_columns(pl.int_range(pl.len()).alias("_row_id"))
    demand = pop.filter(pl.col("od_key") != "none").select(
        "_row_id", "census_tract_ID", "od_key",
    ).with_columns(pl.col("census_tract_ID").str.slice(0, 4).alias("kommun_id"))
    n_demand = demand.height
    n_bypass = pop.height - n_demand
    log.info("S3 demand: %d agents with od_key != 'none' (%d bypass with od_key == 'none').",
              n_demand, n_bypass)

    rng = np.random.default_rng(args.seed)

    deso_pools, kommun_pools, national_pools = build_od_pools(od_df)
    dest_geo, geo_tier_counts = assign_destination_geo(rng, demand, deso_pools, kommun_pools, national_pools)
    log.info("S3 tier counts: %s", geo_tier_counts)

    if dest_geo.height != n_demand:
        raise AssertionError(f"S3: dest_geo row count ({dest_geo.height}) != demand ({n_demand}).")

    # ── Section 4 ──
    dest_assignment = demand.select("_row_id", "od_key").join(dest_geo, on="_row_id")
    deso_b_pools, kommun_b_pools, national_b_pools = build_building_pools(buildings_df)
    building_assignment, building_tier_counts = assign_buildings(
        rng, dest_assignment, deso_b_pools, kommun_b_pools, national_b_pools
    )
    log.info("S4 building tier counts: %s", building_tier_counts)

    if building_assignment.height != n_demand:
        raise AssertionError(f"S4: building assignment row count ({building_assignment.height}) "
                              f"!= demand ({n_demand}).")

    # ── Merge back onto the full population ──
    # A join's output row order isn't guaranteed stable across process runs (same
    # sort-before-shuffle-style discipline as every prior brief) -- re-sort on the
    # deterministic _row_id key before writing, rather than trust the join's own order.
    combined = dest_geo.join(building_assignment.select("_row_id", "building_id", "building_tier"), on="_row_id")
    final = pop.join(combined, on="_row_id", how="left").sort("_row_id").drop("_row_id")

    if final.height != pop.height:
        raise AssertionError(f"Final row count ({final.height}) != population ({pop.height}) "
                              f"-- merge join was not 1:1 as expected.")
    stray_right_cols = [c for c in final.columns if c.endswith("_right")]
    if stray_right_cols:
        raise AssertionError(
            f"Final table has stray '_right'-suffixed column(s) {stray_right_cols} -- the "
            f"idempotency guard should have prevented this join collision. Do not ship a table "
            f"with duplicate columns silently."
        )
    n_dest_filled = final.filter(pl.col("dest_geo_id").is_not_null()).height
    n_building_filled = final.filter(pl.col("building_id").is_not_null()).height
    if not (n_dest_filled == n_building_filled == n_demand):
        raise AssertionError(
            f"S5 check FAILED: dest_geo_id filled={n_dest_filled} building_id filled="
            f"{n_building_filled} demand={n_demand} -- all three must agree."
        )
    n_od_none = final.filter(pl.col("od_key") == "none").height
    if n_od_none != n_bypass:
        raise AssertionError(f"od_key=='none' count ({n_od_none}) != bypass count ({n_bypass}).")
    if final.filter((pl.col("od_key") == "none") & pl.col("dest_geo_id").is_not_null()).height:
        raise AssertionError("S5 check FAILED: some od_key=='none' rows have a non-null dest_geo_id.")
    log.info("S5 checks OK: dest_geo_id/building_id filled exactly for the %d-agent demand, "
              "null exactly for the %d od_key=='none' agents.", n_demand, n_bypass)

    oversub = oversubscription_report(final, buildings_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    final.write_parquet(args.output)

    elapsed = time.time() - t0
    summary = dict(
        seed=args.seed,
        total_rows=final.height,
        n_demand=n_demand,
        n_bypass=n_bypass,
        geo_tier_counts=geo_tier_counts,
        building_tier_counts=building_tier_counts,
        reconciliation_rows=reconciliation_rows,
        null_deso_n=null_deso_n,
        buildings_total=buildings_total,
        output_path=str(args.output),
        elapsed_s=round(elapsed, 1),
    )
    print_run_summary(summary, oversub)
    return summary, oversub


def print_run_summary(summary, oversub):
    print("\n=== PMD-012 run summary ===")
    print(f"seed: {summary['seed']}")
    print(f"total rows: {summary['total_rows']:,}")
    print(f"demand (od_key != 'none'): {summary['n_demand']:,}")
    print(f"bypass (od_key == 'none'): {summary['n_bypass']:,}")
    print("S3 destination-geo tier counts:")
    for tier, n in summary["geo_tier_counts"].items():
        pct = 100.0 * n / summary["n_demand"] if summary["n_demand"] else 0.0
        print(f"  {tier}: {n:,} ({pct:.4f}%)")
    print("S4 building tier counts:")
    for tier, n in summary["building_tier_counts"].items():
        pct = 100.0 * n / summary["n_demand"] if summary["n_demand"] else 0.0
        print(f"  {tier}: {n:,} ({pct:.4f}%)")
    print("S2 reconciliation (school levels, pop vs od_by_activity kommun-level):")
    for row in summary["reconciliation_rows"]:
        print(f"  {row}")
    print(f"null-deso buildings: {summary['null_deso_n']:,}/{summary['buildings_total']:,}")
    print("Top oversubscribed buildings (assigned_count / capacity):")
    for row in oversub.to_dicts():
        print(f"  {row}")
    print(f"output: {summary['output_path']}")
    print(f"elapsed: {summary['elapsed_s']}s")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducibility. Defaults to a time-derived seed if "
                         "omitted -- either way, the resolved value is recorded in the run summary.")
    p.add_argument("--population-input", type=Path, default=DEFAULT_POPULATION_INPUT)
    p.add_argument("--od-by-activity-parquet", type=Path, default=DEFAULT_OD_BY_ACTIVITY_PARQUET)
    p.add_argument("--buildings-parquet", type=Path, default=DEFAULT_BUILDINGS_PARQUET)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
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
