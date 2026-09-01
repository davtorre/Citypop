#!/usr/bin/env python3
"""PMD-015 -- assign each household a residence building + coordinate in
dynamo_full_population.parquet.

`dynamo_full_population.parquet` carries `census_tract_ID` (the person's
home DeSO) but no actual building or coordinate for the home itself --
only for the destination side (`building_id`/`dest_geo_id`, PMD-012).
This brief adds the missing residence-side pair using buildings.parquet's
`category == "dwelling"` rows -- the same table PMD-012 already draws
destination buildings from, a different `category` filter.

Grain (PMD-015 S2, the one thing this brief has that no prior ladder in
this pipeline does): every member of a household lives in the SAME
dwelling. Draw one residence building per unique (census_tract_ID,
household_id) pair, then join it onto every person row sharing that pair
-- never draw per person.

Ladder (PMD-015 S3, exactly two rungs, no kommun-level dwelling
fallback -- user-specified):
  1. deso_dwelling -- exact-DeSO dwelling pool, capacity-weighted draw
     with replacement (PMD-012 S4's own sample_weighted primitive).
  2. deso_centroid_fallback -- used only when a household's
     census_tract_ID has zero rows in the DeSO-exact dwelling pool (9
     DeSOs, confirmed this session). Sentinel building_id
     "deso_fallback:<census_tract_ID>"; lon/lat = the DeSO polygon's own
     centroid from DeSO_2018.gpkg, computed in the file's native CRS
     (EPSG:3006) and reprojected to EPSG:4326 afterward -- centroids
     computed directly in degree space are distorted for anything but
     tiny polygons. Known vintage mismatch: this shapefile is DeSO 2018
     boundaries, v0.1.1 is SCB DeSO 2025 -- codes matched exactly this
     session (all 9 present), but boundaries themselves could have
     shifted for a small number of zones between vintages. Any needed
     census_tract_ID absent from the shapefile's own desokod set is a
     stop condition (checked directly, not assumed away).

Capacity: weighted-with-replacement, no hard cap -- same "explicitly
defers a real capacity constraint" precedent as PMD-012 S4 (total
dwelling capacity is 9.4% short of the population's household count
nationally, re-verified this session, so a hard cap would be infeasible
in aggregate before even reaching per-DeSO imbalances).

Depends on PMD-011's/PMD-014's output (dynamo_full_population.parquet).
Independent of PMD-012/PMD-013/PMD-016 -- touches disjoint new columns,
does not read or modify destination/schedule/demographic columns. Pure
postprocessing: does not touch prototype_dynamo.c, the Makefile, or
re-run any upstream assignment logic.

Run with scripts/report_generation/.venv activated (polars, numpy,
geopandas all already installed, no new deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/assign_residence.py --seed 42

See briefs/PMD-015.md for the full spec.
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_POPULATION_INPUT = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "output" / "dynamo_full_population.parquet"
)
DEFAULT_BUILDINGS_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "buildings.parquet"
)
DEFAULT_DESO_SHAPEFILE = (
    REPO_ROOT / "data" / "dynamo-ab-2020-v0.1.0" / "deso_shapefile" / "DeSO_2018.gpkg"
)
DEFAULT_OUTPUT = DEFAULT_POPULATION_INPUT  # updated in place, PMD-015's own convention

PMD015_COLS = ["residence_building_id", "residence_lon", "residence_lat", "residence_building_tier"]

SHAPEFILE_CRS = "EPSG:3006"
TARGET_CRS = "EPSG:4326"

log = logging.getLogger("assign_residence")


# ── dwelling pools (deso-only -- no kommun rung, S3) ───────────────────────

def build_dwelling_pools(buildings_df):
    """Returns a dict deso -> sorted (building_id, capacity, lon, lat)
    DataFrame, built from category=='dwelling' rows only. sort-before-
    shuffle discipline, same as every prior brief."""
    dwellings = buildings_df.filter(pl.col("category") == "dwelling").filter(pl.col("deso").is_not_null())
    sorted_df = dwellings.sort(["deso", "building_id"])
    pools = sorted_df.partition_by(["deso"], maintain_order=True, as_dict=True)
    return {k[0]: v for k, v in pools.items()}


def sample_weighted_row(rng, pool):
    """Draws one row (as a dict) from `pool`, weighted by `capacity`."""
    w = pool["capacity"].to_numpy().astype(np.float64)
    p = w / w.sum()
    idx = rng.choice(pool.height, p=p)
    return pool.row(idx, named=True)


# ── DeSO centroid fallback (rung 2) ────────────────────────────────────────

def compute_deso_centroids(shapefile_path, needed_codes):
    """Loads the DeSO shapefile, computes centroids in its native CRS
    (EPSG:3006) then reprojects to EPSG:4326 (PMD-015 S3 -- centroids
    computed directly in degree space are distorted). Returns a dict
    census_tract_ID -> (lon, lat). Raises if any needed code is absent
    from the shapefile's own desokod set -- a stop condition, not
    something to default away."""
    import geopandas as gpd

    gdf = gpd.read_file(shapefile_path)
    if gdf.crs is None or gdf.crs.to_string() != SHAPEFILE_CRS:
        raise AssertionError(
            f"S3: {shapefile_path} has CRS {gdf.crs} -- expected {SHAPEFILE_CRS}. Don't compute "
            f"centroids under an unverified CRS assumption."
        )

    present = set(gdf["desokod"].tolist())
    missing = [c for c in needed_codes if c not in present]
    if missing:
        raise AssertionError(
            f"S3 stop condition: {len(missing)} census_tract_ID(s) needing the deso_centroid_"
            f"fallback are absent from {shapefile_path}'s own desokod set -- {missing}. Per the "
            f"brief, stop and flag rather than defaulting to a national centroid or dropping the "
            f"row (known DeSO-2018-vs-2025 vintage mismatch could mean a split/merge for these)."
        )

    subset = gdf[gdf["desokod"].isin(needed_codes)].copy()
    subset["centroid_native"] = subset.geometry.centroid  # computed in EPSG:3006, per S3
    centroids_wgs84 = gpd.GeoSeries(subset["centroid_native"], crs=SHAPEFILE_CRS).to_crs(TARGET_CRS)

    return {
        code: (pt.x, pt.y)
        for code, pt in zip(subset["desokod"].tolist(), centroids_wgs84.tolist())
    }


# ── Household-level draw ────────────────────────────────────────────────

def assign_residences(rng, households, dwelling_pools, centroids):
    """households: DataFrame [census_tract_ID, household_id] (one row per
    unique household -- S2's grain requirement). Returns a DataFrame
    [census_tract_ID, household_id, residence_building_id, residence_lon,
    residence_lat, residence_building_tier]."""
    households_sorted = households.sort(["census_tract_ID", "household_id"])

    tract_out, hh_out, bldg_out, lon_out, lat_out, tier_out = [], [], [], [], [], []
    tier_counts = {"deso_dwelling": 0, "deso_centroid_fallback": 0}

    for tract, hh_group in households_sorted.group_by(["census_tract_ID"], maintain_order=True):
        (tract,) = tract
        pool = dwelling_pools.get(tract)
        hh_ids = hh_group["household_id"].to_list()
        n = len(hh_ids)

        if pool is not None and pool.height:
            for hh_id in hh_ids:
                row = sample_weighted_row(rng, pool)
                tract_out.append(tract)
                hh_out.append(hh_id)
                bldg_out.append(row["building_id"])
                lon_out.append(row["lon"])
                lat_out.append(row["lat"])
                tier_out.append("deso_dwelling")
            tier_counts["deso_dwelling"] += n
        else:
            lon, lat = centroids[tract]
            for hh_id in hh_ids:
                tract_out.append(tract)
                hh_out.append(hh_id)
                bldg_out.append(f"deso_fallback:{tract}")
                lon_out.append(lon)
                lat_out.append(lat)
                tier_out.append("deso_centroid_fallback")
            tier_counts["deso_centroid_fallback"] += n

    result = pl.DataFrame({
        "census_tract_ID": tract_out,
        "household_id": hh_out,
        "residence_building_id": bldg_out,
        "residence_lon": lon_out,
        "residence_lat": lat_out,
        "residence_building_tier": tier_out,
    })
    return result, tier_counts


def oversubscription_report(final_pop, buildings_df, top_n=20):
    """Mirrors PMD-012's own oversubscription_report -- top building_id by
    assigned_household_count/capacity. Sentinel deso_fallback:* rows
    excluded (capacity is meaningless for them, S6)."""
    real = final_pop.filter(pl.col("residence_building_tier") == "deso_dwelling")
    assigned_counts = (
        real.select("household_id", "residence_building_id").unique()
        .group_by("residence_building_id").len().rename({"len": "assigned_household_count"})
    )
    joined = assigned_counts.join(
        buildings_df.select(pl.col("building_id").alias("residence_building_id"), "capacity"),
        on="residence_building_id", how="left",
    ).with_columns((pl.col("assigned_household_count") / pl.col("capacity")).alias("ratio"))
    return joined.sort("ratio", descending=True).head(top_n)


def verify_household_consistency(final_pop):
    """S6's required invariant: every household_id's member rows must have
    identical residence_building_id/lon/lat/tier. Checked directly against
    the output, not trusted from the join logic."""
    check = final_pop.group_by("household_id").agg(
        pl.col("residence_building_id").n_unique().alias("n_bldg"),
        pl.col("residence_lon").n_unique().alias("n_lon"),
        pl.col("residence_lat").n_unique().alias("n_lat"),
        pl.col("residence_building_tier").n_unique().alias("n_tier"),
    )
    bad = check.filter((pl.col("n_bldg") > 1) | (pl.col("n_lon") > 1) | (pl.col("n_lat") > 1) | (pl.col("n_tier") > 1))
    if bad.height:
        raise AssertionError(
            f"S6 household-consistency invariant FAILED: {bad.height} household(s) have "
            f"non-identical residence_* values across their own member rows -- {bad.head(5).to_dicts()}"
        )
    log.info("S6 household-consistency invariant OK: all %d households have identical residence_* "
              "values across every member row.", check.height)


def run(args):
    t0 = time.time()

    pop = pl.read_parquet(args.population_input)
    already_present = [c for c in pop.columns if c in PMD015_COLS or c in {f"{x}_right" for x in PMD015_COLS}]
    if already_present:
        log.info("Input already carries PMD-015 (or stale duplicate) columns %s -- dropping and "
                  "recomputing rather than colliding on the final join.", already_present)
        pop = pop.drop(already_present)
    log.info("Loaded %d agents from %s", pop.height, args.population_input)

    buildings_df = pl.read_parquet(args.buildings_parquet)
    log.info("Loaded buildings (%d rows).", buildings_df.height)

    dwelling_pools = build_dwelling_pools(buildings_df)

    households = pop.select("census_tract_ID", "household_id").unique().sort(["census_tract_ID", "household_id"])
    n_households = households.height
    log.info("S2 grain: %d unique (census_tract_ID, household_id) pairs to draw for.", n_households)

    tracts_with_pop = set(households["census_tract_ID"].unique().to_list())
    tracts_needing_fallback = sorted(t for t in tracts_with_pop if t not in dwelling_pools)
    log.info("S3: %d DeSO(s) with population but zero dwelling-category buildings -- %s",
              len(tracts_needing_fallback), tracts_needing_fallback)

    centroids = {}
    if tracts_needing_fallback:
        centroids = compute_deso_centroids(args.deso_shapefile, tracts_needing_fallback)
        log.info("S3: centroids computed (EPSG:3006 -> EPSG:4326) for all %d fallback DeSO(s).",
                  len(tracts_needing_fallback))

    rng = np.random.default_rng(args.seed)
    residence_assignment, hh_tier_counts = assign_residences(rng, households, dwelling_pools, centroids)

    if residence_assignment.height != n_households:
        raise AssertionError(
            f"S2: residence assignment row count ({residence_assignment.height}) != unique "
            f"household count ({n_households})."
        )

    # ── Join back onto the full population (household grain -> every member row) ──
    final = pop.join(
        residence_assignment, on=["census_tract_ID", "household_id"], how="left",
    )
    # A join's output row order isn't guaranteed stable across process runs (same sort-before-
    # write discipline as every prior brief). No _row_id was minted above since the join key here
    # (census_tract_ID, household_id) is already a stable, deterministic sort key.
    final = final.sort(["census_tract_ID", "household_id", "person_id"])

    if final.height != pop.height:
        raise AssertionError(f"Final row count ({final.height}) != population ({pop.height}) "
                              f"-- household join was not many-to-one as expected.")
    stray_right_cols = [c for c in final.columns if c.endswith("_right")]
    if stray_right_cols:
        raise AssertionError(
            f"Final table has stray '_right'-suffixed column(s) {stray_right_cols} -- the "
            f"idempotency guard should have prevented this join collision."
        )
    for col in PMD015_COLS:
        n_null = final.filter(pl.col(col).is_null()).height
        if n_null:
            raise AssertionError(f"S6 coverage FAILED: {col} has {n_null} null row(s), 100% required.")
    log.info("S6 coverage OK: all four residence_* columns 100%% filled, 0 nulls.")

    verify_household_consistency(final)

    # S6: confirm every deso_dwelling-tier draw is genuinely category=='dwelling'.
    real_dwelling_ids = set(
        buildings_df.filter(pl.col("category") == "dwelling")["building_id"].to_list()
    )
    drawn_real = final.filter(pl.col("residence_building_tier") == "deso_dwelling")
    n_not_dwelling = drawn_real.filter(
        ~pl.col("residence_building_id").is_in(list(real_dwelling_ids))
    ).height
    if n_not_dwelling:
        raise AssertionError(
            f"S6 sanity check FAILED: {n_not_dwelling} deso_dwelling-tier row(s) reference a "
            f"building_id that isn't category=='dwelling' in buildings.parquet."
        )
    log.info("S6 sanity check OK: every deso_dwelling-tier residence_building_id is genuinely "
              "category=='dwelling'.")

    # Person-level tier counts, for the run summary (households vs. people, per §6).
    person_tier_counts = dict(
        final.group_by("residence_building_tier").len().sort("residence_building_tier").rows()
    )

    oversub = oversubscription_report(final, buildings_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    final.write_parquet(args.output)

    elapsed = time.time() - t0
    summary = dict(
        seed=args.seed,
        total_rows=final.height,
        n_households=n_households,
        hh_tier_counts=hh_tier_counts,
        person_tier_counts=person_tier_counts,
        tracts_needing_fallback=tracts_needing_fallback,
        output_path=str(args.output),
        elapsed_s=round(elapsed, 1),
    )
    print_run_summary(summary, oversub)
    return summary, oversub


def print_run_summary(summary, oversub):
    print("\n=== PMD-015 run summary ===")
    print(f"seed: {summary['seed']}")
    print(f"total rows: {summary['total_rows']:,}")
    print(f"unique households: {summary['n_households']:,}")
    print("Household-level tier counts:")
    for tier, n in summary["hh_tier_counts"].items():
        pct = 100.0 * n / summary["n_households"] if summary["n_households"] else 0.0
        print(f"  {tier}: {n:,} households ({pct:.4f}%)")
    print("Person-level tier counts:")
    for tier, n in summary["person_tier_counts"].items():
        pct = 100.0 * n / summary["total_rows"] if summary["total_rows"] else 0.0
        print(f"  {tier}: {n:,} people ({pct:.4f}%)")
    print(f"DeSOs needing the centroid fallback: {len(summary['tracts_needing_fallback'])} -- "
          f"{summary['tracts_needing_fallback']}")
    print("Top oversubscribed residence buildings (assigned_household_count / capacity, "
          "deso_centroid_fallback excluded):")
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
    p.add_argument("--buildings-parquet", type=Path, default=DEFAULT_BUILDINGS_PARQUET)
    p.add_argument("--deso-shapefile", type=Path, default=DEFAULT_DESO_SHAPEFILE)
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
