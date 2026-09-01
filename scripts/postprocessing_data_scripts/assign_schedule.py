#!/usr/bin/env python3
"""PMD-013 -- assign a schedule_type and its presence windows to every
agent in dynamo_full_population.parquet.

The simplest stage in the whole pipeline (PMD-013 S0): schedule_assignment
.parquet (E2) is a flat P(schedule_type | activity) table with no
geography at all, prob summing to exactly 1.0 per activity (all 11
values). The entire assignment is a single unconditional weighted
multinomial draw keyed on `od_key` alone (PMD-012's derived column,
already translating unknown_industry -> none) -- no exact/bootstrap
distinction, no escalation, no census-tract dependency. No ladder
machinery here; this table doesn't have the problem a ladder solves.

od_key == "none" always draws schedule_type == "home" deterministically
(schedule_assignment has exactly one row for activity == "none",
prob == 1.0) -- this covers PMD-012's unknown_industry -> none
translation and true unemployed agents alike.

Depends on PMD-012's output (activity_detail/od_key columns already on
dynamo_full_population.parquet). Pure postprocessing: does not touch
prototype_dynamo.c, the Makefile, or re-run any upstream assignment logic.

Run with scripts/report_generation/.venv activated (polars only, no new
deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/assign_schedule.py --seed 42

See briefs/PMD-013.md for the full spec.
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_POPULATION_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_full_population.parquet"
DEFAULT_SCHEDULE_ASSIGNMENT_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "schedule_assignment.parquet"
)
DEFAULT_SCHEDULES_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "schedules.parquet"
)
DEFAULT_OUTPUT = DEFAULT_POPULATION_INPUT  # updated in place, PMD-013 S3

SCHEDULE_COLS = ["schedule_1", "schedule_2", "schedule_3",
                  "we_schedule_1", "we_schedule_2", "we_schedule_3"]

PMD013_COLS = ["schedule_type"] + SCHEDULE_COLS

log = logging.getLogger("assign_schedule")


def verify_prob_sums_to_one(sa_df, tol=1e-9):
    """S2's required re-verification: don't assume this session's check on
    whatever copy of schedule_assignment.parquet is loaded -- re-derive."""
    sums = sa_df.group_by("activity").agg(pl.col("prob").sum().alias("total_prob"))
    bad = sums.filter((pl.col("total_prob") - 1.0).abs() > tol)
    if bad.height:
        raise AssertionError(
            f"schedule_assignment.parquet: {bad.height} activity value(s) whose prob doesn't sum "
            f"to 1.0 (tol={tol}) -- {bad.to_dicts()}"
        )
    log.info("prob-sums-to-1.0 re-verified across %d activity values (0 exceptions).", sums.height)
    return sums


def build_schedule_pools(sa_df):
    """Returns a dict activity -> sorted (schedule_type, prob) DataFrame
    (sort-before-shuffle discipline, same as every prior brief -- group_by/
    partition_by row order isn't guaranteed seed-stable across process
    runs)."""
    sorted_df = sa_df.sort(["activity", "schedule_type"])
    return sorted_df.partition_by(["activity"], maintain_order=True, as_dict=True)


def sample_schedule_types(rng, demand, pools):
    """demand: DataFrame [_row_id, od_key]. Returns [_row_id, schedule_type],
    one row per agent, weighted multinomial draw within each od_key group
    (a probability table, not a finite pool -- ordinary weighted-with-
    replacement draw, same as PMD-012 S3)."""
    demand_sorted = demand.sort(["od_key", "_row_id"])
    groups = demand_sorted.partition_by(["od_key"], maintain_order=True, as_dict=True)

    row_ids_out, type_out = [], []
    for key in sorted(groups.keys()):
        (od_key,) = key
        g = groups[key]
        n = g.height
        row_ids = g["_row_id"].to_numpy()

        pool = pools.get((od_key,))
        if pool is None or not pool.height:
            raise AssertionError(
                f"S1: od_key {od_key!r} has zero rows in schedule_assignment.parquet -- every "
                f"one of the 11 activity values should be covered."
            )
        p = pool["prob"].to_numpy().astype(np.float64)
        p = p / p.sum()  # re-normalize defensively even though S2 already re-verified sum==1.0
        idx = rng.choice(pool.height, size=n, replace=True, p=p)
        types = pool["schedule_type"].to_numpy()[idx]

        row_ids_out.append(row_ids)
        type_out.append(types)

    return pl.DataFrame({
        "_row_id": np.concatenate(row_ids_out),
        "schedule_type": np.concatenate(type_out),
    })


def verify_od_key_none_is_always_home(final):
    bad = final.filter((pl.col("od_key") == "none") & (pl.col("schedule_type") != "home")).height
    if bad:
        raise AssertionError(
            f"S1 check FAILED: {bad} od_key=='none' agent(s) did not draw schedule_type=='home' "
            f"deterministically."
        )
    log.info("S1 check OK: every od_key=='none' agent drew schedule_type=='home' deterministically.")


def national_distribution_report(final, sa_df):
    actual = (
        final.group_by(["od_key", "schedule_type"]).len()
        .with_columns((pl.col("len") / pl.col("len").sum().over("od_key")).alias("actual_share"))
        .rename({"len": "count"})
    )
    expected = sa_df.rename({"activity": "od_key", "prob": "expected_prob"})
    merged = actual.join(expected, on=["od_key", "schedule_type"], how="left").sort(["od_key", "schedule_type"])
    return merged


def run(args):
    t0 = time.time()

    pop = pl.read_parquet(args.population_input)
    already_present = [c for c in pop.columns if c in PMD013_COLS or c in {f"{x}_right" for x in PMD013_COLS}]
    if already_present:
        log.info("Input already carries PMD-013 (or stale duplicate) columns %s -- dropping and "
                  "recomputing rather than colliding on the final join.", already_present)
        pop = pop.drop(already_present)
    log.info("Loaded %d agents from %s", pop.height, args.population_input)

    sa_df = pl.read_parquet(args.schedule_assignment_parquet)
    schedules_df = pl.read_parquet(args.schedules_parquet)
    log.info("Loaded schedule_assignment (%d rows), schedules (%d rows).", sa_df.height, schedules_df.height)

    verify_prob_sums_to_one(sa_df)

    n_schedules_dup = schedules_df.height - schedules_df["schedule_type"].n_unique()
    if n_schedules_dup:
        raise AssertionError(
            f"schedules.parquet has {n_schedules_dup} duplicate schedule_type row(s) -- the join "
            f"in step 3 would fan out agent rows."
        )

    rng = np.random.default_rng(args.seed)

    pop = pop.with_columns(pl.int_range(pl.len()).alias("_row_id"))
    demand = pop.select("_row_id", "od_key")

    pools = build_schedule_pools(sa_df)
    draws = sample_schedule_types(rng, demand, pools)

    if draws.height != pop.height:
        raise AssertionError(f"S1: draw count ({draws.height}) != population ({pop.height}).")
    if draws.filter(pl.col("schedule_type").is_null()).height:
        raise AssertionError("S1: some agent(s) drew a null schedule_type.")
    dup_row_ids = draws.height - draws["_row_id"].n_unique()
    if dup_row_ids:
        raise AssertionError(f"S1: {dup_row_ids} agent(s) got more than one schedule_type draw.")
    log.info("S1 OK: every agent got exactly one schedule_type, no nulls, no duplicate draws.")

    pre_join_height = pop.height
    final = (
        pop.join(draws, on="_row_id", how="left")
        .join(schedules_df.select(["schedule_type"] + SCHEDULE_COLS), on="schedule_type", how="left")
        .sort("_row_id")
        .drop("_row_id")
    )
    if final.height != pre_join_height:
        raise AssertionError(
            f"Row count changed across the schedules.parquet join ({pre_join_height} -> "
            f"{final.height}) -- step 3's join dropped or duplicated agent rows."
        )
    stray_right_cols = [c for c in final.columns if c.endswith("_right")]
    if stray_right_cols:
        raise AssertionError(
            f"Final table has stray '_right'-suffixed column(s) {stray_right_cols} -- the "
            f"idempotency guard should have prevented this join collision."
        )
    log.info("Row count unchanged across the schedules.parquet join (%d -> %d).",
              pre_join_height, final.height)

    verify_od_key_none_is_always_home(final)
    dist_report = national_distribution_report(final, sa_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    final.write_parquet(args.output)

    elapsed = time.time() - t0
    summary = dict(
        seed=args.seed,
        total_rows=final.height,
        output_path=str(args.output),
        elapsed_s=round(elapsed, 1),
    )
    print_run_summary(summary, dist_report)
    return summary, dist_report


def print_run_summary(summary, dist_report):
    print("\n=== PMD-013 run summary ===")
    print(f"seed: {summary['seed']}")
    print(f"total rows: {summary['total_rows']:,}")
    print("National schedule_type distribution per od_key (actual_share vs. expected_prob):")
    with pl.Config(tbl_rows=100):
        print(dist_report)
    print(f"output: {summary['output_path']}")
    print(f"elapsed: {summary['elapsed_s']}s")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducibility. Defaults to a time-derived seed if "
                         "omitted -- either way, the resolved value is recorded in the run summary.")
    p.add_argument("--population-input", type=Path, default=DEFAULT_POPULATION_INPUT)
    p.add_argument("--schedule-assignment-parquet", type=Path, default=DEFAULT_SCHEDULE_ASSIGNMENT_PARQUET)
    p.add_argument("--schedules-parquet", type=Path, default=DEFAULT_SCHEDULES_PARQUET)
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
