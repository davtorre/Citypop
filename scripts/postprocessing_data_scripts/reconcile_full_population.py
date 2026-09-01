#!/usr/bin/env python3
"""PMD-009 -- reconcile PMD-005-PMD-008 into one per-agent population table.

Every demand table since PMD-006 was built by grouping the *previous*
brief's own output (PMD-006 grouped PMD-005's households, PMD-007 grouped
PMD-006's ages, PMD-008 grouped PMD-007's activities). That chain means
per-group row counts match EXACTLY at every join -- there is no legitimate
supply/demand gap between our own outputs, unlike PMD-005-PMD-008's own
joins against suppressed source tables. So this brief is
{transform, shuffle, align, assign} too, just the degenerate case where
`align` never needs its bootstrap branch: pure random permutation-pairing
within matching groups.

Four stages:
  Stage 0 -- mint household_id/person_id from a deterministic sort order,
             explode dynamo_family_type_assignment.parquet's household_conf
             into one member-slot row per token.
  Stage 1 -- attach `age` (pair against PMD-006's output, group by
             (census_tract_ID, agegroup, sex)).
  Stage 2 -- attach `activity` (pair against PMD-007's output, group by
             (census_tract_ID, age, sex) -- exact age, not age_band; see
             PMD-014, this used to bucket into age_band[18-bin] and that
             discarded exact age both files already carry, silently
             corrupting the (age, activity) pairing wherever a bucket
             straddled PMD-007's codebook-rule cutoffs).
  Stage 3 -- attach `sector`, employed rows only (pair against PMD-008's
             output, group by (census_tract_ID, age, sex) -- exact age,
             same PMD-014 fix, applied for consistency even though Stage 3
             had no proven correctness bug the way Stage 2 did);
             non-employed rows get sector = null (true null, distinct from
             the literal string "NA" PMD-008 uses for "employed, unknown
             industry").

Every stage's group-size match is a hard assertion (zero tolerance) -- a
mismatch here is a real pipeline bug, not something to route through a
ladder or silently patch (PMD-009 S1).

Pure postprocessing / reconciliation: does not re-run or second-guess
PMD-005-PMD-008's own statistical assignment logic, does not touch
prototype_dynamo.c, the Makefile, or any existing prototypes/data/*.parquet
file in place.

Run with scripts/report_generation/.venv activated (polars only, no new
deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/reconcile_full_population.py --seed 42

See briefs/PMD-009.md for the full spec.
"""
import argparse
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FAMILY_TYPE_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_family_type_assignment.parquet"
DEFAULT_AGE_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_age_assignment.parquet"
DEFAULT_ACTIVITY_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_activity_assignment.parquet"
DEFAULT_SECTOR_INPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_sector_assignment.parquet"
DEFAULT_OUTPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_full_population.parquet"

SECTOR_VALUES = ("ms_01", "ms_02", "ms_03", "ms_04", "ms_05", "ms_06", "NA")

# household_id * MEMBER_ID_MULTIPLIER + person_id -> a single collision-free
# int64 identity per member slot. Dynamo household sizes top out at 10
# (dwelling_columns_order '1'..'10'), so 1000 leaves generous headroom
# without risking int64 overflow at 5.57M households (max ~5.57e9, well
# under int64's ~9.2e18 ceiling).
MEMBER_ID_MULTIPLIER = 1000

log = logging.getLogger("reconcile_full_population")


# ── Stage 0: mint identity, explode households into member slots ──────────

def build_stage0(family_type_df):
    """Sorts households deterministically ((census_tract_ID, household_conf,
    original-row-index) -- the original-row-index tiebreak makes the sort
    fully deterministic regardless of how many households share the same
    (tract, conf) pair, without depending on polars' sort-stability
    guarantees), mints household_id, then explodes each household's
    household_conf into one member-slot row per token with a 0-based
    person_id (token order, i.e. string-split order) and a collision-free
    member_id.

    Returns (member_slots, households_with_id) -- the latter (one row per
    household, household_id + household_conf only) is what the final
    round-trip check (PMD-009 S5) joins against.
    """
    df = family_type_df.with_columns(pl.int_range(pl.len()).alias("_orig_row_idx"))
    df = df.sort(["census_tract_ID", "household_conf", "_orig_row_idx"]).drop("_orig_row_idx")
    df = df.with_columns(pl.int_range(pl.len()).alias("household_id"))

    confs = df["household_conf"].unique().to_list()
    tok_rows = [{"household_conf": c, "tokens": c.split("|")} for c in confs]
    conf_tokens = pl.DataFrame(tok_rows)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        exploded = df.join(conf_tokens, on="household_conf", how="left").explode("tokens")
    exploded = exploded.with_columns(
        pl.int_range(pl.len()).over("household_id").alias("person_id")
    )
    exploded = exploded.with_columns(
        pl.col("tokens").str.split_exact("_", 1).struct.rename_fields(["agegroup", "sex"]).alias("_parsed")
    ).unnest("_parsed")
    exploded = exploded.with_columns(
        (pl.col("household_id") * MEMBER_ID_MULTIPLIER + pl.col("person_id")).alias("member_id")
    )

    member_slots = exploded.select(
        "household_id", "person_id", "member_id", "census_tract_ID", "family_type",
        pl.col("assignment_tier").alias("family_type_tier"),
        "agegroup", "sex",
    )
    households_with_id = df.select("household_id", "household_conf")
    return member_slots, households_with_id


# ── Generic exact-count permutation pairing (Stages 1-3 share this) ───────

def pair_exact(rng, left_df, right_df, group_cols, left_id_col, right_id_col, stage_label):
    """Asserts left/right group sizes match exactly (zero tolerance -- a
    mismatch is a real pipeline bug, PMD-009 S1), then pairs left_id_col
    values against right_id_col values 1:1 within each group via
    independent random permutations of each side (pure permutation-pairing,
    no bootstrap -- align never needs it here). Returns a DataFrame with
    columns [left_id_col, right_id_col], one row per left-side unit."""
    left_counts = left_df.group_by(group_cols).len().rename({"len": "left_n"})
    right_counts = right_df.group_by(group_cols).len().rename({"len": "right_n"})
    merged = left_counts.join(right_counts, on=group_cols, how="full", coalesce=True)
    mismatches = merged.filter(
        (pl.col("left_n") != pl.col("right_n"))
        | pl.col("left_n").is_null() | pl.col("right_n").is_null()
    )
    if mismatches.height:
        raise AssertionError(
            f"{stage_label}: {mismatches.height} group(s) with mismatched/missing left-vs-right "
            f"counts (zero tolerance, PMD-009 S1) -- e.g. {mismatches.head(10).to_dicts()}"
        )
    log.info("%s: exact group-size match verified across %d groups (0 mismatches).",
              stage_label, left_counts.height)

    left_sorted = left_df.select(group_cols + [left_id_col]).sort(group_cols + [left_id_col])
    right_sorted = right_df.select(group_cols + [right_id_col]).sort(group_cols + [right_id_col])
    left_groups = left_sorted.partition_by(group_cols, maintain_order=True, as_dict=True)
    right_groups = right_sorted.partition_by(group_cols, maintain_order=True, as_dict=True)

    left_out, right_out = [], []
    for key in sorted(left_groups.keys()):
        l_ids = left_groups[key][left_id_col].to_numpy()
        r_ids = right_groups[key][right_id_col].to_numpy()
        l_perm = rng.permutation(len(l_ids))
        r_perm = rng.permutation(len(r_ids))
        left_out.append(l_ids[l_perm])
        right_out.append(r_ids[r_perm])
    left_arr = np.concatenate(left_out) if left_out else np.array([], dtype=np.int64)
    right_arr = np.concatenate(right_out) if right_out else np.array([], dtype=np.int64)
    return pl.DataFrame({left_id_col: left_arr, right_id_col: right_arr})


# ── Final verification suite (PMD-009 S5) ──────────────────────────────────

def verify_household_roundtrip(final_df, households_with_id):
    """For every household, re-derives its members' (agegroup, sex)
    multiset from the FINAL table and checks it reproduces the original
    household_conf string exactly -- true by construction from Stage 0
    (agegroup/sex are never altered after Stage 0), but asserted directly
    here rather than just trusted (PMD-009 S5)."""
    reconstructed = (
        final_df
        .with_columns((pl.col("agegroup") + "_" + pl.col("sex")).alias("token"))
        .group_by("household_id")
        .agg(pl.col("token").sort().alias("tokens"))
        .with_columns(pl.col("tokens").list.join("|").alias("reconstructed_conf"))
    )
    check = reconstructed.join(households_with_id, on="household_id")
    mismatches = check.filter(pl.col("reconstructed_conf") != pl.col("household_conf"))
    return mismatches


def run(args):
    t0 = time.time()

    family_type_df = pl.read_parquet(args.family_type_input)
    log.info("Loaded %d households from %s", family_type_df.height, args.family_type_input)

    age_df = pl.read_parquet(args.age_input)
    activity_df = pl.read_parquet(args.activity_input)
    sector_df = pl.read_parquet(args.sector_input)
    log.info("Loaded PMD-006 (%d rows), PMD-007 (%d rows), PMD-008 (%d rows).",
              age_df.height, activity_df.height, sector_df.height)

    # ── Stage 0 ──
    member_slots, households_with_id = build_stage0(family_type_df)
    log.info("Stage 0: minted %d households, exploded into %d member-slot rows.",
              households_with_id.height, member_slots.height)
    if member_slots.height != age_df.height:
        raise AssertionError(
            f"Stage 0 assertion FAILED: member-slot count ({member_slots.height}) != "
            f"PMD-006's row count ({age_df.height}) -- PMD-009 S3 Stage 0 requires exact match."
        )
    log.info("Stage 0 assertion OK: member-slot count == PMD-006 row count exactly (%d).",
              member_slots.height)

    rng = np.random.default_rng(args.seed)

    # ── Stage 1: attach age ──
    right1 = age_df.with_columns(pl.int_range(pl.len()).alias("_src_row_id"))
    pairs1 = pair_exact(rng, member_slots, right1, ["census_tract_ID", "agegroup", "sex"],
                         "member_id", "_src_row_id", "Stage 1 (age)")
    stage1 = member_slots.join(pairs1, on="member_id").join(
        right1.select("_src_row_id", "age", pl.col("assignment_tier").alias("age_tier")),
        on="_src_row_id",
    ).drop("_src_row_id")
    if stage1.height != member_slots.height:
        raise AssertionError(f"Stage 1: row count changed ({member_slots.height} -> {stage1.height}) "
                              f"-- pairing join was not 1:1 as expected.")

    # ── Stage 2: attach activity ──
    # Pair on exact age, not age_band (PMD-014 fix): dynamo_activity_assignment.parquet
    # already carries exact `age` -- it was derived from dynamo_age_assignment.parquet's
    # own age column with no resampling, so the (census_tract_ID, age, sex) multiset is
    # identical between the two files, and Stage 1's own pairing (itself an exact-count
    # permutation) preserves that multiset into `stage1`. Grouping on exact age therefore
    # has identical group counts on both sides at every group, by construction -- not
    # something that needs a new tolerance, it falls directly out of how PMD-006/PMD-007
    # were built. Bucketing into age_band here (the pre-PMD-014 behavior) discarded that
    # already-correct information and replaced it with a same-bucket random permutation,
    # which silently corrupted the pairing wherever a bucket straddled PMD-007's
    # codebook-rule cutoffs (age==0 vs. 1-18) -- see PMD-012's run summary and PMD-014.
    right2 = activity_df.with_columns(pl.int_range(pl.len()).alias("_src_row_id"))
    pairs2 = pair_exact(rng, stage1, right2, ["census_tract_ID", "age", "sex"],
                         "member_id", "_src_row_id", "Stage 2 (activity)")
    stage2 = stage1.join(pairs2, on="member_id").join(
        right2.select("_src_row_id", "activity", pl.col("assignment_tier").alias("activity_tier")),
        on="_src_row_id",
    ).drop("_src_row_id")
    if stage2.height != member_slots.height:
        raise AssertionError(f"Stage 2: row count changed ({member_slots.height} -> {stage2.height}) "
                              f"-- pairing join was not 1:1 as expected.")

    # ── Stage 3: attach sector (employed rows only) ──
    employed_left = stage2.filter(pl.col("activity") == "employed")
    n_employed_activity = activity_df.filter(pl.col("activity") == "employed").height
    if employed_left.height != n_employed_activity:
        raise AssertionError(
            f"Stage 3 assertion FAILED: employed member count ({employed_left.height}) != "
            f"PMD-007's own employed count ({n_employed_activity})."
        )
    log.info("Stage 3 assertion OK: employed count == PMD-007's own employed count exactly (%d).",
              employed_left.height)

    # Same PMD-014 fix as Stage 2: pair on exact age (dynamo_sector_assignment.parquet
    # was built from dynamo_activity_assignment.parquet the same no-resampling way, so the
    # same "identical multiset -> identical group counts by construction" argument applies).
    right3 = sector_df.with_columns(pl.int_range(pl.len()).alias("_src_row_id"))
    pairs3 = pair_exact(rng, employed_left, right3, ["census_tract_ID", "age", "sex"],
                         "member_id", "_src_row_id", "Stage 3 (sector)")
    employed_final = employed_left.join(pairs3, on="member_id").join(
        right3.select("_src_row_id", "sector", pl.col("assignment_tier").alias("sector_tier")),
        on="_src_row_id",
    ).drop("_src_row_id")
    if employed_final.height != employed_left.height:
        raise AssertionError(f"Stage 3: row count changed ({employed_left.height} -> "
                              f"{employed_final.height}) -- pairing join was not 1:1 as expected.")

    non_employed = stage2.filter(pl.col("activity") != "employed").with_columns(
        pl.lit(None, dtype=pl.Utf8).alias("sector"),
        pl.lit(None, dtype=pl.Utf8).alias("sector_tier"),
    )
    final = pl.concat([employed_final, non_employed])

    if final.height != member_slots.height:
        raise AssertionError(
            f"Final row count ({final.height}) != member-slot count ({member_slots.height}) -- "
            f"employed + non-employed split lost or duplicated rows."
        )
    if final.height != age_df.height:
        raise AssertionError(
            f"Final row count ({final.height}) != PMD-006's population ({age_df.height})."
        )
    log.info("Final row count assertion OK: %d rows (== Stage 0 == PMD-006's population).",
              final.height)

    # ── S5 verification suite ──
    n_non_null_sector = final.filter(pl.col("sector").is_not_null()).height
    n_employed_final = final.filter(pl.col("activity") == "employed").height
    if not (n_non_null_sector == n_employed_final == n_employed_activity):
        raise AssertionError(
            f"S5 sector/employed count mismatch: non_null_sector={n_non_null_sector} "
            f"employed_in_final={n_employed_final} PMD-007_employed={n_employed_activity} "
            f"-- all three must match exactly."
        )
    log.info("S5 check OK: non-null sector count == employed count == %d (all three agree).",
              n_non_null_sector)

    bad_sectors = set(final.filter(pl.col("sector").is_not_null())["sector"].unique().to_list()) \
        - set(SECTOR_VALUES)
    if bad_sectors:
        raise AssertionError(f"S5 check FAILED: sector value(s) outside the 7-category domain: {bad_sectors}")
    log.info("S5 check OK: every non-null sector value is one of PMD-008's 7 valid categories.")

    # null vs "NA" distinction -- must never collapse.
    n_na_literal = final.filter(pl.col("sector") == "NA").height
    n_null_sector = final.filter(pl.col("sector").is_null()).height
    if n_na_literal == 0:
        raise AssertionError("S5 check FAILED: 0 literal 'NA' sector rows in the final table -- "
                              "expected some, given PMD-008's own output has ~24,668.")
    if n_null_sector != (final.height - n_employed_final):
        raise AssertionError(
            f"S5 check FAILED: null-sector count ({n_null_sector}) != non-employed count "
            f"({final.height - n_employed_final}) -- sector=null and activity!='employed' must "
            f"coincide exactly."
        )
    log.info("S5 check OK: sector=null (%d rows, non-employed) and sector='NA' (%d rows, employed "
              "with unknown industry) never collapse into each other.", n_null_sector, n_na_literal)

    roundtrip_mismatches = verify_household_roundtrip(final, households_with_id)
    if roundtrip_mismatches.height:
        raise AssertionError(
            f"S5 household round-trip check FAILED: {roundtrip_mismatches.height} household(s) "
            f"whose final-table (agegroup, sex) multiset does not reproduce their original "
            f"household_conf -- e.g. {roundtrip_mismatches.head(5).to_dicts()}"
        )
    log.info("S5 household round-trip check OK: all %d households' reconstructed (agegroup, sex) "
              "multiset exactly reproduces their original household_conf.", households_with_id.height)

    # ── Output ──
    output_cols = [
        "census_tract_ID", "household_id", "person_id", "age", "family_type", "sex",
        "activity", "sector", "age_tier", "activity_tier", "sector_tier", "family_type_tier",
    ]
    result = final.select(output_cols)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(args.output)

    elapsed = time.time() - t0
    summary = dict(
        seed=args.seed,
        total_rows=result.height,
        n_households=households_with_id.height,
        n_employed=n_employed_final,
        n_na_literal=n_na_literal,
        n_null_sector=n_null_sector,
        output_path=str(args.output),
        elapsed_s=round(elapsed, 1),
    )
    print_run_summary(summary)
    return summary


def print_run_summary(summary):
    print("\n=== PMD-009 run summary ===")
    print(f"seed: {summary['seed']}")
    print(f"total rows written: {summary['total_rows']:,}")
    print(f"households: {summary['n_households']:,}")
    print(f"employed (non-null sector): {summary['n_employed']:,}")
    print(f"  of which literal 'NA' (unknown industry): {summary['n_na_literal']:,}")
    print(f"non-employed (null sector): {summary['n_null_sector']:,}")
    print(f"output: {summary['output_path']}")
    print(f"elapsed: {summary['elapsed_s']}s")
    print("All PMD-009 S5 verification checks passed (Stage 0/1/2/3 assertions, final row count, "
          "sector/employed count agreement, sector-domain check, null-vs-'NA' distinction, "
          "household round-trip reconstruction).")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducibility (mirrors PMD-005-008's --seed convention). "
                         "Defaults to a time-derived seed if omitted -- either way, the resolved "
                         "value is recorded in the run summary.")
    p.add_argument("--family-type-input", type=Path, default=DEFAULT_FAMILY_TYPE_INPUT)
    p.add_argument("--age-input", type=Path, default=DEFAULT_AGE_INPUT)
    p.add_argument("--activity-input", type=Path, default=DEFAULT_ACTIVITY_INPUT)
    p.add_argument("--sector-input", type=Path, default=DEFAULT_SECTOR_INPUT)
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
