#!/usr/bin/env python3
"""PMD-005 -- family_type assignment for the DYNAMO synthetic population.

Reads PMD-004's finished solve output (dynamo_sweden_v1.json: per-tract
sparse_vector of {idx: household count}) and assigns one SCB family_type
code (see data/dynamo-ab-2020-v0.1.0/CODEBOOK.md) to every individual
household in it, using household_type_given_conf.parquet (national-level,
household_conf -> family_type distribution) as the source of truth.

Pure postprocessing: does not touch prototype_dynamo.c, the Makefile, or
dynamo_sweden_v1.json itself. Output goes to a new parquet file.

Run with scripts/report_generation/.venv activated (polars only, no new
deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/assign_family_type.py --seed 42

See briefs/PMD-005.md for the full spec (S4 in particular for the four-tier
assignment procedure implemented in assign_family_types_for_group below).
"""
import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

# data.py / output_data.py live in scripts/report_generation -- PMD-005 S0
# says reuse build_idx_to_conf from there rather than re-deriving idx
# resolution from scratch.
sys.path.insert(0, str(REPO_ROOT / "scripts" / "report_generation"))
from data import load_config, load_data, resolve                    # noqa: E402
from output_data import load_output, build_idx_to_conf, normalize_macroregion  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "scripts" / "report_generation" / "configs" / "dynamo_output.json"
DEFAULT_HOUSEHOLD_TYPE_PARQUET = (
    REPO_ROOT / "data" / "dynamo-ab-2020-v0.1.0" / "tables" / "household_type_given_conf.parquet"
)
DEFAULT_OUTPUT = REPO_ROOT / "prototypes" / "data" / "dynamo_family_type_assignment.parquet"

UNKNOWN_FAMILY_TYPE = "0"  # CODEBOOK.md's "unknown" code -- Tier 4 last resort.

log = logging.getLogger("assign_family_type")


# ── Tier 1-4 core: pure numpy/python, no polars/IO -- unit-tested directly ──
# ── in test_assign_family_type.py. ──────────────────────────────────────────

def assign_family_types_for_group(rng, demand_n, supply_pairs, family_size_pairs, conf=None):
    """Assigns family_type + assignment_tier to `demand_n` households of one
    household_conf group, per PMD-005 S4's four-tier procedure.

    supply_pairs: list[(family_type, count)] for this household_conf, from
      household_type_given_conf -- the Tier 1 (exact, without replacement)
      and Tier 2 (within-group bootstrap) pool. Empty when this
      household_conf has zero surviving supply.
    family_size_pairs: list[(family_type, count)] pooled across every
      household_conf sharing this composition's token count -- the Tier 3
      pool. Only consulted when supply_pairs is empty. Empty triggers
      Tier 4.
    conf: household_conf string, for log messages only (Tier 4 warning).

    Returns (family_types, tiers), both length-`demand_n` lists in the same
    row order as the caller's household subset -- result[i] is the
    assignment for the i-th household passed in, not some internal
    atom-pool order.
    """
    family_types = [None] * demand_n
    tiers = [None] * demand_n
    if demand_n == 0:
        return family_types, tiers

    # Shuffle which physical households land in the "exact" vs "excess"
    # slots -- the households themselves are otherwise interchangeable
    # within a household_conf group, but this keeps the procedure explicit
    # about *randomizing* the pairing rather than pairing by incidental
    # array order.
    order = rng.permutation(demand_n)

    supply_n = sum(c for _, c in supply_pairs)
    if supply_pairs:
        fts = np.array([ft for ft, _ in supply_pairs], dtype=object)
        counts = np.array([c for _, c in supply_pairs], dtype=np.int64)
        pool = np.repeat(fts, counts)
        rng.shuffle(pool)  # Tier 1: "shuffle the atoms"
    else:
        pool = np.array([], dtype=object)

    n_exact = min(demand_n, supply_n)
    for k in range(n_exact):
        row = order[k]
        family_types[row] = pool[k]
        tiers[row] = "exact"

    remaining = demand_n - n_exact
    if remaining == 0:
        return family_types, tiers

    remaining_rows = order[n_exact:demand_n]

    if supply_n > 0:
        # Tier 2 -- within-group bootstrap for the excess, weighted by this
        # same group's surviving family_type counts (same pool Tier 1 drew
        # from without replacement, now resampled with replacement). Never
        # widen to a coarser key here -- see PMD-005 S4.
        fts = np.array([ft for ft, _ in supply_pairs], dtype=object)
        weights = np.array([c for _, c in supply_pairs], dtype=np.float64)
        weights = weights / weights.sum()
        draws = rng.choice(fts, size=remaining, p=weights)
        tier = "bootstrap"
    elif family_size_pairs:
        # Tier 3 -- zero-supply fallback, pooled across every household_conf
        # of the same family_size.
        fts = np.array([ft for ft, _ in family_size_pairs], dtype=object)
        weights = np.array([c for _, c in family_size_pairs], dtype=np.float64)
        weights = weights / weights.sum()
        draws = rng.choice(fts, size=remaining, p=weights)
        tier = "family_size_fallback"
    else:
        # Tier 4 -- last resort. Should never trigger given PMD-005 S2's
        # numbers, but must exist and must not silently drop/crash.
        draws = np.array([UNKNOWN_FAMILY_TYPE] * remaining, dtype=object)
        tier = "unknown_no_data"
        log.warning(
            "Tier 4 (unknown_no_data) triggered for household_conf=%r: "
            "%d household(s) got family_type=%r -- zero supply and empty "
            "family-size-pooled distribution.", conf, remaining, UNKNOWN_FAMILY_TYPE,
        )

    for row, ft in zip(remaining_rows, draws):
        family_types[row] = ft
        tiers[row] = tier

    return family_types, tiers


def family_size_of(household_conf, separator="|"):
    """Token count of a household_conf string -- derived from the string
    itself (PMD-005 S4 Tier 3: do not join back to
    household_configuration_distribution for it)."""
    return household_conf.count(separator) + 1


def build_supply_maps(supply_df, separator="|"):
    """household_type_given_conf.parquet -> (by_conf, by_family_size).

    by_conf: {household_conf: [(family_type, count), ...]} -- Tier 1/2 pool.
    by_family_size: {family_size: [(family_type, count), ...]} -- Tier 3
      pool, family_type counts summed across every household_conf sharing
      that token count.
    """
    # group_by/agg row order is not guaranteed stable across runs (hash-map
    # iteration, not seed-controlled) -- assign_family_types_for_group
    # builds its atom pool by walking these lists in order, so leaving them
    # in whatever order polars happens to enumerate would make the "same
    # --seed -> same output" contract depend on incidental group_by
    # ordering rather than the seed alone. Sorted by family_type below so
    # pool construction is deterministic given the seed, full stop.
    by_conf_df = supply_df.group_by(["household_conf", "family_type"]).agg(
        pl.col("count").sum().alias("count")
    )
    by_conf = {}
    for row in by_conf_df.sort(["household_conf", "family_type"]).iter_rows(named=True):
        by_conf.setdefault(row["household_conf"], []).append((row["family_type"], row["count"]))

    sized_df = by_conf_df.with_columns(
        pl.col("household_conf").map_elements(
            lambda c: family_size_of(c, separator), return_dtype=pl.Int64
        ).alias("family_size")
    ).group_by(["family_size", "family_type"]).agg(pl.col("count").sum().alias("count"))
    by_family_size = {}
    for row in sized_df.sort(["family_size", "family_type"]).iter_rows(named=True):
        by_family_size.setdefault(row["family_size"], []).append((row["family_type"], row["count"]))

    return by_conf, by_family_size


# ── I/O / orchestration ──────────────────────────────────────────────────

def build_household_instances(output, idx_to_conf, schema):
    """Expands PMD-004's output (`data`: {tract_id: {sparse_vector: {idx:
    count}, ...}}) into one row per individual household: census_tract_ID,
    macroregional_ID (normalized to this source's own zero-padded
    convention -- see output_data.normalize_macroregion), idx,
    household_conf. Row order is deterministic given the same output JSON
    (dict/JSON key order is insertion order, preserved throughout)."""
    pairs = []
    missing_idx = []
    for tract_id, entry in output["data"].items():
        mr = normalize_macroregion(schema, entry["macroregional_ID"])
        for idx, count in entry["sparse_vector"].items():
            conf = idx_to_conf.get(idx)
            if conf is None:
                missing_idx.append(idx)
                continue
            pairs.append((tract_id, mr, idx, conf, count))

    if missing_idx:
        raise ValueError(
            f"{len(missing_idx)} sparse_vector idx reference(s) have no matching "
            f"household_conf (absent from both the catalog and metadata.extra_configs): "
            f"{sorted(set(missing_idx))[:20]}{'...' if len(set(missing_idx)) > 20 else ''}"
        )

    pairs_df = pl.DataFrame(
        pairs, schema=["census_tract_ID", "macroregional_ID", "idx", "household_conf", "count"],
        orient="row",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        households = (
            pairs_df
            .with_columns(pl.int_ranges(0, pl.col("count")).alias("_rep"))
            .explode("_rep")
            .drop(["_rep", "count"])
        )
    return households


def verify_section2_numbers(households, supply_df):
    """Re-derives PMD-005 S2's numbers against the full data -- demand/
    supply per household_conf, zero-supply count, shortfall total and worst
    offenders. Returns a dict for the run summary; does not take S2's
    numbers on faith."""
    demand_df = households.group_by("household_conf").len().rename({"len": "demand"})
    supply_by_conf = supply_df.group_by("household_conf").agg(pl.col("count").sum().alias("supply"))

    joined = demand_df.join(supply_by_conf, on="household_conf", how="left").with_columns(
        pl.col("supply").fill_null(0)
    ).with_columns((pl.col("demand") - pl.col("supply")).alias("gap"))

    total_households = int(demand_df["demand"].sum())
    n_confs = demand_df.height
    zero_supply = joined.filter(pl.col("supply") == 0)
    shortfall = joined.filter(pl.col("gap") > 0).sort("gap", descending=True)
    total_shortfall = int(shortfall["gap"].sum()) if shortfall.height else 0

    return dict(
        total_households=total_households,
        n_confs=n_confs,
        n_zero_supply=zero_supply.height,
        zero_supply_confs=zero_supply["household_conf"].to_list(),
        n_shortfall_confs=shortfall.height,
        total_shortfall=total_shortfall,
        shortfall_pct=(100.0 * total_shortfall / total_households) if total_households else 0.0,
        worst_offenders=shortfall.head(5).to_dicts(),
    )


def run(args):
    t0 = time.time()
    cfg, schema = load_config(args.config)
    cfg_df, _ct_df = load_data(cfg)

    log.info("Loading solve output: %s", resolve(cfg["output_json"]))
    output = load_output(cfg)
    idx_to_conf = build_idx_to_conf(cfg_df, output["metadata"])

    log.info("Expanding sparse_vectors into one row per household...")
    households = build_household_instances(output, idx_to_conf, schema)
    log.info("Built %d household rows across %d tracts.", households.height, len(output["data"]))

    supply_df = pl.read_parquet(args.household_type_parquet)
    verified = verify_section2_numbers(households, supply_df)
    log.info(
        "S2 re-verification: total_households=%d distinct_confs=%d "
        "zero_supply_confs=%d shortfall_confs=%d total_shortfall=%d (%.3f%%)",
        verified["total_households"], verified["n_confs"], verified["n_zero_supply"],
        verified["n_shortfall_confs"], verified["total_shortfall"], verified["shortfall_pct"],
    )
    if verified["n_zero_supply"] > 0:
        log.warning(
            "COUNTEREXAMPLE to PMD-005 S2's '0 confs with zero supply': %d found: %s -- "
            "these route through Tier 3/4, flagged explicitly per the brief's checklist.",
            verified["n_zero_supply"], verified["zero_supply_confs"],
        )

    by_conf, by_family_size = build_supply_maps(supply_df, cfg["household_conf_separator"])

    rng = np.random.default_rng(args.seed)

    groups = households.partition_by("household_conf", maintain_order=True, as_dict=True)
    tier_counts = {"exact": 0, "bootstrap": 0, "family_size_fallback": 0, "unknown_no_data": 0}
    out_frames = []
    for (conf,), sub_df in sorted(groups.items(), key=lambda kv: kv[0][0]):
        demand_n = sub_df.height
        supply_pairs = by_conf.get(conf, [])
        fam_size = family_size_of(conf, cfg["household_conf_separator"])
        family_size_pairs = by_family_size.get(fam_size, [])
        family_types, tiers = assign_family_types_for_group(
            rng, demand_n, supply_pairs, family_size_pairs, conf=conf
        )
        for t in tiers:
            tier_counts[t] += 1
        out_frames.append(sub_df.with_columns(
            pl.Series("family_type", family_types, dtype=pl.Utf8),
            pl.Series("assignment_tier", tiers, dtype=pl.Utf8),
        ))

    result = pl.concat(out_frames)
    result = result.select(
        "census_tract_ID", "macroregional_ID", "household_conf", "family_type",
        "assignment_tier", "idx",
    )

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
    print("\n=== PMD-005 run summary ===")
    print(f"seed: {summary['seed']}")
    print(f"total rows written: {summary['total_rows']:,}")
    print(f"output: {summary['output_path']}")
    print(f"elapsed: {summary['elapsed_s']}s")
    print("tier counts:")
    for tier, n in summary["tier_counts"].items():
        pct = 100.0 * n / summary["total_rows"] if summary["total_rows"] else 0.0
        print(f"  {tier}: {n:,} ({pct:.3f}%)")
    v = summary["verified_section2"]
    print("S2 re-verified numbers:")
    print(f"  total households: {v['total_households']:,}")
    print(f"  distinct household_conf with demand>0: {v['n_confs']}")
    print(f"  household_conf with zero supply: {v['n_zero_supply']}")
    print(f"  household_conf with supply < demand: {v['n_shortfall_confs']}")
    print(f"  total shortfall: {v['total_shortfall']:,} ({v['shortfall_pct']:.3f}%)")
    print("  worst offenders (by absolute gap):")
    for row in v["worst_offenders"]:
        pct = 100.0 * row["gap"] / row["demand"] if row["demand"] else 0.0
        print(f"    {row['household_conf']}: demand={row['demand']} supply={row['supply']} "
              f"gap={row['gap']} ({pct:.1f}% short)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducibility (mirrors prototype_dynamo.c's --seed "
                         "convention). Defaults to a time-derived seed if omitted -- either way, "
                         "the resolved value is recorded in the run summary.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                    help="report_generation-style config JSON (household_config_csv, "
                         "output_json, schema_json, etc.)")
    p.add_argument("--household-type-parquet", type=Path, default=DEFAULT_HOUSEHOLD_TYPE_PARQUET,
                    help="household_type_given_conf.parquet path")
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
