"""
Config/schema loading and per-project data access for the Input Data Report
builder (see build_report.py for the CLI entry point).

Every project (data source) gets its own config JSON under configs/ (see
configs/dynamo.json for the field reference) plus a schema JSON under
schemas/ (column dictionary + casing/dtype/gotcha notes, written once per
source so chart code never re-derives column semantics from CODEBOOK.md).
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_CONFIG_KEYS = [
    "id", "short_label", "display_name",
    "household_config_csv", "census_tracts_csv", "schema_json",
    "agent_column_format", "output_md", "output_html",
]

# schema_overrides keep macroregional_id/size_label as strings -- polars'
# default sniffing casts them to int and silently drops dynamo's
# zero-padding, e.g. '01' -> 1. Column NAMES are the same across every
# project's household_config/census_tracts pair even though value formats
# differ, so these overrides aren't project-specific.
CFG_OVERRIDES = {"macroregional_id": pl.Utf8, "size_label": pl.Utf8}
# census_tract_ID forced to Utf8 for the same reason: dynamo's IDs are
# alphanumeric ('0114A0010'), so polars' sniffer already infers Utf8 there
# on its own, but siesta's are purely numeric strings ('10010000001'),
# which polars silently infers as Int64 -- fine until output_data.py's
# reconstruct_all() joins ct_df against a solver-output JSON's `data` dict,
# whose keys are always strings (JSON object keys have no other type).
# Un-overridden, that join failed on siesta's first tract with `int
# 10010000001 not in ct_by_id`'s string-keyed dict -- not an isolated
# incident, every tract would have missed the same way, it just surfaces
# immediately as a raised error on whichever tract the output JSON happens
# to iterate first.
CT_OVERRIDES = {"macroregional_ID": pl.Utf8, "census_tract_ID": pl.Utf8}


def resolve(path_str):
    """Resolves a path from a config file against the repo root, so configs
    stay portable regardless of the CWD they're invoked from."""
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{config_path}: config missing required keys: {missing}")
    if cfg["agent_column_format"] not in ("suffix", "prefix"):
        raise ValueError(
            f"{config_path}: agent_column_format must be 'suffix' (e.g. 'adult_F') "
            f"or 'prefix' (e.g. 'F01'), got {cfg['agent_column_format']!r}"
        )
    cfg.setdefault("status_filter", None)
    with open(resolve(cfg["schema_json"])) as f:
        schema = json.load(f)
    return cfg, schema


def load_data(cfg):
    cfg_df = pl.read_csv(resolve(cfg["household_config_csv"]), schema_overrides=CFG_OVERRIDES)
    ct_df = pl.read_csv(resolve(cfg["census_tracts_csv"]), schema_overrides=CT_OVERRIDES)
    return cfg_df, ct_df


def agent_column_parser(agent_column_format):
    """Returns (age_of, sex_of) functions for an agent column name, per the
    project's naming convention (declared in config, not the schema JSON --
    it's a parsing recipe, not data)."""
    if agent_column_format == "suffix":
        # e.g. dynamo: "adult_F" -> age "adult", sex "F"
        return (lambda c: c.rsplit("_", 1)[0]), (lambda c: c.rsplit("_", 1)[1])
    else:
        # "prefix": e.g. siesta: "F01" -> age "01", sex "F"
        return (lambda c: c[1:]), (lambda c: c[0])


def valid_tracts(ct, status_filter):
    """Applies the project's status filter (if any) to the census-tracts
    frame, returning (filtered_df, caption). status_filter is
    {"column": ..., "valid_value": ...} or None."""
    if status_filter is None:
        return ct, f"All {ct.height:,} tracts used as-is (verified clean, no filtering needed)."
    col, valid_value = status_filter["column"], status_filter["valid_value"]
    n_total = ct.height
    ct_use = ct.filter(pl.col(col) == valid_value)
    excluded = n_total - ct_use.height
    dropped = ct.filter(pl.col(col) != valid_value)[col].unique().sort().to_list()
    caption = (
        f"Filtered to `{col} == '{valid_value}'`: {ct_use.height:,} of {n_total:,} tracts used "
        f"({excluded:,} excluded; dropped statuses: {', '.join(dropped)})."
    )
    return ct_use, caption


def household_size_value(cfg, label):
    """Numeric occupancy of a household-size bucket (schema key
    `dwelling_columns_order` -- kept as-is, it's the authoritative name in
    the shared schema JSONs -- but these columns are household counts by
    member count, not physical dwelling-unit counts; see schemas/*.json
    "columns" notes). Plain labels ('1', '2', ...) parse directly; an
    open-ended label ('6+') needs either an explicit override in the config
    (`household_size_value_overrides`, e.g. siesta's SIZE_MAX=8 cap per
    briefs/PM-PROTO-003-A.md) or falls back to the bucket's own floor -- a
    documented simplification, not a solved ambiguity."""
    overrides = cfg.get("household_size_value_overrides") or {}
    if label in overrides:
        return overrides[label]
    if label.endswith("+"):
        return int(label[:-1])
    return int(label)


# ── shared data-prep: RPM-003 Part B (matplotlib) reuses these, not just the
#    Bokeh-plotting code they used to be entangled with -- charts.py's
#    Bokeh figure builders call these too, so there's exactly one place each
#    computation lives regardless of which chart library renders it. ────────

# Balance typology, in the fixed order it should read left-to-right/appear
# in a legend. "capacity" = sum of (household size x count of households of
# that size) per tract, i.e. total household *places* -- not the raw
# household *count* the agents-vs-households scatter plots on its y-axis.
BALANCE_ORDER = ["Under populated", "Balanced", "Over populated"]


def population_pyramid_data(cfg, ct, schema):
    """Age x sex population totals, both absolute and as %-of-total (the
    sign convention -- male negative, female positive -- lives here since
    it's what makes this a "pyramid" at all, not a plotting-library detail)."""
    agents = schema["agent_columns_order"]
    age_order = schema["population_pyramid_age_order"]
    age_of, sex_of = agent_column_parser(cfg["agent_column_format"])
    sums = {a: int(ct[a].sum()) for a in agents}
    total_pop = sum(sums.values())

    labels, male_abs, female_abs = [], [], []
    for age in age_order:
        m_cols = [c for c in agents if age_of(c) == age and sex_of(c) in ("M", "male")]
        f_cols = [c for c in agents if age_of(c) == age and sex_of(c) in ("F", "female")]
        labels.append(age)
        male_abs.append(sum(sums[c] for c in m_cols))
        female_abs.append(sum(sums[c] for c in f_cols))

    male_pct = [-100.0 * v / total_pop for v in male_abs]
    female_pct = [100.0 * v / total_pop for v in female_abs]
    return dict(labels=labels, male_abs=male_abs, female_abs=female_abs,
                male_pct=male_pct, female_pct=female_pct)


def household_size_data(ct, schema):
    sizes = schema["dwelling_columns_order"]
    counts = [int(ct[d].sum()) for d in sizes]
    total_hh = sum(counts)
    pct = [100.0 * c / total_hh for c in counts]
    return dict(sizes=sizes, counts=counts, pct=pct)


def agents_households_data(cfg, ct_use, schema):
    """x = declared agents per tract, y = declared household CAPACITY per
    tract (Sigma count * size across the dwelling-size buckets), not raw
    household count. Capacity is the quantity population_balance_data
    already compares agents against (same household_size_value() per
    bucket) -- y = x on this chart means "balanced" in the same sense that
    function's own Balanced/Under/Over classification does. Raw household
    COUNT (unweighted) is a structurally different, always-smaller number
    (it's off by the average household size, ~1.9 for dynamo) that would
    make y = x meaningless here even for a perfectly balanced tract --
    confirmed directly this session after this exact chart was first read
    as showing "mostly over-populated" when it wasn't; it was comparing
    agents against the wrong-shaped quantity."""
    agents = schema["agent_columns_order"]
    sizes = schema["dwelling_columns_order"]
    size_value = {d: household_size_value(cfg, d) for d in sizes}
    x = ct_use.select(pl.sum_horizontal(agents)).to_series().to_numpy()
    y = ct_use.select(pl.sum_horizontal([pl.col(d) * size_value[d] for d in sizes])).to_series().to_numpy()
    macroregion = ct_use["macroregional_ID"].to_numpy()
    return dict(x=x, y=y, macroregion=macroregion)


def population_balance_data(cfg, ct_use, schema):
    """{(typology, macroregion_code): tract_count} -- BALANCE_ORDER gives the
    typology axis order; the caller supplies which macroregion codes it
    cares about (a chart showing only some codes is still a valid read of
    this same dict)."""
    agents = schema["agent_columns_order"]
    sizes = schema["dwelling_columns_order"]
    size_value = {d: household_size_value(cfg, d) for d in sizes}
    df = ct_use.select(
        pl.sum_horizontal(agents).alias("agents_sum"),
        pl.sum_horizontal([pl.col(d) * size_value[d] for d in sizes]).alias("capacity_sum"),
        pl.col("macroregional_ID"),
    ).with_columns(
        pl.when(pl.col("agents_sum") > pl.col("capacity_sum")).then(pl.lit("Over populated"))
        .when(pl.col("capacity_sum") > pl.col("agents_sum")).then(pl.lit("Under populated"))
        .otherwise(pl.lit("Balanced"))
        .alias("typology")
    )
    return {
        (r["typology"], r["macroregional_ID"]): r["len"]
        for r in df.group_by(["typology", "macroregional_ID"]).len().to_dicts()
    }


def broadcast_expected_counts(probabilities, totals, labels=None):
    """Outer-product broadcast of a distribution that does NOT vary by unit
    (`probabilities`, {category: prob}) against a per-unit total (`totals`,
    length n_units) -- expected_count(unit, category) = probabilities[category]
    x totals[unit]. `labels` (length n_units, e.g. a tract's own geo_id)
    identifies each unit for the caller's own downstream join; unused in the
    arithmetic itself, defaults to a positional index if omitted.

    Written for population_data.family_type_tract_count_comparison's per-tract
    count panel (household_type_given_conf.parquet's family_type rate is
    national-pooled, no per-tract ground truth to join against directly -- see
    that function's own docstring) as a standalone, reusable helper: a
    "broadcast a unit-invariant rate across many totals" need could recur for
    any future national-pooled ground-truth table, not just this one.

    Returns a long-form polars DataFrame with columns [unit, category,
    expected_count], one row per (unit, category) pair -- ready to join
    against an actual-count table on the same two columns."""
    if labels is None:
        labels = list(range(len(totals)))
    totals = np.asarray(totals, dtype=float)
    cats = list(probabilities.keys())
    probs = np.array([probabilities[c] for c in cats], dtype=float)
    expected = np.outer(totals, probs)  # shape (n_units, n_categories)
    n_units, n_cats = expected.shape
    return pl.DataFrame({
        "unit": np.repeat(np.asarray(labels, dtype=object), n_cats),
        "category": np.tile(np.asarray(cats, dtype=object), n_units),
        "expected_count": expected.flatten(),
    })


def rank_probability_data(cfg_df):
    """Dense-ranks every macroregion's declared household_conf probability,
    plus a national "All" aggregate (grouped by household_conf, weighted_count
    summed over the whole file, divided by the grand total -- not looked up,
    since no such row exists in the source; see the schema JSONs' gotchas).

    Returns {"codes": [...], "per_mr": {code: DataFrame[household_conf,
    prob_given_macroregion, rank]}, "all": DataFrame[household_conf,
    probability, rank]} -- ties share a rank (dense), broken deterministically
    by household_conf string for a stable plotting order.
    """
    codes = sorted(cfg_df["macroregional_id"].unique().to_list(), key=lambda c: (len(c), c))

    def rank_df(group):
        g = group.sort(["prob_given_macroregion", "household_conf"], descending=[True, False])
        return g.with_columns(
            pl.col("prob_given_macroregion").rank(method="dense", descending=True)
            .cast(pl.Int64).alias("rank")
        )

    per_mr = {
        code: rank_df(cfg_df.filter(pl.col("macroregional_id") == code)
                      .select(["household_conf", "prob_given_macroregion"]))
        for code in codes
    }
    all_g = (
        cfg_df.group_by("household_conf")
        .agg(pl.col("weighted_count").sum().alias("weighted_count"))
        .with_columns((pl.col("weighted_count") / pl.col("weighted_count").sum()).alias("probability"))
        .sort(["probability", "household_conf"], descending=[True, False])
    )
    all_g = all_g.with_columns(
        pl.col("probability").rank(method="dense", descending=True).cast(pl.Int64).alias("rank")
    )
    return dict(codes=codes, per_mr=per_mr, all=all_g)
