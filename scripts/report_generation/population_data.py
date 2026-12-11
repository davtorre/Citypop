"""
Ground-truth reconstruction (Part A) and DeSO shapefile join (Part B data
prep) for RPM-004 -- dynamo-only, deliberately not generalized (see the
brief). Sits beside data.py/output_data.py as this report's third data-prep
module; population_charts.py (Bokeh) and mpl_charts.py (matplotlib/PDF)
build their charts/maps on top of the objects this module returns.

"Ground truth" here means prototypes/data/census_tracts_dynamo_real.csv --
the ORIGINAL solve input, several pipeline stages upstream of
dynamo_full_population.parquet. This is a different, external check from
RPM-002's output-vs-Input fidelity checks: it verifies the final per-agent
table against the original declared marginals, not against the solver's own
sparse_vector output. See schemas/population_schema.json for the full
procedure this module implements -- read as authoritative, not re-derived
differently here.
"""

import json
import math
import re

import geopandas as gpd
import numpy as np
import polars as pl

from data import broadcast_expected_counts, resolve

# Age-group boundaries -- MUST match household_conf's own tokens /
# preprocess_dynamo.py's AGE_BAND_TO_GROUP exactly (population_schema.json's
# full_population_parquet.columns.age note): child 0-14, youth 15-24,
# adult 25-64, senior >=65. Ground-truth comparison against
# census_tracts_dynamo_real.csv's 8 agent columns depends on this exact
# mapping -- not re-derived differently anywhere in this module.
_AGEGROUP_EXPR = (
    pl.when(pl.col("age") < 15).then(pl.lit("child"))
    .when(pl.col("age") < 25).then(pl.lit("youth"))
    .when(pl.col("age") < 65).then(pl.lit("adult"))
    .otherwise(pl.lit("senior"))
)


def load_full_population(cfg):
    return pl.read_parquet(resolve(cfg["full_population_parquet"]))


def load_status_by_tract(cfg):
    """{census_tract_ID: status}, read directly from the solver output JSON
    -- join key is census_tract_ID itself, no macroregional-format
    normalization needed here (population_schema.json's status_join note,
    unlike RPM-002's macroregional_ID INTEGER-vs-zero-padded-string
    gotcha, which doesn't apply to this particular join)."""
    with open(resolve(cfg["output_json"])) as f:
        output = json.load(f)
    return {tid: entry["status"] for tid, entry in output["data"].items()}


def _pivot_counts(df, group_col, pivot_col, all_columns):
    """(group_col, pivot_col) pairs -> row counts -> one 0-filled column per
    `all_columns` value. Shared by both reconstructions below -- same
    group/count/pivot/fill-missing shape, different grouping columns."""
    counts = df.group_by([group_col, pivot_col]).agg(pl.len().alias("n"))
    pivot = counts.pivot(values="n", index=group_col, on=pivot_col).fill_null(0)
    for c in all_columns:
        if c not in pivot.columns:
            pivot = pivot.with_columns(pl.lit(0).alias(c))
    return pivot.select([group_col, *all_columns])


def reconstruct_agents(schema, pop_df, ct_df):
    """Per-tract declared vs. reconstructed 8-column agent breakdown.
    population_schema.json's Part A agents procedure: derive agegroup from
    age, group by (census_tract_ID, agegroup, sex), pivot to the 8
    agegroup_sex columns, left-join against the declared Input, 0-fill
    tracts the reconstruction has nothing for."""
    agents = schema["agent_columns_order"]
    pop = pop_df.with_columns(_AGEGROUP_EXPR.alias("agegroup")).with_columns(
        (pl.col("agegroup") + "_" + pl.col("sex")).alias("agent_col")
    )
    recon = _pivot_counts(pop, "census_tract_ID", "agent_col", agents)
    declared = ct_df.select(["census_tract_ID", *agents])
    joined = declared.join(recon, on="census_tract_ID", how="left", suffix="_recon")
    for a in agents:
        joined = joined.with_columns(pl.col(f"{a}_recon").fill_null(0))
    return joined


def reconstruct_dwellings(schema, pop_df, ct_df):
    """Per-tract declared vs. reconstructed 10-column dwelling-size
    breakdown. population_schema.json's Part A dwellings procedure: group
    by household_id for (tract, size) [census_tract_ID is invariant within
    a household_id -- take first()], group that by (census_tract_ID, size),
    pivot to the 10 size columns, left-join and diff the same way."""
    sizes = schema["dwelling_columns_order"]
    hh = pop_df.group_by("household_id").agg(
        pl.col("census_tract_ID").first(), pl.col("person_id").count().alias("size"),
    ).with_columns(pl.col("size").cast(pl.Utf8))
    recon = _pivot_counts(hh, "census_tract_ID", "size", sizes)
    declared = ct_df.select(["census_tract_ID", *sizes])
    joined = declared.join(recon, on="census_tract_ID", how="left", suffix="_recon")
    for s in sizes:
        joined = joined.with_columns(pl.col(f"{s}_recon").fill_null(0))
    return joined


def ground_truth_validation(cfg, schema, ct_df):
    """Top-level Part A orchestrator: builds both reconstructions, joins
    status, and returns per-tract rows + summary stats -- the single object
    every Part A chart/table and Part B choropleth panel builds from.

    Interpretation rule (briefs/PM-PROTO-003-A.md Sec.6, restated in
    population_schema.json's status_join note -- must be applied, not
    skipped): agent-count rows are an EQUALITY constraint in every status,
    so agent_error is expected to be zero everywhere; any nonzero value is a
    genuine defect. Dwelling-count rows are ONE-SIDED specifically for
    population_over/population_under (solver may add/remove dwellings by
    design) -- nonzero dwelling error there is expected, not a bug. This
    function keeps the two as separate fields throughout (agent_rows'
    total_abs_error vs. dwelling_rows' signed_total_error/abs_total_error);
    it never merges them into one undifferentiated "error"."""
    agents = schema["agent_columns_order"]
    sizes = schema["dwelling_columns_order"]
    pop_df = load_full_population(cfg)
    status_by_tract = load_status_by_tract(cfg)

    agent_df = reconstruct_agents(schema, pop_df, ct_df)
    dwelling_df = reconstruct_dwellings(schema, pop_df, ct_df)

    agent_rows = []
    for row in agent_df.to_dicts():
        tid = row["census_tract_ID"]
        total_abs = sum(abs(row[f"{a}_recon"] - row[a]) for a in agents)
        agent_rows.append(dict(
            census_tract_ID=tid, status=status_by_tract.get(tid),
            declared={a: row[a] for a in agents},
            reconstructed={a: row[f"{a}_recon"] for a in agents},
            total_abs_error=total_abs,
        ))

    dwelling_rows = []
    for row in dwelling_df.to_dicts():
        tid = row["census_tract_ID"]
        diffs = {s: row[f"{s}_recon"] - row[s] for s in sizes}
        dwelling_rows.append(dict(
            census_tract_ID=tid, status=status_by_tract.get(tid),
            declared={s: row[s] for s in sizes},
            reconstructed={s: row[f"{s}_recon"] for s in sizes},
            signed_total_error=sum(diffs.values()),
            abs_total_error=sum(abs(v) for v in diffs.values()),
        ))

    n_tracts = len(agent_rows)
    n_agent_exact = sum(1 for r in agent_rows if r["total_abs_error"] == 0)
    # Sorted by |error| descending, matching this codebase's established
    # convention for surfacing mismatches explicitly (output_data.error_stats's
    # own breakdown rows) rather than an arbitrary/insertion order.
    agent_mismatches = sorted(
        (r for r in agent_rows if r["total_abs_error"] != 0),
        key=lambda r: -r["total_abs_error"],
    )

    dwelling_exact_by_status = {}
    for r in dwelling_rows:
        s = r["status"] or "(no status)"
        bucket = dwelling_exact_by_status.setdefault(s, dict(n=0, n_exact=0))
        bucket["n"] += 1
        if r["abs_total_error"] == 0:
            bucket["n_exact"] += 1

    return dict(
        agent_rows=agent_rows,
        dwelling_rows=dwelling_rows,
        n_tracts=n_tracts,
        n_agent_exact=n_agent_exact,
        agent_mismatches=agent_mismatches,
        dwelling_exact_by_status=dwelling_exact_by_status,
    )


# ── Part C: assignment-tier provenance (family_type/age/activity/sector) ───
#
# Added on request, alongside RPM-004 but not part of its original brief.
# family_type/age/activity/sector have NO per-tract ground truth to diff
# against the way agent counts and dwelling counts do -- census_tracts_
# dynamo_real.csv (the ORIGINAL declared Input) only carries agegroup x sex
# and dwelling-size columns, nothing about these four attributes at all.
# So Part A's "declared vs. reconstructed, per tract" pattern literally
# doesn't apply here; there is nothing at that granularity to reconstruct.
#
# What DOES exist, already computed by each assignment stage and never
# before surfaced in any report: PMD-005 (family_type) / PMD-006 (age) /
# PMD-007 (activity) / PMD-008 (sector) each ran a hierarchical fallback
# ladder (draw from a real DeSO-exact local distribution first, falling
# back to progressively coarser geography, then a uniform fallback as a
# last resort) and stamped every row with which tier produced it. Each
# stage's own brief run summary already self-validated its own tier counts
# against re-derived reference numbers -- this doesn't re-derive that, it
# surfaces the SAME already-computed provenance columns as a report,
# answering "how much of this field is a real local draw vs. a fallback".

TIER_FIELDS = ["family_type_tier", "age_tier", "activity_tier", "sector_tier"]
TIER_FIELD_LABELS = {
    "family_type_tier": "family_type", "age_tier": "age",
    "activity_tier": "activity", "sector_tier": "sector",
}

# "not applicable" is its own class, not folded into "fallback": sector_tier
# is null for every non-employed person by construction (PMD-008 §1 scoped
# sector assignment to the employed-only demand) -- a null there is a
# structural fact about the field, not a sign of a coarser/less-trustworthy
# draw the way an actual bootstrap/fallback tier is.
def _tier_class(tier_label):
    if tier_label is None:
        return "na"
    if "bootstrap" in tier_label or "fallback" in tier_label:
        return "fallback"
    return "exact"  # covers every *_exact tier and activity's codebook_rule
    # (a deterministic rule, e.g. age==0 -> unemployed -- not a resampled
    # draw at all, so grouped with "exact" rather than "fallback").


def tier_provenance(cfg, pop_df=None):
    """Per-field assignment_tier distribution across the full population
    table. `pop_df` may be passed in already-loaded (build_population_sections
    already has it in hand from ground_truth_validation's own reconstruction
    step) to avoid reading the ~10.4M-row parquet a second time; loads it
    itself otherwise."""
    if pop_df is None:
        pop_df = load_full_population(cfg)
    n_total = pop_df.height
    fields = {}
    for field in TIER_FIELDS:
        counts = (pop_df.group_by(field).agg(pl.len().alias("n"))
                  .sort("n", descending=True).to_dicts())
        rows = [
            dict(tier=(r[field] if r[field] is not None else "(not applicable)"),
                 tier_class=_tier_class(r[field]), n=r["n"], pct=100.0 * r["n"] / n_total)
            for r in counts
        ]
        fields[field] = rows
    return dict(n_total=n_total, fields=fields)


# ── Part B: DeSO shapefile join ─────────────────────────────────────────────
#
# Per the brief Sec.2: the shapefile compatibility test (5,790 matched / 317
# dynamo-only / 194 shapefile-only, a permanent 2018-vs-2025 DeSO vintage
# mismatch) was already run this session and is recorded as verified fact in
# schemas/population_schema.json -- NOT re-run or re-verified here. This
# function performs the actual join for rendering, which is expected to
# reproduce those exact counts, not re-derive them from scratch.

# Topology-preserving geometry simplification tolerance (meters, native
# EPSG:3006 units) -- a standard cartographic step for a national-extent
# map, distinct from "downsampling" the tract *count* (the brief's Sec.3
# note that 5,790 polygons need no downsampling/aggregation is about how
# many features to plot, not each feature's own coordinate resolution).
# Required in practice, not optional polish: the raw shapefile's official
# coastline-quality boundaries carry ~2.72M vertices total (Sweden's
# archipelago is extremely detailed), which serialized to GeoJSON for
# Bokeh's GeoJSONDataSource alone runs ~170MB -- confirmed directly, an
# unsimplified first attempt at this choropleth produced a ~335MB HTML
# file. 50m is well under even the smallest DeSO polygon's own scale
# (checked directly: smallest tract sqrt(area) ~152m) so tiny urban tracts
# keep their shape, while cutting total vertex count ~11x (to ~237k) --
# imperceptible at this map's own rendered scale (a few hundred px across
# the whole country) either way.
SIMPLIFY_TOLERANCE_M = 50


def load_deso_shapefile(cfg):
    gdf = gpd.read_file(resolve(cfg["deso_shapefile"]))
    gdf["geometry"] = gdf.geometry.simplify(SIMPLIFY_TOLERANCE_M, preserve_topology=True)
    return gdf


def _breakdown_str(declared, reconstructed):
    """'adult_F 120->120, adult_M 95->97, ...' -- one compact hover-ready
    string per tract, since a HoverTool tooltip can't cleanly show 8
    separate declared/reconstructed row pairs the way a markdown table
    would (see error_breakdown_md for that Marp-table equivalent)."""
    return ", ".join(f"{k} {declared[k]}→{reconstructed[k]}" for k in declared)


def deso_choropleth_data(cfg, validation):
    """Joins the DeSO shapefile geometry against validation's per-tract
    values on desokod == census_tract_ID. Returns (matched_gdf,
    shapefile_only_gdf, counts) -- matched_gdf carries the primary
    (agent_total_abs_error + full breakdown string) and secondary
    (dwelling signed_total_error + status + full breakdown string) fields
    both panels need, computed once and shared rather than joined twice."""
    gdf = load_deso_shapefile(cfg)
    agent_by_tract = {r["census_tract_ID"]: r for r in validation["agent_rows"]}
    dwelling_by_tract = {r["census_tract_ID"]: r for r in validation["dwelling_rows"]}

    matched_mask = gdf["desokod"].isin(agent_by_tract.keys())
    matched = gdf[matched_mask].copy()
    shapefile_only = gdf[~matched_mask].copy()

    def agent_field(t, key):
        return agent_by_tract[t][key]

    def dwelling_field(t, key):
        return dwelling_by_tract[t][key]

    matched["census_tract_ID"] = matched["desokod"]
    matched["status"] = matched["desokod"].map(lambda t: agent_field(t, "status") or "(no status)")
    matched["agent_total_abs_error"] = matched["desokod"].map(lambda t: agent_field(t, "total_abs_error"))
    matched["agent_match"] = matched["agent_total_abs_error"].map(
        lambda v: "exact match" if v == 0 else "mismatch")
    matched["agent_declared_total"] = matched["desokod"].map(
        lambda t: sum(agent_field(t, "declared").values()))
    matched["agent_reconstructed_total"] = matched["desokod"].map(
        lambda t: sum(agent_field(t, "reconstructed").values()))
    matched["agent_breakdown"] = matched["desokod"].map(
        lambda t: _breakdown_str(agent_field(t, "declared"), agent_field(t, "reconstructed")))
    matched["dwelling_signed_error"] = matched["desokod"].map(
        lambda t: dwelling_field(t, "signed_total_error"))
    matched["dwelling_breakdown"] = matched["desokod"].map(
        lambda t: _breakdown_str(dwelling_field(t, "declared"), dwelling_field(t, "reconstructed")))
    # Alpha-scaled by |signed error|, not a flat fill: this is the secondary
    # panel's magnitude channel (color already carries status categorically)
    # -- a 0.25 floor keeps status == valid tracts (always signed_error == 0,
    # by construction) visibly present rather than fully transparent/looking
    # like missing data, scaling up toward 1.0 for the largest over/under
    # shoots in this run.
    max_abs_dwelling_error = float(matched["dwelling_signed_error"].abs().max() or 1)
    matched["dwelling_alpha"] = 0.25 + 0.75 * (matched["dwelling_signed_error"].abs() / max_abs_dwelling_error)

    n_matched = int(matched_mask.sum())
    n_dynamo_only = len(agent_by_tract) - n_matched
    mismatched_tracts = {r["census_tract_ID"] for r in validation["agent_mismatches"]}
    counts = dict(matched=n_matched, dynamo_only=n_dynamo_only,
                  shapefile_only=int((~matched_mask).sum()),
                  agent_mismatches_visible_on_map=len(mismatched_tracts & set(matched["census_tract_ID"])),
                  agent_mismatches_total=len(mismatched_tracts))
    return matched, shapefile_only, counts


# ── Part D: per-column synthetic-vs-ground-truth comparison ────────────────
#
# Added on request, replacing Part C's tier-provenance view for four of its
# same columns (family_type/age/activity/sector). Tier provenance answers
# "how was this value assigned" (a real local draw vs. a fallback); this
# answers a different question -- "does the assigned DISTRIBUTION actually
# match the distribution it was supposed to be drawn from" -- by pairing
# each (group, category) combination's ground-truth proportion against its
# synthetic proportion and scattering them, y=x meaning a perfect match.
#
# Ground-truth sources (config's ground_truth_tables/assignment_parquets):
#   family_type -> household_type_given_conf.parquet, keyed on household_conf
#     alone (this table is national-pooled, no geo split -- verified
#     directly, its only geo_level value is "national").
#   age         -> age_pyramid.parquet, keyed on (deso, sex).
#   activity    -> professional_condition.parquet, keyed on (deso, age_band,
#     sex) -- ladder-eligible population only (age >= 19), see
#     activity_ground_truth_comparison's own docstring for why.
#   sector      -> working_status.parquet, keyed on (deso, age_band, sex),
#     employed-only (the synthetic side already is, per PMD-008's scope).

def _rankdata(a):
    """Average-rank transform (ties share the mean rank) -- same helper as
    output_data._rankdata, duplicated rather than imported across modules
    (both are small, independent, module-private)."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def _earth_movers_distance(x, y):
    """1D Earth Mover's / Wasserstein distance between the EMPIRICAL
    distributions of x and y as independent populations of numbers -- NOT
    using the (x_i, y_i) pairing the way Pearson/Spearman do. For two
    equal-size unweighted samples this has a closed form: the mean absolute
    gap between their sorted order statistics. No scipy in this codebase
    (same reasoning as _rankdata above) -- hand-rolled rather than pulled
    in just for this one call."""
    xs = np.sort(np.asarray(x, dtype=float))
    ys = np.sort(np.asarray(y, dtype=float))
    return float(np.mean(np.abs(xs - ys)))


def comparison_stats(x, y):
    """Pearson r and Spearman rho on the PAIRED (x_i, y_i) points, plus
    Earth Mover's Distance on the two arrays as independent 1D
    distributions (ignoring the pairing) -- the three-way summary for one
    column's ground-truth comparison scatter."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return dict(n=n, pearson_r=None, spearman_rho=None, emd=None)
    return dict(
        n=n,
        pearson_r=float(np.corrcoef(x, y)[0, 1]),
        spearman_rho=float(np.corrcoef(_rankdata(x), _rankdata(y))[0, 1]),
        emd=_earth_movers_distance(x, y),
    )


_AGE_BAND_RE_RANGE = re.compile(r"^(\d+)-(\d+)$")
_AGE_BAND_RE_PLUS = re.compile(r"^(\d+)\+$")


def _age_band_edges(labels):
    """(label, lo, hi) triples, sorted by lo (hi=None means open-ended,
    'lo+'), parsed from a table's own age_band string values -- not
    hardcoded, since professional_condition.parquet and
    working_status.parquet use different edges (5-year bins starting at 0
    vs. at 15 respectively) -- same regex-driven, derive-don't-hardcode
    discipline PMD-007's own age-band parsing used for this exact pattern."""
    edges = []
    for label in labels:
        m = _AGE_BAND_RE_RANGE.match(label)
        if m:
            edges.append((label, int(m.group(1)), int(m.group(2))))
            continue
        m = _AGE_BAND_RE_PLUS.match(label)
        if m:
            edges.append((label, int(m.group(1)), None))
            continue
        raise ValueError(f"unrecognized age_band label {label!r}")
    return sorted(edges, key=lambda t: t[1])


def _age_band_expr(edges):
    """polars expression bucketing an 'age' column into the given edges."""
    expr = pl.lit(None, dtype=pl.Utf8)
    for label, lo, hi in reversed(edges):
        cond = (pl.col("age") >= lo) if hi is None else pl.col("age").is_between(lo, hi)
        expr = pl.when(cond).then(pl.lit(label)).otherwise(expr)
    return expr


def _paired_comparison(synth_df, synth_group_cols, synth_category_col,
                        truth_df, truth_group_cols, truth_category_col, truth_count_col="count"):
    """Joins a synthetic per-row table (counted and normalized within
    synth_group_cols here) against a pre-aggregated ground-truth count
    table (normalized within truth_group_cols), on (group columns, category
    value). Returns one (ground-truth proportion, synthetic proportion)
    pair per combination present on BOTH sides -- combinations present on
    only one side are counted (n_synth_only/n_truth_only) but not paired,
    same convention as output_data.solved_vs_declared_data's own
    never_used handling: a probability with nothing to compare against
    can't go on a paired scatter."""
    synth_counts = synth_df.group_by(synth_group_cols + [synth_category_col]).agg(pl.len().alias("n"))
    synth_totals = synth_counts.group_by(synth_group_cols).agg(pl.col("n").sum().alias("total"))
    synth = synth_counts.join(synth_totals, on=synth_group_cols).with_columns(
        (pl.col("n") / pl.col("total")).alias("synth_p"))
    # Renamed to the ground-truth side's own column names so the final join
    # doesn't need a separate on_left/on_right mapping.
    synth = synth.rename(dict(zip(synth_group_cols + [synth_category_col],
                                   truth_group_cols + [truth_category_col])))

    truth_totals = truth_df.group_by(truth_group_cols).agg(pl.col(truth_count_col).sum().alias("total"))
    truth = truth_df.join(truth_totals, on=truth_group_cols).with_columns(
        (pl.col(truth_count_col) / pl.col("total")).alias("truth_p"))

    merged = synth.join(truth, on=truth_group_cols + [truth_category_col], how="inner")
    return dict(
        x=merged["truth_p"].to_list(),
        y=merged["synth_p"].to_list(),
        # Category label per point, added alongside x/y (not a behavior change
        # for existing callers -- column_ground_truth_stats_md/
        # column_ground_truth_scatter_grid_mpl only ever read x/y/stats) so the
        # per-measurement validation page (measurement_validation_scatter_pair_mpl)
        # can color Panel 1 by the same category->color mapping as Panel 2.
        category=merged[truth_category_col].to_list(),
        n_pairs=merged.height,
        n_synth_only=synth.height - merged.height,
        n_truth_only=truth.height - merged.height,
    )


def family_type_ground_truth_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["family_type"]))
    synth = pl.read_parquet(resolve(cfg["assignment_parquets"]["family_type"]))
    return _paired_comparison(
        synth, ["household_conf"], "family_type",
        truth, ["household_conf"], "family_type", truth_count_col="count",
    )


def age_ground_truth_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["age"])).filter(pl.col("geo_level") == "deso")
    synth = pl.read_parquet(resolve(cfg["assignment_parquets"]["age"])).rename({"census_tract_ID": "geo_id"})
    return _paired_comparison(
        synth, ["geo_id", "sex"], "age",
        truth, ["geo_id", "sex"], "age", truth_count_col="count",
    )


def activity_ground_truth_comparison(cfg):
    """Excludes PMD-007's deterministic codebook rows (age 0 -> unemployed,
    age 1-18 -> student) -- those have no ground-truth PROBABILITY to
    compare against (the rule forces them with certainty), so including
    them would show a trivial degenerate point rather than a genuine fit
    check. Only the ladder-eligible population (age >= 19) is compared.

    Caveat carried into the caller's caption, not silently hidden: the
    ground-truth table's own `15-19` age_band mixes deterministic ages
    15-18 (excluded here) with ladder-eligible age 19 (included) -- the
    truth side aggregates all of 15-19, but the synthetic side only ever
    contributes age-19 rows to that same band. That one band's point is a
    known, structural asymmetry, not a defect in this comparison."""
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["activity"])).filter(pl.col("geo_level") == "deso")
    edges = _age_band_edges(truth["age_band"].unique().to_list())
    synth = (
        pl.read_parquet(resolve(cfg["assignment_parquets"]["activity"]))
        .filter(pl.col("age") >= 19)
        .rename({"census_tract_ID": "geo_id"})
        .with_columns(_age_band_expr(edges).alias("age_band"))
    )
    return _paired_comparison(
        synth, ["geo_id", "age_band", "sex"], "activity",
        truth, ["geo_id", "age_band", "sex"], "activity", truth_count_col="count",
    )


def sector_ground_truth_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["sector"])).filter(pl.col("geo_level") == "deso")
    edges = _age_band_edges(truth["age_band"].unique().to_list())
    synth = (
        pl.read_parquet(resolve(cfg["assignment_parquets"]["sector"]))
        .rename({"census_tract_ID": "geo_id"})
        .with_columns(_age_band_expr(edges).alias("age_band"))
    )
    return _paired_comparison(
        synth, ["geo_id", "age_band", "sex"], "sector",
        truth, ["geo_id", "age_band", "sex"], "sector", truth_count_col="count",
    )


# Order fixed here, reused by both the chart grid and the stats table so
# the two stay in the same column order.
COLUMN_GROUND_TRUTH_FUNCS = {
    "family_type": family_type_ground_truth_comparison,
    "age": age_ground_truth_comparison,
    "activity": activity_ground_truth_comparison,
    "sector": sector_ground_truth_comparison,
}


def all_column_ground_truth_comparisons(cfg):
    """{column: dict(x=.., y=.., n_pairs=.., n_synth_only=.., n_truth_only=..,
    stats=comparison_stats(...))} for the four assigned attributes with a
    real ground-truth distribution to compare against. See each wrapper
    function's own docstring for its ground-truth source and join key."""
    result = {}
    for col, func in COLUMN_GROUND_TRUTH_FUNCS.items():
        comparison = func(cfg)
        comparison["stats"] = comparison_stats(comparison["x"], comparison["y"])
        result[col] = comparison
    return result


# ── Part D2: per-(tract, category) expected vs. actual COUNT ───────────────
#
# Added on request, as Panel 2 of a redesigned per-measurement validation
# page (one page per column, replacing Part D's 2x2 grid -- see
# mpl_charts.measurement_validation_scatter_pair_mpl). Part D's scatter pairs
# a (group, category) combination's ground-truth PROPORTION against its
# synthetic PROPORTION -- a probability alone carries no information about
# how many people it applies to, so a tight-looking proportion mismatch could
# be a handful of people in one small tract or a systematic error spread
# across the whole country. This section pairs the same combinations'
# expected vs. actual COUNT instead, at (tract, category) granularity, to
# tell those two cases apart -- deliberately a different aggregation from
# Part D's per-(group, category) pairing, not a re-derivation of it.

def _round_expected_count(expr):
    """int(x + 0.5) (round-half-up; equivalent to Python's int() truncation
    for the non-negative x expected_count always is) applied to a polars
    expression -- expected_count is a continuous probability*population
    product with no reason to land on an integer on its own (e.g. a rare
    category's tiny probability times a small tract's total can be 1e-3),
    which reads as a bug on a "count" axis rather than the real fractional
    expectation it is -- confirmed directly, flagged from a rendered chart
    showing 1e-3 on an "expected count" axis. Rounding to the nearest whole
    person is what makes that axis label honest. NOT polars' own .round()
    (round-half-to-even/banker's rounding) -- int(x+0.5) was specifically
    requested over that."""
    return (expr + 0.5).floor()


def _tract_count_pairs(synth_df, synth_group_cols, synth_category_col, tract_col,
                        truth_df, truth_group_cols, truth_category_col, truth_count_col="count"):
    """Per-(tract, category) expected vs. actual COUNT -- companion to
    _paired_comparison's per-(group, category) PROPORTION pairing (same join
    shape, different final aggregation: this keeps counts and collapses only
    the non-tract group dimensions, e.g. sex/age_band, down to one point per
    tract instead of normalizing straight to a proportion). `tract_col` must
    already be one of `truth_group_cols` (post-rename) -- i.e. this is for
    ground truth that DOES vary by tract (age/activity/sector). family_type's
    ground truth doesn't (see family_type_tract_count_comparison's own
    docstring for that different case)."""
    synth_counts = synth_df.group_by(synth_group_cols + [synth_category_col]).agg(pl.len().alias("n"))
    synth_totals = synth_counts.group_by(synth_group_cols).agg(pl.col("n").sum().alias("total"))
    synth = synth_counts.join(synth_totals, on=synth_group_cols)
    synth = synth.rename(dict(zip(synth_group_cols + [synth_category_col],
                                   truth_group_cols + [truth_category_col])))

    truth_totals = truth_df.group_by(truth_group_cols).agg(pl.col(truth_count_col).sum().alias("truth_total"))
    truth = truth_df.join(truth_totals, on=truth_group_cols).with_columns(
        (pl.col(truth_count_col) / pl.col("truth_total")).alias("truth_p"))

    merged = synth.join(truth, on=truth_group_cols + [truth_category_col], how="inner").with_columns(
        (pl.col("truth_p") * pl.col("total")).alias("expected_count"))

    tract_level = merged.group_by([tract_col, truth_category_col]).agg(
        pl.col("expected_count").sum(), pl.col("n").sum().alias("actual_count")
    ).with_columns(_round_expected_count(pl.col("expected_count")))

    return dict(
        tract=tract_level[tract_col].to_list(),
        category=tract_level[truth_category_col].to_list(),
        x=tract_level["expected_count"].to_list(),
        y=tract_level["actual_count"].to_list(),
        n_pairs=tract_level.height,
    )


def family_type_tract_count_comparison(cfg):
    """Per-(tract, family_type) expected vs. actual COUNT. family_type's
    ground truth (household_type_given_conf.parquet) is national-pooled --
    no per-tract breakdown to join against directly (see
    family_type_ground_truth_comparison's own docstring) -- so this panel
    broadcasts family_type's MARGINAL national rate (P(family_type),
    collapsing across household_conf -- deliberately NOT the
    household_conf-conditioned rate Part D's Panel 1 already checks) against
    each tract's own total assigned-row count, via data.broadcast_expected_counts.
    A coarser check than Panel 1 by construction: it answers "do a tract's
    family_type VOLUMES track the national rate, or does error concentrate in
    small tracts", not "is the household_conf-conditioned probability right"
    -- Panel 1 already covers the latter, this pairing would be redundant
    with it if it used the same conditioning."""
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["family_type"]))
    marginal = (
        truth.group_by("family_type").agg(pl.col("count").sum().alias("count"))
        .with_columns((pl.col("count") / pl.col("count").sum()).alias("p"))
    )
    probabilities = dict(zip(marginal["family_type"].to_list(), marginal["p"].to_list()))

    synth = pl.read_parquet(resolve(cfg["assignment_parquets"]["family_type"]))
    actual = synth.group_by(["census_tract_ID", "family_type"]).agg(pl.len().alias("actual_count"))
    tract_totals = synth.group_by("census_tract_ID").agg(pl.len().alias("total"))

    expected = broadcast_expected_counts(
        probabilities, tract_totals["total"].to_list(), labels=tract_totals["census_tract_ID"].to_list())
    merged = expected.join(
        actual.rename({"census_tract_ID": "unit", "family_type": "category"}),
        on=["unit", "category"], how="left",
    ).with_columns(
        pl.col("actual_count").fill_null(0),
        _round_expected_count(pl.col("expected_count")),
    )

    return dict(
        tract=merged["unit"].to_list(),
        category=merged["category"].to_list(),
        x=merged["expected_count"].to_list(),
        y=merged["actual_count"].to_list(),
        n_pairs=merged.height,
    )


def age_tract_count_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["age"])).filter(pl.col("geo_level") == "deso")
    synth = pl.read_parquet(resolve(cfg["assignment_parquets"]["age"])).rename({"census_tract_ID": "geo_id"})
    return _tract_count_pairs(
        synth, ["geo_id", "sex"], "age", "geo_id",
        truth, ["geo_id", "sex"], "age", truth_count_col="count",
    )


def activity_tract_count_comparison(cfg):
    """Same age >=19 / age_band-parsing scope as activity_ground_truth_comparison
    -- see that function's own docstring for why (PMD-007's deterministic
    codebook ages have no probability to validate, and the 15-19 age_band
    asymmetry)."""
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["activity"])).filter(pl.col("geo_level") == "deso")
    edges = _age_band_edges(truth["age_band"].unique().to_list())
    synth = (
        pl.read_parquet(resolve(cfg["assignment_parquets"]["activity"]))
        .filter(pl.col("age") >= 19)
        .rename({"census_tract_ID": "geo_id"})
        .with_columns(_age_band_expr(edges).alias("age_band"))
    )
    return _tract_count_pairs(
        synth, ["geo_id", "age_band", "sex"], "activity", "geo_id",
        truth, ["geo_id", "age_band", "sex"], "activity", truth_count_col="count",
    )


def sector_tract_count_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["sector"])).filter(pl.col("geo_level") == "deso")
    edges = _age_band_edges(truth["age_band"].unique().to_list())
    synth = (
        pl.read_parquet(resolve(cfg["assignment_parquets"]["sector"]))
        .rename({"census_tract_ID": "geo_id"})
        .with_columns(_age_band_expr(edges).alias("age_band"))
    )
    return _tract_count_pairs(
        synth, ["geo_id", "age_band", "sex"], "sector", "geo_id",
        truth, ["geo_id", "age_band", "sex"], "sector", truth_count_col="count",
    )


# ── od_matrix: origin x activity_detail x destination flow validation ──────
#
# Structurally different from the other four fields, on purpose: the field
# being validated (dest_geo_id, the destination tract) has 6,426 distinct
# values -- too many to color/legend the way activity's 3 or even age's 111
# (uncolored/unlabeled) categories work. Both panels here carry a SEPARATE
# `color` field (activity_detail, 11 values -- the trip-purpose typology:
# ms_01-06 work sectors, compulsory/upper_secondary/higher/preschool school
# levels) alongside `category` (dest_geo_id, still returned for
# count_comparison_stats' national per-destination aggregation) --
# mpl_charts.measurement_validation_scatters_mpl colors by `color` when
# present, `category` otherwise. Ground truth: od_by_activity.parquet,
# (geo_level, origin_geo_id, dest_geo_id, activity, count) -- note the
# source's own `activity` column IS this activity_detail typology, not the
# 3-value employment status the `activity` field elsewhere in this module
# validates; unfortunate naming collision in the source data, not this
# module's choice.
#
# Synthetic side reads full_population_parquet directly (od_key/
# dest_geo_id/activity_detail live there, not in a separate per-column
# assignment parquet like the other four fields' assignment_parquets entry).
# Excludes activity_detail in {"none", "unknown_industry"}: "none" is the
# deterministic non-OD-eligible population (activity == "unemployed" forces
# it, no draw ever happens -- same shape as `activity`'s own codebook_rule
# exclusion, 2,504,561 rows); "unknown_industry" is a small (91,257-row) edge
# case where industry couldn't be resolved and no destination was assigned
# at all. Both have dest_geo_id == null by construction -- confirmed
# directly this session, not assumed.

def _od_matrix_joined(cfg):
    """Shared join for od_matrix_ground_truth_comparison (proportions) and
    od_matrix_tract_count_comparison (counts) -- both operate at the SAME
    (origin tract, activity_detail, dest tract) granularity, unlike
    _tract_count_pairs' sex/age_band collapse for the other three fields:
    activity_detail isn't a nuisance dimension to sum away here, it's the
    shared color field both panels use, so it stays resolved in both."""
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["od_matrix"])).filter(pl.col("geo_level") == "deso")
    synth = (
        pl.read_parquet(resolve(cfg["full_population_parquet"]))
        .filter(~pl.col("activity_detail").is_in(["none", "unknown_industry"]))
        .rename({"census_tract_ID": "origin_geo_id"})
    )
    synth_counts = synth.group_by(["origin_geo_id", "activity_detail", "dest_geo_id"]).agg(pl.len().alias("n"))
    synth_totals = synth_counts.group_by(["origin_geo_id", "activity_detail"]).agg(pl.col("n").sum().alias("total"))
    synth_p = synth_counts.join(synth_totals, on=["origin_geo_id", "activity_detail"]).with_columns(
        (pl.col("n") / pl.col("total")).alias("synth_p"))

    truth_totals = truth.group_by(["origin_geo_id", "activity"]).agg(pl.col("count").sum().alias("truth_total"))
    truth_p = truth.join(truth_totals, on=["origin_geo_id", "activity"]).with_columns(
        (pl.col("count") / pl.col("truth_total")).alias("truth_p"))

    merged = synth_p.join(
        truth_p, left_on=["origin_geo_id", "activity_detail", "dest_geo_id"],
        right_on=["origin_geo_id", "activity", "dest_geo_id"], how="inner",
    ).with_columns((pl.col("truth_p") * pl.col("total")).alias("expected_count"))
    merged = merged.with_columns(_round_expected_count(pl.col("expected_count")))
    return merged, synth_p, truth_p


def od_matrix_ground_truth_comparison(cfg):
    """x = ground-truth destination-choice probability, y = synthetic
    destination-choice probability, per (origin tract, activity_detail, dest
    tract) triple -- Panel 1 of the od_matrix validation page. See this
    section's own module comment above for the color-field reasoning and
    exclusion scope."""
    merged, synth_p, truth_p = _od_matrix_joined(cfg)
    return dict(
        x=merged["truth_p"].to_list(), y=merged["synth_p"].to_list(),
        category=merged["dest_geo_id"].to_list(), color=merged["activity_detail"].to_list(),
        n_pairs=merged.height,
        n_synth_only=synth_p.height - merged.height,
        n_truth_only=truth_p.height - merged.height,
    )


def od_matrix_tract_count_comparison(cfg):
    """Expected vs. actual COUNT, same (origin tract, activity_detail, dest
    tract) granularity as od_matrix_ground_truth_comparison -- Panel 2, i.e.
    the OD flow matrix itself (expected vs. actual trips per origin/purpose/
    destination triple)."""
    merged, _, _ = _od_matrix_joined(cfg)
    return dict(
        tract=merged["origin_geo_id"].to_list(), category=merged["dest_geo_id"].to_list(),
        color=merged["activity_detail"].to_list(),
        x=merged["expected_count"].to_list(), y=merged["n"].to_list(),
        n_pairs=merged.height,
    )


# ── schedules: P(schedule_type | od_key) validation ─────────────────────────
#
# The simplest of the six fields, per PMD-013 &sect;0: schedule_assignment.parquet
# is a flat P(schedule_type | activity) table with NO geography at all (prob
# sums to exactly 1.0 per activity, 11 values, 0 exceptions) -- "a single
# unconditional weighted multinomial draw keyed on od_key alone", not a
# per-tract ladder like every other assignment stage. Note the join key is
# `od_key`, NOT `activity_detail`: PMD-012 already folds "unknown_industry"
# into "none" when deriving od_key, activity_detail does not -- confirmed
# directly this session (91,257 rows differ between the two columns, all of
# them exactly the unknown_industry/none split).
#
# Panel 1 (probability) is therefore computed at NATIONAL granularity (group
# = od_key only, no tract) -- matching the ground truth's own unconditional
# structure; grouping by (tract, od_key) instead would just measure small-
# sample noise within each tract's own od_key stratum, not a real per-tract
# effect the model even claims to have. Panel 2 (count) still needs the
# tract dimension (that's the whole point of pairing it with Panel 1), so it
# broadcasts od_key's national rate against each tract's own (tract, od_key)
# synthetic total -- same "broadcast a non-tract-varying rate, conditioned,
# not marginalized" shape as od_matrix's panels, not family_type's fully
# marginalized broadcast (schedule distributions differ far too much between
# od_key groups -- e.g. compulsory students never draw a work schedule -- to
# collapse away like family_type's household_conf conditioning was).
#
# Colored by od_key (`color`, 11 values, legend-friendly) rather than
# schedule_type (`category`, 53 values -- past the legend threshold, and a
# less meaningful grouping than the activity/school-level split od_key
# already carries) -- same reasoning as od_matrix's color/category split.

def schedule_ground_truth_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["schedules"]))
    synth = pl.read_parquet(resolve(cfg["full_population_parquet"]))
    synth_counts = synth.group_by(["od_key", "schedule_type"]).agg(pl.len().alias("n"))
    synth_totals = synth_counts.group_by("od_key").agg(pl.col("n").sum().alias("total"))
    synth_p = synth_counts.join(synth_totals, on="od_key").with_columns(
        (pl.col("n") / pl.col("total")).alias("synth_p"))
    merged = synth_p.join(truth, left_on=["od_key", "schedule_type"], right_on=["activity", "schedule_type"],
                           how="inner")
    return dict(
        x=merged["prob"].to_list(), y=merged["synth_p"].to_list(),
        category=merged["schedule_type"].to_list(), color=merged["od_key"].to_list(),
        n_pairs=merged.height,
        n_synth_only=synth_p.height - merged.height,
        n_truth_only=truth.height - merged.height,
    )


def schedule_tract_count_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["schedules"]))
    synth = pl.read_parquet(resolve(cfg["full_population_parquet"]))
    synth_counts = synth.group_by(["census_tract_ID", "od_key", "schedule_type"]).agg(pl.len().alias("n"))
    synth_totals = synth_counts.group_by(["census_tract_ID", "od_key"]).agg(pl.col("n").sum().alias("total"))
    synth_p = synth_counts.join(synth_totals, on=["census_tract_ID", "od_key"])
    merged = synth_p.join(
        truth, left_on=["od_key", "schedule_type"], right_on=["activity", "schedule_type"], how="inner",
    ).with_columns((pl.col("prob") * pl.col("total")).alias("expected_count"))
    merged = merged.with_columns(_round_expected_count(pl.col("expected_count")))
    return dict(
        tract=merged["census_tract_ID"].to_list(), category=merged["schedule_type"].to_list(),
        color=merged["od_key"].to_list(),
        x=merged["expected_count"].to_list(), y=merged["n"].to_list(),
        n_pairs=merged.height,
    )


# ── income_band / employment_status / education_level / occupation_code /
#    industry_code: PMD-016/017/018 columns, validated for the first time ──
#
# All five read the synthetic side directly from full_population_parquet
# (no separate assignment_parquets entry exists for any of them, unlike
# family_type/age/activity/sector -- these five were added straight into the
# reconciled population table by PMD-016/017/018, never their own per-column
# parquet). Ground truth: config's ground_truth_tables, all in the same
# (geo_level, geo_id, ..., count) long-form shape as age/activity/sector's
# tables, filtered to geo_level == "deso" the same way.
#
#   income_band / employment_status -> zone-marginal, geography-only (no
#     age/sex/activity conditioning in the source at all, per CODEBOOK.md) --
#     group_cols = ["geo_id"] alone, the simplest ladder shape in this file.
#     Both columns are 100% filled on EVERY row including the file's own
#     imputed under-15 population, which the adults-only-register ground
#     truth has no rows for -- the synthetic side is deliberately NOT
#     filtered to any age here, since the assignment itself applied the same
#     adults-only distribution uniformly across the whole population
#     (CODEBOOK.md's "population-scope caveat"); filtering would just measure
#     a subset the model was never asked to differ on.
#   education_level -> real age x sex-conditioned three-rung ladder, same
#     shape as activity/sector but against age_sex_education.parquet's own
#     age_band edges, adults-only (age >= 15, CODEBOOK.md) rather than
#     activity's age >= 19 -- education_level is genuinely null below that,
#     not a deterministic codebook rule to exclude, so the filter is a plain
#     age cut, no _age_band_expr asymmetry caveat needed the way activity's
#     15-19 band has.
#   occupation_code / industry_code -> employed-only, geography-only (no
#     age/sex/sector breakdown in the source), group_cols = ["geo_id"], same
#     shape as income_band/employment_status but employed-scoped. '0' is
#     EXCLUDED from both sides on purpose, not just the synthetic draw: PMD-
#     018's ladder already never places a '0' (the pool is built '0'-free),
#     so leaving '0' IN the ground-truth pool would manufacture a guaranteed
#     100%-miss category that isn't a model error, just restates the already-
#     documented accepted gap (CODEBOOK.md's "occupation_code/industry_code's
#     accepted gap" note) as a fake validation failure. Excluding it here
#     means this page asks "given the design decision to exclude '0',
#     does the model reproduce the remaining conditional distribution
#     correctly" -- the question that's actually still open, not the one
#     PMD-018 already settled.

def _income_band_truth(cfg, key="income_band"):
    """DeSO-level income_band ground truth as [geo_id, income_band, count].

    Default (every config up to v0.2.1): ground_truth_tables[key] is income_band.parquet, read as-is.
    PMD-027 (v0.2.2): with cfg["income_band_ground_truth"] == "j2_emp_income_band", the "income_band"
    entry points at age_sex_edu_occ_income.parquet (J2) instead and is collapsed to its DeSO marginal
    of emp_income_band -- the same EMPLOYMENT-income definition (d01-d10 + 'none', whole population)
    the v0.2.2 draw uses. income_band.parquet (TOTAL income, 15+ only) then only appears as the
    separately-labelled "income_band_total_reference" measurement."""
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"][key])).filter(pl.col("geo_level") == "deso")
    if key == "income_band" and cfg.get("income_band_ground_truth") == "j2_emp_income_band":
        truth = (truth.group_by("geo_id", "emp_income_band").agg(pl.col("count").sum())
                 .rename({"emp_income_band": "income_band"}).sort("geo_id", "income_band"))
    return truth


def _income_band_synth(cfg, key="income_band"):
    """Synthetic [geo_id, income_band, ...] for the income_band pages. PMD-028 (v0.2.3): with
    cfg["income_band_ground_truth"] == "income_band_parquet_15plus" the synthetic side is restricted to
    income_band != 'none' (= ages 15+, asserted by assign_demographics.py in that mode), matching
    income_band.parquet's 15+ total-income scope. Every earlier config: whole population, as before."""
    synth = pl.read_parquet(resolve(cfg["full_population_parquet"])).rename({"census_tract_ID": "geo_id"})
    if key == "income_band" and cfg.get("income_band_ground_truth") == "income_band_parquet_15plus":
        synth = synth.filter(pl.col("income_band") != "none")
    return synth


def income_band_ground_truth_comparison(cfg, key="income_band"):
    truth = _income_band_truth(cfg, key)
    synth = _income_band_synth(cfg, key)
    return _paired_comparison(
        synth, ["geo_id"], "income_band",
        truth, ["geo_id"], "income_band", truth_count_col="count",
    )


def income_band_tract_count_comparison(cfg, key="income_band"):
    truth = _income_band_truth(cfg, key)
    synth = _income_band_synth(cfg, key)
    return _tract_count_pairs(
        synth, ["geo_id"], "income_band", "geo_id",
        truth, ["geo_id"], "income_band", truth_count_col="count",
    )


def employment_status_ground_truth_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["employment_status"])).filter(pl.col("geo_level") == "deso")
    synth = pl.read_parquet(resolve(cfg["full_population_parquet"])).rename({"census_tract_ID": "geo_id"})
    return _paired_comparison(
        synth, ["geo_id"], "employment_status",
        truth, ["geo_id"], "employment_status", truth_count_col="count",
    )


def employment_status_tract_count_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["employment_status"])).filter(pl.col("geo_level") == "deso")
    synth = pl.read_parquet(resolve(cfg["full_population_parquet"])).rename({"census_tract_ID": "geo_id"})
    return _tract_count_pairs(
        synth, ["geo_id"], "employment_status", "geo_id",
        truth, ["geo_id"], "employment_status", truth_count_col="count",
    )


def education_level_ground_truth_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["education_level"])).filter(pl.col("geo_level") == "deso")
    edges = _age_band_edges(truth["age_band"].unique().to_list())
    synth = (
        pl.read_parquet(resolve(cfg["full_population_parquet"]))
        .filter(pl.col("age") >= 15)
        .rename({"census_tract_ID": "geo_id"})
        .with_columns(_age_band_expr(edges).alias("age_band"))
    )
    return _paired_comparison(
        synth, ["geo_id", "age_band", "sex"], "education_level",
        truth, ["geo_id", "age_band", "sex"], "edu_level", truth_count_col="count",
    )


def education_level_tract_count_comparison(cfg):
    truth = pl.read_parquet(resolve(cfg["ground_truth_tables"]["education_level"])).filter(pl.col("geo_level") == "deso")
    edges = _age_band_edges(truth["age_band"].unique().to_list())
    synth = (
        pl.read_parquet(resolve(cfg["full_population_parquet"]))
        .filter(pl.col("age") >= 15)
        .rename({"census_tract_ID": "geo_id"})
        .with_columns(_age_band_expr(edges).alias("age_band"))
    )
    return _tract_count_pairs(
        synth, ["geo_id", "age_band", "sex"], "education_level", "geo_id",
        truth, ["geo_id", "age_band", "sex"], "edu_level", truth_count_col="count",
    )


# '0' = v0.1.1-v0.2.1 placeholder; 'none' = v0.2.2's not-employed code (PMD-027). Both are excluded
# on the truth side (the synthetic side never carries either: occupation_code is null when not
# employed). v0.2.2's 'unknown' (employed, occupation missing) is kept on both sides as a category.
OCCUPATION_EXCLUDED_CODES = ["0", "none"]


def occupation_code_ground_truth_comparison(cfg):
    truth = (
        pl.read_parquet(resolve(cfg["ground_truth_tables"]["occupation_code"]))
        .filter((pl.col("geo_level") == "deso") & ~pl.col("occupation_code").is_in(OCCUPATION_EXCLUDED_CODES))
    )
    synth = (
        pl.read_parquet(resolve(cfg["full_population_parquet"]))
        .filter(pl.col("occupation_code").is_not_null())
        .rename({"census_tract_ID": "geo_id"})
    )
    return _paired_comparison(
        synth, ["geo_id"], "occupation_code",
        truth, ["geo_id"], "occupation_code", truth_count_col="count",
    )


def occupation_code_tract_count_comparison(cfg):
    truth = (
        pl.read_parquet(resolve(cfg["ground_truth_tables"]["occupation_code"]))
        .filter((pl.col("geo_level") == "deso") & ~pl.col("occupation_code").is_in(OCCUPATION_EXCLUDED_CODES))
    )
    synth = (
        pl.read_parquet(resolve(cfg["full_population_parquet"]))
        .filter(pl.col("occupation_code").is_not_null())
        .rename({"census_tract_ID": "geo_id"})
    )
    return _tract_count_pairs(
        synth, ["geo_id"], "occupation_code", "geo_id",
        truth, ["geo_id"], "occupation_code", truth_count_col="count",
    )


def industry_code_ground_truth_comparison(cfg):
    truth = (
        pl.read_parquet(resolve(cfg["ground_truth_tables"]["industry_code"]))
        .filter((pl.col("geo_level") == "deso") & (pl.col("industry_code") != "0"))
    )
    synth = (
        pl.read_parquet(resolve(cfg["full_population_parquet"]))
        .filter(pl.col("industry_code").is_not_null())
        .rename({"census_tract_ID": "geo_id"})
    )
    return _paired_comparison(
        synth, ["geo_id"], "industry_code",
        truth, ["geo_id"], "industry_code", truth_count_col="count",
    )


def industry_code_tract_count_comparison(cfg):
    truth = (
        pl.read_parquet(resolve(cfg["ground_truth_tables"]["industry_code"]))
        .filter((pl.col("geo_level") == "deso") & (pl.col("industry_code") != "0"))
    )
    synth = (
        pl.read_parquet(resolve(cfg["full_population_parquet"]))
        .filter(pl.col("industry_code").is_not_null())
        .rename({"census_tract_ID": "geo_id"})
    )
    return _tract_count_pairs(
        synth, ["geo_id"], "industry_code", "geo_id",
        truth, ["geo_id"], "industry_code", truth_count_col="count",
    )


COLUMN_GROUND_TRUTH_FUNCS["income_band"] = income_band_ground_truth_comparison
COLUMN_GROUND_TRUTH_FUNCS["employment_status"] = employment_status_ground_truth_comparison
COLUMN_GROUND_TRUTH_FUNCS["education_level"] = education_level_ground_truth_comparison
COLUMN_GROUND_TRUTH_FUNCS["occupation_code"] = occupation_code_ground_truth_comparison
COLUMN_GROUND_TRUTH_FUNCS["industry_code"] = industry_code_ground_truth_comparison


# ── PMD-027: config-gated extra measurements (v0.2.2) ──────────────────────────
#
# Not added to COLUMN_GROUND_TRUTH_FUNCS (whose fixed order every existing config's PDF/interactive
# report relies on). measurement_columns(cfg) inserts each one after its anchor only when the config's
# ground_truth_tables carries its key, so configs without these keys see exactly the old list.

def income_band_total_reference_comparison(cfg):
    """Reference only: synthetic income_band (EMPLOYMENT income, whole population) against
    income_band.parquet (TOTAL income, 15+ only) -- a different definition, kept to show that the
    v0.2.1-era 48.67% figure is a definitional mismatch (~= the synthetic 'none' share)."""
    return income_band_ground_truth_comparison(cfg, key="income_band_total_reference")


def income_band_total_reference_tract_count_comparison(cfg):
    return income_band_tract_count_comparison(cfg, key="income_band_total_reference")


def _ssyk1_truth(cfg):
    return (pl.read_parquet(resolve(cfg["ground_truth_tables"]["ssyk1"])).filter(pl.col("geo_level") == "deso")
            .group_by("geo_id", "ssyk1").agg(pl.col("count").sum()).sort("geo_id", "ssyk1"))


def ssyk1_ground_truth_comparison(cfg):
    """Synthetic ssyk1 (all rows, 'none' included) vs J2's DeSO ssyk1 marginal."""
    synth = pl.read_parquet(resolve(cfg["full_population_parquet"]), columns=["census_tract_ID", "ssyk1"]) \
        .rename({"census_tract_ID": "geo_id"})
    return _paired_comparison(synth, ["geo_id"], "ssyk1", _ssyk1_truth(cfg), ["geo_id"], "ssyk1",
                              truth_count_col="count")


def ssyk1_tract_count_comparison(cfg):
    synth = pl.read_parquet(resolve(cfg["full_population_parquet"]), columns=["census_tract_ID", "ssyk1"]) \
        .rename({"census_tract_ID": "geo_id"})
    return _tract_count_pairs(synth, ["geo_id"], "ssyk1", "geo_id", _ssyk1_truth(cfg), ["geo_id"], "ssyk1",
                              truth_count_col="count")


# ── PMD-028: config-gated extra measurements (v0.2.3) ──────────────────────────

def _income_band_j2_frames(cfg):
    """J2's DeSO total-income marginal (v0.2.3 `income_band` column) and the synthetic income_band,
    both restricted to income_band != 'none' (= ages 15+ on both sides in v0.2.3)."""
    truth = (pl.read_parquet(resolve(cfg["ground_truth_tables"]["income_band_j2"]))
             .filter((pl.col("geo_level") == "deso") & (pl.col("income_band") != "none"))
             .group_by("geo_id", "income_band").agg(pl.col("count").sum()).sort("geo_id", "income_band"))
    synth = (pl.read_parquet(resolve(cfg["full_population_parquet"]), columns=["census_tract_ID", "income_band"])
             .rename({"census_tract_ID": "geo_id"}).filter(pl.col("income_band") != "none"))
    return synth, truth


def income_band_j2_comparison(cfg):
    synth, truth = _income_band_j2_frames(cfg)
    return _paired_comparison(synth, ["geo_id"], "income_band", truth, ["geo_id"], "income_band",
                              truth_count_col="count")


def income_band_j2_tract_count_comparison(cfg):
    synth, truth = _income_band_j2_frames(cfg)
    return _tract_count_pairs(synth, ["geo_id"], "income_band", "geo_id", truth, ["geo_id"], "income_band",
                              truth_count_col="count")


def _activity_full_frames(cfg):
    """Final population's activity, ALL ages (no codebook-row exclusion), keyed (DeSO, age_band, sex)
    against professional_condition.parquet's DeSO rows. Unlike the `activity` page (stage-1
    assignment parquet, ages >= 19), this shows the activity the demographics draw conditions on."""
    truth = (pl.read_parquet(resolve(cfg["ground_truth_tables"]["activity_full_population"]))
             .filter(pl.col("geo_level") == "deso"))
    edges = _age_band_edges(truth["age_band"].unique().to_list())
    synth = (pl.read_parquet(resolve(cfg["full_population_parquet"]),
                             columns=["census_tract_ID", "age", "sex", "activity"])
             .rename({"census_tract_ID": "geo_id"})
             .with_columns(_age_band_expr(edges).alias("age_band")))
    return synth, truth


def activity_full_population_comparison(cfg):
    synth, truth = _activity_full_frames(cfg)
    return _paired_comparison(synth, ["geo_id", "age_band", "sex"], "activity",
                              truth, ["geo_id", "age_band", "sex"], "activity", truth_count_col="count")


def activity_full_population_tract_count_comparison(cfg):
    synth, truth = _activity_full_frames(cfg)
    return _tract_count_pairs(synth, ["geo_id", "age_band", "sex"], "activity", "geo_id",
                              truth, ["geo_id", "age_band", "sex"], "activity", truth_count_col="count")


# ── PMD-029: config-gated destination placement page (v0.2.4) ─────────────────

def _destination_placement_frames(cfg):
    """Destination building `placement` (v0.2.4 buildings column: footprint / inside / snapped /
    cell_split / cell_split_any / point / cell_point) within each (destination DeSO, od_key) pool.
    Truth = the capacity share of each placement among that pool's buildings (local_unit rows of the
    sector, school rows of the level), i.e. what the capacity-weighted draw should reproduce. Synthetic
    side = agents whose building was drawn inside their drawn DeSO (activity_detail_tier == deso_od
    and building_tier == exact_geo), so both sides describe the same pool."""
    b = (pl.read_parquet(resolve(cfg["ground_truth_tables"]["destination_placement"]),
                         columns=["building_id", "category", "subtype", "sector", "capacity", "deso", "placement"])
         .filter(pl.col("category").is_in(["local_unit", "school"]))
         .with_columns(pl.when(pl.col("category") == "local_unit").then(pl.col("sector"))
                       .otherwise(pl.col("subtype")).alias("od_key")))
    truth = (b.group_by(pl.col("deso").alias("geo_id"), "od_key", "placement")
             .agg(pl.col("capacity").sum().alias("count")))
    synth = (pl.read_parquet(resolve(cfg["full_population_parquet"]),
                             columns=["od_key", "dest_geo_id", "activity_detail_tier", "building_id", "building_tier"])
             .filter((pl.col("activity_detail_tier") == "deso_od") & (pl.col("building_tier") == "exact_geo"))
             .join(b.select("building_id", "placement"), on="building_id", how="left")
             .select(pl.col("dest_geo_id").alias("geo_id"), "od_key", "placement"))
    return synth, truth


def destination_placement_comparison(cfg):
    synth, truth = _destination_placement_frames(cfg)
    return _paired_comparison(synth, ["geo_id", "od_key"], "placement",
                              truth, ["geo_id", "od_key"], "placement", truth_count_col="count")


def destination_placement_tract_count_comparison(cfg):
    synth, truth = _destination_placement_frames(cfg)
    return _tract_count_pairs(synth, ["geo_id", "od_key"], "placement", "geo_id",
                              truth, ["geo_id", "od_key"], "placement", truth_count_col="count")


EXTRA_MEASUREMENTS = [  # (column, anchor it follows)
    ("destination_placement", "od_matrix"),
    ("activity_full_population", "activity"),
    ("income_band_total_reference", "income_band"),
    ("income_band_j2", "income_band"),
    ("ssyk1", "occupation_code"),
]
EXTRA_GROUND_TRUTH_FUNCS = {
    "destination_placement": destination_placement_comparison,
    "activity_full_population": activity_full_population_comparison,
    "income_band_total_reference": income_band_total_reference_comparison,
    "income_band_j2": income_band_j2_comparison,
    "ssyk1": ssyk1_ground_truth_comparison,
}
EXTRA_TRACT_COUNT_FUNCS = {
    "destination_placement": destination_placement_tract_count_comparison,
    "activity_full_population": activity_full_population_tract_count_comparison,
    "income_band_total_reference": income_band_total_reference_tract_count_comparison,
    "income_band_j2": income_band_j2_tract_count_comparison,
    "ssyk1": ssyk1_tract_count_comparison,
}
EXTRA_MEASUREMENT_TITLES = {
    "destination_placement": "destination building placement vs. buildings.parquet capacity share "
                             "per (destination DeSO, sector/level)",
    "activity_full_population": "activity (final population, all ages) vs. professional_condition",
    "income_band_total_reference": "income_band vs. income_band.parquet (reference only: total income, "
                                   "different definition, 15+ only)",
    "income_band_j2": "income_band vs. J2 (age_sex_edu_occ_income) DeSO total-income marginal, 15+",
    "ssyk1": "ssyk1 assignment vs. J2 (age_sex_edu_occ_income) DeSO marginal",
}


def measurement_columns(cfg):
    """Measurement pages in display order: COLUMN_GROUND_TRUTH_FUNCS' fixed order, plus each
    EXTRA_MEASUREMENTS column right after its anchor when cfg's ground_truth_tables has its key."""
    cols = list(COLUMN_GROUND_TRUTH_FUNCS)
    gt = cfg.get("ground_truth_tables", {})
    for col, anchor in EXTRA_MEASUREMENTS:
        if col in gt and anchor in cols:
            cols.insert(cols.index(anchor) + 1, col)
    return cols


def ground_truth_func(column):
    return COLUMN_GROUND_TRUTH_FUNCS.get(column) or EXTRA_GROUND_TRUTH_FUNCS[column]


def tract_count_func(column):
    return COLUMN_TRACT_COUNT_FUNCS.get(column) or EXTRA_TRACT_COUNT_FUNCS[column]


COLUMN_TRACT_COUNT_FUNCS = {
    "family_type": family_type_tract_count_comparison,
    "age": age_tract_count_comparison,
    "activity": activity_tract_count_comparison,
    "sector": sector_tract_count_comparison,
    "od_matrix": od_matrix_tract_count_comparison,
    "schedules": schedule_tract_count_comparison,
    "income_band": income_band_tract_count_comparison,
    "employment_status": employment_status_tract_count_comparison,
    "education_level": education_level_tract_count_comparison,
    "occupation_code": occupation_code_tract_count_comparison,
    "industry_code": industry_code_tract_count_comparison,
}

# Appended here (not written into the dict literal above COLUMN_GROUND_TRUTH_FUNCS
# was defined at) since od_matrix_ground_truth_comparison/schedule_ground_truth_comparison
# are defined further down in the file than that dict -- same fixed-order-dict
# contract every other consumer (all_column_ground_truth_comparisons,
# build_full_report_pdf.py's Part D loop) already relies on, just assembled
# in more than one step.
COLUMN_GROUND_TRUTH_FUNCS["od_matrix"] = od_matrix_ground_truth_comparison
COLUMN_GROUND_TRUTH_FUNCS["schedules"] = schedule_ground_truth_comparison


def distribution_divergences(expected, actual):
    """KL divergence D_KL(P || Q) and Jensen-Shannon distance between two
    count vectors over the same categories (PMD-024 S3), both in bits (log2).

    P = expected / sum(expected) (ground truth, the reference), Q = actual /
    sum(actual) (synthetic). KL is "information lost by using the synthetic
    distribution in place of the true one", summed over categories with P > 0
    (0 log 0 = 0). If some category has P > 0 and Q = 0, KL is +inf -- NOT
    smoothed away; `kl_absent_categories` counts those categories.

    JS distance = sqrt(JSD), JSD = 1/2 D_KL(P||M) + 1/2 D_KL(Q||M), M = (P+Q)/2,
    base 2: symmetric, always finite, bounded in [0, 1]. This is the distance
    (square root), not the divergence.

    numpy only (no scipy anywhere in this codebase, same reasoning as
    _rankdata/_earth_movers_distance). The 0 log 0 convention is applied by
    boolean masking -- only the masked entries are ever divided/logged -- not
    by np.where, which evaluates both branches eagerly (see the errstate note
    in count_comparison_stats). Returns dict(kl_bits, kl_absent_categories,
    js_distance); all None if either total is 0 (no distribution to compare)."""
    p = np.asarray(expected, dtype=float)
    q = np.asarray(actual, dtype=float)
    sp, sq = p.sum(), q.sum()
    if sp <= 0 or sq <= 0:
        return dict(kl_bits=None, kl_absent_categories=None, js_distance=None)
    p = p / sp
    q = q / sq

    support = p > 0
    absent = support & (q <= 0)
    n_absent = int(absent.sum())
    if n_absent:
        kl = math.inf
    else:
        kl = float(np.sum(p[support] * np.log2(p[support] / q[support])))
        kl = max(kl, 0.0)  # clamp float round-off (KL >= 0 analytically)

    m = 0.5 * (p + q)
    mp, mq = p > 0, q > 0  # m > 0 wherever p > 0 or q > 0
    jsd = 0.5 * float(np.sum(p[mp] * np.log2(p[mp] / m[mp]))) \
        + 0.5 * float(np.sum(q[mq] * np.log2(q[mq] / m[mq])))
    jsd = min(max(jsd, 0.0), 1.0)  # clamp float round-off into [0, 1]
    return dict(kl_bits=kl, kl_absent_categories=n_absent, js_distance=math.sqrt(jsd))


def count_comparison_stats(category, x, y):
    """Aggregate (KL divergence + Jensen-Shannon distance, total normalized error,
    worst-category relative error) stats for a per-(tract, category) count
    comparison (_tract_count_pairs' / family_type_tract_count_comparison's
    output) -- computed on NATIONAL per-category totals (summed across every
    tract), a coarser aggregation than the per-pair scatter itself, which is
    why this takes the raw category/x/y arrays rather than re-deriving from a
    pre-aggregated table."""
    df = pl.DataFrame({"category": category, "expected": x, "actual": y})
    agg = df.group_by("category").agg(pl.col("expected").sum(), pl.col("actual").sum())
    expected = agg["expected"].to_numpy()
    actual = agg["actual"].to_numpy()
    categories = agg["category"].to_list()

    # PMD-024: effect-size divergences on the normalised national totals
    # replace the chi-square statistic + Wilson-Hilferty p-value (with N ~ 1e7
    # any non-zero discrepancy was "significant", so the p-value said nothing
    # about how close the distributions are; the bare chi2 grows with N and
    # isn't comparable across measurements).
    div = distribution_divergences(expected, actual)

    total_expected = float(expected.sum())
    total_abs_error = float(np.sum(np.abs(actual - expected)))
    total_error_pct = 100.0 * total_abs_error / total_expected if total_expected else None

    # np.where evaluates BOTH branches eagerly, so the division below runs
    # (and warns) even on the expected==0 cells it then discards via the
    # np.nan branch -- errstate silences that expected, already-guarded
    # warning rather than letting it fire on every build (surfaced once
    # rounding via _round_expected_count started producing genuine exact
    # zeros at the per-category national total, not just per-cell).
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_errors = np.where(expected > 0, np.abs(actual - expected) / expected, np.nan)
    if np.all(np.isnan(rel_errors)):
        worst_category, worst_rel_error_pct = None, None
    else:
        worst_idx = int(np.nanargmax(rel_errors))
        worst_category = categories[worst_idx]
        worst_rel_error_pct = float(rel_errors[worst_idx]) * 100.0

    # Pearson r / Spearman rho on the raw per-(tract, category) PAIRS (x, y
    # as passed in -- not the national per-category totals KL/JS/total_error_pct
    # above use) -- same point-level granularity as comparison_stats' own
    # probability-panel numbers, just on counts instead. EMD deliberately
    # not carried over here: it's a probability-space metric (mean gap
    # between two SORTED distributions), and "mean gap in raw count units"
    # doesn't mean the same thing across categories of wildly different
    # scale the way it does for two probability distributions on [0, 1].
    point_stats = comparison_stats(x, y)

    return dict(
        n_categories=len(categories),
        kl_bits=div["kl_bits"], kl_absent_categories=div["kl_absent_categories"],
        js_distance=div["js_distance"],
        total_expected=total_expected, total_error_pct=total_error_pct,
        worst_category=worst_category, worst_rel_error_pct=worst_rel_error_pct,
        pearson_r=point_stats["pearson_r"], spearman_rho=point_stats["spearman_rho"],
    )


def all_column_tract_count_comparisons(cfg):
    """{column: dict(tract=.., category=.., x=.., y=.., n_pairs=..,
    stats=count_comparison_stats(...))} -- Part D2's counterpart to
    all_column_ground_truth_comparisons(). Same fixed column order
    (COLUMN_TRACT_COUNT_FUNCS mirrors COLUMN_GROUND_TRUTH_FUNCS)."""
    result = {}
    for col, func in COLUMN_TRACT_COUNT_FUNCS.items():
        comparison = func(cfg)
        comparison["stats"] = count_comparison_stats(comparison["category"], comparison["x"], comparison["y"])
        result[col] = comparison
    return result


# Short prose definition of each measurement, for the caption at the bottom
# of its validation page (measurement_validation_scatter_pair_mpl's slide) --
# sourced from each PMD-0xx brief's own construction rules, not re-derived or
# guessed. Filled in as each measurement's page gets built; see briefs/
# PMD-005 (family_type) / PMD-006 (age) / PMD-007 (activity) / PMD-008
# (sector) for the other three when their pages are built.
MEASUREMENT_DESCRIPTIONS = {
    "family_type": (
        "SCB household-type code (e.g. `11` married couple no children, `50` single person -- "
        "CODEBOOK.md's `family_type` entry). Drawn per `household_conf` (the |-joined "
        "`agegroup_sex` household-composition token) from `household_type_given_conf.parquet` "
        "(PMD-005) -- national-pooled only (no per-tract/deso breakdown in the source) and "
        "disclosure-suppressed (cells with count &lt;5 dropped), so a household_conf's surviving "
        "family_type distribution can slightly undercount its solve-output households."
    ),
    "age": (
        "Single-year age (0&ndash;105) for every agent, consistent with its `agegroup` (child "
        "&lt;15, youth 15&ndash;24, adult 25&ndash;64, senior &ge;65) and `sex`. Drawn per (DeSO, "
        "agegroup, sex) from `age_pyramid.parquet` (PMD-006), falling back to kommun where DeSO "
        "supply runs short -- no national level exists in this source table at all."
    ),
    "activity": (
        "SCB `professional_condition`: `employed` / `unemployed` / `student`. Ages 0 and 1&ndash;18 "
        "are assigned deterministically by the CODEBOOK's own construction rule (age 0 &rarr; "
        "`unemployed`, ages 1&ndash;18 &rarr; `student` -- no resampling, no probability to validate "
        "against, PMD-007 &sect;2). Ages &ge;19 are drawn from a hierarchical fallback ladder against "
        "`professional_condition.parquet` (DeSO-exact, falling back through DeSO-bootstrap / "
        "kommun-exact / kommun-bootstrap / national-bootstrap / uniform, PMD-007 &sect;3) -- this page "
        "validates only that ladder-eligible population."
    ),
    "sector": (
        "SCB macro-sector (`ms_01`&ndash;`ms_06`, or `NA`) -- employed population only "
        "(5,335,456 of 10,359,388 agents; everyone else is out of scope for this field entirely, "
        "not given a placeholder, PMD-008 &sect;1). Drawn from `working_status.parquet`, same "
        "hierarchical fallback ladder as `activity` (DeSO-exact &rarr; DeSO-bootstrap &rarr; "
        "kommun-exact &rarr; kommun-bootstrap &rarr; national-bootstrap &rarr; uniform, PMD-008)."
    ),
    "od_matrix": (
        "Destination tract (`dest_geo_id`) for each agent's `activity_detail` (work sector "
        "`ms_01`&ndash;`ms_06` or school level `preschool`/`compulsory`/`upper_secondary`/`higher`) "
        "-- colored above by `activity_detail`, not destination (6,426 distinct tracts is too many "
        "to usefully color or legend). Excludes the `unemployed`/`none` population (no destination "
        "is ever drawn for them) and a small `unknown_industry` edge case (industry unresolved, no "
        "destination assigned, 91,257 agents). Drawn from `od_by_activity.parquet`."
    ),
    "schedules": (
        "Named daily time-pattern (`schedule_type`, e.g. `work_ms_01_day` = 08:00&ndash;16:45, "
        "defined in `schedules.parquet`) for each agent's `od_key` (work sector or school level; "
        "`unemployed`/unresolved-industry agents deterministically get `home`, no draw, PMD-013). "
        "Unlike every other field here, this draw has NO geography at all -- one national "
        "P(schedule_type | od_key) table, colored above by `od_key` (11 values) rather than "
        "`schedule_type` (53 values, past the legend threshold). Drawn from `schedule_assignment.parquet`."
    ),
    "income_band": (
        "SCB total-income decile (`d01`&ndash;`d10`), register-native. Zone-marginal only -- "
        "`income_band.parquet` has no age/sex/activity breakdown to condition on, so this is drawn "
        "independent of the person's own age, sex, or employment (PMD-016). The adults-only register "
        "distribution is applied uniformly across the WHOLE population here, including this file's own "
        "imputed under-15 rows (1,837,797 of them) -- a real extrapolation beyond the source data's own "
        "scope, not a defect in this comparison."
    ),
    "employment_status": (
        "SCB `EmploymentStatus` register category (`1`,`5`,`6`,`7`,`8`, opaque codes -- no legend "
        "shipped with v0.1.1). Same zone-marginal, geography-only ladder and under-15 extrapolation "
        "caveat as `income_band` (PMD-016), drawn from `employment_status.parquet`."
    ),
    "education_level": (
        "Highest attained education level (`0`&ndash;`6`, opaque codes -- no legend shipped). Real "
        "age &times; sex-conditioned three-rung ladder (DeSO &rarr; kommun &rarr; national) against "
        "`age_sex_education.parquet` (PMD-017 &sect;A). Adults-only by design: `null` on every "
        "`age &lt; 15` row (1,837,797 of them) -- the source table has zero rows for the population's "
        "under-15 age bands at any geo level, so this page only validates the `age &ge; 15` population "
        "the source data actually covers."
    ),
    "occupation_code": (
        "Register-native SSYK occupation code (no legend shipped with v0.1.1). Employed-only, "
        "geography-only ladder (DeSO &rarr; kommun &rarr; national) against `occupation.parquet`. "
        "`'0'` is EXCLUDED from both the drawn domain and this page's ground-truth pool (PMD-018) -- "
        "`PMD-017`'s investigation could not confirm `'0'` as a clean not-employed placeholder (see "
        "CODEBOOK.md's accepted-gap note), so this page deliberately asks whether the model reproduces "
        "the remaining, '0'-free conditional distribution correctly, not whether '0' itself was handled "
        "right -- that question was already settled by explicit user decision, not re-litigated here."
    ),
    "industry_code": (
        "Register-native fine-grained SNI07 industry code (no legend shipped). Same employed-only, "
        "`'0'`-excluded, geography-only ladder as `occupation_code`, against `industry.parquet` "
        "(PMD-018). <strong>Not guaranteed consistent</strong> with the already-shipped `sector` (SNI07 "
        "macro-sector) -- no crosswalk between fine-grained SNI07 and the 6 `ms_01`&ndash;`ms_06` "
        "macro-sectors exists anywhere in the v0.1.1 bundle."
    ),
}


# ── RPM-006 extractions (interactive report) ────────────────────────────────
#
# Computations that used to live inline in mpl_charts.py's Validation
# plotting functions, moved here unchanged so the interactive report
# (interactive/payload_validation.py) and the PDF read the same numbers and
# caption strings. The mpl functions now call these; no behaviour change.

def agent_error_distribution_data(validation):
    """Value counts of per-tract total_abs_error (agent counts) plus the
    PDF caption -- formerly inline in mpl_charts.agent_error_distribution_mpl."""
    values = [r["total_abs_error"] for r in validation["agent_rows"]]
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    xs = sorted(counts)
    n_exact = counts.get(0, 0)
    n_total = len(values)
    caption = (f"{n_exact:,} of {n_total:,} tracts ({100 * n_exact / n_total:.4f}%) show exact "
               f"agent-count match (expected: 100%). Any nonzero bar is a genuine defect, listed "
               f"explicitly below, not rounded away.")
    return dict(xs=xs, ys=[counts[x] for x in xs], counts=counts,
                n_exact=n_exact, n_total=n_total, caption=caption)


def dwelling_error_distribution_data(validation, status_order):
    """Integer-centred histogram of per-tract signed_total_error (dwelling
    counts), one histogram per status present (in `status_order`), plus the
    PDF caption -- formerly inline in mpl_charts.dwelling_error_distribution_mpl.
    `hists[s]` is the full-length count array over `centers` (zeros kept;
    the mpl function drops them at draw time, as before)."""
    rows = validation["dwelling_rows"]
    values = np.array([r["signed_total_error"] for r in rows])
    statuses = np.array([r["status"] or "(no status)" for r in rows])
    lo, hi = int(values.min()), int(values.max())
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    edges = np.arange(lo, hi + 2) - 0.5
    centers = (edges[:-1] + edges[1:]) / 2
    present = [s for s in status_order if (statuses == s).any()]
    hists = {}
    for s in present:
        hist, _ = np.histogram(values[statuses == s], bins=edges)
        hists[s] = hist
    n_valid = validation["dwelling_exact_by_status"].get("valid", {}).get("n", 0)
    n_valid_exact = validation["dwelling_exact_by_status"].get("valid", {}).get("n_exact", 0)
    caption = (f"`valid` tracts: {n_valid_exact:,}/{n_valid:,} exact (equality constraint). "
               f"`population_over`/`population_under` tracts show nonzero error BY DESIGN -- "
               f"expected, not a defect.")
    return dict(edges=edges, centers=centers, present=present, hists=hists, caption=caption)


MEASUREMENT_LEGEND_MAX_CATEGORIES = 15


def log_floor_fill(x, y):
    """Replaces non-positive values with a shared floor just under the
    smallest positive value present, so zero counts still show up (at the
    bottom of the axis) on a log-log scatter instead of being silently
    dropped -- a count of exactly 0 (a category missing entirely from
    one tract's reconstruction) is itself a meaningful, interesting point
    here, not noise to discard. Returns (x_filled, y_filled, floor,
    n_replaced). Formerly mpl_charts._log_floor_fill."""
    positive = np.concatenate([x[x > 0], y[y > 0]])
    floor = max(0.5, float(positive.min()) / 2) if len(positive) else 1.0
    n_replaced = int(((x <= 0) | (y <= 0)).sum())
    return np.where(x <= 0, floor, x), np.where(y <= 0, floor, y), floor, n_replaced


def measurement_scatter_prep(prob_comparison, count_comparison):
    """Shared prep for one measurement page's probability + count panels --
    formerly inline in mpl_charts.measurement_validation_scatters_mpl.
    Colors by each comparison's own `color` field when present, falling
    back to `category` (od_matrix's `category` is dest_geo_id, with a
    smaller `color` field carried for exactly this purpose). Returns the
    colour keys, the sorted category list, the legend gate, the
    floor-filled count arrays and the page's caption notes (legend omitted
    / zero-count floor used), in the order the PDF prints them."""
    notes = []
    prob_color = prob_comparison.get("color", prob_comparison["category"])
    count_color = count_comparison.get("color", count_comparison["category"])
    categories = sorted({str(c) for c in prob_color} | {str(c) for c in count_color})
    show_legend = len(categories) <= MEASUREMENT_LEGEND_MAX_CATEGORIES
    if not show_legend:
        notes.append(f"{len(categories)} categories -- legend omitted past "
                     f"{MEASUREMENT_LEGEND_MAX_CATEGORIES}, colored for grouping only.")
    x2 = np.array(count_comparison["x"], dtype=float)
    y2 = np.array(count_comparison["y"], dtype=float)
    x2f, y2f, floor2, n_zero = log_floor_fill(x2, y2)
    if n_zero:
        notes.append(f"{n_zero:,} (tract, category) count pair(s) had a zero on one side -- "
                      f"shown at the axis floor ({floor2:.2g}), a log scale can't represent 0.")
    return dict(prob_color=prob_color, count_color=count_color, categories=categories,
                show_legend=show_legend, x2f=x2f, y2f=y2f, floor=floor2, n_zero=n_zero,
                notes=notes)
