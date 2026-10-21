"""
Bokeh figure builders for RPM-004 (Full-Population Ground-Truth Validation +
DeSO Error Map, dynamo-only). Part A: ground-truth reconstruction error
charts/tables, sitting beside charts.py/output_charts.py's own per-analysis
functions. Part B: the interactive DeSO choropleth (GeoJSONDataSource +
patches). Part C: assignment-tier provenance for family_type/age/activity/
sector (added alongside RPM-004, not part of its original brief -- see
population_data.py's own Part C docstring for why this exists and what it
answers). See population_data.py for the shared data prep all three build on.
"""

import math
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import (
    CategoricalColorMapper, ColumnDataSource, GeoJSONDataSource, Legend, LegendItem, Range1d, Span,
)

from charts import FIG_HEIGHT, FIG_WIDTH, FIG_WIDTH_HALF, add_hover, new_figure
from output_charts import FLAG_COLOR, STATUS_COLORS, STATUS_ORDER
from palette import NORD
from population_data import TIER_FIELD_LABELS, TIER_FIELDS

# Same 3-class scheme as population_data._tier_class: "exact" (a real local
# draw, or activity's deterministic codebook_rule -- no resampling
# uncertainty either way), "fallback" (bootstrap/coarser-geography/uniform),
# "na" (structurally not applicable, e.g. sector for the non-employed).
TIER_CLASS_COLORS = {"exact": NORD["accent"], "fallback": "#D08770", "na": NORD["muted_text"]}

# ── Part A: summary tables ──────────────────────────────────────────────────

def validation_summary_md(validation):
    n = validation["n_tracts"]
    n_exact = validation["n_agent_exact"]
    pct = 100 * n_exact / n if n else 0.0
    lines = ["| Metric | Value |", "|---|---:|"]
    lines.append(f"| Tracts checked | {n:,} |")
    lines.append(f"| Agent-count exact match (equality constraint, every status) | "
                 f"{n_exact:,} / {n:,} ({pct:.4f}%) |")
    lines.append(f"| Agent-count mismatches (genuine defects) | {n - n_exact:,} |")
    return "\n".join(lines) + "\n"


def dwelling_status_md(validation):
    """Dwelling exact-match rate, broken down by status -- valid/
    trivial_single/trivial_singles_only are expected at 100% (equality);
    population_over/population_under are expected near 0% (one-sided
    constraint, solver may add/remove dwellings by design -- see
    population_data.ground_truth_validation's own docstring)."""
    lines = ["| Status | Tracts | Dwelling-exact | % |", "|---|---:|---:|---:|"]
    for s in STATUS_ORDER:
        b = validation["dwelling_exact_by_status"].get(s)
        if not b:
            continue
        pct = 100 * b["n_exact"] / b["n"] if b["n"] else 0.0
        lines.append(f"| {s} | {b['n']:,} | {b['n_exact']:,} | {pct:.1f}% |")
    for s, b in validation["dwelling_exact_by_status"].items():
        if s not in STATUS_ORDER:  # "(no status)" fallback, unexpected for dynamo but not silently dropped
            pct = 100 * b["n_exact"] / b["n"] if b["n"] else 0.0
            lines.append(f"| {s} | {b['n']:,} | {b['n_exact']:,} | {pct:.1f}% |")
    return "\n".join(lines) + "\n"


def agent_mismatch_md(validation, agents):
    """Full declared->reconstructed 8-column breakdown for every tract with
    nonzero agent-count error -- per the brief, don't just report a count."""
    rows = validation["agent_mismatches"]
    if not rows:
        return (f"No tracts with nonzero agent-count error -- exact match on all "
                f"{validation['n_tracts']:,} tracts (agent-count rows are an equality "
                f"constraint in every status, per PM-PROTO-003-A Sec.6).")
    header = "| census_tract_ID | " + " | ".join(agents) + " |"
    sep = "|---|" + "---:|" * len(agents)
    lines = [header, sep]
    for r in rows:
        cells = " | ".join(f"{r['declared'][a]}→{r['reconstructed'][a]}" for a in agents)
        lines.append(f"| `{r['census_tract_ID']}` (total abs error {r['total_abs_error']}) | {cells} |")
    return "\n".join(lines) + "\n"


# ── Part A: error distribution charts ───────────────────────────────────────

def agent_error_distribution(cfg, validation):
    """Near-delta-at-zero by construction -- that IS the validation result
    (agent counts are an equality constraint everywhere), so this is a
    value-count bar chart (log-y), not a continuous histogram: with ~6,106
    of 6,107 tracts at exactly 0, a continuous binning would just be a
    single overwhelming spike with nothing else visible even on a log axis."""
    label = cfg["short_label"]
    values = [r["total_abs_error"] for r in validation["agent_rows"]]
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    xs = sorted(counts)
    xs_str = [str(x) for x in xs]
    ys = [counts[x] for x in xs]
    colors = [NORD["accent"] if x == 0 else FLAG_COLOR for x in xs]
    src = ColumnDataSource(dict(x=xs_str, y=ys, color=colors))
    fig = new_figure(
        x_range=xs_str, y_axis_type="log",
        title=f"{label} -- agent-count error distribution, per tract",
        x_axis_label="total absolute agent-count error (sum |declared - reconstructed| across 8 columns)",
        y_axis_label="number of tracts (log scale)",
    )
    # bottom=1, not the vbar default of 0: a log-scale y-axis can't
    # represent 0 (log(0) is undefined), and Bokeh silently draws nothing
    # at all for a bar whose bottom edge is at an unrepresentable value --
    # confirmed directly, an earlier version of this chart rendered
    # completely empty despite the data/caption being correct. 1 is also
    # the right floor semantically: every x-value present here occurred at
    # least once.
    r = fig.vbar(x="x", top="y", bottom=1, width=0.6, source=src, color="color")
    add_hover(fig, [r], [("total abs error", "@x"), ("tracts", "@y{,}")])
    n_exact = counts.get(0, 0)
    n_total = len(values)
    caption = (f'<p class="note">{n_exact:,} of {n_total:,} tracts ({100 * n_exact / n_total:.4f}%) show '
               f"exact agent-count match (expected: 100% -- equality constraint in every status). "
               f"Any nonzero bar is a genuine defect, listed explicitly below, not rounded away.</p>")
    return fig, caption


def dwelling_error_distribution(cfg, validation):
    """Signed total dwelling-count error, faceted/colored by status --
    deliberately a SEPARATE chart from the agent one above, per the brief's
    interpretation rule: population_over/population_under are one-sided
    (solver may add/remove dwellings by design), so nonzero error there is
    expected, not a defect. Integer-centered bins (dwelling error is always
    a whole household count)."""
    label = cfg["short_label"]
    rows = validation["dwelling_rows"]
    values = np.array([r["signed_total_error"] for r in rows])
    statuses = np.array([r["status"] or "(no status)" for r in rows])
    lo, hi = int(values.min()), int(values.max())
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    edges = np.arange(lo, hi + 2) - 0.5
    centers = (edges[:-1] + edges[1:]) / 2

    fig = new_figure(
        width=FIG_WIDTH,
        title=f"{label} -- dwelling-count error distribution, per tract, by status",
        x_axis_label="signed total dwelling-count error (reconstructed - declared)",
        y_axis_label="number of tracts",
    )
    present = [s for s in STATUS_ORDER if (statuses == s).any()]
    renderers = []
    for s in present:
        mask = statuses == s
        hist, _ = np.histogram(values[mask], bins=edges)
        nz = hist > 0
        if not nz.any():
            continue
        src = ColumnDataSource(dict(x=centers[nz], y=hist[nz], status=[s] * int(nz.sum())))
        r = fig.vbar(x="x", top="y", width=0.9, source=src, color=STATUS_COLORS[s],
                     legend_label=s, alpha=0.8)
        renderers.append(r)
    add_hover(fig, renderers, [("status", "@status"), ("signed error", "@x{0}"), ("tracts", "@y{,}")])
    fig.add_layout(Span(location=0, dimension="height", line_color=NORD["axis"], line_width=1))
    fig.legend.location = "top_right"
    fig.legend.click_policy = "hide"
    n_valid_exact = validation["dwelling_exact_by_status"].get("valid", {}).get("n_exact", 0)
    n_valid = validation["dwelling_exact_by_status"].get("valid", {}).get("n", 0)
    caption = (f'<p class="note">`valid` tracts: {n_valid_exact:,}/{n_valid:,} exact (equality constraint). '
               f"`population_over`/`population_under` tracts show nonzero error BY DESIGN (solver may "
               f"add/remove dwellings under those statuses) -- expected, not a defect.</p>")
    return fig, caption


# ── Part B: DeSO choropleth ──────────────────────────────────────────────────

# 420, not a naive fit-the-656px-usable-height number: a Bokeh figure's
# *own* title bar + toolbar add ~60-90px on top of this plot height, and the
# slide still needs room below for its "## heading" and the caption
# paragraph -- confirmed directly (a first attempt at 560 overflowed the
# slide, maps and legend clipped at the bottom, caption pushed off
# entirely).
MAP_HEIGHT = 420


def _combined_bounds(*gdfs):
    boxes = [g.total_bounds for g in gdfs if len(g)]
    minx = min(b[0] for b in boxes)
    miny = min(b[1] for b in boxes)
    maxx = max(b[2] for b in boxes)
    maxy = max(b[3] for b in boxes)
    return minx, miny, maxx, maxy


def _map_size(bounds, height=MAP_HEIGHT):
    minx, miny, maxx, maxy = bounds
    aspect = (maxx - minx) / (maxy - miny)
    return max(160, round(height * aspect)), height


def _add_swatch_legend(fig, items, location="bottom_left"):
    """Manual legend built from dummy empty-data glyphs, one per (label,
    color) -- NOT tied to the real choropleth renderer's data source.
    legend_field/CategoricalColorMapper's usual auto-legend needs
    source.column_names to validate against, which GeoJSONDataSource
    (unlike ColumnDataSource) doesn't implement (confirmed directly: Bokeh's
    legend integrity check raised AttributeError at render time). A
    LegendItem only needs *a* renderer to anchor to, not one drawing real
    data, so a same-figure dummy ColumnDataSource-backed glyph with no
    points (invisible, draws nothing) supplies a swatch of the right color
    with no such dependency."""
    legend_items = []
    for label, color in items:
        dummy = ColumnDataSource(dict(x=[], y=[]))
        r = fig.scatter("x", "y", source=dummy, color=color, size=10, marker="square")
        legend_items.append(LegendItem(label=label, renderers=[r]))
    # Styled explicitly to match the deck's Nord dark chrome -- unlike a
    # figure's *own* legend (auto-styled by charts.style_figure(), which
    # runs inside new_figure() before this function is ever called), this
    # Legend model is added afterward via add_layout(), so it never picks
    # up that styling and defaults to Bokeh's white-background/black-text
    # look otherwise (confirmed directly, clashing hard against the dark
    # map background before this was added).
    fig.add_layout(Legend(
        items=legend_items, location=location,
        background_fill_color=NORD["panel"], background_fill_alpha=0.85,
        border_line_color=NORD["axis"], label_text_color=NORD["muted_text"],
    ))


def deso_choropleth_layout(cfg, matched, shapefile_only, counts):
    """Two linked panels (shared x_range/y_range -- pan/zoom one, both move
    together): primary = agent-count error (near-binary exact/mismatch,
    deliberately NOT a smooth gradient -- see module docstring / the brief
    Sec.3 on why a 99.98%-zero continuous scale would hide the result it's
    supposed to show); secondary = signed dwelling-count error, colored
    categorically by status (so population_over/population_under/valid read
    apart at a glance) with fill_alpha scaled by |error| magnitude.

    Both panels share ONE GeoJSONDataSource per feature set (matched /
    shapefile_only) rather than building a fresh one per panel or per
    category: geometry is the expensive part to embed here (see
    population_data.SIMPLIFY_TOLERANCE_M's own note -- even simplified,
    these are still real national administrative boundaries), and Bokeh
    dedupes a model referenced by multiple renderers/figures in one
    document, so reusing the same source object means that geometry is
    serialized into the page exactly once regardless of how many panels or
    color categories reference it."""
    bounds = _combined_bounds(matched, shapefile_only)
    width, height = _map_size(bounds)
    x_range = Range1d(bounds[0], bounds[2])
    y_range = Range1d(bounds[1], bounds[3])

    matched_src = GeoJSONDataSource(geojson=matched.to_json())
    shp_src = GeoJSONDataSource(geojson=shapefile_only.to_json()) if len(shapefile_only) else None

    def shapefile_only_layer(fig):
        if shp_src is None:
            return
        fig.patches("xs", "ys", source=shp_src, fill_color=NORD["panel"], fill_alpha=0.5,
                    line_color=NORD["axis"], line_width=0.3,
                    hatch_pattern="/", hatch_color=NORD["axis"], hatch_alpha=0.35)

    # -- primary panel: agent-count error --
    primary = new_figure(
        width=width, height=height, match_aspect=True, x_range=x_range, y_range=y_range,
        # Short on purpose, not the full "{label} -- ... (DeSO)" convention
        # every other chart in this deck uses -- this panel's own width
        # (computed from Sweden's own tall/narrow aspect ratio, ~240-300px)
        # doesn't fit a long title; Bokeh's Title annotation doesn't wrap,
        # it just gets clipped by the canvas edge (confirmed directly). The
        # slide heading already establishes source/label/"DeSO" context.
        title="Agent-count error",
        tools="pan,wheel_zoom,reset,save",
    )
    primary.axis.visible = False
    primary.grid.visible = False
    shapefile_only_layer(primary)
    match_mapper = CategoricalColorMapper(factors=["exact match", "mismatch"],
                                           palette=[NORD["accent"], FLAG_COLOR])
    r_primary = primary.patches(
        "xs", "ys", source=matched_src,
        fill_color={"field": "agent_match", "transform": match_mapper},
        fill_alpha=0.9, line_color=NORD["bg"], line_width=0.15,
    )
    add_hover(primary, [r_primary], [
        ("census_tract_ID", "@census_tract_ID"), ("match", "@agent_match"),
        ("total abs error", "@agent_total_abs_error"),
        ("declared total", "@agent_declared_total{,}"),
        ("reconstructed total", "@agent_reconstructed_total{,}"),
        ("breakdown", "@agent_breakdown"),
    ])
    _add_swatch_legend(primary, [("exact match", NORD["accent"]), ("mismatch", FLAG_COLOR)])

    # -- secondary panel: dwelling-count error, faceted by status --
    secondary = new_figure(
        width=width, height=height, match_aspect=True, x_range=x_range, y_range=y_range,
        title="Dwelling error, by status",  # short -- see primary panel's own comment on why
        tools="pan,wheel_zoom,reset,save",
    )
    secondary.axis.visible = False
    secondary.grid.visible = False
    shapefile_only_layer(secondary)
    present_statuses = [s for s in STATUS_ORDER if s in set(matched["status"])]
    status_mapper = CategoricalColorMapper(factors=present_statuses,
                                            palette=[STATUS_COLORS[s] for s in present_statuses])
    r_secondary = secondary.patches(
        "xs", "ys", source=matched_src,
        fill_color={"field": "status", "transform": status_mapper},
        fill_alpha="dwelling_alpha", line_color=NORD["bg"], line_width=0.15,
    )
    add_hover(secondary, [r_secondary], [
        ("census_tract_ID", "@census_tract_ID"), ("status", "@status"),
        ("signed dwelling error", "@dwelling_signed_error"),
        ("breakdown", "@dwelling_breakdown"),
    ])
    _add_swatch_legend(secondary, [(s, STATUS_COLORS[s]) for s in present_statuses])

    layout = row(primary, secondary)

    visible_note = (
        "no genuine mismatches fall inside this shapefile's coverage in this run"
        if counts["agent_mismatches_visible_on_map"] == 0 and counts["agent_mismatches_total"] > 0
        else f"{counts['agent_mismatches_visible_on_map']:,} of {counts['agent_mismatches_total']:,} "
             f"genuine agent-count mismatch(es) fall inside this shapefile's coverage"
    )
    caption = (
        f'<p class="note">DeSO join: {counts["matched"]:,} tracts matched (colored above), '
        f'{counts["dynamo_only"]:,} dynamo tracts have no shapefile polygon (2025-vintage-only zones, '
        f'not shown), {counts["shapefile_only"]:,} shapefile polygons have no dynamo data (2018-vintage-only '
        f"zones, hatched grey above). Permanent DeSO 2018-vs-2025 vintage mismatch between this shapefile "
        f"and the data release -- see population_schema.json, not something either file re-reading would "
        f"resolve. Note: {visible_note} -- the primary panel's near-total \"exact match\" color is "
        f"consistent with, not contradicted by, the Part A finding above.</p>"
    )
    return layout, caption


# ── Part C: assignment-tier provenance ──────────────────────────────────────

def tier_provenance_grid(cfg, tier_data):
    """2x2 grid, one horizontal bar chart per field (family_type/age/
    activity/sector), each bar = one assignment_tier, colored by
    population_data.TIER_CLASS_COLORS. Answers "how much of this field is a
    real local draw vs. a fallback", not "is this field correct" -- there's
    no ground truth to check correctness against (see population_data.py's
    own Part C docstring)."""
    # FIG_HEIGHT (380, this codebase's single-row default) stacked two rows
    # deep overflowed the slide -- confirmed directly (rendered PNG showed
    # the bottom row's x-axis and the caption clipped off). This 2x2 layout
    # needs roughly half that per panel to leave room for both rows plus
    # the caption underneath, same margin reasoning as MAP_HEIGHT for the
    # DeSO choropleth just above it in this same module.
    TIER_PANEL_HEIGHT = 230
    figs = []
    for field in TIER_FIELDS:
        rows = tier_data["fields"][field]
        tiers = [r["tier"] for r in rows]
        pcts = [r["pct"] for r in rows]
        ns = [r["n"] for r in rows]
        colors = [TIER_CLASS_COLORS[r["tier_class"]] for r in rows]
        src = ColumnDataSource(dict(tier=tiers, pct=pcts, n=ns, color=colors))
        fig = new_figure(
            y_range=list(reversed(tiers)), width=FIG_WIDTH_HALF, height=TIER_PANEL_HEIGHT,
            title=f"{TIER_FIELD_LABELS[field]} assignment tier",
            x_axis_label="% of rows",
        )
        r = fig.hbar(y="tier", right="pct", height=0.6, source=src, color="color")
        add_hover(fig, [r], [("tier", "@tier"), ("%", "@pct{0.00}%"), ("rows", "@n{,}")])
        figs.append(fig)
    layout = column(row(figs[0], figs[1]), row(figs[2], figs[3]))
    n_total = tier_data["n_total"]
    caption = (
        f'<p class="note">Provenance, not correctness: {n_total:,} rows. '
        f'<span style="color:{TIER_CLASS_COLORS["exact"]}">accent</span> = drawn from a real local '
        f"(DeSO/kommun) distribution, or (for `activity`) a deterministic codebook rule -- no "
        f'resampling uncertainty either way. <span style="color:{TIER_CLASS_COLORS["fallback"]}">orange</span> '
        f"= bootstrap/coarser-geography/uniform fallback, used where local supply ran short. "
        f'<span style="color:{TIER_CLASS_COLORS["na"]}">grey</span> = structurally not applicable '
        f"(`sector` is only assigned to the employed). None of these fields has a per-tract ground "
        f"truth to check correctness against -- see Part A for the two that do (agents, dwellings).</p>"
    )
    return layout, caption


# ── Part D: per-column synthetic-vs-ground-truth comparison (PDF chart ────
# ── lives in mpl_charts.py -- these two formatters are plain markdown, ─────
# ── format-agnostic, so they live here alongside this module's other ───────
# ── md formatters rather than duplicated into mpl_charts.py) ───────────────

def column_ground_truth_stats_md(comparisons):
    """Markdown table for population_data.all_column_ground_truth_comparisons()
    -- one row per column, Pearson r / Spearman rho / Earth Mover's Distance,
    all computed from the same (ground-truth, synthetic) proportion pairs
    the companion scatter grid plots. Answers a different question from
    Part C's tier-provenance chart: not "how was this assigned" but "how
    well does the assigned distribution match the one it was drawn from".
    Excluded-pair counts (present on only one side, so not plotted) live
    here as columns rather than spelled out in the chart's own caption --
    that caption already ran long enough to overflow a slide once (fixed by
    moving this here, not by shrinking the chart)."""
    lines = ["| Column | Pairs plotted | Excl. (synth-only) | Excl. (truth-only) | "
             "Pearson r | Spearman &rho; | Earth Mover's Distance |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for col, d in comparisons.items():
        s = d["stats"]
        pr = f"{s['pearson_r']:.4f}" if s["pearson_r"] is not None else "n/a"
        sr = f"{s['spearman_rho']:.4f}" if s["spearman_rho"] is not None else "n/a"
        emd = f"{s['emd']:.6f}" if s["emd"] is not None else "n/a"
        lines.append(f"| {col} | {d['n_pairs']:,} | {d['n_synth_only']:,} | {d['n_truth_only']:,} | "
                     f"{pr} | {sr} | {emd} |")
    return "\n".join(lines) + "\n"


def _fmt_kl(count_stats):
    """KL to 4 significant figures; +inf is rendered with the number of
    categories that carry ground-truth mass but are absent in synthetic."""
    kl = count_stats["kl_bits"]
    if kl is None:
        return "n/a"
    if math.isinf(kl):
        k = count_stats["kl_absent_categories"]
        return f"&infin; ({k} {'category' if k == 1 else 'categories'} absent in synthetic)"
    return _sig4(kl)


def _sig4(v):
    """4 significant figures, trailing zeros kept (0.006420, not 0.00642);
    an exact 0 prints as 0."""
    return "0" if v == 0 else f"{v:#.4g}".rstrip(".")


def measurement_stats_md(prob_stats, count_stats):
    """Combined metrics table for one measurement's validation page (sits in
    the third of three side-by-side columns, next to the probability and
    count scatter images -- see mpl_charts.measurement_validation_scatters_mpl).
    Panel 1 (probability, per (group, category) pair) and Panel 2 (count, per
    (tract, category) pair, aggregated to national per-category totals --
    population_data.count_comparison_stats) rows stacked into ONE table, on
    request -- the two panels don't need separating at the metric level, just
    the numbers side by side with the charts."""
    lines = ["| Metric | Value |", "|---|---:|"]
    lines.append(f"| Pairs plotted (probability) | {prob_stats['n']:,} |")
    pr = f"{prob_stats['pearson_r']:.4f}" if prob_stats["pearson_r"] is not None else "n/a"
    sr = f"{prob_stats['spearman_rho']:.4f}" if prob_stats["spearman_rho"] is not None else "n/a"
    emd = f"{prob_stats['emd']:.6f}" if prob_stats["emd"] is not None else "n/a"
    lines.append(f"| Pearson r (probability) | {pr} |")
    lines.append(f"| Spearman &rho; (probability) | {sr} |")
    lines.append(f"| Earth Mover's Distance (probability) | {emd} |")
    lines.append(f"| Categories compared (count) | {count_stats['n_categories']} |")
    cpr = f"{count_stats['pearson_r']:.4f}" if count_stats["pearson_r"] is not None else "n/a"
    csr = f"{count_stats['spearman_rho']:.4f}" if count_stats["spearman_rho"] is not None else "n/a"
    lines.append(f"| Pearson r (count) | {cpr} |")
    lines.append(f"| Spearman &rho; (count) | {csr} |")
    # PMD-024: KL / Jensen-Shannon distance (national per-category totals,
    # base 2) replace the chi-square statistic and its approximate p-value.
    lines.append(f"| KL divergence D<sub>KL</sub>(truth&Vert;synthetic) (count, bits) | "
                 f"{_fmt_kl(count_stats)} |")
    js = _sig4(count_stats["js_distance"]) if count_stats["js_distance"] is not None else "n/a"
    lines.append(f"| Jensen&ndash;Shannon distance (count, base 2) | {js} |")
    tep = f"{count_stats['total_error_pct']:.2f}%" if count_stats["total_error_pct"] is not None else "n/a"
    lines.append(f"| Total normalized error (count) | {tep} |")
    # "Worst category (count)" row removed on request -- worst_category/
    # worst_rel_error_pct are still computed by count_comparison_stats
    # (cheap, and a plausible future caption/note use), just not shown in
    # this table anymore.
    return "\n".join(lines) + "\n"


def column_ground_truth_caption_md(comparisons):
    """Short on purpose -- the per-column pair/exclusion counts moved into
    column_ground_truth_stats_md's own table (see its docstring for why: an
    earlier version spelled all four columns' counts out in prose here and
    the caption overflowed the slide, confirmed by rendering to PNG and
    looking). Only the one caveat that isn't visible from the chart or
    table alone survives here: activity's 15-19 age_band asymmetry (see
    population_data.activity_ground_truth_comparison's own docstring)."""
    return ("`activity` compares the ladder-eligible population only (age &ge; 19) -- PMD-007's "
            "deterministic codebook ages (0, 1-18) have no probability to compare against, and the "
            "ground truth's own `15-19` age_band mixes deterministic ages 15-18 (excluded) with "
            "ladder-eligible age 19 (included) -- a known, structural asymmetry in that one band.")
