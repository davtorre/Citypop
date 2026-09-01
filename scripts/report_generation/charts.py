"""
Bokeh figure builders for the Input Data Report -- one function per RPM-001
Sec.3 analysis. Every figure goes through new_figure()/style_figure() for
shared Nord-dark chrome and through add_hover() for a consistently-scoped
HoverTool, so the per-chart functions below only encode what's specific to
that chart.
"""

import polars as pl
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, HoverTool, PrintfTickFormatter, Select, CustomJS
from bokeh.plotting import figure
from bokeh.transform import factor_cmap

from data import (
    BALANCE_ORDER, agent_column_parser, agents_households_data, household_size_data,
    population_balance_data, population_pyramid_data, rank_probability_data,
)
from palette import SEX_COLORS, ALL_LINE_COLOR, NORD, macroregion_colors, ramp_sample

# Marp's "size: 16:9" preset is a fixed 1280x720 logical-px slide (verified
# in the rendered CSS: `section{width:1280px;height:720px}`); the deck's
# `section { padding: 36px 52px 28px 52px; }` (see render.MARP_HEADER)
# leaves 1176px of usable width and ~656px of usable height. Bokeh figures
# render at a literal fixed pixel size (sizing_mode="fixed" below)
# regardless of their flex/layout container, so these budgets are sized to
# fit that box with margin to spare -- and with enough width clearance that
# a figure's own toolbar (rendered ~30-40px past its declared `width`)
# doesn't get covered by whatever sits next to it.
FIG_WIDTH = 1060
# The two side-by-side figures (pyramid + household-size bar) are taller and
# narrower than a naive half-split, so there's headroom to spare vertically
# and toolbar clearance horizontally (2*460 + 28px .two-col gap = 948, well
# under 1176).
FIG_WIDTH_HALF = 460
FIG_HEIGHT_TALL = 480
FIG_HEIGHT = 380


# ── shared chrome ────────────────────────────────────────────────────────────

def style_figure(fig):
    fig.sizing_mode = "fixed"  # ignore container width -- see FIG_WIDTH comment above
    fig.background_fill_color = NORD["bg"]
    fig.border_fill_color = NORD["bg"]
    fig.outline_line_color = NORD["axis"]
    fig.grid.grid_line_color = NORD["grid"]
    fig.axis.axis_line_color = NORD["axis"]
    fig.axis.major_tick_line_color = NORD["axis"]
    fig.axis.minor_tick_line_color = NORD["axis"]
    fig.axis.major_label_text_color = NORD["muted_text"]
    fig.axis.axis_label_text_color = NORD["muted_text"]
    fig.title.text_color = NORD["accent"]
    if fig.legend:
        fig.legend.background_fill_color = NORD["panel"]
        fig.legend.background_fill_alpha = 0.85
        fig.legend.border_line_color = NORD["axis"]
        fig.legend.label_text_color = NORD["muted_text"]
    return fig


def new_figure(**kwargs):
    kwargs.setdefault("width", FIG_WIDTH)
    kwargs.setdefault("height", FIG_HEIGHT)
    kwargs.setdefault("tools", "pan,wheel_zoom,box_zoom,reset,save")
    return style_figure(figure(**kwargs))


def add_hover(fig, renderers, tooltips, **kwargs):
    """Adds a HoverTool scoped to exactly `renderers`, built via the
    constructor rather than the "hover" tools-string shorthand + a later
    `.renderers =` mutation -- the mutate-after pattern is a known Bokeh
    footgun where a bare "hover" tools-string tooltip can fire anywhere in a
    bar's category column instead of only over the bar itself. Verified
    working end-to-end (headless-Chromium hover simulation across every
    chart in this module, both dynamo- and siesta-scale data) before this
    file was finalized -- see the report review notes if this regresses."""
    kwargs.setdefault("mode", "mouse")
    hover = HoverTool(renderers=renderers, tooltips=tooltips, **kwargs)
    fig.add_tools(hover)
    return hover


# ── entity list / area & config counts (plain markdown, no chart) ──────────

def entity_list_md(schema):
    agents = schema["agent_columns_order"]
    sizes = schema["dwelling_columns_order"]
    lines = ["**Agent types** (" + str(len(agents)) + "):"]
    lines.append(", ".join(f"`{a}`" for a in agents))
    lines.append("")
    lines.append("**Household sizes** (" + str(len(sizes)) + "):")
    lines.append(", ".join(f"`{d}`" for d in sizes))
    return "\n".join(lines)


def area_config_counts(cfg, cfg_df, ct):
    n_areas = ct.height
    n_config_rows = cfg_df.height
    n_unique_configs = cfg_df["household_conf"].n_unique()
    rows = [
        ("catalog rows (household_config)", f"{n_config_rows:,}"),
        ("unique compositions (nunique household_conf)", f"{n_unique_configs:,}"),
    ]
    status_filter = cfg["status_filter"]
    if status_filter is not None:
        col, valid_value = status_filter["column"], status_filter["valid_value"]
        n_valid = ct.filter(pl.col(col) == valid_value).height
        rows.insert(0, ("census tracts -- total", f"{n_areas:,}"))
        rows.insert(1, (f"census tracts -- {col} == '{valid_value}'", f"{n_valid:,}"))
    else:
        rows.insert(0, ("census tracts", f"{n_areas:,}"))
    md = "| Quantity | Value |\n|---|---:|\n"
    for k, v in rows:
        md += f"| {k} | {v} |\n"
    return md


def agent_sex_counts_md(cfg, ct, schema):
    """Total declared agents, split by sex -- a companion table to
    area_config_counts, added on request. Sums census_tracts' own 8 agent
    columns by sex (parsed via each project's agent_column_format, same
    age_of/sex_of split output_data.py's reconstruction functions use), not
    a resample -- this is the declared Input total, before any solve."""
    age_of, sex_of = agent_column_parser(cfg["agent_column_format"])
    agents = schema["agent_columns_order"]
    by_sex = {}
    for a in agents:
        s = sex_of(a)
        by_sex[s] = by_sex.get(s, 0) + int(ct[a].sum())
    total = sum(by_sex.values())
    # 'M'/'F' order preferred over dict-insertion order, matching the sex
    # convention used everywhere else in this deck (SEX_COLORS, the
    # population pyramid's own male/female legend order).
    order = [s for s in ("M", "F") if s in by_sex] + [s for s in by_sex if s not in ("M", "F")]
    md = "| Sex | Agents |\n|---|---:|\n"
    for s in order:
        label = {"M": "male", "F": "female"}.get(s, s)
        md += f"| {label} | {by_sex[s]:,} |\n"
    md += f"| **total** | **{total:,}** |\n"
    return md


# ── population pyramid + household-size bar ─────────────────────────────────

def population_pyramid(cfg, ct, schema):
    label = cfg["short_label"]
    d = population_pyramid_data(cfg, ct, schema)
    labels, male_abs, female_abs = d["labels"], d["male_abs"], d["female_abs"]
    male_pct, female_pct = d["male_pct"], d["female_pct"]

    src = ColumnDataSource(dict(
        age=labels, male_pct=male_pct, female_pct=female_pct,
        male_abs=male_abs, female_abs=female_abs,
    ))
    fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL,
        y_range=labels, title=f"{label} -- population pyramid",
        x_axis_label="% of population", y_axis_label="age group",
    )
    r_m = fig.hbar(y="age", right="male_pct", height=0.7, source=src,
                    color=SEX_COLORS["M"], legend_label="male")
    r_f = fig.hbar(y="age", right="female_pct", height=0.7, source=src,
                    color=SEX_COLORS["F"], legend_label="female")
    fig.xaxis.formatter = PrintfTickFormatter(format="%.1f%%")
    add_hover(fig, [r_m, r_f],
              [("age group", "@age"), ("male", "@male_abs{,}"), ("female", "@female_abs{,}")])
    fig.legend.location = "bottom_right"
    return fig


def household_size_bar(cfg, ct, schema):
    label = cfg["short_label"]
    d = household_size_data(ct, schema)
    sizes, counts, pct = d["sizes"], d["counts"], d["pct"]
    colors = ramp_sample(len(sizes))
    src = ColumnDataSource(dict(size=sizes, count=counts, pct=pct, color=colors))
    fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL,
        x_range=sizes, title=f"{label} -- households by size",
        x_axis_label="household size", y_axis_label="% of households",
    )
    r = fig.vbar(x="size", top="pct", width=0.75, source=src, color="color")
    fig.yaxis.formatter = PrintfTickFormatter(format="%.1f%%")
    add_hover(fig, [r], [("size", "@size"), ("households", "@count{,}")])
    return fig


# ── agents-vs-households log-log scatter + tract population balance ────────
#
# The census-tracts columns in `dwelling_columns_order` are household counts
# bucketed by member count (see data.household_size_value's docstring) --
# NOT physical dwelling-unit counts. This scatter plots agents against the
# total number of households per tract, so it's titled/labelled that way
# here even though the schema JSON's key name still says "dwelling".

def macroregion_palette_for(ct_use):
    codes = sorted(set(ct_use["macroregional_ID"].to_list()), key=lambda c: (len(c), c))
    return codes, macroregion_colors(codes)


def scatter_agents_households(cfg, ct_use, schema, codes, color_map):
    label = cfg["short_label"]
    d = agents_households_data(cfg, ct_use, schema)
    x, y, mr = d["x"], d["y"], d["macroregion"]
    palette = [color_map[c] for c in codes]

    # One shared CDS (not one per macroregion) -- important at large scale
    # (e.g. siesta's ~381k valid tracts): a single renderer + factor_cmap
    # keeps the embedded HTML from duplicating the point data N times over.
    src = ColumnDataSource(dict(x=x, y=y, macroregion=mr))
    fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL,
        title=f"{label} -- agents vs. household capacity per tract (log-log)",
        x_axis_type="log", y_axis_type="log",
        x_axis_label="agents (sum over agent columns)",
        # Capacity (Sigma count * size), not raw household count -- see
        # data.agents_households_data's own docstring for why: this is the
        # quantity that makes y = x mean "balanced," consistent with the
        # population-balance chart right next to this one.
        y_axis_label="household capacity (sum count x size)",
        tools="pan,wheel_zoom,box_zoom,reset,save",  # no hover: with
        # 6-figure tract counts the tooltip is more noise than signal on a
        # point cloud this dense.
    )
    # y = x reference line (perfect agents:households match), drawn under
    # the scatter so points stay legible on top of it.
    domain_lo = float(min(x.min(), y.min()))
    domain_hi = float(max(x.max(), y.max()))
    # A legend is only built at all when it'll actually be shown: an N-way
    # (co-)legend for 21 macroregions, even hidden via `.visible = False`,
    # still reserves layout space in the figure's own width calculation --
    # that's what pushes a plot's toolbar under its neighbour on a two-column
    # slide (see population_balance_bar, which shares this exact fix).
    show_legend = len(codes) <= 8
    line_kw = {"legend_label": "y = x (perfect match)"} if show_legend else {}
    fig.line([domain_lo, domain_hi], [domain_lo, domain_hi],
              line_dash="dashed", line_color=NORD["muted_text"], line_alpha=0.6,
              line_width=1.5, **line_kw)
    scatter_kw = {"legend_field": "macroregion"} if show_legend else {}
    fig.scatter(
        "x", "y", source=src, size=5, alpha=0.55,
        color=factor_cmap("macroregion", palette=palette, factors=codes),
        **scatter_kw,
    )
    if show_legend:
        fig.legend.location = "top_left"
        fig.legend.click_policy = "hide"
    return fig


def population_balance_bar(cfg, ct_use, schema, codes, color_map):
    label = cfg["short_label"]
    counts = population_balance_data(cfg, ct_use, schema)
    src_data = {"typology": BALANCE_ORDER}
    for code in codes:
        src_data[code] = [counts.get((t, code), 0) for t in BALANCE_ORDER]

    src = ColumnDataSource(src_data)
    fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL,
        x_range=BALANCE_ORDER, title=f"{label} -- tract population balance",
        x_axis_label="typology (agents vs. household capacity)",
        y_axis_label="number of census tracts",
    )
    # See scatter_agents_households for why the legend is skipped outright
    # (not built-then-hidden) once there are too many macroregions to show.
    show_legend = len(codes) <= 8
    stack_kw = {"legend_label": codes} if show_legend else {}
    renderers = fig.vbar_stack(
        codes, x="typology", width=0.6, source=src,
        color=[color_map[c] for c in codes], **stack_kw,
    )
    add_hover(fig, renderers,
              [("typology", "@typology"), ("macroregion", "$name"), ("tracts", "@$name")])
    if show_legend:
        fig.legend.location = "top_left"
        fig.legend.click_policy = "hide"
    return fig


# ── household-type probability vs rank, with macroregion selector ──────────

def rank_probability_layout(cfg, cfg_df, schema):
    label = cfg["short_label"]
    d = rank_probability_data(cfg_df)
    codes, per_mr, all_g = d["codes"], d["per_mr"], d["all"]
    color_map = macroregion_colors(codes)

    sources = {
        code: ColumnDataSource(dict(
            rank=g["rank"].to_list(),
            probability=g["prob_given_macroregion"].to_list(),
            household_conf=g["household_conf"].to_list(),
        ))
        for code, g in per_mr.items()
    }
    sources["All"] = ColumnDataSource(dict(
        rank=all_g["rank"].to_list(),
        probability=all_g["probability"].to_list(),
        household_conf=all_g["household_conf"].to_list(),
    ))

    display = ColumnDataSource(dict(sources["All"].data))

    # Narrower than FIG_WIDTH: this figure shares the slide with a sidebar
    # selector (150px + margins). Log-log, not just log-y: rank starts at 1
    # in every group so log(rank) is always defined.
    fig = new_figure(
        width=780,
        title=f"{label} -- household-type probability vs. rank",
        x_axis_label="rank (dense, descending probability)",
        y_axis_label="prob_given_macroregion",
        x_axis_type="log", y_axis_type="log",
    )
    line = fig.line("rank", "probability", source=display, color=ALL_LINE_COLOR, line_width=2.5)
    pts = fig.scatter("rank", "probability", source=display, size=4,
                       color=ALL_LINE_COLOR, alpha=0.6)
    # Hit-test the line, not the points, in "vline" mode: nearest-by-x along
    # the curve, not nearest-by-pixel-distance to a marker. An earlier
    # version widened the points into large invisible circles instead (to
    # make the 4px markers easier to hit) -- but rank is dense-ranked, so
    # many rows tie on the exact same (rank, probability), and at the
    # tightly-packed tail those enlarged circles fuse into one blob that
    # extends well past any single visible dot: hovering in clearly empty
    # space next to the curve still fired a tooltip, anchored who-knows-where
    # relative to the cursor. vline mode has no radius to mistune -- it
    # always resolves to whichever rank is closest on the x-axis, so the
    # tooltip is anchored exactly on the curve at the cursor's x position.
    add_hover(fig, [line],
              [("household_conf", "@household_conf"), ("rank", "@rank"),
               ("probability", "@probability{%.3e}")],
              mode="vline", formatters={"@probability": "printf"})

    options = ["All"] + codes
    select = Select(title="Macroregion", value="All", options=options, width=160)
    # `color-scheme` is an inherited property and reaches into this widget's
    # shadow DOM, so the section's `color-scheme: dark` (see render.py) flips
    # the native <select> popup to dark-scheme form-control theming -- but
    # only partially (text color shifts, the popup background doesn't),
    # which makes the value unreadable. Bokeh's `.styles` sets inline styles
    # on the widget's *host* element, not the shadow-DOM-encapsulated native
    # control inside it, so overriding color/background there styles the
    # title chip, not the dropdown. Opting this one widget back into
    # light-scheme form-control rendering is what actually fixes it.
    select.styles = {"color-scheme": "light"}

    callback = CustomJS(args=dict(sources=sources, display=display, line=line, pts=pts,
                                   all_color=ALL_LINE_COLOR, color_map=color_map), code="""
        const key = cb_obj.value;
        display.data = Object.assign({}, sources[key].data);
        const c = (key === "All") ? all_color : color_map[key];
        line.glyph.line_color = c;
        pts.glyph.line_color = c;
        pts.glyph.fill_color = c;
        display.change.emit();
    """)
    select.js_on_change("value", callback)

    sidebar = column(select, width=150, height=FIG_HEIGHT, margin=(30, 10, 10, 10),
                      sizing_mode="fixed")
    return row(sidebar, fig)
