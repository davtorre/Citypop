"""
Bokeh figure builders for the Output Data Report (RPM-002) -- one function
per brief Sec.3 analysis, sitting beside charts.py's Input-side equivalents
and reusing its shared chrome/hover helpers rather than duplicating them.

**Deviation from RPM-002's own prose, stated here since it's load-bearing
for every function below:** the brief's Sec.3.3 attributes the "one-sided,
allowed-to-diverge-for-population_over/population_under" tolerance to
*agent*-count fidelity, and Sec.3.4 to household-count fidelity by
extension ("same treatment"). The brief's own cited source,
briefs/PM-PROTO-003-B.md Sec.2, says the opposite: agent-count rows are
"unaffected by status -- always equality... in all three cases", and it is
the *dwelling*-count rows that are status-conditioned/one-sided. Implemented
here per PM-PROTO-003-B (the solver's actual constraint spec): Sec.3.3
(agent_fidelity_scatter) expects equality for every status, no exceptions;
Sec.3.4 (household_fidelity_scatter) carries the one-sided tolerance for
population_over/population_under. See the RPM-002 run summary for the full
note -- flagging this here too since it changes what "flagged" means in
both functions below.
"""

import polars as pl
from bokeh.layouts import column, row
from bokeh.models import (
    BasicTicker, ColumnDataSource, CustomJS, PrintfTickFormatter, Range1d, Select, Span,
)
from bokeh.transform import dodge, factor_cmap

from charts import FIG_HEIGHT, FIG_HEIGHT_TALL, FIG_WIDTH, FIG_WIDTH_HALF, add_hover, new_figure
from output_data import (
    flag_equality, flag_household_tolerance, national_error_data, national_household_size_data,
    solved_rank_probability_data, solved_vs_declared_data,
)
from palette import ALL_LINE_COLOR, NORD, SEX_COLORS, macroregion_colors, ramp_sample

# Fixed, consistent order/coloring for the 5 possible tract statuses --
# ramp-sampled like macroregion colors elsewhere in this codebase (see
# palette.py's module docstring: the brand ramp is validated as a
# *sequential* ramp, not >2 independent categorical identities; legend +
# hover carry identification here, same documented tradeoff as macroregion
# coloring in charts.py).
STATUS_ORDER = ["valid", "trivial_single", "trivial_singles_only", "population_under", "population_over"]
STATUS_COLORS = dict(zip(STATUS_ORDER, ramp_sample(len(STATUS_ORDER))))
FLAG_COLOR = "#BF616A"  # Nord Aurora red -- reserved for flagged (mismatched) points only.


# ── 3.1 solve summary ───────────────────────────────────────────────────────

def solve_summary_md(output, ct_df, reconstruction):
    meta = output["metadata"]
    rows = [
        ("tracts in output (`data`)", f"{len(output['data']):,}"),
        ("tracts in Input census_tracts file", f"{ct_df.height:,}"),
        ("iterations completed", f"{meta['n_iterations_completed']:,}"),
        ("extra configs minted", f"{len(meta['extra_configs']):,}"),
    ]
    md = "| Quantity | Value |\n|---|---:|\n"
    for k, v in rows:
        md += f"| {k} | {v} |\n"
    if reconstruction["missing_idx"]:
        n = len(reconstruction["missing_idx"])
        md += (f"\n**Data-integrity warning:** {n} distinct `idx` value(s) referenced by a "
               f"tract's `sparse_vector` were found in neither the Input catalog nor "
               f"`metadata.extra_configs`: `{', '.join(reconstruction['missing_idx'][:10])}"
               f"{'...' if n > 10 else ''}`. Every count against a missing idx was excluded "
               f"from every reconstruction below, not silently included as zero.")
    return md


# ── 3.2 status breakdown ────────────────────────────────────────────────────

def status_breakdown_bar(cfg, output):
    label = cfg["short_label"]
    statuses = [e["status"] for e in output["data"].values()]
    total = len(statuses)
    counts = {s: statuses.count(s) for s in STATUS_ORDER}
    present = [s for s in STATUS_ORDER if counts[s] > 0]

    src = ColumnDataSource(dict(
        status=present, count=[counts[s] for s in present],
        color=[STATUS_COLORS[s] for s in present],
    ))
    fig = new_figure(
        x_range=present, title=f"{label} -- output status breakdown",
        x_axis_label="status", y_axis_label="number of tracts",
    )
    r = fig.vbar(x="status", top="count", width=0.7, source=src, color="color")
    add_hover(fig, [r], [("status", "@status"), ("tracts", "@count{,}")])

    dominant = max(present, key=lambda s: counts[s])
    pct_lines = ", ".join(f"`{s}` {counts[s]:,} ({100 * counts[s] / total:.1f}%)" for s in present)
    caption = (
        f'<p class="note">By status: {pct_lines}. Dominant: `{dominant}` at '
        f"{100 * counts[dominant] / total:.1f}% of all {total:,} tracts.</p>"
    )
    return fig, caption


# ── 3.3 agent-count reconstruction fidelity ─────────────────────────────────

def agent_fidelity_scatter(cfg, tract_rows):
    label = cfg["short_label"]
    # Per PM-PROTO-003-B Sec.2: agent-count rows are always an equality
    # constraint, regardless of status -- see this module's docstring. Any
    # mismatch, in any status, is flagged.
    df = flag_equality(tract_rows, "declared_agents", "reconstructed_agents")

    src = ColumnDataSource(dict(
        x=df["declared_agents"].to_list(), y=df["reconstructed_agents"].to_list(),
        status=df["status"].to_list(), tract=df["census_tract_ID"].to_list(),
    ))
    lo = float(min(df["declared_agents"].min(), df["reconstructed_agents"].min()))
    hi = float(max(df["declared_agents"].max(), df["reconstructed_agents"].max()))
    fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL,
        title=f"{label} -- agent-count reconstruction fidelity",
        x_axis_label="declared agents (Input)", y_axis_label="reconstructed agents (Output)",
    )
    fig.line([lo, hi], [lo, hi], line_dash="dashed", line_color=NORD["muted_text"],
              line_alpha=0.6, line_width=1.5)
    # No hover on the main cloud: DeSO census tracts are deliberately sized
    # to near-equal population, so this diagonal is genuinely, densely
    # packed with tracts whose declared totals differ by only a handful of
    # people -- checked directly against the data, the worst-case hover
    # position matches 125 distinct tracts even with the point markers at
    # their default size, and shrinking the hit target doesn't rescue this
    # (still 67-way ties at a 1px hit diameter). Same conclusion the Input
    # report already reached for its own dense agents-vs-households scatter
    # (see charts.py's scatter_agents_households): with tract counts this
    # size, a per-point tooltip on the bulk cloud is noise, not signal.
    # Hover stays on the flagged/mismatch renderer below, which is sparse by
    # construction and is also where the actual validation signal lives.
    fig.scatter("x", "y", source=src, size=5, alpha=0.5,
                color=factor_cmap("status", palette=[STATUS_COLORS[s] for s in STATUS_ORDER],
                                   factors=STATUS_ORDER),
                legend_field="status")

    flagged = df.filter(pl.col("flagged"))
    if flagged.height:
        fsrc = ColumnDataSource(dict(
            x=flagged["declared_agents"].to_list(), y=flagged["reconstructed_agents"].to_list(),
            tract=flagged["census_tract_ID"].to_list(), status=flagged["status"].to_list(),
        ))
        fr = fig.scatter("x", "y", source=fsrc, size=9, fill_alpha=0,
                          line_color=FLAG_COLOR, line_width=2, legend_label="mismatch (flagged)")
        add_hover(fig, [fr], [("FLAGGED tract", "@tract"), ("status", "@status"),
                               ("declared", "@x{,}"), ("reconstructed", "@y{,}")])
    fig.legend.location = "top_left"
    fig.legend.click_policy = "hide"

    n_flag = flagged.height
    caption = (
        f'<p class="note">{n_flag:,} of {df.height:,} tracts show an agent-count mismatch '
        f"(expected: 0, agent-count rows are always equality regardless of status -- "
        f'PM-PROTO-003-B Sec.2){"." if n_flag == 0 else "; flagged in red above."}</p>'
    )
    return fig, caption


# ── 3.4 household-count reconstruction fidelity ─────────────────────────────

def household_fidelity_scatter(cfg, bucket_rows):
    label = cfg["short_label"]
    # Per PM-PROTO-003-B Sec.2: dwelling-count rows ARE status-conditioned --
    # valid: equality; population_over: reconstructed >= declared is the
    # constraint (so reconstructed < declared is the violation);
    # population_under: reconstructed <= declared is the constraint (so
    # reconstructed > declared is the violation). trivial_single/
    # trivial_singles_only tracts are forced allocations, not part of the
    # LP ladder at all (PM-PROTO-003-A/B Sec.1) -- treated as equality here,
    # same as valid, since a forced allocation has no slack to diverge with;
    # not explicitly specified in either brief, flagged as an assumption in
    # the run summary. See output_data.flag_household_tolerance.
    df = flag_household_tolerance(bucket_rows)

    src = ColumnDataSource(dict(
        x=df["declared"].to_list(), y=df["reconstructed"].to_list(),
        status=df["status"].to_list(), tract=df["census_tract_ID"].to_list(),
        bucket=df["bucket"].to_list(),
    ))
    lo = float(min(df["declared"].min(), df["reconstructed"].min()))
    hi = float(max(df["declared"].max(), df["reconstructed"].max()))
    fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL,
        title=f"{label} -- household-count reconstruction fidelity",
        x_axis_label="declared households/bucket (Input)",
        y_axis_label="reconstructed households/bucket (Output)",
    )
    fig.line([lo, hi], [lo, hi], line_dash="dashed", line_color=NORD["muted_text"],
              line_alpha=0.6, line_width=1.5)
    # No hover on the main cloud -- same reasoning as agent_fidelity_scatter
    # above, and worse here: this chart has 10x the points (one per tract
    # PER size bucket, ~61k for dynamo vs ~6.1k tracts).
    fig.scatter("x", "y", source=src, size=4, alpha=0.35,
                color=factor_cmap("status", palette=[STATUS_COLORS[s] for s in STATUS_ORDER],
                                   factors=STATUS_ORDER),
                legend_field="status")

    flagged_df = df.filter(pl.col("flagged"))
    if flagged_df.height:
        fsrc = ColumnDataSource(dict(
            x=flagged_df["declared"].to_list(), y=flagged_df["reconstructed"].to_list(),
            tract=flagged_df["census_tract_ID"].to_list(), status=flagged_df["status"].to_list(),
            bucket=flagged_df["bucket"].to_list(),
        ))
        fr = fig.scatter("x", "y", source=fsrc, size=8, fill_alpha=0,
                          line_color=FLAG_COLOR, line_width=2, legend_label="violation (flagged)")
        add_hover(fig, [fr], [("FLAGGED tract", "@tract"), ("bucket", "@bucket"),
                               ("status", "@status"), ("declared", "@x{,}"), ("reconstructed", "@y{,}")])
    fig.legend.location = "top_left"
    fig.legend.click_policy = "hide"

    n_flag = flagged_df.height
    caption = (
        f'<p class="note">{n_flag:,} of {df.height:,} (tract, size-bucket) pairs violate their '
        f"status's dwelling-count constraint (`valid`: equality; `population_over`: "
        f"reconstructed &ge; declared; `population_under`: reconstructed &le; declared -- "
        f'PM-PROTO-003-B Sec.2).</p>'
    )
    return fig, caption


# ── 3.5 solved-vs-declared household_conf probability ──────────────────────

def solved_vs_declared_probability(cfg, cfg_df, reconstruction):
    label = cfg["short_label"]
    d = solved_vs_declared_data(cfg_df, reconstruction)
    codes, xs, ys, mrs, confs, never_used = (
        d["codes"], d["x"], d["y"], d["macroregion"], d["household_conf"], d["never_used"])
    color_map = macroregion_colors(codes)

    src = ColumnDataSource(dict(x=xs, y=ys, macroregion=mrs, household_conf=confs))
    fig = new_figure(
        width=FIG_WIDTH, height=FIG_HEIGHT_TALL,
        title=f"{label} -- solved vs. declared household-type probability (log-log)",
        x_axis_type="log", y_axis_type="log",
        x_axis_label="declared probability (Input, prob_given_macroregion)",
        y_axis_label="solved probability (Output, observed share)",
    )
    lo = float(min(min(xs, default=1), min(ys, default=1)))
    hi = float(max(max(xs, default=1), max(ys, default=1)))
    fig.line([lo, hi], [lo, hi], line_dash="dashed", line_color=NORD["muted_text"],
              line_alpha=0.6, line_width=1.5, legend_label="y = x (perfect match)")
    r = fig.scatter("x", "y", source=src, size=5, alpha=0.5,
                     color=factor_cmap("macroregion", palette=[color_map[c] for c in codes], factors=codes))
    # printf formatter, not the bare numeral spec -- see charts.py's
    # rank_probability_layout for why: "{0.000e+0}" alone renders as a
    # literal "+0.00079", not scientific notation, for values this small.
    add_hover(fig, [r], [("household_conf", "@household_conf"), ("macroregion", "@macroregion"),
                          ("declared", "@x{%.3e}"), ("solved", "@y{%.3e}")],
              formatters={"@x": "printf", "@y": "printf"})
    fig.legend.location = "top_left"

    total_never_used = sum(never_used.values())
    # Two separate strings, not one -- a markdown table needs plain-markdown
    # parsing (blank-line-separated from surrounding HTML) to pick up
    # Marp's table CSS, while the intro sentence is meant to live inside a
    # `<p class="note">` wrapper like every other caption in this deck.
    # Concatenating both into a single string with a blank line in the
    # middle previously broke the *intro's* markdown: CommonMark treats a
    # `<p ...>`-opened block as raw HTML until the first blank line, so
    # `**bold**` before that line rendered literally while the table after
    # it (now outside the HTML block) rendered fine -- i.e. exactly
    # backwards from what the mixed string looked like it should do.
    note_html = (
        f'<p class="note"><strong>{total_never_used:,}</strong> catalog '
        f"(macroregion, household_conf) pairs had a declared probability but zero solved "
        f"occurrences (excluded above -- can't place on a log axis)"
        + (":</p>" if total_never_used else " -- every catalog composition was observed at "
           "least once in every macroregion.</p>")
    )
    # Only macroregions that actually have a nonzero count, not all of them:
    # dynamo has 21 macroregions, and a full table (all reading 0, in this
    # run) both overflows the slide's fixed height and says nothing a
    #21-times-repeated "0" doesn't already say via the note above.
    nonzero = {mr: n for mr, n in never_used.items() if n}
    table_md = (
        ("| Macroregion | Never-used compositions |\n|---|---:|\n"
         + "\n".join(f"| {mr} | {n:,} |" for mr, n in nonzero.items()))
        if nonzero else ""
    )
    return fig, note_html, table_md


# ── 3.6 extra-configs table ─────────────────────────────────────────────────

# Row/tract-list caps for extra_configs_md -- this table has no natural
# small bound the way the other stats tables do (dynamo minted 0 extra
# configs, so this path went unexercised; siesta minted 2,200, which ran
# off the bottom of a single fixed-height Marp slide with room to spare
# left over for maybe 15-20 -- confirmed by rendering to PNG and looking,
# same standard as every other layout fix in this deck). Capped, not
# paginated across however many slides 2,200 rows would take: this is an
# audit/spot-check table, not a headline result, so "first N of TOTAL" is
# the honest summary (same convention solve_summary_md's own missing_idx
# warning already uses), not a claim that the deck enumerates every one.
EXTRA_CONFIGS_MAX_ROWS = 15
EXTRA_CONFIGS_MAX_TRACTS_PER_ROW = 5


def extra_configs_md(output, reconstruction):
    extra_configs = output["metadata"]["extra_configs"]
    if not extra_configs:
        return "No extra configs were minted in this run (`metadata.extra_configs` is empty)."
    tracts_by_idx = reconstruction["extra_config_tracts"]
    n_total = len(extra_configs)
    shown = list(extra_configs.items())[:EXTRA_CONFIGS_MAX_ROWS]
    md = ""
    if n_total > len(shown):
        md += (f"Showing {len(shown)} of **{n_total:,}** extra configs minted "
               f"(sorted as returned by the output file, not by count or magnitude):\n\n")
    md += "| idx | composition | tract(s) |\n|---|---|---|\n"
    for idx, conf in shown:
        tracts = tracts_by_idx.get(idx, [])
        if not tracts:
            tract_list = "*(none found in output data)*"
        else:
            shown_tracts = ", ".join(f"`{t}`" for t in tracts[:EXTRA_CONFIGS_MAX_TRACTS_PER_ROW])
            extra = len(tracts) - EXTRA_CONFIGS_MAX_TRACTS_PER_ROW
            tract_list = shown_tracts + (f" *(+{extra:,} more)*" if extra > 0 else "")
        md += f"| {idx} | `{conf}` | {tract_list} |\n"
    return md


# ── national error triptych: age/sex pyramid error, gender+total error, ────
# ── household-size distribution (declared vs. solved) ──────────────────────
#
# Not one of RPM-002's numbered Sec.3 analyses -- added per user request, on
# top of the brief. All three panels roll every tract up to a single
# national total first (unlike Sec.3.3/3.4/3.5, which stay per-tract); the
# first two panels are relative error ((solved - declared) / declared),
# the third is a direct declared-vs-solved comparison (not an error), per
# the reference layout supplied with the request.

def national_error_triptych(cfg, schema, reconstruction):
    label = cfg["short_label"]
    err = national_error_data(cfg, schema, reconstruction)
    ages, male_err, female_err = err["ages"], err["male_err"], err["female_err"]
    # Listed Male-Female-Total: Bokeh's categorical axis renders the first
    # factor at the bottom, so this order (which national_error_data already
    # returns) puts Total at the top, matching the reference layout.
    cats, errs = err["cats"], err["errs"]
    colors = [SEX_COLORS["M"], SEX_COLORS["F"], NORD["muted_text"]]

    def symmetric_range(errors):
        # max(abs(min), abs(max)) * 1.05 -- exactly as specified, no added
        # floor. Each panel gets its own bound from its own values (a
        # matplotlib-style per-ax xlim, not one shared across panels):
        # panel 1's bound covers male+female together (one shared x-axis for
        # both bar series, same as any real pyramid); panel 2 gets its own,
        # separately, from its own three values.
        max_abs = max(abs(min(errors)), abs(max(errors)))
        # Guards a literal-zero-width range only (every value exactly 0,
        # i.e. a perfect reconstruction) -- Bokeh needs start != end. Not a
        # floor on real values: 1e-9 is far below anything this chart would
        # ever need to actually show.
        span = max(max_abs * 1.05, 1e-9)
        return Range1d(-span, span)

    pyramid_src = ColumnDataSource(dict(age=ages, male=male_err, female=female_err))
    pyramid_fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL, y_range=ages,
        x_range=symmetric_range(male_err + female_err),
        title=f"{label} -- national age pyramid relative error",
        x_axis_label="relative error (%) by gender", y_axis_label="age group",
    )
    pyramid_fig.add_layout(Span(location=0, dimension="height", line_color=NORD["axis"], line_width=1))
    r_m = pyramid_fig.hbar(y=dodge("age", -0.2, range=pyramid_fig.y_range), right="male", height=0.35,
                            source=pyramid_src, color=SEX_COLORS["M"], legend_label="Male")
    r_f = pyramid_fig.hbar(y=dodge("age", 0.2, range=pyramid_fig.y_range), right="female", height=0.35,
                            source=pyramid_src, color=SEX_COLORS["F"], legend_label="Female")
    # 6 decimals, not 1: with no floor on the axis span, a near-perfect
    # solve (this run: ~1e-4 % at most, and both panel-2 values below run
    # closer to 2-4e-5 %) means the visible range can be a few
    # thousandths of a percent wide or less -- even 4 decimals still
    # rounded real, nonzero values to a flat "0.0000%" here.
    pyramid_fig.xaxis.formatter = PrintfTickFormatter(format="%.6f%%")
    # 6-decimal labels are wide ("-0.000080%"); left at Bokeh's default tick
    # count this chart's 460px width crowded 9+ of them into an unreadable
    # smear. 4 fits comfortably regardless of how wide the labels end up.
    pyramid_fig.xaxis.ticker = BasicTicker(desired_num_ticks=4)
    # printf/%.3e, not the bare numeral spec -- same reason as the rank
    # chart and Sec.3.5's probability scatter: a fixed decimal count can't
    # represent values spanning this many orders of magnitude (exactly 0 up
    # to ~1e-4 %) without either flattening the small ones to "0.0000%" or
    # cluttering the larger ones with trailing zeros.
    add_hover(pyramid_fig, [r_m, r_f], [("age group", "@age"),
                                          ("male error", "@male{%.3e}%"), ("female error", "@female{%.3e}%")],
              formatters={"@male": "printf", "@female": "printf"})
    # top_left, not bottom_right: the y_range's first-listed category
    # ("child", per population_pyramid_age_order) renders at the bottom of
    # a categorical axis, so a bottom-anchored legend sits right on top of
    # that row's bar and the x-axis tick labels below it, clipping both --
    # confirmed from the reported screenshot, reproducible regardless of
    # how small the bars themselves are since it's a fixed-pixel overlap,
    # not a data-driven one.
    pyramid_fig.legend.location = "top_left"

    gender_src = ColumnDataSource(dict(category=cats, error=errs, color=colors))
    gender_fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL // 2 - 15, y_range=cats,
        x_range=symmetric_range(errs),
        title=f"{label} -- total error by gender & population",
        x_axis_label="relative error (%)",
    )
    gender_fig.add_layout(Span(location=0, dimension="height", line_color=NORD["axis"], line_width=1))
    r_g = gender_fig.hbar(y="category", right="error", height=0.6, source=gender_src, color="color")
    gender_fig.xaxis.formatter = PrintfTickFormatter(format="%.6f%%")
    gender_fig.xaxis.ticker = BasicTicker(desired_num_ticks=4)
    add_hover(gender_fig, [r_g], [("category", "@category"), ("relative error", "@error{%.3e}%")],
              formatters={"@error": "printf"})

    # -- panel 3: household-size distribution, declared vs. solved (not an
    #    error -- a direct comparison, per the reference layout) --
    hh_data = national_household_size_data(schema, reconstruction)
    sizes, d_pct, r_pct = hh_data["sizes"], hh_data["declared_pct"], hh_data["solved_pct"]
    hh_src = ColumnDataSource(dict(size=sizes, declared_pct=d_pct, solved_pct=r_pct))
    hh_fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL // 2 - 15, x_range=sizes,
        title=f"{label} -- household size distribution",
        x_axis_label="household size", y_axis_label="% of households",
    )
    r_real = hh_fig.vbar(x=dodge("size", -0.17, range=hh_fig.x_range), top="declared_pct", width=0.32,
                          source=hh_src, color="#4682B4", legend_label="Real")
    r_synth = hh_fig.vbar(x=dodge("size", 0.17, range=hh_fig.x_range), top="solved_pct", width=0.32,
                           source=hh_src, color="#E55934", legend_label="Synthetic")
    hh_fig.yaxis.formatter = PrintfTickFormatter(format="%.0f%%")
    add_hover(hh_fig, [r_real, r_synth], [("size", "@size"),
                                            ("real", "@declared_pct{0.0}%"), ("synthetic", "@solved_pct{0.0}%")])
    hh_fig.legend.location = "top_right"

    return row(pyramid_fig, column(gender_fig, hh_fig))


# ── solved-vs-declared probability, ranked by Input order ──────────────────
#
# Not one of RPM-002's numbered Sec.3 analyses -- added per user request.
# Deliberately mirrors charts.rank_probability_layout (Input report) rather
# than re-deriving its own rank: the rank axis here is the *declared*
# dense-rank from the Input catalog (same rule: ties share a rank, broken
# deterministically by household_conf string), so this chart is directly
# comparable, point-for-point on the x-axis, with the Input report's own
# rank chart -- re-ranking by solved probability instead would answer a
# different question (rearranging the story of "how well the solve tracked
# the declared shape" into one about relative solved-frequency, which the
# user did not ask for).

def solved_rank_probability_layout(cfg, cfg_df, reconstruction):
    label = cfg["short_label"]
    d = solved_rank_probability_data(cfg_df, reconstruction)
    codes, per_mr, all_g = d["codes"], d["per_mr"], d["all"]

    sources = {
        code: ColumnDataSource(dict(
            rank=g["rank"].to_list(), declared=g["prob_given_macroregion"].to_list(),
            household_conf=g["household_conf"].to_list(), solved=g["solved"].to_list(),
        ))
        for code, g in per_mr.items()
    }
    sources["All"] = ColumnDataSource(dict(
        rank=all_g["rank"].to_list(), declared=all_g["probability"].to_list(),
        household_conf=all_g["household_conf"].to_list(), solved=all_g["solved"].to_list(),
    ))

    display = ColumnDataSource(dict(sources["All"].data))

    fig = new_figure(
        width=780,
        title=f"{label} -- solved vs. declared household-type probability, by Input rank",
        x_axis_label="rank (dense, descending declared probability -- Input order)",
        y_axis_label="probability", x_axis_type="log", y_axis_type="log",
    )
    # Color always means the same thing (declared vs. solved) across every
    # macroregion selection, so -- unlike the Input rank chart, where color
    # tracks the selected macroregion -- these two stay fixed; only the
    # underlying data changes when the selector changes.
    # declared_line is drawn wider than solved_line and first, so when the
    # two nearly coincide (this run: they do, almost everywhere -- the
    # solve tracks the declared shape closely) a visible sliver of it still
    # shows past solved_line's edges, instead of being fully painted over
    # and looking like it isn't there at all.
    declared_line = fig.line("rank", "declared", source=display, color=ALL_LINE_COLOR,
                              line_width=4, legend_label="declared (Input)")
    solved_line = fig.line("rank", "solved", source=display, color=NORD["accent"],
                            line_width=2, legend_label="solved (Output)")
    fig.scatter("rank", "solved", source=display, size=4, color=NORD["accent"], alpha=0.6)
    # vline hover on the declared line only, same fix as the Input rank
    # chart's mismatch bug -- a plain circular hit target on a dense/tied
    # log-log curve produces an anchor that isn't under the cursor; vline
    # resolves to the nearest rank regardless. Both series share `display`,
    # so one hover on `declared_line`'s index reads `solved` at that same
    # index for free -- no second HoverTool needed.
    add_hover(fig, [declared_line],
              [("household_conf", "@household_conf"), ("declared", "@declared{%.3e}"),
               ("solved", "@solved{%.3e}")],
              mode="vline", formatters={"@declared": "printf", "@solved": "printf"})
    fig.legend.location = "top_right"

    options = ["All"] + codes
    select = Select(title="Macroregion", value="All", options=options, width=160)
    select.styles = {"color-scheme": "light"}  # see charts.rank_probability_layout for why
    callback = CustomJS(args=dict(sources=sources, display=display), code="""
        display.data = Object.assign({}, sources[cb_obj.value].data);
        display.change.emit();
    """)
    select.js_on_change("value", callback)

    sidebar = column(select, width=150, height=FIG_HEIGHT, margin=(30, 10, 10, 10), sizing_mode="fixed")
    return row(sidebar, fig)


# ── fitted vs. ground truth: agents by age/gender, per tract ───────────────
#
# Not one of RPM-002's numbered Sec.3 analyses -- added per user request. The
# household-by-size equivalent the user also asked for is Sec.3.4
# (household_fidelity_scatter) exactly as it already stands -- same
# (tract, bucket)-pair granularity, same declared-vs-reconstructed framing --
# so it isn't reimplemented here; see the response accompanying this change.

def agent_fitted_scatter(cfg, agent_rows):
    label = cfg["short_label"]
    # Same rule as Sec.3.3: agent-count rows are always equality regardless
    # of status (PM-PROTO-003-B Sec.2) -- see this module's docstring.
    df = flag_equality(agent_rows, "declared", "reconstructed")

    src = ColumnDataSource(dict(
        x=df["declared"].to_list(), y=df["reconstructed"].to_list(),
        status=df["status"].to_list(), tract=df["census_tract_ID"].to_list(),
        agent_column=df["agent_column"].to_list(),
    ))
    lo = float(min(df["declared"].min(), df["reconstructed"].min()))
    hi = float(max(df["declared"].max(), df["reconstructed"].max()))
    fig = new_figure(
        width=FIG_WIDTH_HALF, height=FIG_HEIGHT_TALL,
        title=f"{label} -- agents by age/gender: fitted vs. ground truth",
        x_axis_label="ground truth agents/column (Input)",
        y_axis_label="fitted agents/column (Output)",
    )
    fig.line([lo, hi], [lo, hi], line_dash="dashed", line_color=NORD["muted_text"],
              line_alpha=0.6, line_width=1.5)
    # No hover on the main cloud -- same reasoning as agent_fidelity_scatter/
    # household_fidelity_scatter (charts this dense produce dozens-way
    # tooltip ties on this codebase's real data; see those functions).
    fig.scatter("x", "y", source=src, size=4, alpha=0.35,
                color=factor_cmap("status", palette=[STATUS_COLORS[s] for s in STATUS_ORDER],
                                   factors=STATUS_ORDER),
                legend_field="status")

    flagged = df.filter(pl.col("flagged"))
    if flagged.height:
        fsrc = ColumnDataSource(dict(
            x=flagged["declared"].to_list(), y=flagged["reconstructed"].to_list(),
            tract=flagged["census_tract_ID"].to_list(), status=flagged["status"].to_list(),
            agent_column=flagged["agent_column"].to_list(),
        ))
        fr = fig.scatter("x", "y", source=fsrc, size=8, fill_alpha=0,
                          line_color=FLAG_COLOR, line_width=2, legend_label="mismatch (flagged)")
        add_hover(fig, [fr], [("FLAGGED tract", "@tract"), ("agent column", "@agent_column"),
                               ("status", "@status"), ("declared", "@x{,}"), ("reconstructed", "@y{,}")])
    fig.legend.location = "top_left"
    fig.legend.click_policy = "hide"

    n_flag = flagged.height
    caption = (
        f'<p class="note">{n_flag:,} of {df.height:,} (tract, agent-column) pairs show a mismatch '
        f"(expected: 0, agent-count rows are always equality regardless of status -- "
        f'PM-PROTO-003-B Sec.2){"." if n_flag == 0 else "; flagged in red above."}</p>'
    )
    return fig, caption


# ── stats tables for the PDF deck (RPM-003 Part B addition, on request) ────
# ── mirroring an existing external reporting pipeline's per-chart metrics ──

def error_stats_md(stats, unit="", real_label="Real total", synth_label="Synthetic total"):
    """Markdown table for an output_data.error_stats() result."""
    lines = ["| Metric | Value |", "|---|---:|"]
    lines.append(f"| {real_label} | {stats['total_declared']:,.0f}{unit} |")
    lines.append(f"| {synth_label} | {stats['total_reconstructed']:,.0f}{unit} |")
    lines.append(f"| Absolute difference | {stats['abs_diff']:+,.0f}{unit} |")
    lines.append(f"| Relative error | {stats['relative_error_pct']:+.4f}% |")
    lines.append(f"| MAPE (mean abs % error, {stats['n_bins']:,} bins) | {stats['mape_pct']:.4f}% |")
    lines.append(f"| MAE (mean abs error) | {stats['mae']:,.2f}{unit} |")
    lines.append(f"| RMSE (root mean sq error) | {stats['rmse']:,.2f}{unit} |")
    max_label = f" ({stats['max_abs_error_label']})" if stats.get("max_abs_error_label") else ""
    lines.append(f"| Max abs % error, any bin{max_label} | {stats['max_abs_error_pct']:.4f}% |")
    if stats["n_excluded_zero_declared"]:
        lines.append(f"| Bins excluded from %-metrics (declared = 0) | {stats['n_excluded_zero_declared']:,} |")
    return "\n".join(lines) + "\n"


def _error_breakdown_rows_md(rows, bin_label="Bin"):
    lines = [f"| {bin_label} | Real | Synthetic | Diff | % Error |", "|---|---:|---:|---:|---:|"]
    for row in rows:
        pct = f"{row['pct_err']:+.2f}%" if row["pct_err"] is not None else "n/a"
        lines.append(f"| {row['label']} | {row['declared']:,.0f} | {row['reconstructed']:,.0f} | "
                     f"{row['diff']:+,.0f} | {pct} |")
    return "\n".join(lines) + "\n"


def error_breakdown_md(stats, bin_label="Bin"):
    """Per-bin markdown table for an error_stats(..., include_breakdown=True)
    result. Returns "" if no breakdown was computed (large-N callers skip it
    on purpose -- see error_stats's docstring)."""
    if "rows" not in stats:
        return ""
    return _error_breakdown_rows_md(stats["rows"], bin_label)


# Rows-per-slide fixed at the same 12 used for solved_rank_stats_md's own
# pagination (build_full_report_pdf.py) -- chosen empirically for this
# deck's slide height/font size, not derived from either table's column
# count.
BREAKDOWN_ROWS_PER_SLIDE = 12


def error_breakdown_md_pages(stats, bin_label="Bin", rows_per_page=BREAKDOWN_ROWS_PER_SLIDE):
    """Same table as error_breakdown_md(), split into as many page-sized
    markdown strings as it takes to fit. A single error_breakdown_md() call
    only ever fit dynamo's own breakdowns by accident (<=10 rows, agent
    columns or household sizes both) -- siesta's 32 agent columns overflowed
    straight off the bottom of a fixed-height Marp slide (confirmed by
    rendering to PNG and looking, same standard as every other layout fix in
    this deck; Marp doesn't auto-paginate, it clips). Returns [] if no
    breakdown was computed."""
    if "rows" not in stats:
        return []
    rows = stats["rows"]
    return [_error_breakdown_rows_md(rows[i:i + rows_per_page], bin_label)
            for i in range(0, len(rows), rows_per_page)]


def solved_rank_stats_md(rows):
    """Markdown table for output_data.solved_rank_probability_stats() --
    one row per macroregion (+ "All"), for the "household-type probability
    vs. Input rank" chart. No household_conf label on the max-error column
    (unlike error_breakdown_md): those strings are pipe-joined agent tokens
    and can run long enough to blow out this table's column widths across
    ~20 macroregion rows, where error_breakdown_md's few-row tables have
    room to spare.

    Pearson r and Spearman rho both correlate the *raw* declared/solved
    probability pair, not the log10 of them (see _log_error_stats's own
    docstring) -- Log MAE is what carries the log-scale read on the fit."""
    lines = [
        "| Macroregion | Compositions | Solved | Never solved | Log MAE (decades) | "
        "Pearson r | Spearman &rho; | Max log10 error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        log_mae = f"{row['log_mae']:.4f}" if row["log_mae"] is not None else "n/a"
        pr = f"{row['pearson_r']:.4f}" if row["pearson_r"] is not None else "n/a"
        sr = f"{row['spearman_rho']:.4f}" if row["spearman_rho"] is not None else "n/a"
        max_err = f"{row['max_log_error']:.4f}" if row["max_log_error"] is not None else "n/a"
        lines.append(f"| {row['macroregion']} | {row['n_bins']:,} | {row['n_solved']:,} | "
                     f"{row['n_never_solved']:,} | {log_mae} | {pr} | {sr} | {max_err} |")
    return "\n".join(lines) + "\n"
