"""
Matplotlib static chart builders for the PDF deck (RPM-003 Part B) -- one
function per interactive chart in charts.py/output_charts.py, each consuming
the exact same shared data-prep (data.py/output_data.py) those Bokeh
builders use. Every function here saves a PNG and returns its path (or a
list of paths, for the two small-multiples rank grids) rather than a figure
object, since the PDF assembly embeds images, not live objects.

Per-item static adaptations from the interactive versions (RPM-003 Sec.3):
- Hover-tooltip scatters -> plain scatter, colored by macroregion/status,
  legend outside the axes (or omitted with a caption note, past a legend
  size this codebase already treats as unreadable -- see
  charts.scatter_agents_households's own `show_legend = len(codes) <= 8`;
  mirrored here for the same reason, not re-litigated per chart).
- Both macroregion-selector rank-probability layouts -> a small-multiples
  grid, one subplot per macroregion, log-y, with the national "All" curve
  drawn as a dashed reference line in every panel. Paginated at
  PANELS_PER_PAGE per image.
- Everything else (entity list, area/config counts, solve summary,
  extra-configs table) is already plain markdown -- charts.py's/
  output_charts.py's own functions are reused as-is for those, nothing
  needed in this module.
"""

from pathlib import Path

import numpy as np
from matplotlib.patches import Patch

import data as data_mod
import output_data as output_data_mod
from mpl_style import DPI, new_axes, save
from palette import LIGHT, SEX_COLORS, category_colors, macroregion_colors, ramp_sample

LEGEND_MAX_CODES = 8  # mirrors charts.py's own show_legend threshold

# 4x2, not 4x3: a 3-row page's baked-in image height (~750px) overflows the
# slide's fixed vertical budget -- confirmed directly, the third row's tick
# labels were clipped off the bottom of the rendered PDF page. A 2-row page
# (~500px) fits with margin to spare; verified on both dynamo grid decks.
PANELS_PER_PAGE = 8

# Target on-slide pixel widths, matching charts.py's own FIG_WIDTH_HALF/
# FIG_WIDTH conventions -- baked directly into each figure's `figsize`
# (figsize_in = px / DPI) rather than resized after the fact via CSS/HTML
# `<img style="width:...">`. That was the first approach tried here; Marp's
# PDF pipeline silently drops (or never applies) an inline `style` attribute
# on an embedded `<img>`, so every image rendered at its raw pixel size
# regardless of the attribute -- confirmed by inspecting the generated
# markdown (the attribute was present and well-formed) against the rendered
# PDF (full native size regardless). Sizing the source PNG correctly upstream
# sidesteps that entirely and needs no reliance on Marp's HTML handling.
TWO_COL_PX = 460
FULL_PX = 1000
GRID_PX = 1150


def _figsize(width_px, aspect_w_h):
    """(width_in, height_in) for a target on-slide pixel width and an
    aspect ratio (width/height, matching the chart's own proportions)."""
    w_in = width_px / DPI
    return (w_in, w_in / aspect_w_h)


def _figsize_by_height(height_px, aspect_w_h):
    """Same as _figsize(), but pins HEIGHT instead of width -- needed for
    Sweden's own tall/narrow aspect ratio (~0.425 width/height): pinning
    width to TWO_COL_PX the way every other chart in this module does would
    let the height float to whatever the aspect ratio demands, which for
    this shape is over 1000px on a 720px-tall slide (confirmed directly, an
    earlier version of the DeSO map rendered cut off at the bottom -- Marp
    doesn't auto-paginate, it clips)."""
    h_in = height_px / DPI
    return (h_in * aspect_w_h, h_in)


def _legend_note(n_codes):
    return (f"({n_codes} macroregions -- legend omitted past {LEGEND_MAX_CODES}, "
            f"colored for grouping/continuity only)")


# ── Input Sec.3.3: population pyramid + household-size bar ─────────────────

def population_pyramid_mpl(cfg, ct, schema, path):
    label = cfg["short_label"]
    d = data_mod.population_pyramid_data(cfg, ct, schema)
    fig, ax = new_axes(_figsize(TWO_COL_PX, 1.0))
    y = np.arange(len(d["labels"]))
    ax.barh(y, d["male_pct"], height=0.6, color=SEX_COLORS["M"], label="male")
    ax.barh(y, d["female_pct"], height=0.6, color=SEX_COLORS["F"], label="female")
    ax.axvline(0, color=LIGHT["axis"], linewidth=1)
    ax.set_yticks(y, d["labels"])
    ax.set_xlabel("% of population")
    ax.set_ylabel("age group")
    ax.set_title(f"{label} -- population pyramid")
    ax.legend(loc="lower right")
    save(fig, path)
    return path


def household_size_bar_mpl(cfg, ct, schema, path):
    label = cfg["short_label"]
    d = data_mod.household_size_data(ct, schema)
    colors = ramp_sample(len(d["sizes"]))
    fig, ax = new_axes(_figsize(TWO_COL_PX, 1.0))
    ax.bar(d["sizes"], d["pct"], color=colors)
    ax.set_xlabel("household size")
    ax.set_ylabel("% of households")
    ax.set_title(f"{label} -- households by size")
    save(fig, path)
    return path


# ── Input Sec.3.4: agents-vs-households scatter + population balance ───────

def scatter_agents_households_mpl(cfg, ct_use, schema, codes, color_map, path):
    label = cfg["short_label"]
    d = data_mod.agents_households_data(cfg, ct_use, schema)
    x, y, mr = d["x"], d["y"], d["macroregion"]
    fig, ax = new_axes(_figsize(TWO_COL_PX, 1.0))
    show_legend = len(codes) <= LEGEND_MAX_CODES
    for code in codes:
        mask = mr == code
        ax.scatter(x[mask], y[mask], s=6, alpha=0.5, color=color_map[code],
                   label=code if show_legend else None)
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color=LIGHT["muted_text"], alpha=0.6,
            linewidth=1.2, label="y = x" if show_legend else None)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("agents (sum over agent columns)")
    # Capacity (Sigma count * size), not raw household count -- see
    # data.agents_households_data's own docstring for why.
    ax.set_ylabel("household capacity (sum count x size)")
    ax.set_title(f"{label} -- agents vs. household capacity per tract (log-log)")
    caption = None
    if show_legend:
        ax.legend(loc="upper left", fontsize=5, ncol=2)
    else:
        # The note lives in the slide caption, not drawn inside the axes:
        # at TWO_COL_PX (460px/2.3in) width, in-plot annotation text this
        # long was itself overflowing the canvas -- same class of problem
        # as the title/tick-label overflow fixed elsewhere in this module,
        # simplest to just not put long text in a canvas this narrow.
        caption = _legend_note(len(codes))
    save(fig, path)
    return path, caption


def population_balance_bar_mpl(cfg, ct_use, schema, codes, color_map, path):
    label = cfg["short_label"]
    counts = data_mod.population_balance_data(cfg, ct_use, schema)
    order = data_mod.BALANCE_ORDER
    show_legend = len(codes) <= LEGEND_MAX_CODES
    fig, ax = new_axes(_figsize(TWO_COL_PX, 1.0))
    bottom = np.zeros(len(order))
    x = np.arange(len(order))
    for code in codes:
        vals = np.array([counts.get((t, code), 0) for t in order], dtype=float)
        ax.bar(x, vals, bottom=bottom, color=color_map[code], width=0.6,
               label=code if show_legend else None)
        bottom += vals
    ax.set_xticks(x, order, rotation=20, ha="right")
    ax.set_xlabel("typology (agents vs. household capacity)")
    ax.set_ylabel("number of census tracts")
    ax.set_title(f"{label} -- tract population balance")
    caption = None
    if show_legend:
        ax.legend(loc="upper left", fontsize=5, ncol=2)
    else:
        caption = _legend_note(len(codes))  # see scatter_agents_households_mpl
    save(fig, path)
    return path, caption


# ── Input Sec.3.5 / Output "by Input rank": small-multiples rank grids ─────

def _paginate(codes, per_page=PANELS_PER_PAGE):
    return [codes[i:i + per_page] for i in range(0, len(codes), per_page)]


# Grid panels keep a ~1.15:1 (width:height) aspect per subplot; total grid
# width is pinned to GRID_PX regardless of the (always-4) column count, so
# every rank-grid page ends up the same on-slide size no matter how many
# rows the last page happens to have.
_GRID_NCOLS = 4
_GRID_COL_IN = (GRID_PX / DPI) / _GRID_NCOLS
_GRID_ROW_IN = _GRID_COL_IN / (3.0 / 2.6)


def rank_probability_grid_mpl(cfg, cfg_df, schema, out_dir, base_name):
    """Small-multiples replacement for charts.rank_probability_layout's
    macroregion Select: one subplot per macroregion, the "All" curve drawn
    as a dashed reference in every panel (resolved decision, RPM-003 Sec.3
    -- not re-litigated here). Returns a list of saved page paths."""
    label = cfg["short_label"]
    d = data_mod.rank_probability_data(cfg_df)
    codes, per_mr, all_g = d["codes"], d["per_mr"], d["all"]
    pages = _paginate(codes)
    paths = []
    for page_i, page_codes in enumerate(pages):
        ncols = _GRID_NCOLS
        nrows = -(-len(page_codes) // ncols)  # ceil
        fig, axes = new_axes((_GRID_COL_IN * ncols, _GRID_ROW_IN * nrows), nrows=nrows, ncols=ncols, squeeze=False)
        axes_flat = axes.flatten()
        for i, code in enumerate(page_codes):
            ax = axes_flat[i]
            ax.plot(all_g["rank"].to_list(), all_g["probability"].to_list(),
                    linestyle="--", color=LIGHT["muted_text"], alpha=0.7, linewidth=1, label="All")
            g = per_mr[code]
            ax.plot(g["rank"].to_list(), g["prob_given_macroregion"].to_list(),
                    color=LIGHT["text"], linewidth=1.5, label=code)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"macroregion {code}", fontsize=9)
            ax.tick_params(labelsize=6)
        for ax in axes_flat[len(page_codes):]:
            ax.axis("off")
        # No fig.suptitle() here -- the slide's own markdown heading already
        # carries this exact text (including the page number), and the
        # composite string was long enough to run off both edges of the
        # image at a width that fits every other line in it fine.
        fig.text(0.5, 0.01, "rank (dense, descending probability, log-log) -- dashed: national \"All\"",
                  ha="center", color=LIGHT["muted_text"], fontsize=8)
        path = Path(out_dir) / f"{base_name}_rank_p{page_i + 1}.png"
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        save(fig, path, tight_layout=False)
        paths.append(path)
    return paths


# ── Output: national + per-macroregion declared-vs-solved RANK plots ───────
#
# Redesigned on request: was one small-multiples grid, every panel carrying
# its own dashed national "All" reference line; now split into (1) a single
# full-page national plot (national_rank_probability_mpl, its own slide) and
# (2) this grid with the national reference dropped -- the national line
# doesn't need repeating 21 times when it has its own dedicated page right
# before this one. Ground truth/synthetic recolored to a fixed, consistent
# pair (steelblue/crimson, reusing this deck's own established hexes --
# #4682B4 already used for "Real" in national_error_triptych_mpl, #dc143c
# already used for female/brand accent) so the same two colors mean the same
# two things everywhere in this chart family, in both the new national plot
# and this grid. Rank order in every panel (national and per-region) is the
# GROUND TRUTH's own dense rank -- data.rank_probability_data's per-
# macroregion/"All" ranking was already declared-probability-based before
# this change (each region ranked by its OWN declared probability, "All" by
# the national declared probability); this request confirms/keeps that
# convention, not a switch to ranking by the synthetic curve.
RANK_STEELBLUE = "#4682B4"
RANK_CRIMSON = "#dc143c"


def national_rank_probability_mpl(cfg, cfg_df, reconstruction, path):
    """Single full-page chart: national ground truth (declared, steelblue)
    vs. synthetic (solved, crimson) household-type probability, in national
    ground-truth dense-rank order -- the "big" companion to
    solved_rank_probability_grid_mpl's per-macroregion small multiples,
    split onto its own slide so the national picture isn't just a dashed
    reference line buried in ~20 tiny panels."""
    label = cfg["short_label"]
    d = output_data_mod.solved_rank_probability_data(cfg_df, reconstruction)
    all_g = d["all"]
    fig, ax = new_axes(_figsize(FULL_PX, 2.3))
    # Thin + alpha=0.4, not the solid full-weight line first tried: at full
    # opacity crimson fully occluded steelblue wherever the two curves
    # nearly coincide (confirmed directly -- the fit is close enough almost
    # everywhere that the underlying line was invisible), which is most of
    # this chart's actual point (showing HOW close, not just THAT it's
    # close). Translucent lines let both colors show through and blend
    # where they overlap, so a genuine gap between them still reads clearly.
    ax.plot(all_g["rank"].to_list(), all_g["probability"].to_list(),
            color=RANK_STEELBLUE, linewidth=0.9, alpha=0.4, label="ground truth (declared)")
    ax.plot(all_g["rank"].to_list(), all_g["solved"].to_list(),
            color=RANK_CRIMSON, linewidth=0.9, alpha=0.4, label="synthetic (solved)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rank (dense, by national ground-truth probability, log)")
    ax.set_ylabel("probability (log)")
    ax.set_title(f"{label} -- national household-type probability vs. ground-truth rank")
    ax.legend(loc="upper right", fontsize=6)
    save(fig, path)
    return path


def solved_rank_probability_grid_mpl(cfg, cfg_df, reconstruction, out_dir, base_name):
    """Small-multiples grid, one panel per macroregion: ground truth
    (declared, steelblue) vs. synthetic (solved, crimson), each macroregion
    in its OWN ground-truth dense-rank order -- see this section's own
    module comment above for the national-reference/coloring/ranking
    changes made here on request. Returns saved page paths."""
    label = cfg["short_label"]
    d = output_data_mod.solved_rank_probability_data(cfg_df, reconstruction)
    codes, per_mr = d["codes"], d["per_mr"]
    pages = _paginate(codes)
    paths = []
    for page_i, page_codes in enumerate(pages):
        ncols = _GRID_NCOLS
        nrows = -(-len(page_codes) // ncols)
        fig, axes = new_axes((_GRID_COL_IN * ncols, _GRID_ROW_IN * nrows), nrows=nrows, ncols=ncols, squeeze=False)
        axes_flat = axes.flatten()
        for i, code in enumerate(page_codes):
            ax = axes_flat[i]
            g = per_mr[code]
            # Thin + alpha=0.4 -- see national_rank_probability_mpl's own
            # comment on why (crimson occluding steelblue wherever the fit
            # is close, which was most of every panel).
            ax.plot(g["rank"].to_list(), g["prob_given_macroregion"].to_list(),
                    color=RANK_STEELBLUE, linewidth=0.8, alpha=0.4, label="ground truth")
            ax.plot(g["rank"].to_list(), g["solved"].to_list(),
                    color=RANK_CRIMSON, linewidth=0.8, alpha=0.4, label="synthetic")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"macroregion {code}", fontsize=9)
            ax.tick_params(labelsize=6)
        for ax in axes_flat[len(page_codes):]:
            ax.axis("off")
        # No fig.suptitle() -- see rank_probability_grid_mpl for why.
        fig.text(0.5, 0.01,
                  "rank (per-macroregion ground-truth order, log-log) -- steelblue: ground truth, crimson: synthetic",
                  ha="center", color=LIGHT["muted_text"], fontsize=8)
        path = Path(out_dir) / f"{base_name}_solved_rank_p{page_i + 1}.png"
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        save(fig, path, tight_layout=False)
        paths.append(path)
    return paths


# ── Output Sec.3.2: status breakdown ────────────────────────────────────────

def status_breakdown_bar_mpl(cfg, output, path):
    from output_charts import STATUS_COLORS, STATUS_ORDER
    label = cfg["short_label"]
    statuses = [e["status"] for e in output["data"].values()]
    total = len(statuses)
    counts = {s: statuses.count(s) for s in STATUS_ORDER}
    present = [s for s in STATUS_ORDER if counts[s] > 0]
    fig, ax = new_axes(_figsize(FULL_PX, 2.3))  # see solved_vs_declared_probability_mpl for why
    ax.bar(present, [counts[s] for s in present], color=[STATUS_COLORS[s] for s in present])
    ax.set_xlabel("status")
    ax.set_ylabel("number of tracts")
    ax.set_title(f"{label} -- output status breakdown")
    dominant = max(present, key=lambda s: counts[s])
    caption = (f"By status: " + ", ".join(f"{s} {counts[s]:,} ({100*counts[s]/total:.1f}%)" for s in present)
               + f". Dominant: {dominant} at {100*counts[dominant]/total:.1f}% of {total:,} tracts.")
    save(fig, path)
    return path, caption


# ── national error triptych ─────────────────────────────────────────────────

def national_error_triptych_mpl(cfg, schema, reconstruction, out_dir, base_name):
    """Same three-panel layout as output_charts.national_error_triptych, one
    PNG per panel (simpler to lay out on a Marp slide as a 2-col + stacked
    grid via markdown than a single composite matplotlib figure)."""
    label = cfg["short_label"]
    err = output_data_mod.national_error_data(cfg, schema, reconstruction)
    ages, male_err, female_err = err["ages"], err["male_err"], err["female_err"]
    cats, errs = err["cats"], err["errs"]

    def symmetric_span(values):
        max_abs = max(abs(min(values)), abs(max(values)))
        return max(max_abs * 1.05, 1e-9)

    span1 = symmetric_span(male_err + female_err)
    fig1, ax1 = new_axes(_figsize(TWO_COL_PX, 1.0))
    y = np.arange(len(ages))
    ax1.barh(y - 0.18, male_err, height=0.32, color=SEX_COLORS["M"], label="Male")
    ax1.barh(y + 0.18, female_err, height=0.32, color=SEX_COLORS["F"], label="Female")
    ax1.axvline(0, color=LIGHT["axis"], linewidth=1)
    ax1.set_xlim(-span1, span1)
    ax1.set_yticks(y, ages)
    ax1.set_xlabel("relative error (%) by gender")
    ax1.set_ylabel("age group")
    ax1.set_title(f"{label} -- national age pyramid relative error")
    ax1.legend(loc="upper left", fontsize=5.5)
    p1 = Path(out_dir) / f"{base_name}_triptych_pyramid.png"
    save(fig1, p1)

    span2 = symmetric_span(errs)
    colors2 = [SEX_COLORS["M"], SEX_COLORS["F"], LIGHT["muted_text"]]
    fig2, ax2 = new_axes(_figsize(TWO_COL_PX, 2.0))
    y2 = np.arange(len(cats))
    ax2.barh(y2, errs, color=colors2, height=0.6)
    ax2.axvline(0, color=LIGHT["axis"], linewidth=1)
    ax2.set_xlim(-span2, span2)
    ax2.set_yticks(y2, cats)
    ax2.set_xlabel("relative error (%)")
    ax2.set_title(f"{label} -- total error by gender & population")
    p2 = Path(out_dir) / f"{base_name}_triptych_gender.png"
    save(fig2, p2)

    hh = output_data_mod.national_household_size_data(schema, reconstruction)
    fig3, ax3 = new_axes(_figsize(TWO_COL_PX, 2.0))
    xw = np.arange(len(hh["sizes"]))
    ax3.bar(xw - 0.17, hh["declared_pct"], width=0.32, color="#4682B4", label="Real")
    ax3.bar(xw + 0.17, hh["solved_pct"], width=0.32, color="#E55934", label="Synthetic")
    ax3.set_xticks(xw, hh["sizes"])
    ax3.set_xlabel("household size")
    ax3.set_ylabel("% of households")
    ax3.set_title(f"{label} -- household size distribution")
    ax3.legend(loc="upper right", fontsize=5.5)
    p3 = Path(out_dir) / f"{base_name}_triptych_household.png"
    save(fig3, p3)

    return p1, p2, p3


# ── reconstruction fidelity scatters (Output Sec.3.3/3.4, and the ──────────
# ── per-tract fitted-vs-ground-truth pairing) ───────────────────────────────

def _fidelity_scatter_mpl(label, title, xlabel, ylabel, x, y, status, flagged, path):
    from output_charts import STATUS_COLORS, STATUS_ORDER, FLAG_COLOR
    fig, ax = new_axes(_figsize(TWO_COL_PX, 1.0))
    status_arr = np.array(status)
    for s in STATUS_ORDER:
        mask = status_arr == s
        if mask.any():
            ax.scatter(x[mask], y[mask], s=6, alpha=0.4, color=STATUS_COLORS[s], label=s)
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color=LIGHT["muted_text"], alpha=0.6, linewidth=1.2)
    flagged_arr = np.array(flagged)
    if flagged_arr.any():
        ax.scatter(x[flagged_arr], y[flagged_arr], s=40, facecolors="none",
                   edgecolors=FLAG_COLOR, linewidths=1.5, label="mismatch (flagged)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=5)
    save(fig, path)
    return path


def agent_fidelity_scatter_mpl(cfg, tract_rows, path):
    from output_data import flag_equality
    df = flag_equality(tract_rows, "declared_agents", "reconstructed_agents")
    caption = (f"{df['flagged'].sum():,} of {df.height:,} tracts show an agent-count mismatch "
               f"(expected: 0, always-equality regardless of status -- PM-PROTO-003-B Sec.2).")
    p = _fidelity_scatter_mpl(
        cfg["short_label"], f"{cfg['short_label']} -- agent-count reconstruction fidelity",
        "declared agents (Input)", "reconstructed agents (Output)",
        df["declared_agents"].to_numpy(), df["reconstructed_agents"].to_numpy(),
        df["status"].to_list(), df["flagged"].to_list(), path,
    )
    return p, caption


def household_fidelity_scatter_mpl(cfg, bucket_rows, path):
    from output_data import flag_household_tolerance
    df = flag_household_tolerance(bucket_rows)
    caption = (f"{df['flagged'].sum():,} of {df.height:,} (tract, size-bucket) pairs violate their "
               f"status's dwelling-count constraint (PM-PROTO-003-B Sec.2).")
    p = _fidelity_scatter_mpl(
        cfg["short_label"], f"{cfg['short_label']} -- household-count reconstruction fidelity",
        "declared households/bucket (Input)", "reconstructed households/bucket (Output)",
        df["declared"].to_numpy(), df["reconstructed"].to_numpy(),
        df["status"].to_list(), df["flagged"].to_list(), path,
    )
    return p, caption


def agent_fitted_scatter_mpl(cfg, agent_rows, path):
    from output_data import flag_equality
    df = flag_equality(agent_rows, "declared", "reconstructed")
    caption = (f"{df['flagged'].sum():,} of {df.height:,} (tract, agent-column) pairs show a "
               f"mismatch (expected: 0 -- PM-PROTO-003-B Sec.2).")
    p = _fidelity_scatter_mpl(
        cfg["short_label"], f"{cfg['short_label']} -- agents by age/gender: fitted vs. ground truth",
        "ground truth agents/column (Input)", "fitted agents/column (Output)",
        df["declared"].to_numpy(), df["reconstructed"].to_numpy(),
        df["status"].to_list(), df["flagged"].to_list(), path,
    )
    return p, caption


# ── Output solved-vs-declared probability scatter ───────────────────────────

def solved_vs_declared_probability_mpl(cfg, cfg_df, reconstruction, path):
    label = cfg["short_label"]
    d = output_data_mod.solved_vs_declared_data(cfg_df, reconstruction)
    codes = d["codes"]
    color_map = macroregion_colors(codes)
    x, y, mr = np.array(d["x"]), np.array(d["y"]), np.array(d["macroregion"])
    show_legend = len(codes) <= LEGEND_MAX_CODES
    # Flatter than a naive 8.5:5.2 (1.63:1): at FULL_PX=1000 wide that ratio
    # is ~612px tall, which -- combined with this slide's caption below the
    # image -- didn't leave enough of the fixed 720px-tall slide for the
    # caption to actually land inside it (confirmed missing from a rendered
    # page despite being present, correctly, in the markdown -- pushed below
    # the visible slide, not actually absent).
    fig, ax = new_axes(_figsize(FULL_PX, 2.3))
    for code in codes:
        mask = mr == code
        ax.scatter(x[mask], y[mask], s=6, alpha=0.5, color=color_map[code],
                   label=code if show_legend else None)
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color=LIGHT["muted_text"], alpha=0.6, linewidth=1.2,
            label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("declared probability (Input)")
    ax.set_ylabel("solved probability (Output)")
    ax.set_title(f"{label} -- solved vs. declared household-type probability (log-log)")
    legend_note = ""
    if show_legend:
        ax.legend(loc="upper left", fontsize=5.5, ncol=2)
    else:
        legend_note = " " + _legend_note(len(codes))  # see scatter_agents_households_mpl
    save(fig, path)
    total_never_used = sum(d["never_used"].values())
    caption = (f"{total_never_used:,} catalog (macroregion, household_conf) pairs had a declared "
               f"probability but zero solved occurrences (excluded above).{legend_note}")
    return path, caption


# ── RPM-004 Part A: ground-truth validation error distributions ───────────
# ── (dynamo-only, see population_data.py/population_charts.py) ─────────────

def agent_error_distribution_mpl(cfg, validation, path):
    """Static counterpart to population_charts.agent_error_distribution --
    same value-count-bar-chart-not-a-continuous-histogram reasoning (see
    that function's own docstring)."""
    label = cfg["short_label"]
    values = [r["total_abs_error"] for r in validation["agent_rows"]]
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    xs = sorted(counts)
    xs_str = [str(x) for x in xs]
    ys = [counts[x] for x in xs]
    colors = [LIGHT["accent"] if x == 0 else "#BF616A" for x in xs]  # #BF616A == output_charts.FLAG_COLOR
    fig, ax = new_axes(_figsize(FULL_PX, 2.6))
    ax.bar(xs_str, ys, color=colors, width=0.6)
    ax.set_yscale("log")
    ax.set_ylim(bottom=1)  # every x-value present occurred at least once
    ax.set_xlabel("total absolute agent-count error (sum |declared - reconstructed| across 8 columns)")
    ax.set_ylabel("number of tracts (log scale)")
    ax.set_title(f"{label} -- agent-count error distribution, per tract")
    n_exact = counts.get(0, 0)
    n_total = len(values)
    caption = (f"{n_exact:,} of {n_total:,} tracts ({100 * n_exact / n_total:.4f}%) show exact "
               f"agent-count match (expected: 100%). Any nonzero bar is a genuine defect, listed "
               f"explicitly below, not rounded away.")
    save(fig, path)
    return path, caption


def dwelling_error_distribution_mpl(cfg, validation, path):
    """Static counterpart to population_charts.dwelling_error_distribution
    -- same integer-centered-bins-by-status reasoning (see that function's
    own docstring)."""
    from output_charts import STATUS_COLORS, STATUS_ORDER
    label = cfg["short_label"]
    rows = validation["dwelling_rows"]
    values = np.array([r["signed_total_error"] for r in rows])
    statuses = np.array([r["status"] or "(no status)" for r in rows])
    lo, hi = int(values.min()), int(values.max())
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    edges = np.arange(lo, hi + 2) - 0.5
    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = new_axes(_figsize(FULL_PX, 2.6))
    present = [s for s in STATUS_ORDER if (statuses == s).any()]
    for s in present:
        mask = statuses == s
        hist, _ = np.histogram(values[mask], bins=edges)
        nz = hist > 0
        if not nz.any():
            continue
        ax.bar(centers[nz], hist[nz], width=0.9, color=STATUS_COLORS[s], label=s, alpha=0.85)
    ax.axvline(0, color=LIGHT["axis"], linewidth=1)
    ax.set_xlabel("signed total dwelling-count error (reconstructed - declared)")
    ax.set_ylabel("number of tracts")
    ax.set_title(f"{label} -- dwelling-count error distribution, per tract, by status")
    ax.legend(loc="upper right", fontsize=5.5)
    n_valid = validation["dwelling_exact_by_status"].get("valid", {}).get("n", 0)
    n_valid_exact = validation["dwelling_exact_by_status"].get("valid", {}).get("n_exact", 0)
    caption = (f"`valid` tracts: {n_valid_exact:,}/{n_valid:,} exact (equality constraint). "
               f"`population_over`/`population_under` tracts show nonzero error BY DESIGN -- "
               f"expected, not a defect.")
    save(fig, path)
    return path, caption


# ── RPM-004 Part B: DeSO error map (dynamo-only) ────────────────────────────

def _geo_bounds(*gdfs):
    boxes = [g.total_bounds for g in gdfs if len(g)]
    minx = min(b[0] for b in boxes)
    miny = min(b[1] for b in boxes)
    maxx = max(b[2] for b in boxes)
    maxy = max(b[3] for b in boxes)
    return minx, miny, maxx, maxy


def deso_choropleth_mpl(cfg, matched, shapefile_only, out_dir, base_name):
    """Static counterpart to population_charts.deso_choropleth_layout --
    same primary (agent-count error, near-binary)/secondary (dwelling
    error, by status) split, geopandas' own .plot() in place of Bokeh
    patches. One simplification versus the interactive version: the
    secondary panel's per-tract alpha-scaled-by-|error| magnitude encoding
    is dropped in favor of one flat alpha per status subset here -- the
    interactive deck's HoverTool already carries the exact per-tract
    magnitude, so that encoding is there to reward exploration; a static
    PNG has no hover to fall back on, so the categorical status split
    alone (still faithfully separating population_over/population_under/
    valid) is this panel's whole story here. Returns (primary_path,
    secondary_path)."""
    from output_charts import STATUS_COLORS, STATUS_ORDER
    bounds = _geo_bounds(matched, shapefile_only)
    minx, miny, maxx, maxy = bounds
    aspect = (maxx - minx) / (maxy - miny)  # Sweden's own tall/narrow shape, not assumed square
    # 480, not TWO_COL_PX (this map's own width, computed from `aspect`,
    # ends up ~200px -- narrower than TWO_COL_PX's usual 460, but that's
    # Sweden's own shape, not a mistake): leaves room on a 720px-tall slide
    # for its "## heading" and the caption below, same margin reasoning as
    # population_charts.MAP_HEIGHT (this map's own Bokeh/HTML counterpart).
    MAP_HEIGHT_PX = 480

    fig1, ax1 = new_axes(_figsize_by_height(MAP_HEIGHT_PX, aspect))
    if len(shapefile_only):
        shapefile_only.plot(ax=ax1, facecolor=LIGHT["panel"], edgecolor=LIGHT["axis"],
                             linewidth=0.2, hatch="//")
    for category, color in [("exact match", LIGHT["accent"]), ("mismatch", "#BF616A")]:
        subset = matched[matched["agent_match"] == category]
        if len(subset):
            subset.plot(ax=ax1, facecolor=color, edgecolor=LIGHT["bg"], linewidth=0.05)
    ax1.set_axis_off()
    ax1.set_xlim(minx, maxx)
    ax1.set_ylim(miny, maxy)
    # Short on purpose, not the usual "{label} -- ... " convention every
    # other chart in this module uses -- this panel's own width (~200px at
    # Sweden's own aspect ratio) is too narrow for a longer title;
    # matplotlib doesn't wrap Axes titles, it just runs them past the
    # canvas edge (confirmed directly). The slide heading already
    # establishes source/label/"DeSO" context.
    ax1.set_title("Agent-count error")
    # Manual Patch legend, not ax.legend() off a `label=` kwarg on the
    # per-category .plot() calls above: geopandas' .plot() doesn't feed a
    # legend automatically from separate per-subset calls the way a single
    # categorical=True column-driven call would -- same reasoning as
    # population_charts.deso_choropleth_layout's own manual swatch legend.
    ax1.legend(handles=[Patch(facecolor=c, label=lbl) for lbl, c in
                         [("exact match", LIGHT["accent"]), ("mismatch", "#BF616A")]],
               loc="lower left", fontsize=5)
    p1 = Path(out_dir) / f"{base_name}_deso_agent.png"
    save(fig1, p1)

    fig2, ax2 = new_axes(_figsize_by_height(MAP_HEIGHT_PX, aspect))
    if len(shapefile_only):
        shapefile_only.plot(ax=ax2, facecolor=LIGHT["panel"], edgecolor=LIGHT["axis"],
                             linewidth=0.2, hatch="//")
    present = [s for s in STATUS_ORDER if s in set(matched["status"])]
    for s in present:
        subset = matched[matched["status"] == s]
        if len(subset):
            subset.plot(ax=ax2, facecolor=STATUS_COLORS[s], edgecolor=LIGHT["bg"],
                        linewidth=0.05, alpha=0.85)
    ax2.set_axis_off()
    ax2.set_xlim(minx, maxx)
    ax2.set_ylim(miny, maxy)
    ax2.set_title("Dwelling error, by status")  # short -- see ax1's own comment on why
    ax2.legend(handles=[Patch(facecolor=STATUS_COLORS[s], label=s) for s in present],
               loc="lower left", fontsize=5)
    p2 = Path(out_dir) / f"{base_name}_deso_dwelling.png"
    save(fig2, p2)

    return p1, p2


# ── Part C: assignment-tier provenance ──────────────────────────────────────

# Light-theme counterpart to population_charts.TIER_CLASS_COLORS (same
# 3-class scheme, see population_data._tier_class).
_TIER_CLASS_COLORS_LIGHT = {"exact": LIGHT["accent"], "fallback": "#D08770", "na": LIGHT["muted_text"]}


def tier_provenance_grid_mpl(cfg, tier_data, path):
    """Static counterpart to population_charts.tier_provenance_grid -- same
    2x2 one-subplot-per-field horizontal bar layout, same 3-class coloring."""
    from population_data import TIER_FIELD_LABELS, TIER_FIELDS
    fig, axes = new_axes(_figsize(FULL_PX, 1.8), nrows=2, ncols=2)
    for ax, field in zip(axes.flat, TIER_FIELDS):
        rows = tier_data["fields"][field]
        tiers = [r["tier"] for r in rows]
        pcts = [r["pct"] for r in rows]
        colors = [_TIER_CLASS_COLORS_LIGHT[r["tier_class"]] for r in rows]
        y = np.arange(len(tiers))
        ax.barh(y, pcts, color=colors, height=0.6)
        ax.set_yticks(y, tiers, fontsize=5)
        ax.invert_yaxis()  # largest tier at the top, matching the Bokeh version's reversed y_range
        ax.set_xlabel("% of rows")
        ax.set_title(TIER_FIELD_LABELS[field])
    save(fig, path)
    n_total = tier_data["n_total"]
    caption = (
        f"Provenance, not correctness: {n_total:,} rows. Blue = drawn from a real local (DeSO/"
        f"kommun) distribution, or (for `activity`) a deterministic codebook rule. Orange = "
        f"bootstrap/coarser-geography/uniform fallback. Grey = structurally not applicable "
        f"(`sector` is only assigned to the employed). None of these fields has a per-tract "
        f"ground truth to check correctness against -- see Part A for the two that do.")
    return path, caption


# ── Part D: per-column synthetic-vs-ground-truth comparison (PDF only, ────
# ── on request -- replaces Part C's tier grid for this deck) ───────────────

def column_ground_truth_scatter_grid_mpl(cfg, comparisons, path):
    """One panel per column in population_data.COLUMN_GROUND_TRUTH_FUNCS
    (family_type/age/activity/sector, same order every time -- comparisons
    is an ordered dict) -- log-log scatter of ground-truth proportion (x)
    vs. synthetic proportion (y), one point per (group, category)
    combination present on both sides, dashed y=x reference line. The
    companion Pearson/Spearman/EMD table (population_charts.
    column_ground_truth_stats_md) is a separate slide, not squeezed onto
    this one -- same headroom lesson as every other multi-panel chart in
    this deck."""
    fig, axes = new_axes(_figsize(FULL_PX, 1.8), nrows=2, ncols=2)
    for ax, (col, d) in zip(axes.flat, comparisons.items()):
        x, y = np.array(d["x"]), np.array(d["y"])
        ax.scatter(x, y, s=4, alpha=0.3, color=LIGHT["accent"], edgecolors="none")
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color=LIGHT["muted_text"], alpha=0.7, linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(col, fontsize=8)
        ax.tick_params(labelsize=6)
    fig.text(0.5, 0.01, "ground truth probability (x) vs. synthetic probability (y), log-log -- dashed: y = x",
              ha="center", color=LIGHT["muted_text"], fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save(fig, path, tight_layout=False)
    return path


# ── Part D2: per-measurement validation page (one page per column) ─────────
#
# Redesigned per request, replacing Part D's 2x2 grid + separate stats slide
# with one page per measurement: Panel 1 (this section's own probability
# scatter, same data as column_ground_truth_scatter_grid_mpl's panels but one
# column at a time) + Panel 2 (population_data's new per-(tract, category)
# COUNT comparison) side by side, colored by the SAME category->color mapping
# so a reader can track whether a category's probability drift and its
# count-level volume both move together -- the whole point of pairing the
# two panels on one page (see population_data.py's own Part D2 module
# docstring for why proportion-only and count-only tell different stories).

# Legend shown only up to this many distinct categories -- past that point a
# legend stops being a readable index (most categorical palettes are only
# reliably distinct up to ~12-15 hues anyway) and just adds clutter; the
# color-coding itself still applies regardless of N, carrying the "these
# points share a category" visual signal on its own. Decided directly this
# session, tighter than LEGEND_MAX_CODES (8) above -- that threshold is for
# macroregion codes on a narrower two-col chart, this one has a full-width
# page and a legend row of its own to spend on it.
MEASUREMENT_LEGEND_MAX_CATEGORIES = 15


def _log_floor_fill(x, y):
    """Replaces non-positive values with a shared floor just under the
    smallest positive value present, so zero counts still show up (at the
    bottom of the axis) on a log-log scatter instead of matplotlib silently
    dropping them -- a count of exactly 0 (a category missing entirely from
    one tract's reconstruction) is itself a meaningful, interesting point
    here, not noise to discard. Returns (x_filled, y_filled, floor,
    n_replaced)."""
    positive = np.concatenate([x[x > 0], y[y > 0]])
    floor = max(0.5, float(positive.min()) / 2) if len(positive) else 1.0
    n_replaced = int(((x <= 0) | (y <= 0)).sum())
    return np.where(x <= 0, floor, x), np.where(y <= 0, floor, y), floor, n_replaced


# Target width for each of a measurement page's THREE side-by-side columns
# (probability plot | count plot | metrics table), reusing the existing
# .two-col/.col flex CSS with three children instead of two (that class is a
# generic flex-row, not literally limited to two items -- see render.py's
# own .two-col/.col rules). Narrower than TWO_COL_PX (460) since there's a
# third column sharing the row; a near-square aspect (1.05) keeps each panel
# legible at this width without eating too much vertical space -- confirmed
# directly by rendering.
THREE_COL_PX = 380


def measurement_validation_scatters_mpl(cfg, column, prob_comparison, count_comparison,
                                         prob_path, count_path):
    """Two SEPARATE PNGs (not one combined figure) for one measurement's
    validation page, meant to sit as two of the row's three columns (image |
    image | metrics table): Panel 1 = ground-truth vs. synthetic PROPORTION,
    per (group, category) pair (population_data._paired_comparison's output,
    via COLUMN_GROUND_TRUTH_FUNCS); Panel 2 = expected vs. actual COUNT, per
    (tract, category) pair (population_data._tract_count_pairs' /
    family_type_tract_count_comparison's output, via
    COLUMN_TRACT_COUNT_FUNCS). Both colored by the same category->color map
    (palette.category_colors) -- the legend lives inside Panel 1 only (one
    legend covers both, since the mapping is shared), gated on
    MEASUREMENT_LEGEND_MAX_CATEGORIES. Returns (prob_path, count_path, notes)
    -- notes is a list of short caption-worthy strings (legend omitted /
    zero-count floor used), empty if neither applies."""
    # Colors by each comparison's own `color` field when present, falling
    # back to `category` otherwise -- most measurements validate a small
    # field that's also the natural thing to color by (activity's employed/
    # student/unemployed), but od_matrix's `category` is dest_geo_id (6,426
    # distinct tracts, unusable as a color key) with a separate, smaller
    # `color` field (activity_detail) carried alongside it for exactly this
    # purpose -- see population_data.od_matrix_ground_truth_comparison.
    notes = []
    prob_color = prob_comparison.get("color", prob_comparison["category"])
    count_color = count_comparison.get("color", count_comparison["category"])
    categories = sorted({str(c) for c in prob_color} | {str(c) for c in count_color})
    color_map = category_colors(categories)
    show_legend = len(categories) <= MEASUREMENT_LEGEND_MAX_CATEGORIES

    # -- Panel 1: probability scatter --
    fig1, ax1 = new_axes(_figsize(THREE_COL_PX, 1.05))
    x1, y1 = np.array(prob_comparison["x"]), np.array(prob_comparison["y"])
    cat1 = np.array([str(c) for c in prob_color], dtype=object)
    for cat in categories:
        mask = cat1 == cat
        if mask.any():
            ax1.scatter(x1[mask], y1[mask], s=5, alpha=0.35, color=color_map[cat],
                        edgecolors="none", label=cat if show_legend else None)
    lo1, hi1 = float(min(x1.min(), y1.min())), float(max(x1.max(), y1.max()))
    ax1.plot([lo1, hi1], [lo1, hi1], linestyle="--", color=LIGHT["muted_text"], alpha=0.7, linewidth=1)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("ground truth probability")
    ax1.set_ylabel("synthetic probability")
    # Short on purpose, not "{column} -- ..." -- this panel is only
    # THREE_COL_PX (380px) wide, and the slide's own heading already states
    # the column; a longer title (tried first, with the column name
    # prepended) ran past the canvas edge at this width for family_type's
    # 11-character name specifically (confirmed by rendering: "family_type"
    # is 3 characters longer than "activity", just enough to overflow where
    # activity's title fit) -- matplotlib doesn't wrap Axes titles, it just
    # clips them at the figure boundary, same lesson as the DeSO choropleth's
    # own short panel titles (population_charts.deso_choropleth_layout).
    ax1.set_title("probability, per (group, category)")
    if show_legend:
        # Capped at ~6 rows regardless of category count (1 col up to 6, then
        # 2, then 3 for the 13-15 range) and placed lower-right, not
        # upper-left: for a y=x-hugging log-log cloud, lower-right (high x,
        # low y) is the emptiest corner -- a tall single-column legend at
        # upper-left visibly covered real data points once category counts
        # got past a handful (confirmed directly at family_type's 12
        # categories).
        ncol = -(-len(categories) // 6)
        ax1.legend(loc="lower right", fontsize=4.5, ncol=ncol, framealpha=0.85,
                   handletextpad=0.3, columnspacing=0.6, labelspacing=0.25)
    else:
        notes.append(f"{len(categories)} categories -- legend omitted past "
                     f"{MEASUREMENT_LEGEND_MAX_CATEGORIES}, colored for grouping only.")
    save(fig1, prob_path)

    # -- Panel 2: count scatter --
    fig2, ax2 = new_axes(_figsize(THREE_COL_PX, 1.05))
    x2, y2 = np.array(count_comparison["x"], dtype=float), np.array(count_comparison["y"], dtype=float)
    cat2 = np.array([str(c) for c in count_color], dtype=object)
    x2f, y2f, floor2, n_zero = _log_floor_fill(x2, y2)
    if n_zero:
        notes.append(f"{n_zero:,} (tract, category) count pair(s) had a zero on one side -- "
                      f"shown at the axis floor ({floor2:.2g}), a log scale can't represent 0.")
    for cat in categories:
        mask = cat2 == cat
        if mask.any():
            ax2.scatter(x2f[mask], y2f[mask], s=5, alpha=0.35, color=color_map[cat], edgecolors="none")
    lo2, hi2 = float(min(x2f.min(), y2f.min())), float(max(x2f.max(), y2f.max()))
    ax2.plot([lo2, hi2], [lo2, hi2], linestyle="--", color=LIGHT["muted_text"], alpha=0.7, linewidth=1)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("expected count")
    ax2.set_ylabel("reconstructed (actual) count")
    ax2.set_title("count, per (tract, category)")  # short -- see ax1's own comment on why
    save(fig2, count_path)

    return prob_path, count_path, notes
