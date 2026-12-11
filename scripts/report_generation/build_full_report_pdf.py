"""
Full Report PDF builder -- Part B of RPM-003. Same content scope as Part A
(build_full_report.py) but rendered with matplotlib in place of Bokeh: every
interactive chart gets a static image (mpl_charts.py) built from the same
shared data-prep (data.py/output_data.py) the Bokeh charts use, assembled
into a Marp deck with the same slide/heading structure as Part A, and
rendered to PDF via `marp --pdf`.

Run:
    source scripts/report_generation/.venv/bin/activate
    cd scripts/report_generation
    python build_full_report_pdf.py --config configs/dynamo_full.json
"""

import argparse
import subprocess
from pathlib import Path

import build_population_report
import charts
import mpl_charts
import output_charts
import plot_conditioning_dag
import population_charts as charts_pop
import population_data as data_pop
from data import REPO_ROOT, load_config, load_data, resolve, valid_tracts
from output_charts import BREAKDOWN_ROWS_PER_SLIDE, error_breakdown_md_pages, error_stats_md, solved_rank_stats_md
from output_data import (
    load_output, national_agent_error_stats, national_household_error_stats,
    reconstruct_all, solved_rank_probability_data, solved_rank_probability_stats,
)
import render

# PMD-021: config id -> plot_conditioning_dag.plot_dynamo() version string. Only
# the two `*_full_*` Dynamo configs get a methodology/DAG slide -- Siesta's own
# DAG (plot_siesta()) is the sparse "nothing downstream" case and isn't wired
# into any report deck by this brief (see PMD-021's Non-goals).
# PMD-024: + dynamo_v021 (v0.2.1, PMD-023).
DYNAMO_DAG_VERSION = {"dynamo_v011": "v0.1.1", "dynamo_v020": "v0.2.0", "dynamo_v021": "v0.2.1",
                      "dynamo_v022": "v0.2.2", "dynamo_v023": "v0.2.3",
                      "dynamo_v024": "v0.2.4"}


def relpath(path, md_dir):
    return str(Path(path).resolve().relative_to(md_dir))


def _merged_or_split_stats_slides(sections, label, base_heading, summary_label, summary_md,
                                   breakdown_pages, breakdown_label):
    """One merged two-col slide (summary table next to the breakdown table)
    when the breakdown fits a single page; otherwise falls back to the
    original separate-slide-per-page layout. Both configs sharing this
    build script go through here, so the fallback matters: Dynamo's own
    breakdowns (8 agent columns, 12 dwelling sizes) fit one page and merge
    cleanly, but Siesta's 32-agent-column breakdown does not (confirmed
    directly, same overflow class as every other layout bug in this deck) --
    that one still needs the old multi-slide pagination, not a merge.

    Blank-line padding inside the .two-col div (see build_input_sections'
    own comment on this) is what makes the merge path's tables actually
    render as tables rather than literal pipe characters."""
    if len(breakdown_pages) == 1:
        sections.append(render.slide(
            f"## Output &mdash; {label} &mdash; {base_heading}",
            '<div class="two-col">'
            f'<div class="col">\n\n**{summary_label}**\n\n{summary_md}\n\n</div>'
            f'<div class="col">\n\n**{breakdown_label}**\n\n{breakdown_pages[0]}\n\n</div>'
            "</div>",
        ))
        return
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; {base_heading}",
        f"**{summary_label}**\n\n{summary_md}",
    ))
    for i, page_md in enumerate(breakdown_pages):
        suffix = f" ({i + 1}/{len(breakdown_pages)})" if len(breakdown_pages) > 1 else ""
        sections.append(render.slide(
            f"## Output &mdash; {label} &mdash; {base_heading} ({breakdown_label}){suffix}",
            page_md,
        ))


def build_input_sections(cfg, schema, assets_dir, md_dir):
    cfg_df, ct = load_data(cfg)
    label = cfg["short_label"]
    sections = [render.slide(f"# Input &mdash; {label}", "", section=True)]

    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; entities",
        charts.entity_list_md(schema),
    ))
    # Two tables side by side, not stacked -- each wrapped in its own blank-
    # line-padded block inside the .two-col div: a GFM table only renders as
    # an actual table if markdown-it's block parser is in markdown mode when
    # it hits the pipe syntax, and a raw <div> block stays in literal-HTML
    # mode until a blank line ends it (CommonMark's own HTML-block rule).
    # This exact pattern (blank line after the opening tag, blank line
    # before the closing tag) is the fix for the class of bug RPM-003's
    # caption bug already surfaced once in this deck -- applied deliberately
    # here, not guessed at.
    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; area / config counts",
        '<div class="two-col">'
        f'<div class="col">\n\n{charts.area_config_counts(cfg, cfg_df, ct)}\n\n</div>'
        f'<div class="col">\n\n{charts.agent_sex_counts_md(cfg, ct, schema)}\n\n</div>'
        "</div>",
    ))

    pyramid_png = mpl_charts.population_pyramid_mpl(cfg, ct, schema, assets_dir / f"{cfg['id']}_pyramid.png")
    hhsize_png = mpl_charts.household_size_bar_mpl(cfg, ct, schema, assets_dir / f"{cfg['id']}_hhsize.png")
    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; population pyramid & household sizes",
        '<div class="two-col">'
        f'<div class="col">{render.embed_image(relpath(pyramid_png, md_dir))}</div>'
        f'<div class="col">{render.embed_image(relpath(hhsize_png, md_dir))}</div>'
        "</div>",
    ))

    ct_use, filter_caption = valid_tracts(ct, cfg["status_filter"])
    codes, color_map = charts.macroregion_palette_for(ct_use)
    scatter_png, scatter_caption = mpl_charts.scatter_agents_households_mpl(
        cfg, ct_use, schema, codes, color_map, assets_dir / f"{cfg['id']}_scatter.png")
    balance_png, balance_caption = mpl_charts.population_balance_bar_mpl(
        cfg, ct_use, schema, codes, color_map, assets_dir / f"{cfg['id']}_balance.png")
    # dict.fromkeys, not set(): scatter_caption/balance_caption are the same
    # text whenever both charts hit the >8-macroregion case (this run: they
    # always do together, same `codes` list) -- de-duplicated while keeping
    # first-seen order, rather than printing the identical note twice.
    captions = list(dict.fromkeys([filter_caption] + [c for c in (scatter_caption, balance_caption) if c]))
    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; agents vs. households & population balance",
        '<div class="two-col">'
        f'<div class="col">{render.embed_image(relpath(scatter_png, md_dir))}</div>'
        f'<div class="col">{render.embed_image(relpath(balance_png, md_dir))}</div>'
        "</div>",
        f'<p class="note">{" ".join(captions)}</p>',
    ))

    rank_pages = mpl_charts.rank_probability_grid_mpl(cfg, cfg_df, schema, assets_dir, cfg["id"])
    for i, page_png in enumerate(rank_pages):
        suffix = f" ({i + 1}/{len(rank_pages)})" if len(rank_pages) > 1 else ""
        sections.append(render.slide(
            f"## Input &mdash; {label} &mdash; household-type probability vs. rank{suffix}",
            render.embed_image(relpath(page_png, md_dir)),
        ))

    return sections


def build_methodology_sections(cfg, assets_dir, md_dir):
    """Conditioning-DAG slide (PMD-021) -- documents the pipeline *structure*
    (which attribute conditions on which parents/geography), so it's placed
    right after Input and before Output/Population, same reasoning as every
    other section function's own placement in main(). Saves the DAG PNG into
    this config's own pdf_assets/<cfg id>/ dir (not paper/figures/, which is
    the LaTeX paper's separate asset path) via plot_conditioning_dag's own
    parameterized plot_dynamo(), not a duplicated copy of its drawing logic."""
    version = DYNAMO_DAG_VERSION[cfg["id"]]
    label = cfg["short_label"]
    sections = [render.slide(f"# Methodology &mdash; {label}", "", section=True)]

    dag_png = plot_conditioning_dag.plot_dynamo(
        version=version, out_path=assets_dir / f"{cfg['id']}_conditioning_dag.png",
    )
    sections.append(render.slide(
        f"## Methodology &mdash; {label} &mdash; conditioning DAG",
        render.embed_image(relpath(dag_png, md_dir)),
        '<p class="note">Node = assigned attribute K_i; edge = membership in pa(K_i) '
        "(theory/T-013). Dashed annotations mark documented, unresolved data gaps, "
        "not silent omissions.</p>",
    ))
    return sections


def build_output_sections(cfg, schema, assets_dir, md_dir):
    cfg_df, ct_df = load_data(cfg)
    output = load_output(cfg)
    reconstruction = reconstruct_all(cfg, schema, cfg_df, ct_df, output)
    label = cfg["short_label"]
    sections = [render.slide(f"# Output &mdash; {label}", "", section=True)]

    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; solve summary",
        output_charts.solve_summary_md(output, ct_df, reconstruction),
    ))

    status_png, status_caption = mpl_charts.status_breakdown_bar_mpl(
        cfg, output, assets_dir / f"{cfg['id']}_status.png")
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; status breakdown",
        render.embed_image(relpath(status_png, md_dir)),
        f'<p class="note">{status_caption}</p>',
    ))

    p1, p2, p3 = mpl_charts.national_error_triptych_mpl(cfg, schema, reconstruction, assets_dir, cfg["id"])
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; national totals: relative error",
        '<div class="two-col">'
        f'<div class="col">{render.embed_image(relpath(p1, md_dir))}</div>'
        f'<div class="col">{render.embed_image(relpath(p2, md_dir))}'
        f'{render.embed_image(relpath(p3, md_dir))}</div>'
        "</div>",
    ))

    # Stats tables -- not one of RPM-002/RPM-003's numbered items, added on
    # request, mirroring an existing external reporting pipeline's
    # per-chart MAPE/MAE/RMSE/max-error summary. Own slide(s), not squeezed
    # onto the triptych's: that slide's images already fill the available
    # vertical space (see RPM-003's run summary for the caption-pushed-off-
    # the-bottom bug this exact deck hit earlier from doing that). Summary
    # and breakdown merge onto one slide when the breakdown fits a single
    # page (see _merged_or_split_stats_slides) -- Dynamo's own 8 agent
    # columns / 12 dwelling sizes do; Siesta's 32 agent columns don't and
    # fall back to separate paginated slides automatically.
    pop_stats = national_agent_error_stats(reconstruction)
    hh_stats = national_household_error_stats(schema, reconstruction)
    _merged_or_split_stats_slides(
        sections, label, "national totals: population statistics",
        "By agent column (age x sex, national totals)", error_stats_md(pop_stats),
        error_breakdown_md_pages(pop_stats, bin_label="Agent column"), "per-column",
    )
    _merged_or_split_stats_slides(
        sections, label, "national totals: household statistics",
        "By household size (national totals)", error_stats_md(hh_stats),
        error_breakdown_md_pages(hh_stats, bin_label="Size"), "per-size",
    )

    agent_png, agent_caption = mpl_charts.agent_fidelity_scatter_mpl(
        cfg, reconstruction["tract_rows"], assets_dir / f"{cfg['id']}_agent_fidelity.png")
    hh_png, hh_caption = mpl_charts.household_fidelity_scatter_mpl(
        cfg, reconstruction["bucket_rows"], assets_dir / f"{cfg['id']}_hh_fidelity.png")
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; reconstruction fidelity",
        '<div class="two-col">'
        f'<div class="col">{render.embed_image(relpath(agent_png, md_dir))}</div>'
        f'<div class="col">{render.embed_image(relpath(hh_png, md_dir))}</div>'
        "</div>",
        f'<p class="note">{agent_caption}</p>',
        f'<p class="note">{hh_caption}</p>',
    ))

    # Reconstruction fidelity statistics tables (agents/households) removed
    # on request -- redundant with this scatter's own captions above (which
    # already state the mismatch count) and, for households, with what
    # would have been the fitted-vs-ground-truth statistics slide below
    # (also removed, same request) once this run's numbers are effectively
    # a clean match (MAPE/MAE/RMSE all ~0). agent_fidelity_stats/
    # household_fidelity_stats are no longer called anywhere in this file.

    agent_fit_png, agent_fit_caption = mpl_charts.agent_fitted_scatter_mpl(
        cfg, reconstruction["agent_rows"], assets_dir / f"{cfg['id']}_agent_fitted.png")
    hh_png2, hh_caption2 = mpl_charts.household_fidelity_scatter_mpl(
        cfg, reconstruction["bucket_rows"], assets_dir / f"{cfg['id']}_hh_fidelity2.png")
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; fitted vs. ground truth, per tract",
        '<div class="two-col">'
        f'<div class="col">{render.embed_image(relpath(agent_fit_png, md_dir))}</div>'
        f'<div class="col">{render.embed_image(relpath(hh_png2, md_dir))}</div>'
        "</div>",
        f'<p class="note">{agent_fit_caption}</p>',
        f'<p class="note">{hh_caption2}</p>',
    ))

    # Fitted-vs-ground-truth statistics tables (agents/households) removed
    # on request -- same redundancy reasoning as reconstruction fidelity's
    # own statistics tables above; agent_fitted_stats is no longer called
    # anywhere in this file as a result.

    prob_png, prob_caption = mpl_charts.solved_vs_declared_probability_mpl(
        cfg, cfg_df, reconstruction, assets_dir / f"{cfg['id']}_solved_prob.png")
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; solved vs. declared household-type probability",
        render.embed_image(relpath(prob_png, md_dir)),
        f'<p class="note">{prob_caption}</p>',
    ))

    national_rank_png = mpl_charts.national_rank_probability_mpl(
        cfg, cfg_df, reconstruction, assets_dir / f"{cfg['id']}_national_rank.png")
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; national household-type probability vs. ground-truth rank",
        render.embed_image(relpath(national_rank_png, md_dir)),
    ))

    solved_rank_pages = mpl_charts.solved_rank_probability_grid_mpl(
        cfg, cfg_df, reconstruction, assets_dir, cfg["id"])
    for i, page_png in enumerate(solved_rank_pages):
        suffix = f" ({i + 1}/{len(solved_rank_pages)})" if len(solved_rank_pages) > 1 else ""
        sections.append(render.slide(
            f"## Output &mdash; {label} &mdash; household-type probability vs. Input rank{suffix}",
            render.embed_image(relpath(page_png, md_dir)),
        ))

    # Log-scale fit stats for the chart above -- not error_stats()'s ordinary
    # %-error metrics (see output_data._log_error_stats's own docstring for
    # why: these are log-log probabilities spanning many decades, same
    # reasoning already applied to the solved-vs-declared scatter). One row
    # per macroregion (+ national "All"), paginated the same way and at the
    # same per-slide row count as the population/household breakdown tables
    # above (BREAKDOWN_ROWS_PER_SLIDE) -- a macroregion table is exactly the
    # same shape of problem (row count set by the *data source*, not by the
    # table itself: dynamo has 21 macroregions, siesta 5, some future source
    # could have neither's row count).
    rank_data = solved_rank_probability_data(cfg_df, reconstruction)
    rank_stats_rows = solved_rank_probability_stats(rank_data)
    stats_pages = [rank_stats_rows[i:i + BREAKDOWN_ROWS_PER_SLIDE]
                   for i in range(0, len(rank_stats_rows), BREAKDOWN_ROWS_PER_SLIDE)]
    for i, page_rows in enumerate(stats_pages):
        suffix = f" ({i + 1}/{len(stats_pages)})" if len(stats_pages) > 1 else ""
        sections.append(render.slide(
            f"## Output &mdash; {label} &mdash; household-type probability vs. Input rank: statistics{suffix}",
            solved_rank_stats_md(page_rows),
        ))

    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; extra configs",
        output_charts.extra_configs_md(output, reconstruction),
    ))

    return sections


def build_population_sections(cfg, schema, assets_dir, md_dir):
    """RPM-004's Validation section, matplotlib/PDF counterpart to
    build_population_report.build_sections() -- same slide order/headings,
    static images in place of Bokeh embeds. Dynamo-only: only called from
    main() when build_population_report.has_population_data(cfg) is true."""
    cfg_df, ct_df = load_data(cfg)
    label = cfg["short_label"]
    sections = [render.slide(f"# Validation &mdash; {label}", "", section=True)]

    validation = data_pop.ground_truth_validation(cfg, schema, ct_df)
    agents = schema["agent_columns_order"]

    # Standalone "ground-truth reconstruction summary" slide removed on
    # request -- redundant with the agent/dwelling error-distribution
    # charts' own captions immediately below, which already restate the
    # same exact-match numbers word for word.

    agent_png, agent_caption = mpl_charts.agent_error_distribution_mpl(
        cfg, validation, assets_dir / f"{cfg['id']}_agent_error_dist.png")
    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; agent-count error distribution",
        render.embed_image(relpath(agent_png, md_dir)),
        f'<p class="note">{agent_caption}</p>',
    ))

    dwelling_png, dwelling_caption = mpl_charts.dwelling_error_distribution_mpl(
        cfg, validation, assets_dir / f"{cfg['id']}_dwelling_error_dist.png")
    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; dwelling-count error distribution, by status",
        render.embed_image(relpath(dwelling_png, md_dir)),
        f'<p class="note">{dwelling_caption}</p>',
    ))

    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; agent-count mismatches (genuine defects)",
        charts_pop.agent_mismatch_md(validation, agents),
    ))

    matched, shapefile_only, counts = data_pop.deso_choropleth_data(cfg, validation)
    p1, p2 = mpl_charts.deso_choropleth_mpl(cfg, matched, shapefile_only, assets_dir, cfg["id"])
    visible_note = (
        "no genuine mismatches fall inside this shapefile's coverage in this run"
        if counts["agent_mismatches_visible_on_map"] == 0 and counts["agent_mismatches_total"] > 0
        else f"{counts['agent_mismatches_visible_on_map']:,} of {counts['agent_mismatches_total']:,} "
             f"genuine agent-count mismatch(es) fall inside this shapefile's coverage"
    )
    map_caption = (
        f'<p class="note">DeSO join: {counts["matched"]:,} tracts matched (colored above), '
        f'{counts["dynamo_only"]:,} dynamo tracts have no shapefile polygon (2025-vintage-only zones, '
        f'not shown), {counts["shapefile_only"]:,} shapefile polygons have no dynamo data (2018-vintage-only '
        f"zones, hatched grey above). Permanent DeSO 2018-vs-2025 vintage mismatch between this shapefile "
        f"and the data release -- see population_schema.json. Note: {visible_note}.</p>"
    )
    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; DeSO error map",
        '<div class="two-col">'
        f'<div class="col">{render.embed_image(relpath(p1, md_dir))}</div>'
        f'<div class="col">{render.embed_image(relpath(p2, md_dir))}</div>'
        "</div>",
        map_caption,
    ))

    # Part D: per-column synthetic-vs-ground-truth comparison -- replaces
    # Part C's tier-provenance chart in THIS (PDF) deck only, on request:
    # tier provenance answers "how was this assigned" (a real local draw vs.
    # a fallback), which wasn't a clear enough answer to "is the result any
    # good" -- this instead pairs each (group, category) combination's
    # ground-truth proportion against its synthetic proportion and scatters
    # them, y=x meaning a perfect match, with a companion Pearson r /
    # Spearman rho / Earth Mover's Distance table. Gated on the presence of
    # the new ground_truth_tables/assignment_parquets config fields (not
    # just has_population_data(cfg)'s three original fields), falling back
    # to the old tier-provenance chart for any config that predates them --
    # population_charts.py's own Bokeh version of Part C is untouched
    # either way, this swap is PDF-specific.
    if "ground_truth_tables" in cfg and "assignment_parquets" in cfg:
        # One page per measurement (family_type/age/activity/sector), on
        # request -- replaces the old 2x2 proportion-only grid + separate
        # stats slide. Each page: probability scatter | count scatter |
        # combined metrics table, one row, plus a short measurement
        # description caption -- see population_data.py's Part D/D2 module
        # docstrings and mpl_charts.measurement_validation_scatters_mpl's
        # own docstring for what each panel answers and why they're paired.
        for column in data_pop.COLUMN_GROUND_TRUTH_FUNCS:
            prob = data_pop.COLUMN_GROUND_TRUTH_FUNCS[column](cfg)
            prob["stats"] = data_pop.comparison_stats(prob["x"], prob["y"])
            count = data_pop.COLUMN_TRACT_COUNT_FUNCS[column](cfg)
            count["stats"] = data_pop.count_comparison_stats(count["category"], count["x"], count["y"])

            prob_png, count_png, chart_notes = mpl_charts.measurement_validation_scatters_mpl(
                cfg, column, prob, count,
                assets_dir / f"{cfg['id']}_{column}_prob.png",
                assets_dir / f"{cfg['id']}_{column}_count.png",
            )
            stats_md = charts_pop.measurement_stats_md(prob["stats"], count["stats"])
            description = data_pop.MEASUREMENT_DESCRIPTIONS.get(
                column, f"(no description written yet for `{column}`)")
            note_html = (f'<p class="note" style="margin-top:6px">{" ".join(chart_notes)}</p>'
                         if chart_notes else "")

            sections.append(render.slide(
                f"## Validation &mdash; {label} &mdash; `{column}` assignment vs. ground truth",
                note_html,
                '<div class="two-col">'
                f'<div class="col">{render.embed_image(relpath(prob_png, md_dir))}</div>'
                f'<div class="col">{render.embed_image(relpath(count_png, md_dir))}</div>'
                f'<div class="col">\n\n{stats_md}\n\n</div>'
                "</div>",
                f'<p class="note" style="margin-top:6px">{description}</p>',
            ))
    else:
        tier_data = data_pop.tier_provenance(cfg)
        tier_png, tier_caption = mpl_charts.tier_provenance_grid_mpl(
            cfg, tier_data, assets_dir / f"{cfg['id']}_tier_provenance.png")
        sections.append(render.slide(
            f"## Validation &mdash; {label} &mdash; assignment tier provenance "
            "(family_type / age / activity / sector)",
            render.embed_image(relpath(tier_png, md_dir)),
            f'<p class="note">{tier_caption}</p>',
        ))

    return sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True,
        help="Path to a project config JSON (see configs/dynamo_full.json).",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"config file not found: {config_path}")
    cfg, schema = load_config(config_path)

    output_path = resolve(cfg["output_json"])
    if not output_path.is_file():
        print(f"BLOCKED: {output_path} does not exist yet -- not building {cfg['short_label']}'s "
              f"Full Report PDF (its Output half can't be built without it; see RPM-002 Sec.1 / "
              f"RPM-003 Sec.1). Re-run this command once the file exists.")
        return

    out_md = resolve(cfg["output_md"]).with_name(f"{cfg['id']}_full_report_pdf.md")
    out_pdf = resolve(cfg["output_md"]).with_name(f"{cfg['id']}_full_report.pdf")
    md_dir = out_md.parent
    assets_dir = md_dir / "pdf_assets" / cfg["id"]
    assets_dir.mkdir(parents=True, exist_ok=True)

    sections = build_input_sections(cfg, schema, assets_dir, md_dir)
    sections += build_output_sections(cfg, schema, assets_dir, md_dir)

    # PMD-022: Methodology (conditioning DAG) moved here, right before
    # Validation -- narratively it documents *how* each attribute is
    # assigned (its parent set/ladder), which belongs immediately ahead of
    # the pages that check that assignment against its own ground truth,
    # not ahead of Output's household-solve fidelity content (a different
    # kind of "ground truth" -- input demand vs. solved allocation, not
    # attribute vs. source table). Only emitted when Validation itself will
    # be (same `has_population_data` gate, right below) -- no Methodology
    # slide for a config with no Validation section to precede.
    has_population = build_population_report.has_population_data(cfg)
    if has_population and cfg["id"] in DYNAMO_DAG_VERSION:
        sections += build_methodology_sections(cfg, assets_dir, md_dir)

    # RPM-004's Validation section -- same config-field gate as the HTML
    # path (build_full_report.py), not an `id == "dynamo"` special-case.
    if has_population:
        sections += build_population_sections(cfg, schema, assets_dir, md_dir)

    # No Bokeh resources to embed for this deck -- every chart is a static
    # image, there's no JS at all. build_marp_source() skips the <script>
    # tag entirely when resources_js is falsy (see its own comment for why
    # emitting an empty one specifically broke the PDF's title slide).
    md = render.build_marp_source(cfg, sections, "", report_title="Full Report (PDF)", theme="light")

    out_md.write_text(md)
    print(f"Wrote {out_md} ({len(md):,} chars)")

    subprocess.run(
        ["marp", str(out_md), "--pdf", "--allow-local-files", "-o", str(out_pdf)],
        check=True, cwd=REPO_ROOT,
    )
    print(f"Rendered {out_pdf}")


if __name__ == "__main__":
    main()
