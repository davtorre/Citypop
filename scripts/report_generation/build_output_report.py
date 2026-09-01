"""
Output Data Report builder (Marp + Bokeh) -- config-driven, one project per
run. Sibling to build_report.py (RPM-001, Input side); see RPM-002 for the
brief this implements.

Loads a project's Input catalogs (household_config/census_tracts, same as
the Input report) plus its solver-output JSON, resolves every tract's
sparse_vector back to agent/size totals (output_data.py, following
schemas/output_schema.json's procedure), builds the six Sec.3 analyses
(output_charts.py), and renders the same self-contained offline Marp deck
convention as build_report.py.

Run:
    source scripts/report_generation/.venv/bin/activate
    cd scripts/report_generation
    python build_output_report.py --config configs/dynamo_output.json
"""

import argparse
import subprocess
from pathlib import Path

from bokeh.resources import INLINE

import output_charts as charts_out
from data import REPO_ROOT, load_config, load_data, resolve
from output_data import load_output, reconstruct_all
import render


def build_sections(cfg, schema):
    cfg_df, ct_df = load_data(cfg)
    output = load_output(cfg)
    reconstruction = reconstruct_all(cfg, schema, cfg_df, ct_df, output)
    label = cfg["short_label"]
    sections = [render.slide(f"# Output &mdash; {label}", "", section=True)]

    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; solve summary",
        charts_out.solve_summary_md(output, ct_df, reconstruction),
    ))

    status_fig, status_caption = charts_out.status_breakdown_bar(cfg, output)
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; status breakdown",
        render.embed(status_fig),
        status_caption,
    ))

    # National error triptych -- not a numbered Sec.3 item, added on request.
    triptych = charts_out.national_error_triptych(cfg, schema, reconstruction)
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; national totals: relative error",
        render.embed(triptych),
    ))

    agent_fig, agent_caption = charts_out.agent_fidelity_scatter(cfg, reconstruction["tract_rows"])
    hh_fig, hh_caption = charts_out.household_fidelity_scatter(cfg, reconstruction["bucket_rows"])
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; reconstruction fidelity",
        '<div class="two-col">'
        f'<div class="col">{render.embed(agent_fig)}</div>'
        f'<div class="col">{render.embed(hh_fig)}</div>'
        "</div>",
        agent_caption,
        hh_caption,
    ))

    # Per-(tract, agent-column) fitted-vs-ground-truth -- not a numbered
    # Sec.3 item, added on request. Paired with the *existing* Sec.3.4
    # household chart (already at (tract, bucket) granularity) rather than
    # a new duplicate of it -- see output_charts.agent_fitted_scatter's
    # docstring.
    agent_fit_fig, agent_fit_caption = charts_out.agent_fitted_scatter(cfg, reconstruction["agent_rows"])
    hh_fig2, hh_caption2 = charts_out.household_fidelity_scatter(cfg, reconstruction["bucket_rows"])
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; fitted vs. ground truth, per tract",
        '<div class="two-col">'
        f'<div class="col">{render.embed(agent_fit_fig)}</div>'
        f'<div class="col">{render.embed(hh_fig2)}</div>'
        "</div>",
        agent_fit_caption,
        hh_caption2,
    ))

    prob_fig, never_used_note, never_used_table = charts_out.solved_vs_declared_probability(
        cfg, cfg_df, reconstruction)
    prob_blocks = [render.embed(prob_fig), never_used_note]
    if never_used_table:
        prob_blocks.append(never_used_table)
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; solved vs. declared household-type probability",
        *prob_blocks,
    ))

    # Solved-vs-declared by Input rank -- not a numbered Sec.3 item, added
    # on request ("do the probability ranks as we did in the input, but
    # with the output... use the [input's] rank order").
    rank_layout = charts_out.solved_rank_probability_layout(cfg, cfg_df, reconstruction)
    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; household-type probability vs. Input rank",
        render.embed(rank_layout),
    ))

    sections.append(render.slide(
        f"## Output &mdash; {label} &mdash; extra configs",
        charts_out.extra_configs_md(output, reconstruction),
    ))

    return sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True,
        help="Path to a project config JSON (see configs/dynamo_output.json). "
             "Relative paths resolve against the repo root.",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"config file not found: {config_path}")
    cfg, schema = load_config(config_path)

    output_path = resolve(cfg["output_json"])
    if not output_path.is_file():
        print(f"BLOCKED: {output_path} does not exist yet -- not building {cfg['short_label']}'s "
              f"Output report. This is expected if the solver run hasn't finished (see RPM-002 "
              f"Sec.1); re-run this command once the file exists.")
        return

    sections = build_sections(cfg, schema)
    resources_js = "\n".join(INLINE.js_raw)
    md = render.build_marp_source(cfg, sections, resources_js, report_title="Output Data Report")

    out_md = resolve(cfg["output_md"])
    out_html = resolve(cfg["output_html"])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md)
    print(f"Wrote {out_md} ({len(md):,} chars)")

    subprocess.run(
        ["marp", str(out_md), "--html", "-o", str(out_html)],
        check=True, cwd=REPO_ROOT,
    )
    print(f"Rendered {out_html}")


if __name__ == "__main__":
    main()
