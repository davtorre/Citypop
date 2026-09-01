"""
Full-Population Ground-Truth Validation + DeSO Error Map builder (Marp +
Bokeh) -- RPM-004, dynamo-only. Sibling to build_report.py/
build_output_report.py; see RPM-004 for the brief this implements.

Loads dynamo's full per-person population table (population_data.py),
reconstructs agent/dwelling counts per tract, diffs them against the
ORIGINAL declared Input (a different, external check from RPM-002's
solver-output fidelity checks), joins the result against the DeSO 2018
shapefile, and builds Part A (error distributions/tables) + Part B (the
choropleth) as Marp slides, reusing this codebase's existing chrome/hover
conventions throughout.

Dynamo-only, deliberately not generalized -- see the brief's own Non-goals.
This module (and build_full_report.py's use of it) is gated on the presence
of `full_population_parquet`/`deso_shapefile` in the project config, not on
`id == "dynamo"`, so siesta's config (which has neither) is naturally
skipped without a source-name special-case.

Run:
    source scripts/report_generation/.venv/bin/activate
    cd scripts/report_generation
    python build_population_report.py --config configs/dynamo_full.json
"""

import argparse
import subprocess
from pathlib import Path

from bokeh.resources import INLINE

from data import REPO_ROOT, load_config, load_data, resolve
import population_charts as charts_pop
import population_data as data_pop
import render

# Config fields that must all be present for RPM-004's section to apply --
# checked by has_population_data(), the single gate build_full_report.py/
# build_full_report_pdf.py both use instead of an `id == "dynamo"` special-case.
REQUIRED_FIELDS = ["full_population_parquet", "population_schema_json", "deso_shapefile"]


def has_population_data(cfg):
    return all(cfg.get(k) for k in REQUIRED_FIELDS)


def build_sections(cfg, schema):
    cfg_df, ct_df = load_data(cfg)
    label = cfg["short_label"]
    sections = [render.slide(f"# Validation &mdash; {label}", "", section=True)]

    validation = data_pop.ground_truth_validation(cfg, schema, ct_df)
    agents = schema["agent_columns_order"]

    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; ground-truth reconstruction summary",
        charts_pop.validation_summary_md(validation),
        "\n**Dwelling-count exact match, by status** (one-sided for `population_over`/"
        "`population_under` -- solver may add/remove dwellings there by design, so "
        "non-exact is expected, not a defect):\n\n" + charts_pop.dwelling_status_md(validation),
    ))

    agent_fig, agent_caption = charts_pop.agent_error_distribution(cfg, validation)
    dwelling_fig, dwelling_caption = charts_pop.dwelling_error_distribution(cfg, validation)
    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; agent-count error distribution",
        render.embed(agent_fig),
        agent_caption,
    ))
    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; dwelling-count error distribution, by status",
        render.embed(dwelling_fig),
        dwelling_caption,
    ))

    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; agent-count mismatches (genuine defects)",
        charts_pop.agent_mismatch_md(validation, agents),
    ))

    matched, shapefile_only, counts = data_pop.deso_choropleth_data(cfg, validation)
    map_layout, map_caption = charts_pop.deso_choropleth_layout(cfg, matched, shapefile_only, counts)
    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; DeSO error map",
        render.embed(map_layout),
        map_caption,
    ))

    # Part C: assignment-tier provenance for family_type/age/activity/sector
    # -- added alongside RPM-004, not part of its original brief (those four
    # fields have no per-tract ground truth the way agents/dwellings do; see
    # population_data.py's own Part C docstring for what this answers
    # instead).
    tier_data = data_pop.tier_provenance(cfg)
    tier_layout, tier_caption = charts_pop.tier_provenance_grid(cfg, tier_data)
    sections.append(render.slide(
        f"## Validation &mdash; {label} &mdash; assignment tier provenance "
        "(family_type / age / activity / sector)",
        render.embed(tier_layout),
        tier_caption,
    ))

    return sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True,
        help="Path to a project config JSON with full_population_parquet/population_schema_json/"
             "deso_shapefile set (see configs/dynamo_full.json). Relative paths resolve against "
             "the repo root.",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"config file not found: {config_path}")
    cfg, schema = load_config(config_path)

    if not has_population_data(cfg):
        missing = [k for k in REQUIRED_FIELDS if not cfg.get(k)]
        print(f"BLOCKED: {config_path} is missing {missing} -- this report is dynamo-only "
              f"(RPM-004); not building for {cfg['short_label']}.")
        return

    sections = build_sections(cfg, schema)
    resources_js = "\n".join(INLINE.js_raw)
    md = render.build_marp_source(cfg, sections, resources_js, report_title="Ground-Truth Validation Report")

    out_md = resolve(cfg["output_md"]).with_name(f"{cfg['id']}_population_report.md")
    out_html = resolve(cfg["output_html"]).with_name(f"{cfg['id']}_population_report.html")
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
