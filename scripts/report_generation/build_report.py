"""
Input Data Report builder (Marp + Bokeh) -- config-driven, one project per
run.

Each project (data source) gets its own config JSON under configs/ (see
configs/dynamo.json for the field reference). Loads that project's
household_config/census_tracts CSVs (data.py), builds the three content
sections -- population pyramid & household sizes, agents-vs-households &
population balance, household-type probability vs. rank (charts.py) --
embeds each Bokeh figure via bokeh.embed.components(), assembles one Marp
markdown deck, and renders it to static HTML via the `marp` CLI (render.py).

Run:
    source scripts/report_generation/.venv/bin/activate
    cd scripts/report_generation
    python build_report.py --config configs/dynamo.json
"""

import argparse
import subprocess
from pathlib import Path

from bokeh.resources import INLINE

import charts
from data import REPO_ROOT, load_config, load_data, resolve, valid_tracts
import render


def build_sections(cfg, schema):
    cfg_df, ct = load_data(cfg)
    label = cfg["short_label"]
    sections = [render.slide(f"# Input &mdash; {label}", "", section=True)]

    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; entities",
        charts.entity_list_md(schema),
    ))

    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; area / config counts",
        charts.area_config_counts(cfg, cfg_df, ct),
        '<p class="note">Catalog rows = one row per (macroregion, size, composition) triple. '
        "Unique compositions = distinct `household_conf` strings, macroregion-independent.</p>",
    ))

    pyramid = charts.population_pyramid(cfg, ct, schema)
    size_bar = charts.household_size_bar(cfg, ct, schema)
    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; population pyramid & household sizes",
        '<div class="two-col">'
        f'<div class="col">{render.embed(pyramid)}</div>'
        f'<div class="col">{render.embed(size_bar)}</div>'
        "</div>",
    ))

    # ct_use: status-filtered tract set (a no-op filter for projects with no
    # status_filter, e.g. dynamo); codes/color_map are shared across both
    # charts below so the same macroregion keeps the same color in each.
    ct_use, filter_caption = valid_tracts(ct, cfg["status_filter"])
    codes, color_map = charts.macroregion_palette_for(ct_use)
    scatter = charts.scatter_agents_households(cfg, ct_use, schema, codes, color_map)
    balance = charts.population_balance_bar(cfg, ct_use, schema, codes, color_map)
    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; agents vs. households & population balance",
        '<div class="two-col">'
        f'<div class="col">{render.embed(scatter)}</div>'
        f'<div class="col">{render.embed(balance)}</div>'
        "</div>",
        f'<p class="note">{filter_caption}</p>',
    ))

    rankprob = charts.rank_probability_layout(cfg, cfg_df, schema)
    sections.append(render.slide(
        f"## Input &mdash; {label} &mdash; household-type probability vs. rank",
        render.embed(rankprob),
        '<p class="note">Metric: `prob_given_macroregion`. "All" is derived at build time '
        "(grouped by `household_conf`, summed `weighted_count` over the whole file, "
        "divided by the grand total) -- it is not a row present in the source data.</p>",
    ))

    return sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True,
        help="Path to a project config JSON (see configs/dynamo.json). "
             "Relative paths resolve against the repo root.",
    )
    args = parser.parse_args()
    # --config resolves against the current working directory (normal CLI
    # convention), unlike the paths *inside* a config file, which resolve
    # against the repo root (see data.resolve()) since they're meant to be
    # portable regardless of where the script is invoked from.
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"config file not found: {config_path}")
    cfg, schema = load_config(config_path)

    sections = build_sections(cfg, schema)
    # bokeh.resources.INLINE.js_raw is a list of JS blobs (bokeh core +
    # widgets + tables); concatenate them all and embed once, shared by
    # every figure's components() script -- not once per figure.
    resources_js = "\n".join(INLINE.js_raw)
    md = render.build_marp_source(cfg, sections, resources_js)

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
