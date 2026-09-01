"""
Single-page prototype for the redesigned per-measurement validation page
(Part D2) -- builds exactly ONE Marp slide for ONE column (default:
`activity`), not a full report, so the new layout (probability scatter +
count scatter side by side, metrics table, measurement description) can be
reviewed on its own before wiring it into build_full_report_pdf.py's Part D
in place of the old 2x2 grid.

Run:
    source scripts/report_generation/.venv/bin/activate
    cd scripts/report_generation
    python build_measurement_prototype.py --config configs/dynamo_full_v011.json --column activity
"""

import argparse
import subprocess
from pathlib import Path

import mpl_charts
import population_charts as charts_pop
import population_data as data_pop
import render
from data import REPO_ROOT, load_config, resolve


def build_measurement_slide(cfg, column, assets_dir, md_dir):
    label = cfg["short_label"]
    prob_func = data_pop.COLUMN_GROUND_TRUTH_FUNCS[column]
    count_func = data_pop.COLUMN_TRACT_COUNT_FUNCS[column]

    prob = prob_func(cfg)
    prob["stats"] = data_pop.comparison_stats(prob["x"], prob["y"])
    count = count_func(cfg)
    count["stats"] = data_pop.count_comparison_stats(count["category"], count["x"], count["y"])

    prob_png, count_png, chart_notes = mpl_charts.measurement_validation_scatters_mpl(
        cfg, column, prob, count,
        assets_dir / f"{cfg['id']}_{column}_prob.png",
        assets_dir / f"{cfg['id']}_{column}_count.png",
    )
    stats_md = charts_pop.measurement_stats_md(prob["stats"], count["stats"])
    description = data_pop.MEASUREMENT_DESCRIPTIONS.get(
        column, f"(no description written yet for `{column}`)")

    note_html = ""
    if chart_notes:
        # Tight top margin (the deck's default .note margin-top:44px is
        # tuned for a caption sitting alone under a single chart -- on this
        # already-dense slide it just eats vertical budget the description
        # below needs).
        note_html = f'<p class="note" style="margin-top:6px">{" ".join(chart_notes)}</p>'

    def rel(p):
        return str(Path(p).resolve().relative_to(md_dir))

    return render.slide(
        f"## Validation &mdash; {label} &mdash; `{column}` assignment vs. ground truth",
        note_html,
        # Three side-by-side columns (probability plot | count plot | metrics
        # table) via the existing .two-col/.col flex CSS -- that class is a
        # generic flex-row, not literally limited to two children.
        '<div class="two-col">'
        f'<div class="col">{render.embed_image(rel(prob_png))}</div>'
        f'<div class="col">{render.embed_image(rel(count_png))}</div>'
        f'<div class="col">\n\n{stats_md}\n\n</div>'
        "</div>",
        f'<p class="note" style="margin-top:6px">{description}</p>',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--column", default="activity",
                         choices=list(data_pop.COLUMN_GROUND_TRUTH_FUNCS))
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"config file not found: {config_path}")
    cfg, schema = load_config(config_path)

    out_md = resolve(cfg["output_md"]).with_name(f"{cfg['id']}_measurement_prototype.md")
    out_pdf = resolve(cfg["output_md"]).with_name(f"{cfg['id']}_measurement_prototype.pdf")
    md_dir = out_md.parent
    assets_dir = md_dir / "pdf_assets" / f"{cfg['id']}_proto"
    assets_dir.mkdir(parents=True, exist_ok=True)

    sections = [build_measurement_slide(cfg, args.column, assets_dir, md_dir)]
    md = render.build_marp_source(cfg, sections, "", report_title="Measurement Validation Prototype", theme="light")

    out_md.write_text(md)
    print(f"Wrote {out_md} ({len(md):,} chars)")

    subprocess.run(
        ["marp", str(out_md), "--pdf", "--allow-local-files", "-o", str(out_pdf)],
        check=True, cwd=REPO_ROOT,
    )
    print(f"Rendered {out_pdf}")


if __name__ == "__main__":
    main()
