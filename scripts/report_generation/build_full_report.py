"""
Full Report builder (Marp + Bokeh) -- Part A of RPM-003. Merges a project's
already-built Input and Output decks into one HTML file by concatenating
their `build_sections(cfg, schema)` return values unchanged: no chart
regeneration, no re-titling. The `Input --`/`Output --` slide-heading
prefix convention (RPM-001 Sec.1) exists specifically so this concatenation
never collides.

Run:
    source scripts/report_generation/.venv/bin/activate
    cd scripts/report_generation
    python build_full_report.py --config configs/dynamo_full.json
"""

import argparse
import subprocess
from pathlib import Path

from bokeh.resources import INLINE

import build_output_report
import build_population_report
import build_report
from data import REPO_ROOT, load_config, resolve
import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True,
        help="Path to a project config JSON (see configs/dynamo_full.json). Must carry every "
             "field both build_report.build_sections() and build_output_report.build_sections() "
             "need -- the *_output.json configs already are such a superset of the *.json ones.",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"config file not found: {config_path}")
    cfg, schema = load_config(config_path)

    output_path = resolve(cfg["output_json"])
    if not output_path.is_file():
        print(f"BLOCKED: {output_path} does not exist yet -- not building {cfg['short_label']}'s "
              f"Full report (its Output half can't be built without it; see RPM-002 Sec.1 / "
              f"RPM-003 Sec.1). Re-run this command once the file exists.")
        return

    # No extra title slide built here -- build_marp_source() already
    # constructs one (and is where resources_js gets embedded, exactly
    # once); report_title="Full Report" is enough to make that title slide
    # correct for the merge. Input's and Output's own section-divider
    # slides (`# Input -- Dynamo`, `# Output -- Dynamo`) already provide
    # the internal structure.
    sections = build_report.build_sections(cfg, schema) + build_output_report.build_sections(cfg, schema)

    # RPM-004's Validation section, appended third -- gated on the presence
    # of full_population_parquet/population_schema_json/deso_shapefile in
    # this config, NOT on `id == "dynamo"` (the brief's own instruction):
    # siesta's config has none of these fields (no equivalent pipeline
    # exists for it -- see RPM-004's own Non-goals), so this naturally no-ops
    # for siesta without a source-name special-case anywhere in this file.
    if build_population_report.has_population_data(cfg):
        sections += build_population_report.build_sections(cfg, schema)

    resources_js = "\n".join(INLINE.js_raw)
    md = render.build_marp_source(cfg, sections, resources_js, report_title="Full Report")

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
