#!/usr/bin/env python3
"""Renders Siesta's missing pooled-national "household-type probability vs.
ground-truth rank" chart, for paper/sections/validation.tex.

Context: scripts/report_generation/build_full_report_pdf.py's
build_output_sections() calls mpl_charts.national_rank_probability_mpl()
unconditionally for every config -- it is NOT Dynamo-specific. Siesta's
existing report (reports/siesta_full_report_pdf.md, built 2026-08-13) simply
predates that function's addition to the deck (first appears for Dynamo
v0.1.1, built 2026-08-17 -- see reports/pdf_assets/dynamo_v011/
dynamo_v011_national_rank.png's mtime vs. reports/pdf_assets/siesta/'s own
rank charts). Siesta's per-macroregion statistics table (already in
siesta_full_report_pdf.md's "household-type probability vs. Input rank:
statistics" section) has always included the pooled national "All" row
(Pearson r=0.8376, Spearman rho=0.7690) computed from this exact same
solved_rank_probability_data() -- the chart was just never invoked, not
missing any underlying data.

This script changes NOTHING about that pipeline: it imports
mpl_charts.national_rank_probability_mpl() (and output_data's
solved_rank_probability_data/_log_error_stats-backed stats, for a printed
cross-check) unmodified, and calls it against Siesta's real, already-solved
output (prototypes/data/siesta_output.json, produced 2026-08-11 -- the same
file every other siesta_* chart in the existing report is built from) via
the existing configs/siesta_full.json. No solver re-run, no fabricated or
resampled data, no edit to prototype_siesta.c/Makefile/checkpoint/output
files, no change to charts.py/mpl_charts.py/output_data.py/
build_full_report_pdf.py themselves.

Pure postprocessing: run with scripts/report_generation/.venv activated (no
new deps -- reuses that venv's existing polars/numpy/scipy/matplotlib):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/render_siesta_national_rank.py

Writes paper/figures/siesta_national_rank.png and prints the pooled ("All")
Pearson r / Spearman rho read straight off the same rank_data this script
hands to the chart function, for the paper-author's own cross-check against
siesta_full_report_pdf.md's stats-table "All" row.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_GEN_DIR = REPO_ROOT / "scripts" / "report_generation"
sys.path.insert(0, str(REPORT_GEN_DIR))

import mpl_charts  # noqa: E402
from data import load_config, load_data, resolve  # noqa: E402
from output_data import (  # noqa: E402
    _log_error_stats, load_output, reconstruct_all, solved_rank_probability_data,
)

CONFIG_PATH = REPORT_GEN_DIR / "configs" / "siesta_full.json"
OUT_PATH = REPO_ROOT / "paper" / "figures" / "siesta_national_rank.png"


def main():
    cfg, schema = load_config(CONFIG_PATH)

    output_path = resolve(cfg["output_json"])
    if not output_path.is_file():
        raise SystemExit(f"BLOCKED: {output_path} does not exist -- nothing to render from.")

    cfg_df, ct_df = load_data(cfg)
    output = load_output(cfg)
    reconstruction = reconstruct_all(cfg, schema, cfg_df, ct_df, output)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    path = mpl_charts.national_rank_probability_mpl(cfg, cfg_df, reconstruction, OUT_PATH)
    print(f"Wrote {path}")

    # Cross-check only -- prints the pooled "All" stats off the exact same
    # rank_data (all_g["probability"] declared vs. all_g["solved"]) the
    # chart above just plotted, using the same _log_error_stats() the
    # existing stats-table row (solved_rank_probability_stats) is built
    # from, so this number should match siesta_full_report_pdf.md's "All"
    # row (r=0.8376, rho=0.7690) exactly -- any mismatch would mean the
    # source data changed since that report was built, not a computation
    # difference in this script.
    rank_data = solved_rank_probability_data(cfg_df, reconstruction)
    all_g = rank_data["all"]
    stats = _log_error_stats(all_g["probability"].to_list(), all_g["solved"].to_list())
    print(
        f"Pooled 'All' cross-check: n_bins={stats['n_bins']:,} n_solved={stats['n_solved']:,} "
        f"n_never_solved={stats['n_never_solved']:,} log_mae={stats['log_mae']:.4f} "
        f"Pearson r={stats['pearson_r']:.4f} Spearman rho={stats['spearman_rho']:.4f} "
        f"max_log_error={stats['max_log_error']:.4f}"
    )


if __name__ == "__main__":
    main()
