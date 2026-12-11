"""
RPM-006-B: Input + Output section payloads for the interactive report.

Every number here comes from the same data function the PDF deck
(build_full_report_pdf.build_input_sections / build_output_sections) calls --
data.py, output_data.py, charts.py's/output_charts.py's markdown-table
builders and palette.py. Tables are taken from those *_md() builders' own
output (parsed back into rows), so a table cell is byte-for-byte the string
the PDF prints. Charts get the raw arrays behind the PDF's matplotlib figures.

Contract: brief RPM-006 Sec.7.1 -- each function returns a list of section
dicts; chart kinds are namespaced `io.*` (rendered by js/charts_io.js).
"""

import html
import math
import re
import sys
from pathlib import Path

_RG = Path(__file__).resolve().parents[1]
if str(_RG) not in sys.path:
    sys.path.insert(0, str(_RG))

import charts  # noqa: E402  (markdown table builders; same calls as the PDF)
import data as data_mod  # noqa: E402
import output_charts  # noqa: E402
import output_data as od  # noqa: E402
from palette import macroregion_colors  # noqa: E402

# Above this many rows a fidelity scatter is collapsed to its distinct
# (declared, reconstructed, status, flagged) points with a multiplicity -- the
# plotted picture is identical (the PDF overplots the same integer points),
# and hover then names one example tract plus the count it stands for.
DEDUPE_ABOVE = 20_000


# ── helpers ─────────────────────────────────────────────────────────────────

def _sig(x, digits=6):
    """Float rounded to `digits` significant digits; NaN/inf/None -> None."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return float(f"{x:.{digits}g}")


def _sigs(xs, digits=6):
    return [_sig(v, digits) for v in xs]


_CODE_RE = re.compile(r"`([^`]*)`")
_BOLD_RE = re.compile(r"\*\*([^*]*)\*\*")
_ITAL_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")


def _cell_text(cell):
    """Markdown table cell -> plain text (core renders table cells as text)."""
    cell = cell.strip()
    cell = _BOLD_RE.sub(r"\1", cell)
    cell = _ITAL_RE.sub(r"\1", cell)
    cell = _CODE_RE.sub(r"\1", cell)
    return html.unescape(cell)


def _md_inline_html(text):
    """Tiny markdown-inline -> HTML for prose lines (code, bold, italics)."""
    out = html.escape(html.unescape(text), quote=False)
    out = _CODE_RE.sub(r"<code>\1</code>", out)
    out = _BOLD_RE.sub(r"<strong>\1</strong>", out)
    out = _ITAL_RE.sub(r"<em>\1</em>", out)
    return out


def _md_to_blocks(md):
    """Splits a *_md() builder's output into table / html blocks, in order.
    Only the GFM subset those builders emit is handled: pipe tables, blank-
    line-separated paragraphs."""
    blocks, para, table = [], [], []

    def flush_para():
        if para:
            blocks.append({"type": "html", "html": f"<p>{_md_inline_html(' '.join(para))}</p>"})
            para.clear()

    def flush_table():
        if table:
            header = [_cell_text(c) for c in table[0].strip().strip("|").split("|")]
            rows = [[_cell_text(c) for c in line.strip().strip("|").split("|")]
                    for line in table[2:]]
            blocks.append({"type": "table", "columns": header, "rows": rows})
            table.clear()

    for line in md.splitlines():
        if line.strip().startswith("|"):
            flush_para()
            table.append(line)
        elif not line.strip():
            flush_para()
            flush_table()
        else:
            flush_table()
            para.append(line.strip())
    flush_para()
    flush_table()
    return blocks


def _md_table(md):
    tables = [b for b in _md_to_blocks(md) if b["type"] == "table"]
    assert len(tables) == 1, f"expected exactly one table in:\n{md}"
    return tables[0]


def _note(*texts):
    texts = [t for t in texts if t]
    if not texts:
        return None
    return "".join(f"<p class='note'>{_md_inline_html(t)}</p>" for t in texts)


def _section(group, slug, eyebrow, title, blocks, note_html=None):
    return {"id": f"{group.lower()}-{slug}", "group": group, "eyebrow": eyebrow,
            "title": title, "blocks": blocks, "note_html": note_html}


def _conf_index(confs):
    """Dictionary-encodes household_conf strings: (unique list, index map)."""
    uniq = sorted(set(confs))
    return uniq, {c: i for i, c in enumerate(uniq)}


def _status_lookup(cfg):
    """census_tract_ID -> solver status, for hover on Input charts (a lookup,
    not a metric). Empty when the output file is absent."""
    path = data_mod.resolve(cfg["output_json"])
    if not path.is_file():
        return {}
    return {tid: e["status"] for tid, e in od.load_output(cfg)["data"].items()}


# ── Input ───────────────────────────────────────────────────────────────────

def build_input_sections(cfg, schema):
    cfg_df, ct = data_mod.load_data(cfg)
    G = "Input"
    sections = []

    # entities
    agents = schema["agent_columns_order"]
    sizes = schema["dwelling_columns_order"]
    tags = lambda xs: " ".join(f"<span class='tag'>{html.escape(x)}</span>" for x in xs)  # noqa: E731
    sections.append(_section(G, "entities", "INPUT · ENTITIES", "Entities", [
        {"type": "html", "html": f"<p><strong>Agent types</strong> ({len(agents)})</p><p>{tags(agents)}</p>"},
        {"type": "html", "html": f"<p><strong>Household sizes</strong> ({len(sizes)})</p><p>{tags(sizes)}</p>"},
    ]))

    # area / config counts -- the PDF's own two markdown tables
    sections.append(_section(G, "counts", "INPUT · AREA / CONFIG COUNTS", "Area / config counts", [
        {"type": "row", "blocks": [
            _md_table(charts.area_config_counts(cfg, cfg_df, ct)),
            _md_table(charts.agent_sex_counts_md(cfg, ct, schema)),
        ]},
    ]))

    # population pyramid + household sizes
    pyr = data_mod.population_pyramid_data(cfg, ct, schema)
    hh = data_mod.household_size_data(ct, schema)
    sections.append(_section(G, "pyramid", "INPUT · POPULATION", "Population pyramid & household sizes", [
        {"type": "row", "blocks": [
            {"type": "chart", "kind": "io.pyramid", "id": "c-input-pyramid", "height": 420, "data": {
                "labels": pyr["labels"], "male_abs": pyr["male_abs"], "female_abs": pyr["female_abs"],
                "male_pct": _sigs(pyr["male_pct"]), "female_pct": _sigs(pyr["female_pct"]),
            }},
            {"type": "chart", "kind": "io.hhsize", "id": "c-input-hhsize", "height": 420, "data": {
                "sizes": hh["sizes"], "counts": hh["counts"], "pct": _sigs(hh["pct"]),
            }},
        ]},
    ]))

    # agents vs households + population balance
    ct_use, filter_caption = data_mod.valid_tracts(ct, cfg["status_filter"])
    codes, color_map = charts.macroregion_palette_for(ct_use)
    sc = data_mod.agents_households_data(cfg, ct_use, schema)
    status = _status_lookup(cfg)
    tract_ids = ct_use["census_tract_ID"].to_list()
    bal = data_mod.population_balance_data(cfg, ct_use, schema)
    order = data_mod.BALANCE_ORDER
    sections.append(_section(G, "balance", "INPUT · AGENTS VS. HOUSEHOLDS",
                             "Agents vs. households & population balance", [
        {"type": "row", "blocks": [
            {"type": "chart", "kind": "io.scatter_agents", "id": "c-input-scatter", "height": 460, "data": {
                "tract": tract_ids,
                "macroregion": [str(m) for m in sc["macroregion"]],
                "agents": [int(v) for v in sc["x"]],
                "capacity": [int(v) for v in sc["y"]],
                "status": [status.get(t) for t in tract_ids],
                "codes": codes, "colors": [color_map[c] for c in codes],
            }},
            {"type": "chart", "kind": "io.balance", "id": "c-input-balance", "height": 460, "data": {
                "typologies": order, "codes": codes, "colors": [color_map[c] for c in codes],
                "counts": [[int(bal.get((t, c), 0)) for t in order] for c in codes],
                "n_tracts": ct_use.height,
            }},
        ]},
    ], _note(filter_caption)))

    # rank-probability: PDF pages 1/3..3/3 merged into one dropdown chart
    rp = data_mod.rank_probability_data(cfg_df)
    confs, cidx = _conf_index(cfg_df["household_conf"].to_list())
    regions = {}
    for code in rp["codes"]:
        g = rp["per_mr"][code]
        regions[code] = {"conf": [cidx[c] for c in g["household_conf"].to_list()],
                         "rank": g["rank"].to_list(),
                         "p": _sigs(g["prob_given_macroregion"].to_list())}
    all_g = rp["all"]
    sections.append(_section(G, "rank", "INPUT · HOUSEHOLD TYPES",
                             "Household-type probability vs. rank", [
        {"type": "chart", "kind": "io.rank_probability", "id": "c-input-rank", "height": 520, "data": {
            "mode": "input", "confs": confs, "codes": rp["codes"],
            "all": {"conf": [cidx[c] for c in all_g["household_conf"].to_list()],
                    "rank": all_g["rank"].to_list(), "p": _sigs(all_g["probability"].to_list())},
            "regions": regions,
        }},
    ], _note("Pick a macroregion from the dropdown; the national \"All\" curve stays as a dashed "
             "reference. Rank is dense, by descending declared probability (log-log). "
             "Replaces the PDF's three paginated small-multiples pages.")))

    return sections


# ── Output ──────────────────────────────────────────────────────────────────

def _fidelity_chart(chart_id, df, x_col, y_col, xlabel, ylabel, extra_col=None):
    """Scatter payload for a flagged declared-vs-reconstructed frame (from
    output_data.*_flags). Dedupes to distinct points past DEDUPE_ABOVE."""
    x = df[x_col].to_list()
    y = df[y_col].to_list()
    st = df["status"].to_list()
    fl = df["flagged"].to_list()
    tid = df["census_tract_ID"].to_list()
    ex = df[extra_col].to_list() if extra_col else None
    n_rows = len(x)
    if n_rows > DEDUPE_ABOVE:
        groups = {}
        for i in range(n_rows):
            key = (x[i], y[i], st[i], fl[i])
            if key in groups:
                groups[key][0] += 1
            else:
                groups[key] = [1, tid[i], ex[i] if ex else None]
        keys = list(groups)
        out = {"x": [k[0] for k in keys], "y": [k[1] for k in keys],
               "status": [k[2] for k in keys], "flagged": [bool(k[3]) for k in keys],
               "n": [groups[k][0] for k in keys], "tract": [groups[k][1] for k in keys]}
        if ex:
            out["extra"] = [groups[k][2] for k in keys]
        deduped = True
    else:
        out = {"x": x, "y": y, "status": st, "flagged": [bool(f) for f in fl], "tract": tid}
        if ex:
            out["extra"] = ex
        deduped = False
    out.update(xlabel=xlabel, ylabel=ylabel, n_rows=n_rows, deduped=deduped,
               extra_label=extra_col, status_order=output_charts.STATUS_ORDER)
    return {"type": "chart", "kind": "io.fidelity_scatter", "id": chart_id, "height": 440, "data": out}


def _stats_row(summary_label, summary_md, breakdown_label, breakdown_pages):
    """Mirrors build_full_report_pdf._merged_or_split_stats_slides: summary
    table next to the (unpaginated -- one scrolling table) breakdown table."""
    breakdown = _md_table("".join(
        p if i == 0 else "\n".join(p.splitlines()[2:]) + "\n" for i, p in enumerate(breakdown_pages)))
    return [
        {"type": "row", "blocks": [
            {"type": "html", "html": f"<p class='table-caption'><strong>{html.escape(summary_label)}</strong></p>"},
            {"type": "html", "html": f"<p class='table-caption'><strong>{html.escape(breakdown_label)}</strong></p>"},
        ]},
        {"type": "row", "blocks": [_md_table(summary_md), breakdown]},
    ]


def build_output_sections(cfg, schema):
    cfg_df, ct_df = data_mod.load_data(cfg)
    output = od.load_output(cfg)
    rec = od.reconstruct_all(cfg, schema, cfg_df, ct_df, output)
    G = "Output"
    sections = []

    # solve summary
    sections.append(_section(G, "solve-summary", "OUTPUT · SOLVE SUMMARY", "Solve summary",
                             _md_to_blocks(output_charts.solve_summary_md(output, ct_df, rec))))

    # status breakdown
    sb = od.status_breakdown_data(output, output_charts.STATUS_ORDER)
    sections.append(_section(G, "status", "OUTPUT · STATUS", "Status breakdown", [
        {"type": "chart", "kind": "io.status_bar", "id": "c-output-status", "height": 380, "data": {
            "statuses": sb["present"], "counts": [sb["counts"][s] for s in sb["present"]],
            "total": sb["total"],
        }},
    ], _note(sb["caption"])))

    # national totals: relative error (triptych)
    err = od.national_error_data(cfg, schema, rec)
    hh_nat = od.national_household_size_data(schema, rec)
    pop_stats = od.national_agent_error_stats(rec)
    hh_stats = od.national_household_error_stats(schema, rec)
    hh_by_size = {r["label"]: r for r in hh_stats["rows"]}
    sections.append(_section(G, "national-error", "OUTPUT · NATIONAL TOTALS",
                             "National totals: relative error", [
        {"type": "row", "blocks": [
            {"type": "chart", "kind": "io.national_age_error", "id": "c-output-nat-age", "height": 460, "data": {
                "ages": err["ages"], "male_err": _sigs(err["male_err"]), "female_err": _sigs(err["female_err"]),
                "male_declared": err["male_declared"], "male_reconstructed": err["male_reconstructed"],
                "female_declared": err["female_declared"], "female_reconstructed": err["female_reconstructed"],
            }},
            {"type": "chart", "kind": "io.national_cat_error", "id": "c-output-nat-cat", "height": 220, "data": {
                "cats": err["cats"], "errs": _sigs(err["errs"]),
                "declared": err["cat_declared"], "reconstructed": err["cat_reconstructed"],
            }},
        ]},
        {"type": "chart", "kind": "io.national_hhsize", "id": "c-output-nat-hh", "height": 340, "data": {
            "sizes": hh_nat["sizes"], "declared_pct": _sigs(hh_nat["declared_pct"]),
            "solved_pct": _sigs(hh_nat["solved_pct"]),
            "declared": [int(hh_by_size[s]["declared"]) for s in hh_nat["sizes"]],
            "reconstructed": [int(hh_by_size[s]["reconstructed"]) for s in hh_nat["sizes"]],
        }},
    ]))

    # national totals: population / household statistics tables
    sections.append(_section(G, "pop-stats", "OUTPUT · NATIONAL TOTALS",
                             "National totals: population statistics",
                             _stats_row("By agent column (age x sex, national totals)",
                                        output_charts.error_stats_md(pop_stats), "per-column",
                                        output_charts.error_breakdown_md_pages(pop_stats, bin_label="Agent column"))))
    sections.append(_section(G, "hh-stats", "OUTPUT · NATIONAL TOTALS",
                             "National totals: household statistics",
                             _stats_row("By household size (national totals)",
                                        output_charts.error_stats_md(hh_stats), "per-size",
                                        output_charts.error_breakdown_md_pages(hh_stats, bin_label="Size"))))

    # reconstruction fidelity
    a_df, a_cap = od.agent_fidelity_flags(rec["tract_rows"])
    h_df, h_cap = od.household_fidelity_flags(rec["bucket_rows"])
    hh_chart = lambda cid: _fidelity_chart(  # noqa: E731
        cid, h_df, "declared", "reconstructed",
        "declared households/bucket (Input)", "reconstructed households/bucket (Output)", "bucket")
    sections.append(_section(G, "fidelity", "OUTPUT · RECONSTRUCTION FIDELITY", "Reconstruction fidelity", [
        {"type": "row", "blocks": [
            _fidelity_chart("c-output-fid-agents", a_df, "declared_agents", "reconstructed_agents",
                            "declared agents (Input)", "reconstructed agents (Output)"),
            hh_chart("c-output-fid-hh"),
        ]},
    ], _note(a_cap, h_cap)))

    # fitted vs ground truth, per tract
    f_df, f_cap = od.agent_fitted_flags(rec["agent_rows"])
    sections.append(_section(G, "fitted", "OUTPUT · FITTED VS. GROUND TRUTH",
                             "Fitted vs. ground truth, per tract", [
        {"type": "row", "blocks": [
            _fidelity_chart("c-output-fit-agents", f_df, "declared", "reconstructed",
                            "ground truth agents/column (Input)", "fitted agents/column (Output)",
                            "agent_column"),
            hh_chart("c-output-fit-hh"),
        ]},
    ], _note(f_cap, h_cap)))

    # solved vs declared probability
    svd = od.solved_vs_declared_data(cfg_df, rec)
    confs, cidx = _conf_index(cfg_df["household_conf"].to_list())
    colors = macroregion_colors(svd["codes"])
    sections.append(_section(G, "solved-prob", "OUTPUT · HOUSEHOLD TYPES",
                             "Solved vs. declared household-type probability", [
        {"type": "chart", "kind": "io.solved_vs_declared", "id": "c-output-svd", "height": 520, "data": {
            "confs": confs, "codes": svd["codes"], "colors": [colors[c] for c in svd["codes"]],
            "x": _sigs(svd["x"]), "y": _sigs(svd["y"]),
            "macroregion": svd["macroregion"], "conf": [cidx[c] for c in svd["household_conf"]],
        }},
    ], _note(od.solved_vs_declared_never_used_caption(svd))))

    # national rank + per-macroregion rank (pages 1/3..3/3 merged)
    srp = od.solved_rank_probability_data(cfg_df, rec)
    all_g = srp["all"]
    all_payload = {"conf": [cidx[c] for c in all_g["household_conf"].to_list()],
                   "rank": all_g["rank"].to_list(), "p": _sigs(all_g["probability"].to_list()),
                   "solved": _sigs(all_g["solved"].to_list())}
    sections.append(_section(G, "national-rank", "OUTPUT · HOUSEHOLD TYPES",
                             "National household-type probability vs. ground-truth rank", [
        {"type": "chart", "kind": "io.national_rank", "id": "c-output-nat-rank", "height": 460, "data": {
            "confs": confs, "all": all_payload,
        }},
    ]))
    regions = {}
    for code in srp["codes"]:
        g = srp["per_mr"][code]
        regions[code] = {"conf": [cidx[c] for c in g["household_conf"].to_list()],
                         "rank": g["rank"].to_list(),
                         "p": _sigs(g["prob_given_macroregion"].to_list()),
                         "solved": _sigs(g["solved"].to_list())}
    rank_stats = od.solved_rank_probability_stats(srp)
    sections.append(_section(G, "rank", "OUTPUT · HOUSEHOLD TYPES",
                             "Household-type probability vs. Input rank", [
        {"type": "chart", "kind": "io.rank_probability", "id": "c-output-rank", "height": 520, "data": {
            "mode": "output", "confs": confs, "codes": srp["codes"], "all": all_payload,
            "regions": regions,
        }},
    ], _note("Pick a macroregion from the dropdown: ground truth (declared) vs. synthetic (solved), "
             "in that macroregion's own ground-truth dense-rank order; the national \"All\" ground "
             "truth stays as a dashed reference. Gaps are compositions never solved. Replaces the "
             "PDF's three paginated small-multiples pages.")))

    # rank statistics (PDF pages 1/2..2/2 merged into one table)
    sections.append(_section(G, "rank-stats", "OUTPUT · HOUSEHOLD TYPES",
                             "Household-type probability vs. Input rank: statistics",
                             [_md_table(output_charts.solved_rank_stats_md(rank_stats))]))

    # extra configs
    sections.append(_section(G, "extra-configs", "OUTPUT · EXTRA CONFIGS", "Extra configs",
                             _md_to_blocks(output_charts.extra_configs_md(output, rec))))

    return sections
