"""
RPM-006-C: Validation section payload for the interactive report.

build_validation_sections(cfg, schema) returns the section dicts (RPM-006
Sec.7.1) for every "Validation --" page of the v0.2.1 PDF deck, in PDF order:

  agent-count error distribution, dwelling-count error distribution by
  status, agent-count mismatch table, DeSO error map, then one page per
  measurement (population_data.COLUMN_GROUND_TRUTH_FUNCS order).

Every number comes from the same function build_full_report_pdf.
build_population_sections calls (population_data / population_charts); the
markdown tables (mismatch rows, measurement metrics) are produced by the
PDF's own *_md helpers and only converted to HTML here, so they match the
PDF text exactly. Nothing here computes a metric.

Payload-size rules (RPM-006 Sec.4): a scatter panel with more than
DENSITY_THRESHOLD points ships as a 2-D log10-space histogram over the FULL
data plus a seeded, category-stratified sample of at most SAMPLE_SIZE points;
the map geometry is re-simplified in EPSG:3006 (MAP_SIMPLIFY_TOLERANCE_M),
reprojected to EPSG:4326, quantised to 5 decimals and delta-encoded as
integers (decoded to GeoJSON client-side by charts_validation.js).
"""

import math
import re

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

import population_charts as charts_pop
import population_data as data_pop
from data import load_data

DENSITY_THRESHOLD = 50_000
SAMPLE_SIZE = 10_000          # <= 20k per RPM-006 Sec.4; chosen for the 12 MB share
SAMPLE_MIN_PER_CATEGORY = 20  # stratification floor so rare categories stay visible
SAMPLE_SEED = 6006
DENSITY_BINS = 72
MAP_SIMPLIFY_TOLERANCE_M = 50  # same as population_data.SIMPLIFY_TOLERANCE_M; map stays ~2.4 MB
COORD_SCALE = 100_000           # 5 decimals


# ── small helpers ───────────────────────────────────────────────────────────

def _clean(v):
    """JSON-safe scalar: NaN/inf -> None, numpy -> python."""
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return v


def _sig(v, digits=4):
    v = _clean(v)
    if v is None:
        return None
    return float(f"{v:.{digits}g}")


def _inline_md(text):
    """Minimal markdown-inline -> HTML for the PDF's note/description strings:
    `code` spans only. Content is NOT re-escaped: these strings already carry
    HTML entities verbatim (e.g. `age &lt; 15`), which the PDF's raw-HTML
    note blocks render as characters."""
    parts = re.split(r"(`[^`]*`)", text)
    out = []
    for p in parts:
        if len(p) >= 2 and p.startswith("`") and p.endswith("`"):
            out.append(f"<code>{p[1:-1]}</code>")
        else:
            out.append(p)
    return "".join(out)


def _md_table_block(md, css_class=None):
    """Converts a pipe table emitted by one of the PDF's *_md helpers into a
    core `table` block, cell text unchanged (inline `code` -> <code>; HTML
    entities such as &rho; kept, hence {"html": ...} cells). The first
    column is text; the rest follow the separator row's alignment."""
    lines = [ln.strip() for ln in md.strip().splitlines() if ln.strip().startswith("|")]
    split = lambda ln: [c.strip() for c in ln.strip("|").split("|")]
    header, sep, body = split(lines[0]), split(lines[1]), [split(ln) for ln in lines[2:]]
    cls = ["txt" if (i == 0 or not s.endswith(":")) else "" for i, s in enumerate(sep)]
    rows = [[dict(html=_inline_md(c), cls=k) for c, k in zip(r, cls)] for r in body]
    block = dict(type="table", columns=header, rows=rows)
    if css_class:
        block["class"] = css_class
    return block


def _note(text_html):
    return f'<p class="note">{text_html}</p>'


# ── Part A: error distributions + mismatch table ───────────────────────────

def _agent_error_section(cfg, validation):
    ed = data_pop.agent_error_distribution_data(validation)
    return dict(
        id="val-agent-error", group="Validation",
        eyebrow="VALIDATION · AGENT-COUNT ERROR",
        title="Agent-count error distribution",
        blocks=[dict(type="chart", kind="val.error_bars", id="c-val-agent-error", height=360, data=dict(
            xs=[int(x) for x in ed["xs"]], ys=[int(y) for y in ed["ys"]],
            n_total=ed["n_total"], n_exact=ed["n_exact"],
            xlabel="total absolute agent-count error (sum |declared − reconstructed| across 8 columns)",
            ylabel="number of tracts (log scale)",
        ))],
        note_html=_note(_inline_md(ed["caption"])),
    )


def _dwelling_error_section(cfg, validation, status_order):
    dd = data_pop.dwelling_error_distribution_data(validation, status_order)
    centers = [int(round(c)) for c in dd["centers"]]
    series = []
    for s in dd["present"]:
        hist = dd["hists"][s]
        nz = np.nonzero(hist)[0]
        series.append(dict(status=s, x=[centers[i] for i in nz], y=[int(hist[i]) for i in nz],
                           n=int(hist.sum())))
    return dict(
        id="val-dwelling-error", group="Validation",
        eyebrow="VALIDATION · DWELLING-COUNT ERROR",
        title="Dwelling-count error distribution, by status",
        blocks=[dict(type="chart", kind="val.error_hist_status", id="c-val-dwelling-error", height=400,
                     data=dict(series=series, status_order=list(status_order),
                               xlabel="signed total dwelling-count error (reconstructed − declared)",
                               ylabel="number of tracts"))],
        note_html=_note(_inline_md(dd["caption"])),
    )


def _mismatch_section(validation, agents):
    md = charts_pop.agent_mismatch_md(validation, agents)
    block = (_md_table_block(md, "val-mismatch") if md.lstrip().startswith("|")
             else dict(type="html", html=f'<div class="card val-mismatch"><p>{_inline_md(md)}</p></div>'))
    return dict(
        id="val-agent-mismatch", group="Validation",
        eyebrow="VALIDATION · AGENT-COUNT MISMATCHES",
        title="Agent-count mismatches (genuine defects)",
        blocks=[block],
        note_html=None,
    )


# ── Part B: DeSO map ────────────────────────────────────────────────────────

def _encode_ring(coords):
    """[(lon, lat), ...] -> flat delta-encoded int list at 1e-5 deg."""
    q = np.round(np.asarray(coords, dtype=float)[:, :2] * COORD_SCALE).astype(np.int64)
    d = np.vstack([q[:1], np.diff(q, axis=0)])
    return d.ravel().tolist()


def _encode_geom(geom):
    """Polygon/MultiPolygon -> [[ring, ring, ...], ...] (one entry per
    polygon; exterior first). Exterior rings oriented clockwise, holes
    counter-clockwise -- the winding d3-geo (Plotly's geo choropleth)
    expects for a polygon smaller than a hemisphere."""
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    out = []
    for p in polys:
        if not isinstance(p, Polygon) or p.is_empty:
            continue
        p = orient(p, sign=-1.0)
        out.append([_encode_ring(p.exterior.coords)] + [_encode_ring(r.coords) for r in p.interiors])
    return out


def _prep_geoms(gdf, tolerance_m):
    g = gdf.geometry
    if tolerance_m:
        g = g.simplify(tolerance_m, preserve_topology=True)
    return g.to_crs(4326)


def _map_section(cfg, validation, status_order, tolerance_m=MAP_SIMPLIFY_TOLERANCE_M):
    matched, shapefile_only, counts = data_pop.deso_choropleth_data(cfg, validation)

    geoms_m = _prep_geoms(matched, tolerance_m)
    geoms_s = _prep_geoms(shapefile_only, tolerance_m)
    statuses = [s for s in status_order if s in set(matched["status"])]
    if "(no status)" in set(matched["status"]):
        statuses.append("(no status)")
    sidx = {s: i for i, s in enumerate(statuses)}

    m_payload = dict(
        id=matched["desokod"].tolist(),
        geom=[_encode_geom(g) for g in geoms_m],
        status=[sidx[s] for s in matched["status"]],
        agent_err=[int(v) for v in matched["agent_total_abs_error"]],
        agent_decl=[int(v) for v in matched["agent_declared_total"]],
        agent_recon=[int(v) for v in matched["agent_reconstructed_total"]],
        dwelling_err=[int(v) for v in matched["dwelling_signed_error"]],
    )
    s_payload = dict(id=shapefile_only["desokod"].tolist(),
                     geom=[_encode_geom(g) for g in geoms_s])

    # Caption text: same formatting as build_full_report_pdf.build_population_sections
    # (inline there, not a data function), counts from deso_choropleth_data.
    visible_note = (
        "no genuine mismatches fall inside this shapefile's coverage in this run"
        if counts["agent_mismatches_visible_on_map"] == 0 and counts["agent_mismatches_total"] > 0
        else f"{counts['agent_mismatches_visible_on_map']:,} of {counts['agent_mismatches_total']:,} "
             f"genuine agent-count mismatch(es) fall inside this shapefile's coverage"
    )
    caption = (
        f'DeSO join: {counts["matched"]:,} tracts matched (colored above), '
        f'{counts["dynamo_only"]:,} dynamo tracts have no shapefile polygon (2025-vintage-only zones, '
        f'not shown), {counts["shapefile_only"]:,} shapefile polygons have no dynamo data (2018-vintage-only '
        f"zones, hatched grey above). Permanent DeSO 2018-vs-2025 vintage mismatch between this shapefile "
        f"and the data release -- see population_schema.json. Note: {visible_note}."
    )
    return dict(
        id="val-deso-map", group="Validation",
        eyebrow="VALIDATION · DESO MAP",
        title="DeSO error map",
        blocks=[dict(type="chart", kind="val.deso_map", id="c-val-deso-map", height=720, data=dict(
            scale=COORD_SCALE, statuses=statuses, status_order=list(status_order),
            matched=m_payload, nodata=s_payload,
            counts={k: int(v) for k, v in counts.items()},
            simplify_tolerance_m=tolerance_m,
        ))],
        note_html=_note(caption),
    )


# ── Part D: measurement pages ───────────────────────────────────────────────

def _stratified_sample(cat_idx, k, rng):
    """Seeded sample of <= k indices, allocated across categories
    proportionally with a SAMPLE_MIN_PER_CATEGORY floor."""
    n = len(cat_idx)
    if n <= k:
        return np.arange(n)
    cats, inv, sizes = np.unique(cat_idx, return_inverse=True, return_counts=True)
    quota = np.minimum(sizes, np.maximum(SAMPLE_MIN_PER_CATEGORY, np.floor(k * sizes / n).astype(int)))
    # trim the largest strata until the total fits k ...
    while quota.sum() > k:
        excess = quota.sum() - k
        j = int(np.argmax(quota))
        quota[j] -= min(excess, quota[j] - 1)
    # ... or top up (floor() rounding) from the strata with the most headroom
    while quota.sum() < k:
        j = int(np.argmax(sizes - quota))
        quota[j] += min(k - quota.sum(), sizes[j] - quota[j])
    picks = []
    for ci in range(len(cats)):
        members = np.nonzero(inv == ci)[0]
        picks.append(rng.choice(members, size=int(quota[ci]), replace=False))
    return np.sort(np.concatenate(picks))


def _lookup(values):
    """values -> (sorted unique list as str, int index array)."""
    arr = np.array([str(v) for v in values], dtype=object)
    uniq, inv = np.unique(arr, return_inverse=True)
    return uniq.tolist(), inv


def _scatter_panel(panel, x_plot, y_plot, x_raw, y_raw, color_keys, categories,
                   category=None, tract=None, floor=None, rng=None):
    """One probability/count panel payload. x_plot/y_plot are the values the
    PDF plots (count panel: floor-filled); x_raw/y_raw are what hover shows."""
    n = len(x_plot)
    cidx_map = {c: i for i, c in enumerate(categories)}
    c_idx = np.array([cidx_map[str(c)] for c in color_keys], dtype=np.int64)
    lx, ly = np.log10(x_plot), np.log10(y_plot)
    lo, hi = float(min(lx.min(), ly.min())), float(max(lx.max(), ly.max()))
    is_count = panel == "count"

    def points(idx):
        fmt = (lambda a: [int(round(v)) for v in a]) if is_count else (lambda a: [_sig(v) for v in a])
        pts = dict(x=fmt(x_raw[idx]), y=fmt(y_raw[idx]), c=c_idx[idx].tolist())
        if category is not None:
            k_list, k_idx = _lookup(np.asarray(category, dtype=object)[idx])
            pts["k"], pts["k_list"] = k_idx.tolist(), k_list
        if tract is not None:
            t_list, t_idx = _lookup(np.asarray(tract, dtype=object)[idx])
            pts["t"], pts["t_list"] = t_idx.tolist(), t_list
        return pts

    out = dict(panel=panel, n=n, lo=lo, hi=hi, categories=categories, floor=_clean(floor),
               xlabel="expected count" if is_count else "ground truth probability",
               ylabel="reconstructed (actual) count" if is_count else "synthetic probability",
               title="count, per (tract, category)" if is_count else "probability, per (group, category)")
    if n <= DENSITY_THRESHOLD:
        out["mode"] = "points"
        out["points"] = points(np.arange(n))
        return out

    pad = (hi - lo) * 0.01 or 0.05
    edges = np.linspace(lo - pad, hi + pad, DENSITY_BINS + 1)
    h, _, _ = np.histogram2d(lx, ly, bins=[edges, edges])
    z = [[(int(h[i, j]) or None) for i in range(DENSITY_BINS)] for j in range(DENSITY_BINS)]  # z[y][x]
    sample_idx = _stratified_sample(c_idx, SAMPLE_SIZE, rng)
    out["mode"] = "density"
    out["density"] = dict(e0=float(edges[0]), de=float(edges[1] - edges[0]), nb=DENSITY_BINS, z=z,
                          max=int(h.max()))
    out["points"] = points(sample_idx)
    out["n_sample"] = int(len(sample_idx))
    return out


def _measurement_section(cfg, column, rng):
    # Same calls, same order, as build_full_report_pdf.build_population_sections.
    prob = data_pop.ground_truth_func(column)(cfg)
    prob["stats"] = data_pop.comparison_stats(prob["x"], prob["y"])
    count = data_pop.tract_count_func(column)(cfg)
    count["stats"] = data_pop.count_comparison_stats(count["category"], count["x"], count["y"])
    prep = data_pop.measurement_scatter_prep(prob, count)
    stats_md = charts_pop.measurement_stats_md(prob["stats"], count["stats"])
    categories = prep["categories"]

    x1, y1 = np.asarray(prob["x"], dtype=float), np.asarray(prob["y"], dtype=float)
    has_sep_color = "color" in prob
    p_panel = _scatter_panel("prob", x1, y1, x1, y1, prep["prob_color"], categories,
                             category=prob["category"] if has_sep_color else None, rng=rng)
    x2, y2 = np.asarray(count["x"], dtype=float), np.asarray(count["y"], dtype=float)
    c_panel = _scatter_panel("count", prep["x2f"], prep["y2f"], x2, y2, prep["count_color"], categories,
                             category=count["category"] if "color" in count else None,
                             tract=count["tract"], floor=prep["floor"], rng=rng)
    for p in (p_panel, c_panel):
        p["show_legend"] = prep["show_legend"]
        p["column"] = column
        p["color_label"] = "group" if has_sep_color else "category"

    blocks = []
    if prep["notes"]:
        blocks.append(dict(type="html", html=_note(_inline_md(" ".join(prep["notes"])))))
    blocks.append(dict(type="row", blocks=[
        dict(type="chart", kind="val.measure_scatter", id=f"c-val-{column}-prob", height=420, data=p_panel),
        dict(type="chart", kind="val.measure_scatter", id=f"c-val-{column}-count", height=420, data=c_panel),
        _md_table_block(stats_md, "val-metrics"),
    ]))
    slug = column.replace("_", "-")
    return dict(
        id=f"val-m-{slug}", group="Validation",
        eyebrow=f"VALIDATION · {column.upper()}",
        title=data_pop.EXTRA_MEASUREMENT_TITLES.get(column, f"{column} assignment vs. ground truth"),
        blocks=blocks,
        # The PDF's MEASUREMENT_DESCRIPTIONS paragraph is deliberately omitted here: the user
        # judged it redundant on the interactive page (the DAG already states each parent set).
        # PMD-027: a config may still attach a short per-page note (cfg["measurement_notes"]),
        # used by v0.2.2 to say what the income/occupation pages compare; absent -> None as before.
        note_html=(_note(cfg["measurement_notes"][column])
                   if column in cfg.get("measurement_notes", {}) else None),
    )


# ── entry point ─────────────────────────────────────────────────────────────

def build_validation_sections(cfg, schema):
    from output_charts import STATUS_ORDER  # same source the PDF's mpl functions use

    _, ct_df = load_data(cfg)
    validation = data_pop.ground_truth_validation(cfg, schema, ct_df)
    agents = schema["agent_columns_order"]

    sections = [
        _agent_error_section(cfg, validation),
        _dwelling_error_section(cfg, validation, STATUS_ORDER),
        _mismatch_section(validation, agents),
        _map_section(cfg, validation, STATUS_ORDER),
    ]
    if "ground_truth_tables" in cfg and "assignment_parquets" in cfg:
        rng = np.random.default_rng(SAMPLE_SEED)
        for column in data_pop.measurement_columns(cfg):
            sections.append(_measurement_section(cfg, column, rng))
    return sections
