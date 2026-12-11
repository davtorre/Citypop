"""RPM-006-D: Methodology section payload -- the Dynamo conditioning DAG.

Single source of truth is plot_conditioning_dag.dynamo_spec(version): nodes,
edges, class colour pairs, footnote and DYNAMO_LEGEND are read from it and
only re-shaped for the browser (inch -> SVG px, mathtext -> Unicode). Nothing
is retyped here. The version is picked through build_full_report_pdf's own
DYNAMO_DAG_VERSION mapping, imported rather than copied.
"""
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:  # scripts/report_generation on the path
    sys.path.insert(0, str(_HERE.parent))

import plot_conditioning_dag as pcd  # noqa: E402
from build_full_report_pdf import DYNAMO_DAG_VERSION  # noqa: E402

# Linear inch -> px map. The matplotlib canvas is 18.6 x 9.0 in (plot_dynamo's
# new_fig); y is flipped because SVG grows downward.
PX_PER_IN = 64.0
FIG_W_IN, FIG_H_IN = 18.6, 9.0

# The PDF slide's note text (build_full_report_pdf.build_methodology_sections).
_NOTE = ("Node = assigned attribute K<sub>i</sub>; edge = membership in pa(K<sub>i</sub>) "
         "(theory/T-013). Dashed annotations mark documented, unresolved data gaps, "
         "not silent omissions.")

_MATHTEXT = {
    r"\geq": "≥", r"\leq": "≤", r"\to": "→", r"\ldots": "…", r"\cdots": "⋯",
    r"\times": "×", r"\neq": "≠", r"\approx": "≈",
}


def clean_mathtext(s):
    """Strips matplotlib mathtext ($...$) to plain Unicode: `$\\geq$` -> `≥`."""
    if not s:
        return s

    def repl(m):
        body = m.group(1)
        body = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", body)
        for k, v in _MATHTEXT.items():
            body = body.replace(k, v)
        body = re.sub(r"_\{([^}]*)\}", r"\1", body).replace("{", "").replace("}", "")
        return body.replace("\\", "").strip()

    return re.sub(r"\$([^$]*)\$", repl, s)


def _ladder_text(sub):
    """The node box shows only the ladder/tier part of `sub`: the pa={...} part repeats what the
    edges already draw (and spans lines for sector/income_band). The info panel keeps full `sub`."""
    rest = re.sub(r"pa=\{.*?\}\s*(only)?,?\s*", "", sub, flags=re.S)
    return "\n".join(l.strip() for l in rest.split("\n") if l.strip())


def _class_table():
    """DYNAMO_LEGEND -> [{id, name, fill, border}] in legend order."""
    out = []
    for i, ((fill, border), name) in enumerate(pcd.DYNAMO_LEGEND):
        out.append({"id": f"c{i}", "name": name, "fill": fill, "border": border})
    return out


def build_dag_data(version):
    nodes, edges, extra = pcd.dynamo_spec(version)
    classes = _class_table()
    by_pair = {(c["fill"], c["border"]): c for c in classes}

    out_nodes = []
    for key, spec in nodes.items():
        cls = by_pair.get(tuple(spec["color"]))
        if cls is None:
            raise ValueError(f"node {key!r} colour {spec['color']} not in DYNAMO_LEGEND")
        sub = clean_mathtext(spec.get("sub") or "")
        out_nodes.append({
            "id": key,
            "label": spec["label"],
            "sub": sub,
            "ladder": _ladder_text(sub),
            "cls": cls["id"],
            "class_name": cls["name"],
            "fill": cls["fill"],
            "border": cls["border"],
            "x": round(spec["x"] * PX_PER_IN, 1),
            "y": round((FIG_H_IN - spec["y"]) * PX_PER_IN, 1),
            "w": round(spec.get("w", pcd.NODE_W) * PX_PER_IN, 1),
            "h": round(pcd.NODE_H * PX_PER_IN, 1),
        })

    out_edges = [{"source": a, "target": b, "curve": float(c)} for a, b, c in edges]
    keys = set(nodes)
    for e in out_edges:
        if e["source"] not in keys or e["target"] not in keys:
            raise ValueError(f"edge {e} references an unknown node")

    return {
        "version": version,
        "px_per_in": PX_PER_IN,
        "canvas": {"w": round(FIG_W_IN * PX_PER_IN, 1), "h": round(FIG_H_IN * PX_PER_IN, 1)},
        "classes": classes,
        "nodes": out_nodes,
        "edges": out_edges,
        "footnote": clean_mathtext(extra.get("footnote")),
        "addresses_gap": bool(extra.get("addresses_gap")),
    }


def build_methodology_sections(cfg):
    version = DYNAMO_DAG_VERSION[cfg["id"]]
    data = build_dag_data(version)
    return [{
        "id": "methodology-conditioning-dag",
        "group": "Methodology",
        "eyebrow": "METHODOLOGY · CONDITIONING DAG",
        "title": "Conditioning DAG",
        "blocks": [{
            "type": "chart", "kind": "dag.graph", "id": f"c-dag-{cfg['id']}",
            "height": None, "data": data,
        }],
        "note_html": f"<p class='note'>{_NOTE}</p>",
    }]


if __name__ == "__main__":
    import json
    d = build_dag_data(DYNAMO_DAG_VERSION["dynamo_v021"])
    print(json.dumps(d, ensure_ascii=False, indent=1))
