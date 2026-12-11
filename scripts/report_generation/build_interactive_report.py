"""Builds the interactive (Plotly + SVG) HTML report for one project config (RPM-006).

    .venv/bin/python build_interactive_report.py --config configs/dynamo_full_v021.json

The payload modules under interactive/ (payload_io, payload_dag, payload_validation) each
return a list of section dicts (RPM-006 Sec.7.1). A module that is missing or raises is
skipped with a warning, so the shell can be built before every module has landed. Sections
are concatenated Input, Output, Methodology, Validation; interactive/css/*.css and
interactive/js/*.js (core.js first, then alphabetical) are inlined with the JSON payload
into interactive/template.html, and the result is written to
reports/<cfg id>_interactive_report.html.

Dev/testing flags: --sections-module PATH (a .py file exposing build_sections(cfg, schema),
repeatable) appends extra sections; --no-default-modules skips the real payload modules;
--out overrides the output path.
"""
import argparse
import datetime as _dt
import html
import importlib
import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data import load_config, resolve  # noqa: E402

INTERACTIVE = HERE / "interactive"
TEMPLATE = INTERACTIVE / "template.html"
GROUP_ORDER = ["Introduction", "Input", "Output", "Methodology", "Validation"]
SIZE_BUDGET_MB = 25.0

# (group, module, function, takes_schema)
PAYLOAD_SOURCES = [
    ("Introduction", "interactive.payload_intro", "build_intro_sections", True),
    ("Input", "interactive.payload_io", "build_input_sections", True),
    ("Output", "interactive.payload_io", "build_output_sections", True),
    ("Methodology", "interactive.payload_dag", "build_methodology_sections", False),
    ("Validation", "interactive.payload_validation", "build_validation_sections", True),
]


def warn(msg):
    print(f"WARNING: {msg}", file=sys.stderr)


def _sanitize(obj, path, issues):
    """Replace NaN/inf with None (JSON has no NaN) and coerce numpy-ish scalars."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            issues.append(path)
            return None
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize(v, f"{path}.{k}", issues) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, f"{path}[{i}]", issues) for i, v in enumerate(obj)]
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        return _sanitize(obj.item(), path, issues)
    if hasattr(obj, "tolist") and callable(obj.tolist):  # numpy array / polars series
        return _sanitize(obj.tolist(), path, issues)
    raise TypeError(f"{path}: value of type {type(obj).__name__} is not JSON-serialisable")


def _call_source(module_name, func_name, args, label):
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name and (e.name == module_name or module_name.startswith(e.name + ".")):
            warn(f"{label}: module {module_name} not found -- skipping its sections")
        else:
            warn(f"{label}: importing {module_name} failed ({e}) -- skipping\n{traceback.format_exc()}")
        return []
    except Exception as e:  # noqa: BLE001
        warn(f"{label}: importing {module_name} raised {type(e).__name__}: {e} -- skipping\n"
             f"{traceback.format_exc()}")
        return []
    fn = getattr(mod, func_name, None)
    if not callable(fn):
        warn(f"{label}: {module_name}.{func_name} not defined -- skipping")
        return []
    try:
        result = fn(*args)
    except Exception as e:  # noqa: BLE001
        warn(f"{label}: {module_name}.{func_name} raised {type(e).__name__}: {e} -- skipping\n"
             f"{traceback.format_exc()}")
        return []
    if not isinstance(result, list):
        warn(f"{label}: {module_name}.{func_name} returned {type(result).__name__}, expected list -- skipping")
        return []
    return result


def _load_file_module(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"_cp_extra_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect_sections(cfg, schema, use_defaults=True, extra_modules=()):
    by_group = {g: [] for g in GROUP_ORDER}
    other = []
    if use_defaults:
        for group, module_name, func_name, takes_schema in PAYLOAD_SOURCES:
            args = (cfg, schema) if takes_schema else (cfg,)
            secs = _call_source(module_name, func_name, args, group)
            for s in secs:
                if isinstance(s, dict):
                    s.setdefault("group", group)
                    if s["group"] != group:
                        warn(f"section {s.get('id')!r} from {func_name} declares group {s['group']!r}, "
                             f"expected {group!r}; keeping {s['group']!r}")
            print(f"  {group:<12} {module_name}.{func_name}: {len(secs)} section(s)")
            (by_group.get(group) if group in by_group else other).extend(secs)
    for p in extra_modules:
        try:
            mod = _load_file_module(p)
            secs = mod.build_sections(cfg, schema)
        except Exception as e:  # noqa: BLE001
            warn(f"extra module {p} failed: {type(e).__name__}: {e} -- skipping\n{traceback.format_exc()}")
            continue
        print(f"  {'(extra)':<12} {p}: {len(secs)} section(s)")
        for s in secs:
            by_group.get(s.get("group"), other).append(s)

    ordered = [s for g in GROUP_ORDER for s in by_group[g]] + other
    seen, sections = set(), []
    for i, s in enumerate(ordered):
        if not isinstance(s, dict) or "id" not in s or "blocks" not in s:
            warn(f"dropping malformed section #{i} (needs 'id' and 'blocks'): {str(s)[:120]}")
            continue
        sid = str(s["id"])
        if sid in seen:
            n = 2
            while f"{sid}-{n}" in seen:
                n += 1
            warn(f"duplicate section id {sid!r}; renaming to {sid}-{n}")
            sid = f"{sid}-{n}"
            s["id"] = sid
        seen.add(sid)
        s.setdefault("eyebrow", None)
        s.setdefault("title", sid)
        s.setdefault("note_html", None)
        sections.append(s)
    return sections


def _read_assets(subdir, suffix, first=None):
    d = INTERACTIVE / subdir
    files = sorted(p for p in d.glob(f"*{suffix}") if p.is_file())
    if first:
        files.sort(key=lambda p: (p.name != first, p.name))
    parts = []
    for p in files:
        parts.append(f"/* ---- {subdir}/{p.name} ---- */\n{p.read_text(encoding='utf-8')}")
    return "\n".join(parts), [p.name for p in files]


def _json_for_script(obj):
    s = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Keep the inline <script> from being closed or commented by payload text.
    return s.replace("</", "<\\/").replace("<!--", "<\\!--").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def render_html(cfg, sections):
    issues = []
    sections = _sanitize(sections, "sections", issues)
    if issues:
        warn(f"{len(issues)} NaN/inf value(s) replaced with null, e.g. {issues[:3]}")
    generated = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "meta": {
            "id": cfg["id"], "short_label": cfg["short_label"], "display_name": cfg["display_name"],
            "generated": generated,
        },
        "sections": sections,
    }
    css, css_names = _read_assets("css", ".css", first="report.css")  # base styles first; module CSS overrides
    js, js_names = _read_assets("js", ".js", first="core.js")
    if "core.js" not in js_names:
        raise FileNotFoundError(f"{INTERACTIVE / 'js' / 'core.js'} is required")
    print(f"  css: {', '.join(css_names)}")
    print(f"  js:  {', '.join(js_names)}")

    counts = {g: sum(1 for s in sections if s.get("group") == g) for g in GROUP_ORDER}
    tags = [f'<span class="tag">{html.escape(cfg["short_label"])}</span>']
    tags += [f'<span class="tag neutral">{g} · {n}</span>' for g, n in counts.items() if n]
    tags.append(f'<span class="tag neutral">generated {html.escape(generated)}</span>')

    repl = {
        "{{TITLE}}": html.escape(f"{cfg['short_label']} interactive report"),
        "{{SHORT_LABEL}}": html.escape(cfg["short_label"]),
        "{{DISPLAY_NAME}}": html.escape(cfg["display_name"]),
        "{{HERO_EYEBROW}}": "CityPop · synthetic population report",
        "{{META_TAGS}}": " ".join(tags),
        "{{FOOTER}}": html.escape(f"CityPop · {cfg['display_name']} · config {cfg['id']} · generated {generated}"),
        "/*{{CSS}}*/": css,
        "/*{{JS}}*/": js.replace("</script", "<\\/script"),
        "{{PAYLOAD}}": _json_for_script(payload),
    }
    out = TEMPLATE.read_text(encoding="utf-8")
    # Payload/JS/CSS last so placeholder-looking text inside them is never substituted.
    for key in [k for k in repl if k not in ("/*{{CSS}}*/", "/*{{JS}}*/", "{{PAYLOAD}}")]:
        out = out.replace(key, repl[key])
    head, sep, tail = out.partition("{{PAYLOAD}}")
    head = head.replace("/*{{CSS}}*/", css)
    tail = tail.replace("/*{{JS}}*/", repl["/*{{JS}}*/"])
    return head + sep.replace("{{PAYLOAD}}", repl["{{PAYLOAD}}"]) + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a project config JSON.")
    parser.add_argument("--out", help="Output HTML path (default reports/<cfg id>_interactive_report.html).")
    parser.add_argument("--sections-module", action="append", default=[],
                        help="Extra .py file exposing build_sections(cfg, schema) (testing; repeatable).")
    parser.add_argument("--no-default-modules", action="store_true",
                        help="Skip interactive.payload_* modules (testing with --sections-module).")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"config file not found: {config_path}")
    cfg, schema = load_config(config_path)
    print(f"Building interactive report for {cfg['short_label']} ({cfg['id']})")

    sections = collect_sections(cfg, schema, use_defaults=not args.no_default_modules,
                                extra_modules=args.sections_module)
    print(f"  {len(sections)} section(s) total")

    out_path = Path(args.out).resolve() if args.out else \
        resolve(cfg["output_md"]).parent / f"{cfg['id']}_interactive_report.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = render_html(cfg, sections)
    out_path.write_text(doc, encoding="utf-8")
    size = out_path.stat().st_size
    mb = size / (1024 * 1024)
    print(f"Wrote {out_path} ({size:,} bytes, {mb:.2f} MB)")
    if mb > SIZE_BUDGET_MB:
        warn(f"report is {mb:.2f} MB, over the {SIZE_BUDGET_MB:.0f} MB budget (RPM-006 Sec.4)")


if __name__ == "__main__":
    main()
