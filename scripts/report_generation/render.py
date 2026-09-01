"""
Marp markdown assembly: slide chrome, Bokeh figure embedding, and the deck
header/theme. See build_report.py for the CLI entry point that drives this.
"""

import base64
import datetime
import re

from bokeh.embed import components

DATE_STR = datetime.date.today().isoformat()

MARP_HEADER = """\
---
marp: true
html: true
theme: default
paginate: true
size: 16:9
---

<style>
/*
  Nord dark palette reference
  Polar Night : #2E3440  #3B4252  #434C5E  #4C566A
  Snow Storm  : #D8DEE9  #E5E9F0  #ECEFF4
  Frost       : #8FBCBB  #88C0D0  #81A1C1  #5E81AC
  Aurora      : #BF616A  #D08770  #EBCB8B  #A3BE8C  #B48EAD

  Adapted from ../contact_matrices/report/report.md's Nord theme. The
  Computer Modern @import (Google-fonts-style CDN webfont) used there is
  dropped here on purpose: this report requires the rendered HTML to carry
  zero network dependency at view time, so this deck falls back to a system
  serif stack instead of fetching a CDN font.
*/

/* -- Global -- */
section {
  /* Marp's built-in "default" theme styles many elements (tables among
     them) with CSS light-dark(light, dark) values that key off this
     property; left unset it falls back to the OS/browser preference, so on
     a light-mode machine those elements render their *light* value despite
     every explicit color in this stylesheet being dark -- e.g. table rows
     not covered by the .two-col below fell back to a white background with
     barely-visible text. Forcing dark here makes every light-dark() in
     Marp's own theme resolve the same way this stylesheet already does. */
  color-scheme: dark;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 20px;
  padding: 36px 52px 28px 52px;
  background: #2E3440;
  color: #ECEFF4;
}
h1 {
  font-size: 1.4em;
  color: #88C0D0;
  border-bottom: 2.5px solid #4C566A;
  padding-bottom: 6px;
  margin-bottom: 12px;
  font-weight: normal;
}
h2 { font-size: 1.1em; color: #81A1C1; margin-bottom: 8px; font-weight: normal; }
h3 { font-size: 0.9em; color: #8FBCBB; font-weight: 600; margin-bottom: 4px; }
a  { color: #88C0D0; }

section::after {
  color: #4C566A;
  font-family: Georgia, "Times New Roman", serif;
}

table {
  font-size: 0.68em;
  border-collapse: collapse;
  width: 100%;
  margin-top: 6px;
}
th { background: #3B4252; color: #ECEFF4; padding: 5px 8px; text-align: left; border-bottom: 2px solid #4C566A; }
td { padding: 4px 8px; border-bottom: 1px solid #3B4252; color: #D8DEE9; }
tr:nth-child(even) td { background: #333c49; }

code {
  font-family: "Courier New", monospace;
  background: #3B4252;
  color: #A3BE8C;
  padding: 1px 5px;
  border-radius: 3px;
  font-size: 0.85em;
}

/* position:relative + z-index lifts this into the "positioned elements"
   paint bucket. Without it, a plain static <p> loses to any positioned
   sibling regardless of DOM order or vertical distance -- CSS always
   paints positioned content after (on top of) non-positioned content, and
   Bokeh's plot canvases are position:absolute. A caption below a chart on
   the same slide was getting silently painted over by that chart's canvas
   even though it sat well below the canvas's own layout box. */
.note { font-size: 0.68em; color: #9aa5b8; margin-top: 44px; position: relative; z-index: 1; }
/* flex:0 0 auto + centering (not flex:1 stretch) -- each column sizes to
   its fixed-width Bokeh figure and sits snugly against its neighbour with a
   consistent gap, instead of stretching to an oversized column that leaves
   the figure's own toolbar (rendered past its declared `width`) reaching
   into, or past, the gap. */
.two-col { display: flex; gap: 28px; justify-content: center; }
.col { flex: 0 0 auto; }

section.section {
  background: #2E3440;
  border-left: 8px solid #88C0D0;
  color: #ECEFF4;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: flex-start;
}
section.section h1 { color: #88C0D0; border-bottom: 2px solid #4C566A; font-size: 2em; }
section.section h2 { color: #81A1C1; font-size: 1.3em; }
section.section p  { color: #D8DEE9; }

section.title {
  background: #2E3440;
  border-top: 6px solid #88C0D0;
  color: #ECEFF4;
  justify-content: center;
}
section.title h1 { color: #ECEFF4; border: none; font-size: 2.2em; font-weight: normal; }
section.title h2 { color: #81A1C1; font-size: 1.3em; font-weight: normal; }
section.title p  { color: #D8DEE9; font-size: 0.9em; }

.bk-embed { display: flex; justify-content: center; }
</style>

"""

# Light variant of MARP_HEADER, used only by build_full_report_pdf.py (RPM-003
# Part B, switched to white on request) -- the interactive HTML decks
# (build_report.py/build_output_report.py/build_full_report.py) keep the Nord
# theme above unchanged. Same structure/selectors, brand-ramp colors instead
# of Nord ones (`#173753`/`#1d70a2`/`#4682b4`, already this codebase's own
# accent colors -- see palette.py's BRAND_RAMP and mpl_style.py's LIGHT
# theme, which this matches so an embedded matplotlib chart's own white
# background doesn't sit inside a dark slide looking like a mistake).
MARP_HEADER_LIGHT = """\
---
marp: true
html: true
theme: default
paginate: true
size: 16:9
---

<style>
section {
  color-scheme: light;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 20px;
  padding: 36px 52px 28px 52px;
  background: #ffffff;
  color: #222222;
}
h1 {
  font-size: 1.4em;
  color: #173753;
  border-bottom: 2.5px solid #cccccc;
  padding-bottom: 6px;
  margin-bottom: 12px;
  font-weight: normal;
}
h2 { font-size: 1.1em; color: #1d70a2; margin-bottom: 8px; font-weight: normal; }
h3 { font-size: 0.9em; color: #4682b4; font-weight: 600; margin-bottom: 4px; }
a  { color: #1d70a2; }

section::after {
  color: #999999;
  font-family: Georgia, "Times New Roman", serif;
}

table {
  font-size: 0.68em;
  border-collapse: collapse;
  width: 100%;
  margin-top: 6px;
}
th { background: #f0f0f0; color: #222222; padding: 5px 8px; text-align: left; border-bottom: 2px solid #cccccc; }
td { padding: 4px 8px; border-bottom: 1px solid #e5e5e5; color: #333333; }
tr:nth-child(even) td { background: #f8f8f8; }

code {
  font-family: "Courier New", monospace;
  background: #f0f0f0;
  color: #1d70a2;
  padding: 1px 5px;
  border-radius: 3px;
  font-size: 0.85em;
}

/* See MARP_HEADER's own comment on .note -- same fix, same reason. */
.note { font-size: 0.68em; color: #666666; margin-top: 44px; position: relative; z-index: 1; }
.two-col { display: flex; gap: 28px; justify-content: center; }
.col { flex: 0 0 auto; }

section.section {
  background: #ffffff;
  border-left: 8px solid #1d70a2;
  color: #222222;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: flex-start;
}
section.section h1 { color: #173753; border-bottom: 2px solid #cccccc; font-size: 2em; }
section.section h2 { color: #1d70a2; font-size: 1.3em; }
section.section p  { color: #333333; }

section.title {
  background: #ffffff;
  border-top: 6px solid #1d70a2;
  color: #222222;
  justify-content: center;
}
section.title h1 { color: #173753; border: none; font-size: 2.2em; font-weight: normal; }
section.title h2 { color: #1d70a2; font-size: 1.3em; font-weight: normal; }
section.title p  { color: #333333; font-size: 0.9em; }

.bk-embed { display: flex; justify-content: center; }
</style>

"""


def safe_script(js_text):
    """Wraps `js_text` as a `<script src="data:...;base64,...">` tag instead
    of writing it into the markdown as literal inline JS.

    Necessary, not cosmetic: Marp/marpit's markdown-to-HTML pipeline does
    not treat a large inline <script> body as fully opaque raw text (verified
    by bisection: an un-encoded bokeh.resources.INLINE bundle reproducibly
    corrupts once embedded past ~150KB -- self-closing tags inside an
    embedded SVG data-URI string literal get a space inserted before `/>`,
    `<`/`>` elsewhere get entity-escaped, and every later <script> tag in
    the document desyncs from there). Base64 has no `<`, `>`, `&`, or quote
    characters, so nothing tag-like can ever be found inside it, whether it
    sits in a script body or -- as here -- in a `src` attribute value;
    putting it in the attribute lets the browser's native script loading do
    the decoding, instead of a hand-rolled atob()/TextDecoder bootstrap.
    """
    b64 = base64.b64encode(js_text.encode("utf-8")).decode("ascii")
    return f'<script src="data:application/javascript;base64,{b64}"></script>'


def build_marp_source(cfg, sections, resources_js, report_title="Input Data Report", theme="dark"):
    # Slides are joined WITH a "---" *between* them, not appended after each
    # one -- appending unconditionally after every slide (including the
    # last) would leave a trailing separator with nothing following it,
    # which Marp renders as one extra, empty slide at the end of the deck.
    title_slide = (
        "<!-- _class: title -->\n\n"
        f"# CityPop -- {report_title}\n"
        f"## {cfg['display_name']}\n"
        f"<p>generated {DATE_STR}</p>\n\n"
    )
    # A deck with nothing interactive (RPM-003 Part B's PDF build: every
    # chart is a static image, no Bokeh JS at all) has no resources_js to
    # embed -- skip the <script> tag entirely rather than emit an empty
    # one. An empty `data:application/javascript;base64,` src reproducibly
    # rendered as literal visible text ("<script src=...></script>") on the
    # PDF's title slide instead of executing invisibly, confirmed by
    # bisection against this exact deck; whatever specifically triggers
    # that in Marp's PDF pipeline, a script tag with nothing to run has no
    # reason to be there regardless.
    if resources_js:
        title_slide += safe_script(resources_js)
    all_slides = [title_slide] + list(sections)
    header = MARP_HEADER_LIGHT if theme == "light" else MARP_HEADER
    return header + "\n\n---\n\n".join(all_slides) + "\n"


def slide(title_md, *html_blocks, section=False):
    cls = "<!-- _class: section -->\n\n" if section else ""
    body = "\n\n".join(html_blocks)
    return f"{cls}{title_md}\n\n{body}"


_SCRIPT_TAG_RE = re.compile(r"^\s*<script[^>]*>(.*)</script>\s*$", re.DOTALL)


def embed(fig_or_layout):
    # components() returns a full "<script ...>...</script>" tag, not bare
    # JS -- unwrap it before handing the inner JS to safe_script(), which
    # supplies its own <script src="data:..."> wrapper (see above).
    script, div = components(fig_or_layout)
    m = _SCRIPT_TAG_RE.match(script)
    inner_js = m.group(1) if m else script
    return f'<div class="bk-embed">{div}</div>\n{safe_script(inner_js)}'


def embed_image(rel_path, alt="", width_px=None):
    """Static-image counterpart to embed(), for the Part B (matplotlib/PDF)
    deck -- RPM-003's own instruction is to embed via plain markdown image
    syntax (a path reference, not a base64 blob like embed()'s JS), reusing
    `.bk-embed`'s centering so mixed Bokeh/matplotlib decks (or slides that
    reuse the same layout CSS) still line up. `rel_path` must already be
    relative to the .md file's own directory -- Marp resolves image paths
    that way, and the PDF render needs `--allow-local-files` for this to
    work at all (see build_full_report_pdf.py)."""
    width_attr = f' style="width:{width_px}px"' if width_px else ""
    return f'<div class="bk-embed"><img src="{rel_path}" alt="{alt}"{width_attr}></div>'
