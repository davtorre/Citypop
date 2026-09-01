"""
Matplotlib chrome for the static PDF deck (RPM-003 Part B) -- the
matplotlib-equivalent of charts.py's style_figure()/new_figure(). Light
theme on request (was Nord-dark, matching the Bokeh HTML decks -- the PDF
now deliberately diverges from those; the interactive decks are untouched).
"""

from pathlib import Path

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from palette import LIGHT

matplotlib.use("Agg")  # no display backend needed -- this process only saves PNGs

# Printed/zoomed-in legibility, not just laptop-screen: matplotlib's default
# is 100 DPI, soft even on screen and visibly fuzzy once a PDF page is
# actually printed or zoomed past 100%. 200 DPI is a common "looks crisp in
# print" floor for figures embedded at roughly their native size.
DPI = 200

# Explicit font-file registration, not just setting `font.family` and hoping
# matplotlib's own system-font scan finds it: right after `brew install
# --cask font-liberation`, the installed TTFs sat in ~/Library/Fonts/ but
# matplotlib's cached font list (built once, on first import, then reused)
# didn't include them until each file was registered by path -- confirmed
# directly, `font.family: "Liberation Sans"` silently fell back to
# matplotlib's default sans-serif otherwise, no error or warning obvious
# enough to notice. Registering by path sidesteps the cache being stale
# regardless of install order. Missing files (font not installed at all, a
# different machine) fail soft: whichever variants are found get registered,
# `font.family` below still asks for "Liberation Sans" by name and
# matplotlib falls back to its own default if literally none were found --
# better than a hard crash over a font.
_LIBERATION_DIR = Path.home() / "Library" / "Fonts"
for _variant in ("Regular", "Bold", "Italic", "BoldItalic"):
    _path = _LIBERATION_DIR / f"LiberationSans-{_variant}.ttf"
    if _path.exists():
        fm.fontManager.addfont(str(_path))


def apply_style():
    """Sets matplotlib's global rcParams to the deck's light theme. Call
    once per process (or per figure, harmlessly) before creating any figure
    -- static, not scoped per-axes, since every chart in this deck uses it."""
    plt.rcParams.update({
        "figure.facecolor": LIGHT["bg"],
        "figure.edgecolor": LIGHT["bg"],
        "axes.facecolor": LIGHT["panel"],
        "axes.edgecolor": LIGHT["axis"],
        "axes.labelcolor": LIGHT["text"],
        "axes.titlecolor": LIGHT["accent"],
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": LIGHT["grid"],
        "grid.alpha": 0.8,
        "grid.linewidth": 0.6,
        "text.color": LIGHT["text"],
        "xtick.color": LIGHT["muted_text"],
        "ytick.color": LIGHT["muted_text"],
        "legend.facecolor": LIGHT["bg"],
        "legend.edgecolor": LIGHT["grid"],
        "legend.labelcolor": LIGHT["text"],
        "legend.framealpha": 0.9,
        "savefig.facecolor": LIGHT["bg"],
        "savefig.edgecolor": LIGHT["bg"],
        "font.family": "Liberation Sans",
        "mathtext.fontset": "dejavusans",
        # Small on purpose: at 200 DPI, a 10pt font is ~28px tall -- fine
        # for a full-page figure, way oversized for the 460px-wide two-col
        # slot most charts in this deck actually render into (confirmed
        # directly: 10pt titles/legends were overflowing that canvas and
        # colliding with the plot area). These sizes are tuned for the
        # *smallest* chart width this deck uses (TWO_COL_PX in
        # mpl_charts.py); full-width charts end up with comfortable margin
        # to spare rather than needing their own separate scale.
        "font.size": 6,
        "axes.titlesize": 5.5,
        "legend.fontsize": 5.5,
    })


def new_axes(figsize, **subplot_kw):
    """figsize in inches (matplotlib's native unit). Applies the style and
    returns (fig, ax) with the outline/spine colors set explicitly. `ax` may
    be a single Axes (no nrows/ncols kwarg) or an ndarray of them
    (small-multiples grids pass nrows/ncols) -- both are styled the same way
    and returned in whatever shape plt.subplots() itself would give back, so
    callers can index a grid exactly as they would without this wrapper."""
    apply_style()
    fig, axes = plt.subplots(figsize=figsize, dpi=DPI, **subplot_kw)
    for ax in (axes.flat if isinstance(axes, np.ndarray) else [axes]):
        for spine in ax.spines.values():
            spine.set_color(LIGHT["axis"])
        ax.tick_params(colors=LIGHT["muted_text"])
    return fig, axes


def save(fig, path, tight_layout=True, **kwargs):
    """Saves at exactly the figure's own `figsize x dpi` pixel dimensions --
    deliberately NOT `bbox_inches="tight"`. That option *expands the canvas*
    to fit whatever labels/titles would otherwise overflow it, which
    silently overrides any figsize a caller picked to hit a specific
    on-slide pixel size (confirmed directly: two figures given the same
    target figsize came out different pixel widths in the saved PNG, purely
    because one had longer tick labels). `fig.tight_layout()` is the
    correct tool for "don't let labels get clipped" instead: it shrinks the
    *axes* to fit inside the canvas that's already fixed, rather than
    growing the canvas -- pass `tight_layout=False` if the caller already
    arranged its own layout (e.g. the rank grids, which need a custom `rect`
    to leave room for a suptitle) so it isn't redundantly re-applied."""
    if tight_layout:
        fig.tight_layout()
    kwargs.setdefault("dpi", DPI)
    fig.savefig(path, **kwargs)
    plt.close(fig)
