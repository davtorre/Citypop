"""
Color palette for RPM-001 (Input Data Report: Dynamo & Siesta).

Design note (see run summary in briefs/RPM-001.md for the full rationale):
the six brand hexes given for this report --
    #173753  #4682b4  #1d70a2  #dc143c  #e55934  #ffc857
-- were validated with the dataviz skill's `validate_palette.js` (six-check
categorical validator, OKLab CVD simulation). Three of the six (173753,
4682b4, 1d70a2) are the same blue hue family at different tints (~5-8 degrees
apart in OKLCH hue) and, at any shared lightness/chroma, the warm trio
(dc143c, e55934, ffc857) sits on the deuteranopia confusion line -- an
all-pairs categorical run on any subset larger than 2 hard-FAILs the
normal-vision floor. So this set is used as intended: a single cool-to-warm
*sequential ramp* (household-size bars, and the per-macroregion gradient
below), not six independent categorical identities.

Where the report genuinely needs categorical identity (male/female in the
population pyramid), a validated-PASS 2-color pair is used instead: a
snapped blue (#2f86c8, same hue family as the brand blues, nudged into the
OKLCH categorical band/chroma floor) against the brand crimson (#dc143c,
already inside the band as given). ΔE 21.8 (deutan) / 32.7 (normal) --
comfortably clears the target.

Per-macroregion color in Sec 3.4/3.5 (5 categories for siesta, 21 for
dynamo) samples evenly along the 6-stop brand ramp in OKLab space. This is
NOT claimed to be pairwise CVD-safe at N=21 (the dataviz skill is explicit
that no ordering of even 8 hues clears an all-pairs test beyond ~3 series --
21 is well past what any color-only encoding can carry). It is a grouping/
continuity aid; the legend and the mandatory HoverTool (already required by
the brief) are the actual identification channel, and each figure's caption
says so explicitly.
"""

import numpy as np

BRAND_RAMP = ["#173753", "#4682b4", "#1d70a2", "#dc143c", "#e55934", "#ffc857"]

# Validated categorical pair (male / female) -- see module docstring.
SEX_COLORS = {"M": "#2f86c8", "F": "#dc143c"}

# Reserved, always-distinct identity for the "All macroregions" aggregate in
# Sec 3.5 -- deliberately outside the macroregion ramp (Nord "Snow Storm",
# already used for body text in the Marp theme) so it never collides with a
# macroregion's ramp-sampled color regardless of N.
ALL_LINE_COLOR = "#ECEFF4"

# Nord dark-theme chrome shared by every Bokeh figure, to match the Marp deck.
NORD = {
    "bg": "#2E3440",
    "panel": "#3B4252",
    "grid": "#3B4252",
    "axis": "#4C566A",
    "text": "#ECEFF4",
    "muted_text": "#D8DEE9",
    "accent": "#88C0D0",
}

# Light-theme chrome for the matplotlib/PDF deck (RPM-003 Part B, switched to
# white on request) -- same token names as NORD so mpl_style.py can be a
# straight swap, not a parallel set of hardcoded literals. "accent" reuses
# BRAND_RAMP's darkest blue (already the deck's own brand color, used
# elsewhere for the household-distribution "Real" bars) rather than Nord's
# frost accent, which is calibrated for a dark background and reads washed
# out against white.
LIGHT = {
    "bg": "#ffffff",
    "panel": "#f8f8f8",
    "grid": "#dddddd",
    "axis": "#999999",
    "text": "#222222",
    "muted_text": "#444444",
    "accent": "#173753",
}


# ── OKLab <-> sRGB (mirrors dataviz skill's validate_palette.js) ───────────

def _hex_to_srgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def _s2lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin2s(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def hex_to_oklab(h):
    lin = _s2lin(_hex_to_srgb(h))
    lms = np.cbrt(_M1 @ lin)
    return _M2 @ lms


def oklab_to_hex(lab):
    lms = _M2_INV @ lab
    lin = _M1_INV @ (lms ** 3)
    srgb = np.clip(_lin2s(lin), 0, 1)
    return "#" + "".join(f"{round(c * 255):02x}" for c in srgb)


# ── Ramp sampling ───────────────────────────────────────────────────────────

def ramp_sample(n, anchors=None):
    """n colors, evenly spaced along the piecewise-linear OKLab path through
    `anchors` (default BRAND_RAMP). n=1 returns the ramp midpoint."""
    anchors = anchors or BRAND_RAMP
    labs = [hex_to_oklab(h) for h in anchors]
    n_seg = len(labs) - 1
    if n == 1:
        ts = [0.5]
    else:
        ts = [i / (n - 1) for i in range(n)]
    out = []
    for t in ts:
        pos = t * n_seg
        seg = min(int(pos), n_seg - 1)
        frac = pos - seg
        lab = (1 - frac) * np.array(labs[seg]) + frac * np.array(labs[seg + 1])
        out.append(oklab_to_hex(lab))
    return out


def macroregion_colors(codes):
    """Stable code -> hex map, ramp-sampled in ascending sorted-code order."""
    ordered = sorted(codes, key=lambda c: (len(c), c))
    colors = ramp_sample(len(ordered))
    return dict(zip(ordered, colors))


def category_colors(categories):
    """Stable category -> hex map, ramp-sampled in sorted order -- generic
    counterpart to macroregion_colors for the per-measurement validation
    panels (Part D2), where "category" is a measurement's own value domain
    (activity's employed/student/unemployed, sector's ms_01.., etc.) rather
    than a macroregion code specifically. Same non-CVD-safe-at-high-N caveat
    as macroregion_colors -- see this module's own docstring; a legend (shown
    only up to a handful of categories, see mpl_charts's own threshold) is
    the actual identification channel past a small N, this is a grouping/
    continuity aid."""
    ordered = sorted({str(c) for c in categories})
    colors = ramp_sample(len(ordered))
    return dict(zip(ordered, colors))
