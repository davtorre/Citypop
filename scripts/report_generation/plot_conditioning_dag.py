#!/usr/bin/env python3
"""Renders the conditioning-DAG schematics for paper/sections/methodology_assignation.tex
(theory/T-013): SIESTA's (Stage 1 only, no Stage-2 pipeline exists) and Dynamo's (full
Stage-2 attribute chain, PMD-005..PMD-018) -- plus (PMD-021) a second Dynamo DAG for the
v0.2.0 release, embedded (not just the paper) in both `_full_v011`/`_full_v020` Full Report
decks via build_full_report_pdf.py.

Every node/edge below was re-verified directly against the postprocessing scripts' own
group_by/partition_by keys in scripts/postprocessing_data_scripts/*.py this session
(PMD-021 S1) -- not just trusted from this file's own prior authoring session. Two real
corrections came out of that re-check, relative to the DAG this file drew before:

  1. `residence_building`'s parent set was wrong. It was drawn as pa={area,household_conf},
     but assign_residence.py never references household_conf or family_size anywhere --
     grepped directly, zero hits. The draw is a capacity-weighted pick from a pool keyed
     purely by `deso` (== area); household_id is used only as the one-residence-per-
     household grain key (PMD-015 S2: "every member of a household lives in the same
     dwelling"), which is a join/grain mechanic, not a conditioning variable -- same
     distinction this file's own module docstring already draws for reconcile_full_
     population.py's use of exact age as a join key. Fixed to pa={area}, recolored
     GEO_ONLY (it was miscolored AGE_SEX despite never conditioning on age or sex either).
  2. `sector`'s tier count was mislabeled "6-tier". assign_sector.py's own docstring says
     "Same 5-tier deso -> kommun -> national -> uniform ladder as PMD-006/PMD-007" --
     i.e. the same five-rung shape as `age`'s ladder (which this file already correctly
     labels "5-tier" despite also having 6 distinct assignment_tier string values:
     deso_exact/deso_bootstrap/kommun_exact/kommun_bootstrap/national_bootstrap/
     uniform_fallback). Fixed to "5-tier" for consistency with the convention this file
     already uses everywhere else.

One correction carried over from before (still holds): `activity`/`sector` statistically
condition on age_BAND (5-yr bins, from professional_condition.parquet / working_status
.parquet's own grain), not exact age -- exact age is used only as reconcile_full_
population.py's join key to avoid a row-count-changing pairing (its own PMD-014 fix),
mechanics-of-the-join, not the draw's actual parent set.

Everything else (all remaining nodes/edges/tier counts) was re-checked against the current
scripts this session and found to still match this file's existing claims exactly.

v0.2.0 spec (PMD-021 S2, from PMD-020's own brief spec -- built without waiting for
PMD-020's run summary, per PMD-021's own instruction; flag in the run summary if a
landed PMD-020 run summary's actual delivered parent set differs): identical to v0.1.1's
graph except `income_band` gains a richer parent set (area, age_band, sex, education_
level, occupation_code -- drawing from the new age_sex_edu_occ_income.parquet, "J2"),
moving it from a rank-1 to a rank-4 node, plus a dashed annotation documenting that
`addresses.parquet` (C2, the other table new to v0.2.0) is corrupted/unusable, so
`residence_building` gets no new edge this release.

Manual hierarchical layout (rank = longest path from the Stage-1-given roots), plain
matplotlib -- no networkx/graphviz available in scripts/report_generation/.venv and none
installed for this (per repo convention: don't add deps for a one-off plot).

Run:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/report_generation/plot_conditioning_dag.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "paper" / "figures"

# Node classes are NOMINAL, so they get a categorical encoding: one distinct hue
# per class, drawn as a light tinted fill + a saturated border in the same hue,
# with dark text (PMD-024 S1). This deliberately does NOT reuse palette.py's
# BRAND_RAMP: that is a single-hue sequential ramp (right for the report's
# ordered/quantitative charts), and four of its shades made the five classes
# near-identical dark blues here. Each class is a (fill, border) pair.
#
# Checked, not asserted (PMD-024 run summary has the numbers): every label/
# subtitle colour reaches >= 4.5:1 WCAG contrast on its fill (lowest 10.3:1),
# and every pair of classes stays separable under simulated protanopia and
# deuteranopia (Machado et al. 2009 severity-1.0 matrices in linear sRGB,
# CIEDE2000 on the simulated colours; implemented in numpy -- no CVD library in
# the venv). The brief's starting palette failed that check (its blue and
# purple collapsed to dE2000 0.5 / 0.4 under protan / deutan), so national-only
# is amber/brown here, not purple.
GIVEN = ("#E5E7EB", "#4B5563")              # Stage-1-fixed input (household_conf, area) -- neutral grey
AGE_SEX = ("#BFDBFE", "#1D4ED8")            # geography + age/sex (or richer, v0.2.0+) ladder -- blue
GEO_ONLY = ("#A7F3D0", "#047857")           # geography-only ladder -- green
DETERMINISTIC = ("#FED7AA", "#C2410C")      # pure function, no resampling -- orange
TERMINAL_NATIONAL = ("#FDE68A", "#78350F")  # national-only, no geography -- amber fill, brown border
EDGE_COLOR = "#374151"
HEAD_COLOR = "#111827"
TEXT_DARK = "#111827"       # node label
TEXT_SUB = "#1F2937"        # node subtitle
NODE_BORDER_LW = 1.4
# "Not yet resolved" dashed-box annotation (plot_siesta()'s gap box, v0.2.0's
# addresses note). Was orange (#b34700), which now reads as DETERMINISTIC --
# moved to crimson so it stays separable from every node class (incl. under
# CVD simulation) on top of being dashed.
GAP_EDGE = "#BE123C"
GAP_FILL = "#FFF1F2"

NODE_W, NODE_H = 2.5, 0.62

# Edge geometry (PMD-024 S2): edges are clipped to the real source/target box
# outlines (patchA/patchB), so the head lands on the target border at any angle;
# a small shrinkB keeps the tip just off the border line.
EDGE_LW = 1.1
HEAD_SCALE = 15
EDGE_SHRINK_A, EDGE_SHRINK_B = 1.0, 1.5


def draw_node(ax, x, y, label, sub, color, w=NODE_W, h=NODE_H, fontsize=8.3):
    """`color` is a (fill, border) class pair. Returns the box patch so edges
    can be clipped to its outline (draw_edge's patchA/patchB)."""
    fill, border = color
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        linewidth=NODE_BORDER_LW, edgecolor=border, facecolor=fill, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x, y + 0.11, label, ha="center", va="center", fontsize=fontsize,
             color=TEXT_DARK, fontweight="bold", zorder=4, family="sans-serif")
    if sub:
        ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=6.4,
                 color=TEXT_SUB, zorder=4, family="sans-serif")
    return box


def draw_edge(ax, p0, p1, patch_a, patch_b, curve=0.0):
    """Edge from p0 to p1 (node centres), clipped by matplotlib to the actual
    outlines of `patch_a`/`patch_b` (PMD-024 S2) -- replaces the old fixed
    35 pt shrink, which left most heads inside (and hidden by) the target box.
    Edges stay under the node boxes (zorder 2 < 3) so lines never cross a
    node's text; clipping keeps every head outside its target box anyway."""
    arrow = FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=HEAD_SCALE, linewidth=EDGE_LW,
        color=EDGE_COLOR, zorder=2,
        connectionstyle=f"arc3,rad={curve}",
        patchA=patch_a, patchB=patch_b,
        shrinkA=EDGE_SHRINK_A, shrinkB=EDGE_SHRINK_B,
    )
    arrow.set_facecolor(HEAD_COLOR)
    ax.add_patch(arrow)
    return arrow


def legend_swatches(ax, x0, y0, entries, fontsize=7.2):
    """Same (fill, border) pair and border width as draw_node, so the legend
    is the node encoding at small scale."""
    for i, ((fill, border), text) in enumerate(entries):
        yy = y0 - i * 0.34
        ax.add_patch(FancyBboxPatch((x0, yy - 0.09), 0.28, 0.18,
                                     boxstyle="round,pad=0.01,rounding_size=0.03",
                                     linewidth=NODE_BORDER_LW, edgecolor=border, facecolor=fill, zorder=3))
        ax.text(x0 + 0.4, yy, text, ha="left", va="center", fontsize=fontsize, family="sans-serif",
                color=TEXT_DARK)


def dashed_gap_annotation(ax, x, y, w, h, text, fontsize=6.0):
    """plot_siesta()'s own "not yet resolved" dashed-box convention, reused here (PMD-021
    S2) so v0.2.0's `addresses.parquet` gap gets the same honest, visible treatment rather
    than a silent omission."""
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        linewidth=1.0, edgecolor=GAP_EDGE, facecolor=GAP_FILL, zorder=1,
        linestyle=(0, (4, 2)),
    ))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
             color=GAP_EDGE, family="sans-serif", zorder=2)


def new_fig(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


# ---------------------------------------------------------------------------
# SIESTA: Stage 1 only. No scripts/postprocessing_data_scripts/*.py reference
# siesta_*.{parquet,csv} anywhere (verified: every one reads dynamo_*.parquet
# or dynamo-* source tables) -- so the honest DAG is the two Stage-1-given
# nodes and nothing downstream. The sparseness IS the finding.
# ---------------------------------------------------------------------------

def plot_siesta(out_path=None):
    fig, ax = new_fig(7.4, 3.0)
    ax.text(3.7, 2.72, "SIESTA (Italy) — conditioning DAG", ha="center", fontsize=12, fontweight="bold")
    ax.text(3.7, 2.42, r"Stage 1 fixes $K_1,\ldots,K_r$; no Stage-2 attribute has been assigned yet",
            ha="center", fontsize=8.6, style="italic", color="#444444")

    draw_node(ax, 2.4, 1.35, "household_conf", "household composition\n(Stage 1 allocation X)", GIVEN, w=2.7)
    draw_node(ax, 5.3, 1.35, "area", "census tract\n(Stage 1 allocation X)", GIVEN, w=2.2)

    ax.add_patch(FancyBboxPatch((0.35, 0.25), 6.7, 0.62,
                                 boxstyle="round,pad=0.03,rounding_size=0.08",
                                 linewidth=1.0, edgecolor=GAP_EDGE, facecolor=GAP_FILL, zorder=1,
                                 linestyle=(0, (4, 2))))
    ax.text(3.7, 0.56, r"$K_{r+1},\ldots,K_n$ — income, education, occupation, residence, …",
            ha="center", va="center", fontsize=8.4, color=GAP_EDGE, family="sans-serif")

    legend_swatches(ax, 0.35, 2.0, [(GIVEN, "Stage 1-given (not resampled)")])

    fig.tight_layout()
    out = Path(out_path) if out_path else (OUT_DIR / "siesta_conditioning_dag.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Dynamo: full Stage-2 chain, PMD-005..PMD-018 + reconcile_full_population.py
# (PMD-009). Node placement is by rank = longest path from the two Stage-1
# roots (household_conf, area). Parent sets and ladder depths re-verified
# this session (PMD-021 S1) against each script's own group_by/partition_by
# calls -- see module docstring for the two corrections found and the one
# pre-existing correction carried over.
#
# One parameterized spec (v0.1.1's graph, the base case) plus a small,
# explicit diff applied for v0.2.0 -- not two independent ~180-line copies
# of the drawing code (PMD-021's own instruction).
# ---------------------------------------------------------------------------

def _base_dynamo_nodes():
    """v0.1.1's node spec -- key -> dict(x, y, label, sub, color, w)."""
    return {
        "hh_conf": dict(x=1.6, y=6.4, label="household_conf",
                         sub="Stage 1 allocation X", color=GIVEN, w=2.5),
        "area": dict(x=1.6, y=3.6, label="area (DeSO)",
                      sub="Stage 1 allocation X", color=GIVEN, w=2.2),

        "family_type": dict(x=4.6, y=7.6, label="family_type",
                             sub="pa={household_conf}\nnational-only, 4-tier",
                             color=TERMINAL_NATIONAL, w=NODE_W),
        "age": dict(x=4.6, y=5.6, label="age",
                    sub="pa={area,agegroup,sex}\n5-tier: deso/kommun/nat.",
                    color=AGE_SEX, w=NODE_W),
        # FIX (PMD-021 S1): was pa={area,household_conf}, colored AGE_SEX --
        # assign_residence.py never references household_conf/family_size;
        # the draw is deso-only. See module docstring.
        "residence": dict(x=4.6, y=3.6, label="residence_building",
                           sub="pa={area}\n2-tier: deso/centroid",
                           color=GEO_ONLY, w=NODE_W),
        "income_band": dict(x=4.6, y=1.9, label="income_band",
                             sub="pa={area}, 3-tier geo-only",
                             color=GEO_ONLY, w=NODE_W),
        "employment_status": dict(x=4.6, y=0.6, label="employment_status",
                                   sub="pa={area}, 3-tier geo-only",
                                   color=GEO_ONLY, w=NODE_W),

        "activity": dict(x=7.7, y=5.6, label="activity",
                          sub="pa={area,age_band,sex}\n6-tier (0/1-18 deterministic)",
                          color=AGE_SEX, w=NODE_W),
        "education_level": dict(x=7.7, y=3.0, label="education_level",
                                 sub="pa={area,age_band,sex}\n3-tier, age$\\geq$15 only",
                                 color=AGE_SEX, w=NODE_W),

        # FIX (PMD-021 S1): was labeled "6-tier" -- assign_sector.py's own
        # docstring: "Same 5-tier ... ladder as PMD-006/PMD-007". See module
        # docstring.
        "sector": dict(x=10.5, y=6.2, label="sector",
                        sub="pa={area,age_band,sex,\nactivity=employed}\n5-tier",
                        color=AGE_SEX, w=NODE_W),
        "occupation_code": dict(x=10.5, y=4.4, label="occupation_code",
                                 sub="pa={area}, employed-only\n'0' excluded, 3-tier geo",
                                 color=GEO_ONLY, w=NODE_W),
        "industry_code": dict(x=10.5, y=2.8, label="industry_code",
                               sub="pa={area}, employed-only\n'0' excluded, 3-tier geo",
                               color=GEO_ONLY, w=NODE_W),

        "od_key": dict(x=13.1, y=6.2, label="activity_detail\n/ od_key",
                        sub="pa={activity,sector,age}\ndeterministic (no draw)",
                        color=DETERMINISTIC, w=2.4),

        "dest_geo": dict(x=15.7, y=7.0, label="dest_geo_id",
                          sub="pa={area,od_key}\n3-tier: deso/kommun/nat.",
                          color=GEO_ONLY, w=2.2),

        "schedule": dict(x=15.7, y=5.2, label="schedule_type",
                          sub="pa={od_key} only\nnational, no geography",
                          color=TERMINAL_NATIONAL, w=2.2),
    }


_BASE_DYNAMO_EDGES = [
    ("hh_conf", "family_type", 0.0),
    ("hh_conf", "age", 0.0),
    ("area", "age", -0.1),
    # NOTE: no hh_conf -> residence edge (fixed, see module docstring / node spec).
    ("area", "residence", 0.1),
    ("area", "income_band", 0.0),
    ("area", "employment_status", 0.0),
    ("age", "activity", 0.0),
    ("area", "activity", -0.15),
    ("age", "education_level", 0.1),
    ("area", "education_level", -0.05),
    ("activity", "sector", 0.0),
    ("age", "sector", 0.2),
    ("area", "sector", -0.2),
    ("area", "occupation_code", 0.15),
    ("area", "industry_code", 0.25),
    ("activity", "od_key", 0.15),
    # PMD-024 S2: curve 0.0 -> -0.6. The two boxes are only 0.15 in apart, so a
    # straight edge left a head stub squeezed between the borders; the arc lifts
    # it over the gap so the head lands on od_key's top border, clearly visible.
    ("sector", "od_key", -0.6),
    ("age", "od_key", 0.25),
    ("od_key", "dest_geo", 0.0),
    ("area", "dest_geo", 0.2),
    ("od_key", "schedule", 0.0),
]

DYNAMO_LEGEND = [
    (GIVEN, "Stage 1-given (not resampled)"),
    (AGE_SEX, "geography + age/sex ladder"),
    (GEO_ONLY, "geography-only ladder"),
    (DETERMINISTIC, "deterministic (no draw)"),
    (TERMINAL_NATIONAL, "national-only, no geography"),
]


DYNAMO_VERSIONS = ("v0.1.1", "v0.2.0", "v0.2.1", "v0.2.2", "v0.2.3", "v0.2.4")


def dynamo_spec(version):
    """Returns (nodes, edges, extra) for `version` (one of DYNAMO_VERSIONS).
    v0.1.1 is the base case; v0.2.0 is v0.1.1's spec with exactly the PMD-021
    S2 diff applied on top -- income_band's parent set/color/position/
    incoming-edges change, plus a dashed addresses.parquet annotation near
    residence_building. v0.2.1 (PMD-024 S4) is v0.2.0's spec minus that
    annotation, with residence_building's subtitle/footnote following PMD-023's
    run summary. Everything else is untouched, by construction."""
    if version not in DYNAMO_VERSIONS:
        raise ValueError(f"unknown Dynamo DAG version {version!r} -- expected one of {DYNAMO_VERSIONS}")

    nodes = _base_dynamo_nodes()
    edges = list(_BASE_DYNAMO_EDGES)
    extra = {"footnote": None, "addresses_gap": False}

    if version in ("v0.2.0", "v0.2.1", "v0.2.2", "v0.2.3", "v0.2.4"):
        # PMD-020 spec (this brief's own S2): income_band now draws from
        # age_sex_edu_occ_income.parquet ("J2"), conditioned on
        # {area, age_band, sex, education_level, occupation_code} -- a
        # rank-4 node now (downstream of education_level/rank-2 and
        # occupation_code/rank-3), not v0.1.1's rank-1 geography-only node.
        # Re-derived position: same column as od_key (rank 4, x=13.1),
        # placed low in that column to keep incoming edges forward-only.
        # PMD-022: label updated to match PMD-020's actual delivered ladder --
        # 4 rungs (deso_j2/kommun_j2/national_j2_fallback/
        # national_j2_no_ssyk_fallback), not the 3-tier prediction PMD-021's
        # DAG was drawn against before PMD-020 landed. Parent set/edges
        # re-verified unchanged against assign_demographics.py's current
        # code (assign_income_band_j2's demand key is still
        # (census_tract_ID, age_band, sex, edu_level_j2, ssyk1_derived) --
        # i.e. area/age_band/sex/education_level/occupation_code, exactly
        # as before; PMD-020 added a 4th fallback rung, not a new parent).
        nodes["income_band"] = dict(
            x=13.1, y=1.6, label="income_band",
            sub="pa={area,age_band,sex,\nedu_level,occ_code}\n4-tier (J2)",
            color=AGE_SEX, w=3.15,
        )
        # Drop v0.1.1's lone area->income_band edge; re-add area plus the
        # three new parents (age stands in for age_band, same convention
        # this graph already uses for activity/sector/education_level,
        # none of which get their own separate age_band node either).
        edges = [e for e in edges if e[1] != "income_band"]
        edges += [
            ("area", "income_band", 0.15),
            ("age", "income_band", 0.3),
            ("education_level", "income_band", 0.1),
            ("occupation_code", "income_band", -0.12),
        ]
        extra["footnote"] = (
            "New in v0.2.0: income_band draws from age_sex_edu_occ_income.parquet (“J2”), conditioned on "
            "area+age_band+sex+education_level+occupation_code (v0.1.1: geography-only).\n"
            "4-rung ladder: deso_j2 82.98% / kommun_j2 14.75% / national_j2_fallback 2.25% / "
            "national_j2_no_ssyk_fallback 0.02% — age<15 rows now resolve deterministically to “none”."
        )
        extra["addresses_gap"] = True

    if version in ("v0.2.1", "v0.2.2", "v0.2.3", "v0.2.4"):
        # PMD-024 S4, from PMD-023's run summary: v0.2.1's addresses.parquet is a
        # valid file (2,776,679 rows, every building_id resolves), so v0.2.0's
        # "corrupted/unusable" note no longer applies -- dropped. It is still not
        # consumed by the pipeline, so no new edge either. Residence: every
        # dwelling row now has a deso, the centroid-fallback rung fired for 0
        # households (shapefile never loaded) -- the code path exists, but
        # labelling it "2-tier: deso/centroid" would advertise a rung that is
        # unused. Parent set unchanged (pa={area}).
        nodes["residence"] = dict(nodes["residence"],
                                  sub="pa={area}\ndeso dwelling (centroid fallback: 0 hh)")
        extra["addresses_gap"] = False
        extra["footnote"] = (
            "v0.2.1 (data fix; v0.2.0 solve and seed reused): residence 100% deso_dwelling, centroid fallback 0 hh, "
            "1.104 hh per dwelling-capacity unit (v0.2.0: 1.397). income_band: J2 4-tier, unchanged.\n"
            "Destination: deso_od 99.9945% / kommun_od 0.0055% (v0.2.0: 98.40% / 1.60%); "
            "building kommun_fallback 0.22% (v0.2.0: 0.10%; ~6.9k local units re-zoned by the bundle)."
        )

    if version in ("v0.2.2", "v0.2.3", "v0.2.4"):
        # PMD-027: income_band and ssyk1 (first SSYK digit) are drawn as ONE joint J2 draw given
        # (area, age_band, sex, education_level, activity class) -- employed agents only from J2
        # rows with ssyk1 1-9/unknown, not-employed only from 'none'. occupation_code (3-digit) is
        # then drawn within the drawn ssyk1, ladder DeSO -> kommun -> national. So the old
        # area-only occupation_code -> income_band edge goes; income_band is replaced by the joint
        # node, and occupation_code moves downstream of it. age stands in for age_band and sex,
        # as for every other node here.
        del nodes["income_band"]
        nodes["ssyk1_income"] = dict(
            x=10.5, y=4.4, label="ssyk1 × income_band",
            sub="pa={area,age_band,sex,\nedu_level,activity}\n4-tier joint (J2)",
            color=AGE_SEX, w=3.15,
        )
        nodes["occupation_code"] = dict(
            x=13.1, y=2.0, label="occupation_code",
            sub="pa={area,ssyk1}, employed-only\nwithin ssyk1, 3-tier geo",
            color=GEO_ONLY, w=3.15,
        )
        edges = [e for e in edges if e[1] not in ("income_band", "occupation_code")
                 and e[0] != "income_band"]
        edges += [
            ("area", "ssyk1_income", 0.15),
            ("age", "ssyk1_income", 0.2),
            ("education_level", "ssyk1_income", 0.1),
            ("activity", "ssyk1_income", -0.15),
            ("ssyk1_income", "occupation_code", 0.1),
            ("area", "occupation_code", 0.2),
        ]
        extra["footnote"] = (
            "v0.2.2 (v0.2.1 population reused up to demographics): ssyk1 and income_band (employment income) "
            "drawn jointly from J2 given area+age_band+sex+edu_level+activity class.\n"
            "Joint tiers: deso 96.28% / kommun 3.61% / national 0.11% / national no-edu 0%. "
            "occupation_code within ssyk1: deso 91.65% / kommun 23 agents / 'unknown' (no draw) 8.35% of employed."
        )

    if version in ("v0.2.3", "v0.2.4"):
        # PMD-028: same graph as v0.2.2 (pa of the joint node = {area, age, education_level,
        # activity}), but activity now enters with its full 3 classes (employed/student/unemployed,
        # matched to J2's own activity column) and income_band is TOTAL income (same definition as
        # income_band.parquet). Destination/schedule/residence were re-run on v0.2.3's od_by_activity.
        nodes["ssyk1_income"] = dict(
            nodes["ssyk1_income"],
            sub="pa={area,age_band,sex,\nedu_level,activity (3-class)}\n4-tier joint (J2, total income)",
        )
        extra["footnote"] = (
            "v0.2.3 (solve..reconcile reused; destination/schedule/residence/demographics re-run): ssyk1 and "
            "income_band (total income) drawn jointly from J2 given area+age_band+sex+edu_level+activity (3-class).\n"
            "Joint tiers: deso 96.50% / kommun 3.13% / national 0.35% / national no-edu 0.02%. "
            "occupation_code within ssyk1: deso 90.74% / kommun 42 agents / 'unknown' (no draw) 9.26% of employed."
        )

    if version == "v0.2.4":
        # PMD-029: same graph as v0.2.3 (no parent set changes). The bundle places destinations on
        # Lantmaeteriet Byggnad footprints (wbld:/campus: ids, no scell: schools) and changes school
        # flows; only destination and schedule were re-run, everything else is v0.2.3's.
        extra["footnote"] = (
            "v0.2.4 (v0.2.3 population reused; destination/schedule re-run): destinations sit on building footprints "
            "(workers 94.33%, students 89.69%; wbld:/campus: ids, no scell: schools).\n"
            "Joint (ssyk1, income) draw as v0.2.3. Destination: deso_od 99.99% / kommun_od 455 agents; "
            "building kommun_fallback 0.14%; higher-education students outside home kommun 38.0% (v0.2.3: 11.0%)."
        )

    return nodes, edges, extra


def plot_dynamo(version="v0.1.1", out_path=None):
    """Draws the Dynamo conditioning DAG for `version`. Writes to `out_path`
    if given (e.g. a report deck's pdf_assets/<cfg id>/ dir), otherwise to
    paper/figures/ under this version's default filename: v0.1.1 keeps the
    original `dynamo_conditioning_dag.png` name so paper/main.tex doesn't
    regress; every later version is `dynamo_v<digits>_conditioning_dag.png`
    (v0.2.0 -> dynamo_v020_..., v0.2.1 -> dynamo_v021_...)."""
    nodes, edges, extra = dynamo_spec(version)

    fig, ax = new_fig(18.6, 9.0)
    ax.text(9.3, 8.72, f"Dynamo (Sweden, {version}) — conditioning DAG",
             ha="center", fontsize=13, fontweight="bold")
    ax.text(9.3, 8.42,
            r"node = attribute $K_i$; edge = membership in $\mathrm{pa}(K_i)$; "
            r"subtitle = parent set + ladder depth (deso $\to$ kommun $\to$ national)",
            ha="center", fontsize=8.8, style="italic", color="#444444")

    pos, patches = {}, {}
    for key, spec in nodes.items():
        pos[key] = (spec["x"], spec["y"])
        patches[key] = draw_node(ax, spec["x"], spec["y"], spec["label"], spec["sub"], spec["color"],
                                 w=spec["w"])

    for a, b, curve in edges:
        draw_edge(ax, pos[a], pos[b], patches[a], patches[b], curve=curve)

    legend_swatches(ax, 0.35, 2.2, DYNAMO_LEGEND)

    if extra["addresses_gap"]:
        rx, ry = pos["residence"]
        dashed_gap_annotation(
            ax, rx + 0.05, ry - 1.15, 3.7, 0.62,
            "v0.2.0: addresses.parquet (C2) exists but is corrupted/unusable\n"
            "(pyarrow: “Parquet magic bytes not found in footer”) — no new edge here",
        )

    if extra["footnote"]:
        # PMD-024: left-aligned right of employment_status's column (its box spans
        # y 0.29-0.91 at x 3.35-5.85) -- the old centred footnote ran under that
        # box, which the new light fills made visible.
        ax.text(6.2, 0.28, extra["footnote"], ha="left", va="center", fontsize=7.0,
                 style="italic", color="#1F2937", family="sans-serif")

    fig.tight_layout()
    if out_path:
        out = Path(out_path)
    else:
        fname = ("dynamo_conditioning_dag.png" if version == "v0.1.1"
                 else f"dynamo_{version.replace('.', '')}_conditioning_dag.png")
        out = OUT_DIR / fname
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("wrote", plot_siesta())
    for v in DYNAMO_VERSIONS:
        print("wrote", plot_dynamo(v))
