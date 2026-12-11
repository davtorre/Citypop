"""Introduction section: what the report shows, the geography hierarchy, and a glossary
(tract, catalog, household_conf, status, parent set, ladder/rung) -- the vocabulary every
later section uses without defining it.

Counts are read from the config's own input CSVs, never typed in, so the page stays correct
for another release. The geography hierarchy relies on DeSO ids nesting by prefix
(`0114A0010` -> lan `01`, kommun `0114`); build_intro_sections checks that the lan prefix
equals macroregional_ID on every row and refuses to draw the hierarchy otherwise.
"""
import sys
from pathlib import Path

import polars as pl

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

REPO_ROOT = _HERE.parents[2]


def _resolve(p):
    return REPO_ROOT / p


def _fmt(n):
    return f"{n:,}"


def _counts(cfg):
    ct = pl.read_csv(_resolve(cfg["census_tracts_csv"]), infer_schema_length=0)
    hc = pl.read_csv(_resolve(cfg["household_config_csv"]), infer_schema_length=0)
    tract = ct["census_tract_ID"]
    nested = bool((tract.str.slice(0, 2) == ct["macroregional_ID"]).all())
    agent_cols = [c for c in ct.columns if "_" in c and c.rsplit("_", 1)[-1] in ("F", "M")]
    return {
        "tracts": tract.n_unique(),
        "kommun": tract.str.slice(0, 4).n_unique(),
        "lan": ct["macroregional_ID"].n_unique(),
        "nested": nested,
        "example": tract.sort()[0],
        "catalog_rows": hc.height,
        "compositions": hc["household_conf"].n_unique(),
        "sizes": hc["size_label"].n_unique(),
        "agent_types": sorted(agent_cols),
    }


def _hierarchy_html(c):
    ex = c["example"]
    levels = [
        ("Sweden", "national", "1", "the whole country; last geographic rung of every ladder"),
        ("Län", "macroregion", _fmt(c["lan"]),
         f"county; <code>macroregional_ID</code> (e.g. <code>{ex[:2]}</code>). The household catalog is defined per län"),
        ("Kommun", "municipality", _fmt(c["kommun"]),
         f"first 4 characters of the DeSO id (e.g. <code>{ex[:4]}</code>); middle rung of most ladders"),
        ("DeSO", "tract · area", _fmt(c["tracts"]),
         f"SCB demographic statistical area (e.g. <code>{ex}</code>); the unit Stage 1 solves and the first rung of most ladders"),
    ]
    rows = "".join(
        f'<div class="intro-geo-level" style="--depth:{i}">'
        f'<div class="intro-geo-n">{n}</div>'
        f'<div class="intro-geo-name"><strong>{name}</strong> <span class="tag">{alias}</span></div>'
        f'<div class="intro-geo-desc">{desc}</div></div>'
        for i, (name, alias, n, desc) in enumerate(levels)
    )
    return (
        '<div class="intro-geo">' + rows + "</div>"
        '<p class="intro-aside">Each level nests exactly inside the one above it: a DeSO id starts with '
        "its kommun code, which starts with its län code. In this report <strong>tract</strong>, "
        "<strong>area</strong> and <strong>DeSO</strong> mean the same thing.</p>"
    )


def _ladder_html():
    rungs = [("DeSO", "the person's own tract"), ("kommun", "the tract's municipality"),
             ("national", "all of Sweden"), ("uniform", "last resort: equal odds")]
    steps = '<span class="intro-rung-arrow" aria-hidden="true">→</span>'.join(
        f'<div class="intro-rung"><div class="intro-rung-k">rung {i + 1}</div>'
        f'<div class="intro-rung-name">{name}</div><div class="intro-rung-desc">{desc}</div></div>'
        for i, (name, desc) in enumerate(rungs)
    )
    return f'<div class="intro-ladder" role="img" aria-label="A typical four-rung ladder">{steps}</div>'


def _card(title, body):
    return f'<div class="card intro-card"><h3>{title}</h3>{body}</div>'


def build_intro_sections(cfg, schema=None):
    c = _counts(cfg)
    agent_tags = " ".join(f'<span class="tag">{a}</span>' for a in c["agent_types"])

    overview = (
        '<div class="intro-lead">'
        "<p>CityPop builds a synthetic population in two stages. <strong>Stage 1</strong> decides, "
        "for every tract, how many households of each composition live there, so that the tract's "
        "people by age group and sex and its dwellings by size are reproduced. <strong>Stage 2</strong> "
        "then gives each person their attributes (age, activity, sector, income, destination, schedule, …), "
        "each one drawn conditional on a few others, as the conditioning DAG shows.</p>"
        "<p>The report follows that order:</p></div>"
        '<div class="intro-flow">'
        '<div class="card"><span class="step-n">INPUT</span><p>What the solver is given: tract demand and the household catalog.</p></div>'
        '<div class="card"><span class="step-n">OUTPUT</span><p>What Stage 1 returned, and how faithfully it reproduces the input.</p></div>'
        '<div class="card"><span class="step-n">METHODOLOGY</span><p>The conditioning DAG: which attribute is drawn from which parents.</p></div>'
        '<div class="card"><span class="step-n">VALIDATION</span><p>The finished population against SCB register ground truth, attribute by attribute.</p></div>'
        "</div>"
    )

    glossary = '<div class="intro-grid">' + "".join([
        _card("Agent &amp; agent type",
              f"<p>An agent is one person. Stage 1 sees people only through {len(c['agent_types'])} "
              "agent types, age group × sex: child (&lt;15), youth (15–24), adult (25–64), senior (≥65).</p>"
              f'<div class="intro-tags">{agent_tags}</div>'),
        _card("Household composition (<code>household_conf</code>)",
              "<p>The sorted, <code>|</code>-joined list of a household's agent types, e.g. "
              "<code>adult_F|adult_M|child_F</code>. Its length is the household size.</p>"),
        _card("Catalog",
              f"<p>The table of compositions Stage 1 may build households from: one row per "
              f"(län, size, composition) with its observed probability. <strong>{_fmt(c['catalog_rows'])}</strong> rows, "
              f"<strong>{_fmt(c['compositions'])}</strong> distinct compositions, sizes 1–{c['sizes']}. "
              "A tract can only receive compositions from its own län's catalog. "
              "<em>Extra configs</em> are compositions the solver had to invent outside it.</p>"),
        _card("Tract status",
              "<p>Each tract is classified before solving. The number of people is always matched exactly; "
              "the status says how the dwelling counts are treated.</p><ul>"
              "<li><strong>valid</strong>: dwelling counts matched exactly too.</li>"
              "<li><strong>population_over</strong>: more people than the declared dwellings can hold even when full, "
              "so dwelling counts are a floor and the solver may add dwellings.</li>"
              "<li><strong>population_under</strong>: too few people to fill every declared dwelling, "
              "so dwelling counts are a ceiling and the solver may use fewer.</li>"
              "<li><strong>trivial_single</strong> / <strong>trivial_singles_only</strong>: one household, "
              "or only single-person dwellings.</li></ul>"),
        _card("Attribute &amp; parent set pa(K<sub>i</sub>)",
              "<p>Each Stage 2 attribute K<sub>i</sub> is drawn from a probability table conditioned on a few other "
              "variables, its <strong>parent set</strong> pa(K<sub>i</sub>). For example, <code>activity</code> depends "
              "on the person's area, age band and sex. In the DAG each node is an attribute and each arrow means "
              "“is in the parent set of”.</p>"),
        _card("Ground truth",
              "<p>The SCB register tables shipped with the data release. Validation compares the synthetic population "
              "against them per tract and category, both as probabilities and as counts.</p>"),
        _card("Ladder &amp; rung",
              "<p>A source table can be empty or too thin for a person's exact cell (say, women aged 80–84 in one small "
              "tract). The <strong>ladder</strong> is the ordered list of fallbacks the assignment tries, from most to "
              "least local. Each step is a <strong>rung</strong>, and a person is served by the first rung with data "
              "for them. “5-tier” in the DAG means five rungs.</p>" + _ladder_html() +
              '<p class="intro-aside">Which rung served each person is recorded as its <code>assignment_tier</code>. '
              "The more people served by the top rung, the more local the result.</p>"),
    ]) + "</div>"

    sections = [
        dict(id="intro-overview", group="Introduction", eyebrow="INTRODUCTION · OVERVIEW",
             title="What this report shows", blocks=[{"type": "html", "html": overview}], note_html=None),
    ]
    if c["nested"]:
        sections.append(dict(
            id="intro-geography", group="Introduction", eyebrow="INTRODUCTION · GEOGRAPHY",
            title="Geography: from DeSO to Sweden",
            blocks=[{"type": "html", "html": _hierarchy_html(c)}], note_html=None))
    else:
        print("  WARNING: DeSO ids do not nest under macroregional_ID -- geography hierarchy omitted")
    sections.append(dict(
        id="intro-glossary", group="Introduction", eyebrow="INTRODUCTION · GLOSSARY",
        title="Terms used in this report", blocks=[{"type": "html", "html": glossary}], note_html=None))
    return sections
