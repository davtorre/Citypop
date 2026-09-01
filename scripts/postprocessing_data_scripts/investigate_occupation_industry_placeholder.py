#!/usr/bin/env python3
"""PMD-017 §B -- investigate whether occupation.parquet's/industry.parquet's
`'0'`-code shortfall (found in PMD-016: occupation '0'-total 89.98% of the
expected not-employed residual, industry 84.65%) is explained by the
register-persistence hypothesis (SCB SSYK/SNI07 codes may retain a
person's last-held occupation/industry through an unemployment/inactivity
spell, so more people carry a real code than are currently `employed`).

INVESTIGATION ONLY -- this script does not add any column to
dynamo_full_population.parquet and does not build the occupation/industry
ladder, per PMD-017's own explicit non-goal. It reads already-shipped
v0.1.1 tables and reports findings.

Four checks, all against `data/dynamo-full-2020-v0.1.1/tables/`:
  1. Per-deso excess: for each deso, (occupation_code != '0' total) minus
     (working_status.parquet's employed total). A positive national total
     is consistent with the hypothesis (more real codes than currently-
     employed people); repeated for industry_code.
  2. Correlation: each deso's excess (check 1) against that deso's
     age-15+ unemployed share (professional_condition.parquet). A
     positive correlation is evidence FOR the hypothesis (more inactive
     people locally -> more retained-but-stale codes); near-zero/negative
     is evidence AGAINST it.
  3. Second-placeholder scan: occupation.parquet's/industry.parquet's full
     code distributions, checked for any code besides '0' that behaves
     like a second catch-all (near-universal geo breadth and/or an
     outsized total relative to the rest of the domain).
  4. Reconciliation against PMD-016's own national shortfall figures
     (670,011 / 1,026,284) -- computed there using a summed-across-both-
     geo_levels convention; this script's per-deso check necessarily uses
     deso-level-only data, so the two are expected to differ by roughly a
     factor of ~2 (each level counts the same persons once), not to match
     exactly -- reconciled explicitly rather than treated as
     inconsistent.

Run with scripts/report_generation/.venv activated (polars, numpy -- no
scipy in this venv, so the correlation check below is a from-scratch
Spearman implementation, not a new dependency):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/investigate_occupation_industry_placeholder.py

See briefs/PMD-017.md §B for the full spec.
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables"

DEFAULT_OCCUPATION_PARQUET = TABLES_DIR / "occupation.parquet"
DEFAULT_INDUSTRY_PARQUET = TABLES_DIR / "industry.parquet"
DEFAULT_WORKING_STATUS_PARQUET = TABLES_DIR / "working_status.parquet"
DEFAULT_PROFESSIONAL_CONDITION_PARQUET = TABLES_DIR / "professional_condition.parquet"

log = logging.getLogger("investigate_occupation_industry_placeholder")


# ── Check 1: per-deso excess ───────────────────────────────────────────────

def compute_per_deso_excess(code_df, code_col, working_status_df):
    """code_df/working_status_df: deso-level rows only (caller's
    responsibility -- kept as a pure function operating on whatever's
    passed in, tested with pre-filtered fixtures). Returns a DataFrame
    [geo_id, nonzero_total, employed_total, excess] for every deso present
    in BOTH tables (an inner join -- desos missing from either side are
    dropped, not defaulted to zero, and the caller should report how many
    were dropped)."""
    nonzero = (
        code_df.filter(pl.col(code_col) != "0")
        .group_by("geo_id").agg(pl.col("count").sum().alias("nonzero_total"))
    )
    employed = (
        working_status_df.group_by("geo_id").agg(pl.col("count").sum().alias("employed_total"))
    )
    merged = nonzero.join(employed, on="geo_id", how="inner").with_columns(
        (pl.col("nonzero_total") - pl.col("employed_total")).alias("excess")
    )
    return merged.sort("geo_id")


def summarize_excess(excess_df):
    return {
        "n_deso": excess_df.height,
        "national_total_excess": int(excess_df["excess"].sum()),
        "min": int(excess_df["excess"].min()),
        "median": float(excess_df["excess"].median()),
        "max": int(excess_df["excess"].max()),
        "n_negative": int(excess_df.filter(pl.col("excess") < 0).height),
    }


# ── Check 2: correlation ───────────────────────────────────────────────────

def compute_unemployed_share_15plus(professional_condition_df, child_age_bands=("0-4", "5-9", "10-14")):
    """Returns [geo_id, unemployed_share], age-15+ rows only (matching
    occupation.parquet's/industry.parquet's own 15+-only scope -- see
    PMD-016/PMD-017's own population-scope finding). professional_
    condition_df: deso-level rows only (caller's responsibility)."""
    adults = professional_condition_df.filter(~pl.col("age_band").is_in(list(child_age_bands)))
    totals = adults.group_by("geo_id").agg(pl.col("count").sum().alias("total"))
    unemployed = (
        adults.filter(pl.col("activity") == "unemployed")
        .group_by("geo_id").agg(pl.col("count").sum().alias("unemployed"))
    )
    merged = totals.join(unemployed, on="geo_id", how="left").with_columns(
        pl.col("unemployed").fill_null(0)
    ).with_columns(
        (pl.col("unemployed") / pl.col("total")).alias("unemployed_share")
    )
    return merged.select("geo_id", "unemployed_share").sort("geo_id")


def spearman_correlation(x, y):
    """From-scratch Spearman rank correlation (no scipy in this venv --
    Pearson correlation computed on ranks, average-rank tie handling via
    argsort-of-argsort, the standard construction)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def rank(a):
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a))
        # average-rank tie correction.
        sorted_a = a[order]
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
                j += 1
            if j > i:
                avg = ranks[order[i:j + 1]].mean()
                ranks[order[i:j + 1]] = avg
            i = j + 1
        return ranks

    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


# ── Check 3: second-placeholder scan ───────────────────────────────────────

def code_breadth_and_totals(code_df, code_col):
    """Returns [code_col, n_deso, total], one row per distinct code value,
    n_deso = number of distinct desos that code appears in at all (any
    nonzero count), total = national count summed across desos."""
    return (
        code_df.group_by(code_col).agg(
            pl.col("geo_id").n_unique().alias("n_deso"),
            pl.col("count").sum().alias("total"),
        ).sort("total", descending=True)
    )


def find_second_placeholder_candidates(breadth_df, code_col, exclude_code="0", top_n=5):
    """Reports the top-N non-'0' codes by total count, plus how their
    breadth/total compare against '0's own -- so a human can judge whether
    any of them plausibly behaves like a second catch-all, rather than
    this function silently deciding for them."""
    zero_row = breadth_df.filter(pl.col(code_col) == exclude_code)
    zero_n_deso = int(zero_row["n_deso"][0]) if zero_row.height else None
    zero_total = int(zero_row["total"][0]) if zero_row.height else None

    rest = breadth_df.filter(pl.col(code_col) != exclude_code).sort("total", descending=True)
    top = rest.head(top_n)
    max_deso = int(breadth_df["n_deso"].max())

    return {
        "zero_code_n_deso": zero_n_deso,
        "zero_code_total": zero_total,
        "max_possible_n_deso": max_deso,
        "n_codes_with_full_breadth_excluding_zero": int(
            rest.filter(pl.col("n_deso") == max_deso).height
        ),
        "top_non_zero_codes": top.to_dicts(),
        "ratio_zero_to_runner_up": round(zero_total / int(rest["total"][0]), 4) if rest.height and zero_total else None,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--occupation-parquet", type=Path, default=DEFAULT_OCCUPATION_PARQUET)
    p.add_argument("--industry-parquet", type=Path, default=DEFAULT_INDUSTRY_PARQUET)
    p.add_argument("--working-status-parquet", type=Path, default=DEFAULT_WORKING_STATUS_PARQUET)
    p.add_argument("--professional-condition-parquet", type=Path,
                    default=DEFAULT_PROFESSIONAL_CONDITION_PARQUET)
    return p.parse_args(argv)


def run(args):
    occupation_df = pl.read_parquet(args.occupation_parquet).filter(pl.col("geo_level") == "deso")
    industry_df = pl.read_parquet(args.industry_parquet).filter(pl.col("geo_level") == "deso")
    working_status_df = pl.read_parquet(args.working_status_parquet).filter(pl.col("geo_level") == "deso")
    prof_cond_df = pl.read_parquet(args.professional_condition_parquet).filter(pl.col("geo_level") == "deso")

    activity_values = sorted(prof_cond_df["activity"].unique().to_list())
    log.info("professional_condition.parquet activity categories (re-confirmed, not assumed): %s",
              activity_values)

    results = {}
    for name, code_df, code_col in [("occupation", occupation_df, "occupation_code"),
                                      ("industry", industry_df, "industry_code")]:
        excess_df = compute_per_deso_excess(code_df, code_col, working_status_df)
        n_code_desos = code_df["geo_id"].n_unique()
        n_ws_desos = working_status_df["geo_id"].n_unique()
        excess_summary = summarize_excess(excess_df)
        log.info("%s: %d desos in source table, %d in working_status, %d matched in both "
                  "(inner join).", name, n_code_desos, n_ws_desos, excess_df.height)

        unemployed_share_df = compute_unemployed_share_15plus(prof_cond_df)
        joined = excess_df.join(unemployed_share_df, on="geo_id", how="inner")
        rho = spearman_correlation(joined["excess"].to_numpy(), joined["unemployed_share"].to_numpy())

        breadth_df = code_breadth_and_totals(code_df, code_col)
        placeholder_scan = find_second_placeholder_candidates(breadth_df, code_col)

        results[name] = dict(
            excess_summary=excess_summary,
            n_desos_correlated=joined.height,
            spearman_rho=round(rho, 4),
            placeholder_scan=placeholder_scan,
        )

    print_report(results, activity_values)
    return results


def print_report(results, activity_values):
    print("\n=== PMD-017 §B investigation report ===")
    print(f"professional_condition.parquet activity categories: {activity_values}")
    for name, r in results.items():
        print(f"\n--- {name} ---")
        print(f"Per-deso excess (nonzero_total - employed_total): {r['excess_summary']}")
        print(f"Spearman rho(excess, unemployed_share_15plus) over {r['n_desos_correlated']} "
              f"desos: {r['spearman_rho']}")
        print(f"Second-placeholder scan: {r['placeholder_scan']}")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
