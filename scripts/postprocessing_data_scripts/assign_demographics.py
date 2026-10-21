#!/usr/bin/env python3
"""PMD-016 (extended by PMD-017 §A and PMD-018) -- enrich dynamo_full_
population.parquet with education, income, employment, occupation and
industry attributes.

PMD-016's own §1 claims all five new tables (education/income_band/
employment_status/occupation/industry) "share the same population scope as
professional_condition.parquet/working_status.parquet ... confirmed this
session, every one of these seven tables' count column sums to exactly
17,068,811". Re-verified against the actual files (not trusted) while
scoping this brief: **that premise is false**. `professional_condition`'s
own per-geo-level universe is 10,365,111 (deso) -- the *whole* synthetic
population, all ages -- while the five new B-block tables (plus
age_sex_education) sum to only 8,527,314 at deso level. The gap,
1,837,797, is *exactly* the population's own age 0-4/5-9/10-14 headcount
(confirmed by direct computation, and independently corroborated by
CODEBOOK.md's own text: "family_size -- 15+ register members + imputed
0-14 children" -- these B-block tables are SCB-register-native and only
cover the 15+ population; ages 0-14 in this whole dataset are imputed and
have no register counterpart here). The "17,068,811" total in the brief
and in manifest.json's own `persons_in` field is itself a manifest
artifact -- deso-level and kommun-level rows are two *alternate*
representations of the same universe, not additive, and manifest.json
sums them as if they were.

Consequences, worked out per column in the module body below:
  - `education_level` -- BLOCKED as of PMD-016, IMPLEMENTED (adults-only)
    as of PMD-017 §A. age_sex_education.parquet (the only source with the
    age×sex conditioning the ladder needs) has literally zero rows for
    age_band in {0-4, 5-9, 10-14}, at every geo level including the
    would-be national fallback -- not an approximation gap, a hard
    absence of data. PMD-017 §A is the user's explicit decision (2026-08-
    17) to relax PMD-016's original 100%-coverage requirement for this
    one column and ship it adults-only (age>=15): the same three-rung
    deso/kommun/national ladder as originally specified, restricted to
    age>=15 rows; age<15 rows get an explicit null (by design, not a gap
    -- see verify_education_null_pattern()). check_education_level_
    feasibility() (kept from PMD-016) still documents exactly why the
    unrestricted version was impossible.
  - `income_band` / `employment_status` -- IMPLEMENTED. Geography-only,
    unconditioned on age (matches §2 exactly) -- so the ladder still
    produces a value for every row, including under-15 agents. The
    caveat is documented rather than papered over: the *pools* backing
    that draw are built from a 15+-only register population, so applying
    them uniformly to under-15 agents is an extrapolation beyond the
    source data's own actual scope, on top of the already-flagged
    "zone-marginal, not age/sex/activity-conditioned" simplification the
    brief itself calls out.
  - `occupation_code` / `industry_code` -- BLOCKED as of PMD-016,
    INVESTIGATED (not resolved either way) by PMD-017 §B, IMPLEMENTED as
    of PMD-018 on the user's explicit "proceed anyway, deliberately
    simplified" decision. PMD-016's own required pre-check ('0'-code
    national total vs. the not-employed residual) never landed close
    (occupation 90.0% of the expected residual, industry 84.7%);
    PMD-017 §B's empirical follow-up (per-deso excess vs. working_status,
    correlation against local unemployment) found the geographic pattern
    actually runs *against* the register-persistence hypothesis (negative
    Spearman rho for both). PMD-018's ladder is built anyway, '0' excluded
    from the sampling pool, restricted to activity=="employed" rows --
    with two explicitly accepted gaps, not resolved: genuinely-employed
    people whose real code happens to be '0' are excluded from their own
    correct pool, and non-employed people (chiefly ~1M age>=15 students)
    who evidently carry a real register code get nothing here. See
    check_occupation_industry_zero_code() (kept as a historical/
    diagnostic record) and verify_placeholder_excluded()/verify_employed_
    only_null_pattern() for PMD-018's own verification.

PMD-020 (v0.2.0-only, opt-in via --age-sex-edu-occ-income-parquet): income_band can optionally be
drawn from the new age_sex_edu_occ_income.parquet joint table (J2) instead of the PMD-016
geography-only ladder above -- a 5-key parent set (deso/kommun/national x age_band x sex x
edu_level x ssyk1) instead of geography alone. Two new join keys are derived from columns this
script already assigns: ssyk1_derived (first char of occupation_code, "none" if not employed) and
edu_level_j2 (education_level as-is, "NA" if null/age<15). Because both source columns must already
exist on the working frame, this ladder runs *after* the education_level and occupation_code/
industry_code blocks below, not in income_band's/employment_status's old early position --
employment_status/education_level/occupation_code/industry_code themselves are untouched by this
flag. When the flag is omitted (default), income_band/income_band_tier keep their exact PMD-016
geo-only behavior -- this script is shared with v0.1.1-shaped runs, which have no J2 table to point
at. See briefs/PMD-020.md for the full spec and required verification.

Depends on PMD-012's output (activity/od_key already on the population
table, needed for the occupation/industry employed-only scoping check).
Pure postprocessing: does not touch prototype_dynamo.c, the Makefile, or
re-run any upstream assignment logic.

Note on the population file's location: PMD-012/013's own DEFAULT_*
constants point at prototypes/data/dynamo_full_population.parquet, which
no longer exists on disk -- the canonical current copy (verified via row
count and full 25-column schema match) is at
data/dynamo-full-2020-v0.1.1/output/dynamo_full_population.parquet,
alongside that folder's own CODEBOOK.md/AUDIT.md. Flagged here as an
infrastructure note for project-manager; not fixed in the other scripts
by this brief.

Run with scripts/report_generation/.venv activated (polars only, no new
deps):

    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/assign_demographics.py --seed 42

See briefs/PMD-016.md, briefs/PMD-017.md §A, and briefs/PMD-018.md for the full spec.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_sector import parse_age_band_edges, age_band_of_age_expr  # noqa: E402 -- PMD-017 §A
# reuses PMD-008's own age-band-label parser rather than re-deriving the same regex-based
# bucketing logic a third time in this codebase.

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_POPULATION_INPUT = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "output" / "dynamo_full_population.parquet"
)
DEFAULT_INCOME_BAND_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "income_band.parquet"
)
DEFAULT_EMPLOYMENT_STATUS_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "employment_status.parquet"
)
DEFAULT_EDUCATION_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "education.parquet"
)
DEFAULT_AGE_SEX_EDUCATION_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "age_sex_education.parquet"
)
DEFAULT_OCCUPATION_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "occupation.parquet"
)
DEFAULT_INDUSTRY_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "industry.parquet"
)
DEFAULT_WORKING_STATUS_PARQUET = (
    REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "working_status.parquet"
)
DEFAULT_OUTPUT = DEFAULT_POPULATION_INPUT  # updated in place, matching every prior PMD-0xx script

# Columns this script delivers: income_band/employment_status (PMD-016); education_level
# (adults-only, PMD-017 §A); occupation_code/industry_code (employed-only, '0'-excluded, PMD-018).
PMD016_COLS = ["income_band", "income_band_tier", "employment_status", "employment_status_tier"]
PMD017_COLS = ["education_level", "education_level_tier"]
PMD018_COLS = ["occupation_code", "occupation_tier", "industry_code", "industry_tier"]
OWN_COLS = PMD016_COLS + PMD017_COLS + PMD018_COLS

CHILD_AGE_BANDS = ("0-4", "5-9", "10-14")
EDU_TIER_DESO, EDU_TIER_KOMMUN, EDU_TIER_NATIONAL = "deso_edu", "kommun_edu", "national_edu_fallback"
PLACEHOLDER_CODE = "0"  # PMD-018 §2: excluded from the occupation/industry sampling pool
# PMD-020: income_band's richer J2 ladder tier vocabulary -- deliberately distinct from the old
# deso_income_band/kommun_income_band/national_income_band_fallback names (build_geo_pools/
# assign_geo_marginal's own tier_prefix="income_band" default), since the parent set changed.
J2_TIER_DESO, J2_TIER_KOMMUN, J2_TIER_NATIONAL = "deso_j2", "kommun_j2", "national_j2_fallback"
# 4th rung, added after re-verifying against the real J2 file (see build_j2_pools's docstring): the
# brief's own 3-rung spec leaves a small real-data residual (small-cell-suppressed combinations)
# unmatched even at national -- this drops ssyk1_derived from the key as a last resort.
J2_TIER_NATIONAL_NO_SSYK = "national_j2_no_ssyk_fallback"

log = logging.getLogger("assign_demographics")


# ── Geography-only ladder (shared by income_band and employment_status) ───

def build_geo_pools(df, value_col):
    """df: [geo_level, geo_id, value_col, count]. Returns (deso_pools,
    kommun_pools, national_pool): deso_pools/kommun_pools are dicts
    geo_id -> sorted (value_col, count) DataFrame; national_pool is a
    single sorted (value_col, count) DataFrame aggregated across every
    kommun-level row (sort-before-shuffle discipline, same as every prior
    brief -- group_by/partition_by row order isn't guaranteed seed-stable
    across process runs)."""
    deso_df = df.filter(pl.col("geo_level") == "deso").sort(["geo_id", value_col])
    deso_pools = deso_df.partition_by(["geo_id"], maintain_order=True, as_dict=True)
    deso_pools = {k[0]: v for k, v in deso_pools.items()}

    kommun_df = df.filter(pl.col("geo_level") == "kommun").sort(["geo_id", value_col])
    kommun_pools = kommun_df.partition_by(["geo_id"], maintain_order=True, as_dict=True)
    kommun_pools = {k[0]: v for k, v in kommun_pools.items()}

    national_pool = (
        kommun_df.group_by(value_col).agg(pl.col("count").sum())
        .sort(value_col)
    )
    return deso_pools, kommun_pools, national_pool


def sample_weighted(rng, values, weights, n):
    w = np.asarray(weights, dtype=np.float64)
    p = w / w.sum()
    idx = rng.choice(len(values), size=n, replace=True, p=p)
    return values[idx]


def assign_geo_marginal(rng, demand, deso_pools, kommun_pools, national_pool, value_col, out_col, tier_col,
                         tier_prefix=None):
    """demand: DataFrame [_row_id, census_tract_ID, kommun_id]. Returns
    [_row_id, out_col, tier_col]. Ladder: deso exact -> kommun fallback ->
    national fallback (built from every kommun row, so this rung always
    has data -- unlike PMD-012's ladders there is no "raise if even
    national is empty" case here, since national_pool is never empty for
    a non-empty source table). tier_prefix defaults to value_col (income_
    band/employment_status's own convention, PMD-016); PMD-018 passes a
    short prefix ("occ"/"ind") to match its own {deso_occ, kommun_occ,
    national_occ_fallback}-style tier vocabulary instead."""
    prefix = tier_prefix if tier_prefix is not None else value_col
    demand_sorted = demand.sort(["census_tract_ID", "_row_id"])
    groups = demand_sorted.partition_by(["census_tract_ID"], maintain_order=True, as_dict=True)

    row_ids_out, val_out, tier_out = [], [], []
    tier_counts = {f"deso_{prefix}": 0, f"kommun_{prefix}": 0, f"national_{prefix}_fallback": 0}
    for key in sorted(groups.keys()):
        (tract,) = key
        g = groups[key]
        n = g.height
        row_ids = g["_row_id"].to_numpy()

        pool = deso_pools.get(tract)
        if pool is not None and pool.height:
            tier = f"deso_{prefix}"
        else:
            kommun_id = tract[:4]
            pool = kommun_pools.get(kommun_id)
            if pool is not None and pool.height:
                tier = f"kommun_{prefix}"
            else:
                pool = national_pool
                tier = f"national_{prefix}_fallback"

        vals = sample_weighted(rng, pool[value_col].to_numpy(), pool["count"].to_numpy(), n)
        row_ids_out.append(row_ids)
        val_out.append(vals)
        tier_out.append(np.full(n, tier))
        tier_counts[tier] += n

    result = pl.DataFrame({
        "_row_id": np.concatenate(row_ids_out),
        out_col: np.concatenate(val_out),
        tier_col: np.concatenate(tier_out),
    })
    return result, tier_counts


# ── education_level feasibility check (BLOCKED -- diagnostic only) ────────

def check_education_level_feasibility(age_sex_education_df, professional_condition_df):
    """Returns a dict describing exactly why/how badly the age×sex ladder
    PMD-016 §2 specifies for education_level cannot reach 100% coverage.
    Pure/testable -- does not raise, just reports (the module docstring
    explains why this brief stops short of building the ladder)."""
    ase_age_bands = set(age_sex_education_df["age_band"].unique().to_list())
    missing_age_bands = [b for b in CHILD_AGE_BANDS if b not in ase_age_bands]

    pc_deso = professional_condition_df.filter(pl.col("geo_level") == "deso")
    affected = (
        pc_deso.filter(pl.col("age_band").is_in(list(missing_age_bands)))["count"].sum()
        if missing_age_bands else 0
    )
    total = pc_deso["count"].sum()
    return {
        "age_sex_education_age_bands": sorted(ase_age_bands),
        "missing_age_bands": missing_age_bands,
        "affected_population": int(affected),
        "total_population": int(total),
        "affected_pct": round(100.0 * affected / total, 3) if total else 0.0,
        "feasible": len(missing_age_bands) == 0,
    }


# ── education_level ladder (PMD-017 §A -- adults-only, age>=15) ───────────

def build_age_sex_geo_pools(df, value_col):
    """df: [geo_level, geo_id, age_band, sex, value_col, count]. Returns
    (deso_pools, kommun_pools, national_pools): deso_pools/kommun_pools are
    dicts (geo_id, age_band, sex) -> sorted (value_col, count) DataFrame;
    national_pools is a dict (age_band, sex) -> sorted (value_col, count)
    DataFrame, aggregated across every kommun-level row for that
    (age_band, sex) (sort-before-shuffle discipline, same as every prior
    brief)."""
    deso_df = df.filter(pl.col("geo_level") == "deso").sort(["geo_id", "age_band", "sex", value_col])
    deso_pools = deso_df.partition_by(["geo_id", "age_band", "sex"], maintain_order=True, as_dict=True)

    kommun_df = df.filter(pl.col("geo_level") == "kommun").sort(["geo_id", "age_band", "sex", value_col])
    kommun_pools = kommun_df.partition_by(["geo_id", "age_band", "sex"], maintain_order=True, as_dict=True)

    national_df = (
        kommun_df.group_by(["age_band", "sex", value_col]).agg(pl.col("count").sum())
        .sort(["age_band", "sex", value_col])
    )
    national_pools = national_df.partition_by(["age_band", "sex"], maintain_order=True, as_dict=True)

    return deso_pools, kommun_pools, national_pools


def assign_education_level(rng, demand, deso_pools, kommun_pools, national_pools):
    """demand: DataFrame [_row_id, census_tract_ID, kommun_id, age_band,
    sex] -- age>=15 rows only (caller's responsibility, PMD-017 §A).
    Returns [_row_id, education_level, education_level_tier]. Ladder:
    deso exact -> kommun fallback -> national fallback. Unlike income_
    band/employment_status's geo-only ladder, national here is keyed by
    (age_band, sex) too and CAN be empty for a given key in principle
    (defensive -- raises rather than silently defaulting, though not
    expected to fire since age_sex_education.parquet's own age_band x sex
    domain is fully populated for every 15+ combination)."""
    demand_sorted = demand.sort(["census_tract_ID", "age_band", "sex", "_row_id"])
    groups = demand_sorted.partition_by(["census_tract_ID", "age_band", "sex"], maintain_order=True, as_dict=True)

    row_ids_out, val_out, tier_out = [], [], []
    tier_counts = {EDU_TIER_DESO: 0, EDU_TIER_KOMMUN: 0, EDU_TIER_NATIONAL: 0}
    for key in sorted(groups.keys()):
        tract, age_band, sex = key
        g = groups[key]
        n = g.height
        row_ids = g["_row_id"].to_numpy()

        pool = deso_pools.get((tract, age_band, sex))
        if pool is not None and pool.height:
            tier = EDU_TIER_DESO
        else:
            kommun_id = tract[:4]
            pool = kommun_pools.get((kommun_id, age_band, sex))
            if pool is not None and pool.height:
                tier = EDU_TIER_KOMMUN
            else:
                pool = national_pools.get((age_band, sex))
                if pool is None or not pool.height:
                    raise AssertionError(
                        f"§A: (age_band={age_band!r}, sex={sex!r}) has zero rows even in the "
                        f"national-pooled fallback -- age_sex_education.parquet's own age_band x "
                        f"sex domain should cover every 15+ combination."
                    )
                tier = EDU_TIER_NATIONAL

        vals = sample_weighted(rng, pool["edu_level"].to_numpy(), pool["count"].to_numpy(), n)
        row_ids_out.append(row_ids)
        val_out.append(vals)
        tier_out.append(np.full(n, tier))
        tier_counts[tier] += n

    result = pl.DataFrame({
        "_row_id": np.concatenate(row_ids_out),
        "education_level": np.concatenate(val_out),
        "education_level_tier": np.concatenate(tier_out),
    })
    return result, tier_counts


def verify_education_null_pattern(final, n_adult_expected, n_child_expected):
    """PMD-017 §A's required verification: non-null count for both new
    columns must equal exactly the population's age>=15 row count
    (re-derived by the caller, not assumed); null count must equal the
    age<15 row count."""
    for col in ("education_level", "education_level_tier"):
        n_non_null = final.filter(pl.col(col).is_not_null()).height
        n_null = final.filter(pl.col(col).is_null()).height
        if n_non_null != n_adult_expected:
            raise AssertionError(
                f"§A null-pattern check FAILED: {col} has {n_non_null} non-null rows, expected "
                f"exactly {n_adult_expected} (the file's own age>=15 row count)."
            )
        if n_null != n_child_expected:
            raise AssertionError(
                f"§A null-pattern check FAILED: {col} has {n_null} null rows, expected exactly "
                f"{n_child_expected} (the file's own age<15 row count)."
            )
    log.info("§A null-pattern check OK: education_level/education_level_tier non-null exactly on "
              "the %d age>=15 rows, null exactly on the %d age<15 rows.",
              n_adult_expected, n_child_expected)


# ── income_band richer ladder against age_sex_edu_occ_income.parquet (PMD-020, v0.2.0-only, ──
# ── opt-in via --age-sex-edu-occ-income-parquet) -- runs after education_level/occupation_code ──
# ── are already assigned, since both derivations below read those columns. ────────────────────

def derive_ssyk1(df):
    """df: any DataFrame carrying occupation_code (string, nullable -- PMD-018's own 3-digit-SSYK
    domain, null on non-'employed' rows) and age (int). Returns df with an added ssyk1_derived
    column: the first character of occupation_code where non-null (e.g. '351' -> '3'); where null,
    PLACEHOLDER_CODE ('0') for age>=15 rows, 'none' for age<15 rows.

    **Corrected this session against the brief's own literal §1 text** (which reads 'none'
    unconditionally on null occupation_code) -- re-verifying against the actual loaded
    age_sex_edu_occ_income.parquet (per the brief's own "re-verify, don't assume" §0 instruction)
    showed the unconditional version is wrong, not just a style choice: at every geo_level, J2's own
    ssyk1=='none' occurs *only* on the three under-15 age bands (the degenerate cell §0 already
    describes); not-employed *adults* are instead coded ssyk1=='0' there -- the same PLACEHOLDER_CODE
    PMD-016/PMD-017/PMD-018 already established as occupation_code/industry_code's own not-employed
    marker throughout this pipeline. Deriving ssyk1_derived='none' unconditionally on null leaves
    3,395,902 population rows (essentially every age>=15 non-employed row) with no match at *any*
    ladder rung, national fallback included -- confirmed by joining the derived keys against J2's own
    domain before adopting this fix. See PMD-020's run summary (appended to briefs/PMD-020.md) for
    the full before/after numbers."""
    return df.with_columns(
        pl.when(pl.col("occupation_code").is_not_null())
        .then(pl.col("occupation_code").str.slice(0, 1))
        .when(pl.col("age") < 15)
        .then(pl.lit("none"))
        .otherwise(pl.lit(PLACEHOLDER_CODE))
        .alias("ssyk1_derived")
    )


def derive_edu_level_j2(df):
    """df: any DataFrame carrying education_level (string, nullable -- PMD-017 §A's own '0'..'6'
    domain, null on age<15 rows). Returns df with an added edu_level_j2 column: education_level
    unchanged where non-null (already the same string coding age_sex_edu_occ_income.parquet uses,
    re-verified against the live files this session -- both are '0'..'6'), 'NA' where null,
    matching that table's own null-coding convention for edu_level."""
    return df.with_columns(
        pl.when(pl.col("education_level").is_null())
        .then(pl.lit("NA"))
        .otherwise(pl.col("education_level"))
        .alias("edu_level_j2")
    )


def build_j2_pools(df, value_col):
    """df: [geo_level, geo_id, age_band, sex, edu_level, ssyk1, value_col, count] --
    age_sex_edu_occ_income.parquet's own schema. Returns (deso_pools, kommun_pools,
    national_pools, national_no_ssyk_pools): deso_pools/kommun_pools are dicts
    (geo_id, age_band, sex, edu_level, ssyk1) -> sorted (value_col, count) DataFrame;
    national_pools is a dict (age_band, sex, edu_level, ssyk1) -> sorted (value_col, count)
    DataFrame, aggregated across every kommun-level row for that key (sort-before-shuffle
    discipline, same as every prior brief). Generalizes build_age_sex_geo_pools's 2-key
    (age_band, sex) non-geo group to J2's 4-key (age_band, sex, edu_level, ssyk1) group, per
    PMD-020 §1.

    national_no_ssyk_pools is an *additional* rung beyond the brief's own 3-rung spec, added this
    session after re-verification against the real data (see derive_ssyk1's docstring): a small
    residual (2,281 of 10,365,111 population rows, 0.022% -- small-cell-suppressed real
    (age_band, sex, edu_level, ssyk1) combinations, overwhelmingly among *employed* adults with
    uncommon education/occupation pairings) has no match even at the full-key national rung. It's a
    dict (age_band, sex, edu_level) -> sorted (value_col, count) DataFrame, aggregated across every
    kommun-level row for that 3-key group (ssyk1 dropped), used only as the last-resort rung when
    the 5-key/4-key/3-key (deso/kommun/national) rungs above all miss."""
    key_cols = ["age_band", "sex", "edu_level", "ssyk1"]
    deso_df = df.filter(pl.col("geo_level") == "deso").sort(["geo_id"] + key_cols + [value_col])
    deso_pools = deso_df.partition_by(["geo_id"] + key_cols, maintain_order=True, as_dict=True)

    kommun_df = df.filter(pl.col("geo_level") == "kommun").sort(["geo_id"] + key_cols + [value_col])
    kommun_pools = kommun_df.partition_by(["geo_id"] + key_cols, maintain_order=True, as_dict=True)

    national_df = (
        kommun_df.group_by(key_cols + [value_col]).agg(pl.col("count").sum())
        .sort(key_cols + [value_col])
    )
    national_pools = national_df.partition_by(key_cols, maintain_order=True, as_dict=True)

    no_ssyk_key_cols = ["age_band", "sex", "edu_level"]
    national_no_ssyk_df = (
        kommun_df.group_by(no_ssyk_key_cols + [value_col]).agg(pl.col("count").sum())
        .sort(no_ssyk_key_cols + [value_col])
    )
    national_no_ssyk_pools = national_no_ssyk_df.partition_by(
        no_ssyk_key_cols, maintain_order=True, as_dict=True
    )

    return deso_pools, kommun_pools, national_pools, national_no_ssyk_pools


def assign_income_band_j2(rng, demand, deso_pools, kommun_pools, national_pools, national_no_ssyk_pools):
    """demand: DataFrame [_row_id, census_tract_ID, kommun_id, age_band, sex, edu_level_j2,
    ssyk1_derived]. Returns [_row_id, income_band, income_band_tier]. Ladder (PMD-020 §1, plus the
    extra rung documented on build_j2_pools): exact match on (deso, age_band, sex, edu_level_j2,
    ssyk1_derived) against J2's deso-level rows first; fall back to J2's kommun-level rows on the
    same 4 non-geo keys; fall back to J2's national-level rows (geo dropped entirely); fall back
    further to national rows with ssyk1_derived also dropped (age_band/sex/edu_level_j2 only) for
    the small real-data residual with no exact national match. Raises (rather than silently
    defaulting) if even that last rung is empty for a given key -- not expected, re-verified against
    the real v0.2.0 files (0 rows fall through all four rungs), but defensive per this file's own
    convention (assign_education_level does the same at its own last rung)."""
    demand_sorted = demand.sort(
        ["census_tract_ID", "age_band", "sex", "edu_level_j2", "ssyk1_derived", "_row_id"]
    )
    groups = demand_sorted.partition_by(
        ["census_tract_ID", "age_band", "sex", "edu_level_j2", "ssyk1_derived"],
        maintain_order=True, as_dict=True,
    )

    row_ids_out, val_out, tier_out = [], [], []
    tier_counts = {
        J2_TIER_DESO: 0, J2_TIER_KOMMUN: 0, J2_TIER_NATIONAL: 0, J2_TIER_NATIONAL_NO_SSYK: 0,
    }
    for key in sorted(groups.keys()):
        tract, age_band, sex, edu_level_j2, ssyk1_derived = key
        g = groups[key]
        n = g.height
        row_ids = g["_row_id"].to_numpy()

        pool = deso_pools.get((tract, age_band, sex, edu_level_j2, ssyk1_derived))
        if pool is not None and pool.height:
            tier = J2_TIER_DESO
        else:
            kommun_id = tract[:4]
            pool = kommun_pools.get((kommun_id, age_band, sex, edu_level_j2, ssyk1_derived))
            if pool is not None and pool.height:
                tier = J2_TIER_KOMMUN
            else:
                pool = national_pools.get((age_band, sex, edu_level_j2, ssyk1_derived))
                if pool is not None and pool.height:
                    tier = J2_TIER_NATIONAL
                else:
                    pool = national_no_ssyk_pools.get((age_band, sex, edu_level_j2))
                    if pool is None or not pool.height:
                        raise AssertionError(
                            f"PMD-020: (age_band={age_band!r}, sex={sex!r}, "
                            f"edu_level_j2={edu_level_j2!r}) has zero rows even in the "
                            f"ssyk1-dropped national-pooled fallback -- age_sex_edu_occ_income."
                            f"parquet's own national rows (aggregated over ssyk1) should cover "
                            f"every (age_band, sex, edu_level) combination the population's own "
                            f"already-assigned columns can produce."
                        )
                    tier = J2_TIER_NATIONAL_NO_SSYK

        vals = sample_weighted(rng, pool["emp_income_band"].to_numpy(), pool["count"].to_numpy(), n)
        row_ids_out.append(row_ids)
        val_out.append(vals)
        tier_out.append(np.full(n, tier))
        tier_counts[tier] += n

    result = pl.DataFrame({
        "_row_id": np.concatenate(row_ids_out),
        "income_band": np.concatenate(val_out),
        "income_band_tier": np.concatenate(tier_out),
    })
    return result, tier_counts


# ── occupation_code/industry_code ladder (PMD-018 -- employed-only, '0' excluded) ─────────────

def verify_employed_only_null_pattern(final, code_col, tier_col, n_employed_expected, n_non_employed_expected):
    """PMD-018 §3's required verification: non-null count for both new
    columns must equal exactly activity=='employed' row count (re-derived
    by the caller, not assumed); null count must equal every other row."""
    for col in (code_col, tier_col):
        n_non_null = final.filter(pl.col(col).is_not_null()).height
        n_null = final.filter(pl.col(col).is_null()).height
        if n_non_null != n_employed_expected:
            raise AssertionError(
                f"§3 null-pattern check FAILED: {col} has {n_non_null} non-null rows, expected "
                f"exactly {n_employed_expected} (the file's own activity=='employed' row count)."
            )
        if n_null != n_non_employed_expected:
            raise AssertionError(
                f"§3 null-pattern check FAILED: {col} has {n_null} null rows, expected exactly "
                f"{n_non_employed_expected} (every non-employed row)."
            )
    log.info("§3 null-pattern check OK: %s/%s non-null exactly on the %d activity=='employed' "
              "rows, null exactly on the %d non-employed rows.",
              code_col, tier_col, n_employed_expected, n_non_employed_expected)


def verify_placeholder_excluded(final, code_col):
    """§3's required check: '0' must never appear as a drawn value -- the
    pool exclusion (filtering code_col != '0' before build_geo_pools)
    should make this structurally impossible; verify it actually is,
    don't just trust the exclusion logic."""
    n_zero = final.filter(pl.col(code_col) == PLACEHOLDER_CODE).height
    if n_zero:
        raise AssertionError(
            f"§3 check FAILED: {n_zero} row(s) have {code_col} == {PLACEHOLDER_CODE!r} -- the "
            f"pool-exclusion filter should have made this structurally impossible."
        )
    log.info("§3 check OK: %r never appears as a drawn %s value (0 occurrences).",
              PLACEHOLDER_CODE, code_col)


# ── occupation/industry '0'-code check (PMD-016's original pre-check; PMD-017 investigated it, ──
# ── PMD-018 proceeds with the ladder anyway per the user's explicit decision -- kept here as a  ──
# ── historical/diagnostic record, not a gate on whether the ladder below runs) ───────────────

def check_occupation_industry_zero_code(occupation_df, industry_df, block_b_total, working_status_employed_total,
                                          close_ratio_threshold=0.95):
    """PMD-016 §2's required pre-check, computed using the brief's own
    stated convention (sum count across BOTH geo_level rows, i.e. the same
    "manifest persons_in-style" convention the brief's own 17,068,811 /
    10,381,188 figures use -- internally consistent because it's applied
    identically to both operands of the subtraction). Returns a dict with
    the real numbers and a plain confirmed/flagged outcome per column --
    does not raise, does not decide to build the ladder either way."""
    expected_not_employed = block_b_total - working_status_employed_total

    def _summary(df, code_col, table_name):
        zero_total = df.filter(pl.col(code_col) == "0")["count"].sum()
        ratio = zero_total / expected_not_employed if expected_not_employed else 0.0
        outcome = "confirmed placeholder" if ratio >= close_ratio_threshold else "flagged as unexplained"
        return {
            "table": table_name,
            "zero_code_total": int(zero_total),
            "expected_not_employed": int(expected_not_employed),
            "ratio": round(ratio, 4),
            "shortfall": int(expected_not_employed - zero_total),
            "outcome": outcome,
        }

    return {
        "occupation": _summary(occupation_df, "occupation_code", "occupation.parquet"),
        "industry": _summary(industry_df, "industry_code", "industry.parquet"),
    }


def run(args):
    t0 = time.time()

    pop = pl.read_parquet(args.population_input)
    already_present = [c for c in pop.columns if c in OWN_COLS or c in {f"{x}_right" for x in OWN_COLS}]
    if already_present:
        log.info("Input already carries PMD-016/PMD-017/PMD-018 (or stale duplicate) columns %s -- "
                  "dropping and recomputing rather than colliding on the final join.", already_present)
        pop = pop.drop(already_present)
    log.info("Loaded %d agents from %s", pop.height, args.population_input)

    income_df = pl.read_parquet(args.income_band_parquet)
    employment_df = pl.read_parquet(args.employment_status_parquet)
    education_df = pl.read_parquet(args.education_parquet)
    ase_df = pl.read_parquet(args.age_sex_education_parquet)
    occupation_df = pl.read_parquet(args.occupation_parquet)
    industry_df = pl.read_parquet(args.industry_parquet)
    working_status_df = pl.read_parquet(args.working_status_parquet)
    log.info("Loaded income_band (%d), employment_status (%d), education (%d), age_sex_education "
              "(%d), occupation (%d), industry (%d), working_status (%d) rows.",
              income_df.height, employment_df.height, education_df.height, ase_df.height,
              occupation_df.height, industry_df.height, working_status_df.height)

    # ── §1 re-verification: don't trust the brief's stated 17,068,811 claim ──
    prof_cond_df = None
    if args.professional_condition_parquet:
        prof_cond_df = pl.read_parquet(args.professional_condition_parquet)

    block_b_deso_totals = {
        "education": education_df.filter(pl.col("geo_level") == "deso")["count"].sum(),
        "income_band": income_df.filter(pl.col("geo_level") == "deso")["count"].sum(),
        "employment_status": employment_df.filter(pl.col("geo_level") == "deso")["count"].sum(),
        "occupation": occupation_df.filter(pl.col("geo_level") == "deso")["count"].sum(),
        "industry": industry_df.filter(pl.col("geo_level") == "deso")["count"].sum(),
        "age_sex_education": ase_df.filter(pl.col("geo_level") == "deso")["count"].sum(),
    }
    distinct_totals = set(block_b_deso_totals.values())
    if len(distinct_totals) != 1:
        raise AssertionError(
            f"§1 re-verification FAILED: the five new tables (+age_sex_education) don't even agree "
            f"with EACH OTHER at deso level -- {block_b_deso_totals}"
        )
    block_b_total_deso = distinct_totals.pop()
    working_status_employed_deso = working_status_df.filter(pl.col("geo_level") == "deso")["count"].sum()
    pop_total = pop.height
    log.info("§1 re-verification: block-B tables agree with each other at deso level (%d). "
              "Population table has %d rows. Gap = %d.",
              block_b_total_deso, pop_total, pop_total - block_b_total_deso)
    if prof_cond_df is not None:
        pc_total_deso = prof_cond_df.filter(pl.col("geo_level") == "deso")["count"].sum()
        under15 = prof_cond_df.filter(
            (pl.col("geo_level") == "deso") & (pl.col("age_band").is_in(list(CHILD_AGE_BANDS)))
        )["count"].sum()
        log.warning(
            "§1 PREMISE CHECK: brief claims block-B tables 'share the same population scope as "
            "professional_condition'. Actual: professional_condition deso-total=%d, block-B "
            "deso-total=%d, gap=%d, under-15 (0-4/5-9/10-14) deso-total=%d -- gap == under-15 "
            "population exactly: %s. The brief's premise is FALSE; block-B tables are register-"
            "native and cover ages 15+ only.",
            pc_total_deso, block_b_total_deso, pc_total_deso - block_b_total_deso, under15,
            (pc_total_deso - block_b_total_deso) == under15,
        )

    # ── education_level feasibility (BLOCKED, diagnostic only) ──
    edu_feasibility = check_education_level_feasibility(ase_df, prof_cond_df) if prof_cond_df is not None else None
    if edu_feasibility is not None:
        log.warning("education_level BLOCKED: %s", edu_feasibility)

    # ── occupation/industry '0'-code check (BLOCKED, diagnostic only) ──
    block_b_total_both_levels = (
        education_df["count"].sum()  # any of the 5 tables works, all agree per §1 check above
    )
    working_status_employed_both_levels = working_status_df["count"].sum()
    zero_code_check = check_occupation_industry_zero_code(
        occupation_df, industry_df, block_b_total_both_levels, working_status_employed_both_levels,
    )
    log.warning("occupation_code/industry_code '0'-code check: %s", zero_code_check)

    # ── income_band / employment_status: geography-only ladder ──
    rng = np.random.default_rng(args.seed)

    pop = pop.with_columns(pl.int_range(pl.len()).alias("_row_id"))
    demand = pop.select("_row_id", "census_tract_ID").with_columns(
        pl.col("census_tract_ID").str.slice(0, 4).alias("kommun_id")
    )

    use_j2_income = args.age_sex_edu_occ_income_parquet is not None
    income_draws, income_tier_counts = None, None
    if not use_j2_income:
        income_deso, income_kommun, income_national = build_geo_pools(income_df, "income_band")
        income_draws, income_tier_counts = assign_geo_marginal(
            rng, demand, income_deso, income_kommun, income_national,
            "income_band", "income_band", "income_band_tier",
        )
        log.info("income_band tier counts (geo-only ladder, PMD-016): %s", income_tier_counts)
    else:
        log.info("PMD-020: --age-sex-edu-occ-income-parquet provided -- skipping the old geo-only "
                  "income_band ladder here. income_band/income_band_tier will be computed below, "
                  "after education_level/occupation_code, against the richer J2 ladder instead.")

    employment_deso, employment_kommun, employment_national = build_geo_pools(employment_df, "employment_status")
    employment_draws, employment_tier_counts = assign_geo_marginal(
        rng, demand, employment_deso, employment_kommun, employment_national,
        "employment_status", "employment_status", "employment_status_tier",
    )
    log.info("employment_status tier counts: %s", employment_tier_counts)

    if (income_draws is not None and income_draws.height != pop.height) or employment_draws.height != pop.height:
        raise AssertionError(
            f"Draw count mismatch: income={income_draws.height if income_draws is not None else 'N/A'} "
            f"employment={employment_draws.height} population={pop.height}."
        )

    # ── education_level: age×sex×geo ladder, adults-only (PMD-017 §A) ──
    ase_age_bands = sorted(ase_df["age_band"].unique().to_list())
    ase_edges = parse_age_band_edges(ase_age_bands)
    log.info("§A: age_sex_education.parquet's own age_band edges (re-derived, not assumed): %s",
              ase_edges)

    pop_with_edu_band = pop.with_columns(age_band_of_age_expr(ase_edges).alias("_edu_age_band"))
    n_adult = pop_with_edu_band.filter(pl.col("age") >= 15).height
    n_child = pop_with_edu_band.filter(pl.col("age") < 15).height
    log.info("§A: re-derived (not assumed from PMD-016) age>=15 row count=%d, age<15 row count=%d "
              "(sum=%d, population=%d).", n_adult, n_child, n_adult + n_child, pop.height)
    if n_adult + n_child != pop.height:
        raise AssertionError("§A: age>=15 + age<15 row counts don't sum to the population total.")

    edu_demand = pop_with_edu_band.filter(pl.col("age") >= 15).select(
        "_row_id", "census_tract_ID", "sex", pl.col("_edu_age_band").alias("age_band"),
    ).with_columns(pl.col("census_tract_ID").str.slice(0, 4).alias("kommun_id"))
    if edu_demand.filter(pl.col("age_band").is_null()).height:
        raise AssertionError(
            "§A: some age>=15 row(s) got a null age_band from age_sex_education.parquet's own "
            "edges -- the 15+ domain should be fully covered, contiguous bands."
        )

    edu_deso, edu_kommun, edu_national = build_age_sex_geo_pools(ase_df, "edu_level")
    edu_draws, edu_tier_counts = assign_education_level(rng, edu_demand, edu_deso, edu_kommun, edu_national)
    log.info("education_level tier counts (age>=15 rows only): %s", edu_tier_counts)

    if edu_draws.height != n_adult:
        raise AssertionError(f"§A: education_level draw count ({edu_draws.height}) != age>=15 row "
                              f"count ({n_adult}).")

    # ── occupation_code / industry_code: employed-only, '0'-excluded geo ladder (PMD-018) ──
    for name, df, code_col in [("occupation", occupation_df, "occupation_code"),
                                 ("industry", industry_df, "industry_code")]:
        extra_cols = set(df.columns) - {"geo_level", "geo_id", code_col, "count"}
        if extra_cols:
            raise AssertionError(
                f"§2 premise check FAILED: {name}.parquet carries unexpected column(s) {extra_cols} "
                f"-- PMD-016/PMD-018 both assumed geography-only (no age/sex/sector breakdown to "
                f"condition on); re-verify the ladder design if this table has grown a new column."
            )
    log.info("§2 premise re-confirmed: occupation.parquet/industry.parquet are still geography-only "
              "(no age/sex/sector column beyond geo_level/geo_id/%s/count).", "code")

    n_employed = pop.filter(pl.col("activity") == "employed").height
    n_non_employed = pop.height - n_employed
    n_employed_under15 = pop.filter((pl.col("activity") == "employed") & (pl.col("age") < 15)).height
    log.info("§2: re-derived (not assumed) employed row count=%d, non-employed=%d; employed rows "
              "with age<15=%d (should be 0 -- 'employed' is definitionally age>=15 by construction).",
              n_employed, n_non_employed, n_employed_under15)
    if n_employed_under15:
        raise AssertionError(
            f"§2 premise check FAILED: {n_employed_under15} activity=='employed' row(s) have "
            f"age<15 -- the 'no separate age filter needed' assumption doesn't hold on this file."
        )

    employed_demand = pop.filter(pl.col("activity") == "employed").select(
        "_row_id", "census_tract_ID",
    ).with_columns(pl.col("census_tract_ID").str.slice(0, 4).alias("kommun_id"))

    occ_pool_df = occupation_df.filter(pl.col("occupation_code") != PLACEHOLDER_CODE)
    occ_deso, occ_kommun, occ_national = build_geo_pools(occ_pool_df, "occupation_code")
    occ_draws, occ_tier_counts = assign_geo_marginal(
        rng, employed_demand, occ_deso, occ_kommun, occ_national,
        "occupation_code", "occupation_code", "occupation_tier", tier_prefix="occ",
    )
    log.info("occupation_code tier counts (employed rows only): %s", occ_tier_counts)

    ind_pool_df = industry_df.filter(pl.col("industry_code") != PLACEHOLDER_CODE)
    ind_deso, ind_kommun, ind_national = build_geo_pools(ind_pool_df, "industry_code")
    ind_draws, ind_tier_counts = assign_geo_marginal(
        rng, employed_demand, ind_deso, ind_kommun, ind_national,
        "industry_code", "industry_code", "industry_tier", tier_prefix="ind",
    )
    log.info("industry_code tier counts (employed rows only): %s", ind_tier_counts)

    if occ_draws.height != n_employed or ind_draws.height != n_employed:
        raise AssertionError(
            f"§2: draw count mismatch -- occupation={occ_draws.height} industry={ind_draws.height} "
            f"employed={n_employed}."
        )

    # ── income_band (PMD-020): richer J2 ladder, replacing the geo-only draw above -- only when
    # --age-sex-edu-occ-income-parquet was provided. Ordering constraint (brief §1): depends on
    # education_level (edu_draws) and occupation_code (occ_draws) already being computed above. ──
    if use_j2_income:
        j2_df = pl.read_parquet(args.age_sex_edu_occ_income_parquet)
        log.info("PMD-020: loaded age_sex_edu_occ_income.parquet (%d rows).", j2_df.height)

        j2_age_bands = sorted(j2_df["age_band"].unique().to_list())
        j2_edges = parse_age_band_edges(j2_age_bands)
        log.info("PMD-020: age_sex_edu_occ_income.parquet's own age_band edges (re-derived, not "
                  "assumed): %s", j2_edges)

        income_demand = (
            pop.select("_row_id", "census_tract_ID", "sex", "age",
                       age_band_of_age_expr(j2_edges).alias("age_band"))
            .with_columns(pl.col("census_tract_ID").str.slice(0, 4).alias("kommun_id"))
            .join(edu_draws.select("_row_id", "education_level"), on="_row_id", how="left")
            .join(occ_draws.select("_row_id", "occupation_code"), on="_row_id", how="left")
        )
        income_demand = derive_edu_level_j2(income_demand)
        income_demand = derive_ssyk1(income_demand)
        if income_demand.filter(pl.col("age_band").is_null()).height:
            raise AssertionError(
                "PMD-020: some row(s) got a null age_band from age_sex_edu_occ_income.parquet's own "
                "edges -- its 18-band domain should be contiguous and fully covering (0..110)."
            )

        j2_deso, j2_kommun, j2_national, j2_national_no_ssyk = build_j2_pools(j2_df, "emp_income_band")
        income_draws, income_tier_counts = assign_income_band_j2(
            rng, income_demand, j2_deso, j2_kommun, j2_national, j2_national_no_ssyk,
        )
        log.info("income_band tier counts (PMD-020 richer J2 ladder): %s", income_tier_counts)

        if income_draws.height != pop.height:
            raise AssertionError(
                f"PMD-020: income_band (J2 ladder) draw count ({income_draws.height}) != population "
                f"({pop.height})."
            )

    combined = (
        income_draws.join(employment_draws, on="_row_id")
        .join(edu_draws, on="_row_id", how="left")
        .join(occ_draws, on="_row_id", how="left")
        .join(ind_draws, on="_row_id", how="left")
    )
    final = pop.join(combined, on="_row_id", how="left").sort("_row_id").drop("_row_id")

    if final.height != pop.height:
        raise AssertionError(f"Final row count ({final.height}) != population ({pop.height}).")
    stray_right_cols = [c for c in final.columns if c.endswith("_right")]
    if stray_right_cols:
        raise AssertionError(
            f"Final table has stray '_right'-suffixed column(s) {stray_right_cols} -- the "
            f"idempotency guard should have prevented this join collision."
        )
    for col in ("income_band", "employment_status"):
        n_null = final.filter(pl.col(col).is_null()).height
        if n_null:
            raise AssertionError(f"§3 coverage FAILED: {col} has {n_null} null row(s), 100% required.")
    log.info("§3 coverage OK: income_band/employment_status both 100%% filled, 0 nulls.")

    verify_education_null_pattern(final, n_adult, n_child)

    verify_employed_only_null_pattern(final, "occupation_code", "occupation_tier", n_employed, n_non_employed)
    verify_employed_only_null_pattern(final, "industry_code", "industry_tier", n_employed, n_non_employed)
    verify_placeholder_excluded(final, "occupation_code")
    verify_placeholder_excluded(final, "industry_code")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    final.write_parquet(args.output)

    elapsed = time.time() - t0
    summary = dict(
        seed=args.seed,
        n_adult=n_adult,
        n_child=n_child,
        edu_tier_counts=edu_tier_counts,
        n_employed=n_employed,
        n_non_employed=n_non_employed,
        occ_tier_counts=occ_tier_counts,
        ind_tier_counts=ind_tier_counts,
        total_rows=final.height,
        income_tier_counts=income_tier_counts,
        income_ladder=("PMD-020 J2 (5-key)" if use_j2_income else "PMD-016 geo-only"),
        employment_tier_counts=employment_tier_counts,
        edu_feasibility=edu_feasibility,
        zero_code_check=zero_code_check,
        output_path=str(args.output),
        elapsed_s=round(elapsed, 1),
    )
    print_run_summary(summary)
    return summary


def print_run_summary(summary):
    print("\n=== PMD-016 / PMD-017 §A / PMD-018 / PMD-020 run summary ===")
    print(f"seed: {summary['seed']}")
    print(f"total rows: {summary['total_rows']:,}")
    print(f"income_band ladder: {summary['income_ladder']}")
    print("income_band tier counts:")
    for tier, n in summary["income_tier_counts"].items():
        pct = 100.0 * n / summary["total_rows"] if summary["total_rows"] else 0.0
        print(f"  {tier}: {n:,} ({pct:.4f}%)")
    print("employment_status tier counts:")
    for tier, n in summary["employment_tier_counts"].items():
        pct = 100.0 * n / summary["total_rows"] if summary["total_rows"] else 0.0
        print(f"  {tier}: {n:,} ({pct:.4f}%)")
    print(f"education_level (adults-only, age>=15={summary['n_adult']:,}, "
          f"age<15={summary['n_child']:,}) tier counts:")
    for tier, n in summary["edu_tier_counts"].items():
        pct = 100.0 * n / summary["n_adult"] if summary["n_adult"] else 0.0
        print(f"  {tier}: {n:,} ({pct:.4f}% of age>=15 rows)")
    if summary["edu_feasibility"] is not None:
        print("education_level unrestricted-ladder feasibility (why it's adults-only, PMD-016's "
              "original finding, kept for reference):")
        print(f"  {summary['edu_feasibility']}")
    print(f"occupation_code/industry_code (employed-only, employed={summary['n_employed']:,}, "
          f"non-employed={summary['n_non_employed']:,}) tier counts:")
    print("  occupation_code:")
    for tier, n in summary["occ_tier_counts"].items():
        pct = 100.0 * n / summary["n_employed"] if summary["n_employed"] else 0.0
        print(f"    {tier}: {n:,} ({pct:.4f}% of employed rows)")
    print("  industry_code:")
    for tier, n in summary["ind_tier_counts"].items():
        pct = 100.0 * n / summary["n_employed"] if summary["n_employed"] else 0.0
        print(f"    {tier}: {n:,} ({pct:.4f}% of employed rows)")
    print("occupation_code/industry_code '0'-code pre-check (PMD-016's original check, PMD-017 "
          "investigated it further -- ladder built anyway per the user's PMD-018 decision, kept "
          "here for reference, not a gate):")
    print(f"  {summary['zero_code_check']}")
    print(f"output: {summary['output_path']}")
    print(f"elapsed: {summary['elapsed_s']}s")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=None,
                    help="RNG seed for reproducibility. Defaults to a time-derived seed if "
                         "omitted -- either way, the resolved value is recorded in the run summary.")
    p.add_argument("--population-input", type=Path, default=DEFAULT_POPULATION_INPUT)
    p.add_argument("--income-band-parquet", type=Path, default=DEFAULT_INCOME_BAND_PARQUET)
    p.add_argument("--employment-status-parquet", type=Path, default=DEFAULT_EMPLOYMENT_STATUS_PARQUET)
    p.add_argument("--education-parquet", type=Path, default=DEFAULT_EDUCATION_PARQUET)
    p.add_argument("--age-sex-education-parquet", type=Path, default=DEFAULT_AGE_SEX_EDUCATION_PARQUET)
    p.add_argument("--occupation-parquet", type=Path, default=DEFAULT_OCCUPATION_PARQUET)
    p.add_argument("--industry-parquet", type=Path, default=DEFAULT_INDUSTRY_PARQUET)
    p.add_argument("--working-status-parquet", type=Path, default=DEFAULT_WORKING_STATUS_PARQUET)
    p.add_argument("--age-sex-edu-occ-income-parquet", type=Path, default=None,
                    help="PMD-020, v0.2.0-only, opt-in. Path to age_sex_edu_occ_income.parquet "
                         "(the J2 joint (geo, age_band, sex, edu_level, ssyk1) -> emp_income_band "
                         "table). When provided, replaces the income_band/income_band_tier draw "
                         "with PMD-020's richer 5-key ladder instead of the PMD-016 geo-only one; "
                         "when omitted (default), income_band/income_band_tier are unchanged -- "
                         "v0.1.1-shaped runs have no such table to point at.")
    p.add_argument("--professional-condition-parquet", type=Path, default=(
        REPO_ROOT / "data" / "dynamo-full-2020-v0.1.1" / "tables" / "professional_condition.parquet"
    ), help="Used only for the §1 premise re-verification / education_level feasibility diagnostic "
             "-- pass an empty/missing path to skip that diagnostic.")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args(argv)
    if args.seed is None:
        args.seed = int(time.time())
    if args.professional_condition_parquet and not args.professional_condition_parquet.exists():
        args.professional_condition_parquet = None
    return args


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
