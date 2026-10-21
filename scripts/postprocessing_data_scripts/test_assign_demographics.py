#!/usr/bin/env python3
"""Unit tests for assign_demographics.py (PMD-016, extended by PMD-017 §A, PMD-018, PMD-020).
Stdlib unittest only -- no pytest, no new deps.

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_assign_demographics.py -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_demographics import (  # noqa: E402
    build_geo_pools, sample_weighted, assign_geo_marginal,
    check_education_level_feasibility, check_occupation_industry_zero_code,
    build_age_sex_geo_pools, assign_education_level, verify_education_null_pattern,
    verify_employed_only_null_pattern, verify_placeholder_excluded,
    EDU_TIER_DESO, EDU_TIER_KOMMUN, EDU_TIER_NATIONAL, PLACEHOLDER_CODE,
    derive_ssyk1, derive_edu_level_j2, build_j2_pools, assign_income_band_j2,
    J2_TIER_DESO, J2_TIER_KOMMUN, J2_TIER_NATIONAL, J2_TIER_NATIONAL_NO_SSYK,
    run, parse_args, CHILD_AGE_BANDS,
)


class TestBuildGeoPools(unittest.TestCase):
    def test_partitions_deso_and_kommun_separately(self):
        df = pl.DataFrame({
            "geo_level": ["deso", "deso", "kommun", "kommun"],
            "geo_id": ["0114A0010", "0114A0010", "0114", "0114"],
            "income_band": ["d02", "d01", "d02", "d01"],
            "count": [30, 20, 300, 200],
        })
        deso_pools, kommun_pools, national_pool = build_geo_pools(df, "income_band")
        self.assertIn("0114A0010", deso_pools)
        self.assertIn("0114", kommun_pools)
        # sorted by value within the group.
        self.assertEqual(deso_pools["0114A0010"]["income_band"].to_list(), ["d01", "d02"])

    def test_national_pool_aggregates_across_all_kommun_rows(self):
        df = pl.DataFrame({
            "geo_level": ["kommun", "kommun", "kommun", "kommun"],
            "geo_id": ["0114", "0114", "0180", "0180"],
            "income_band": ["d01", "d02", "d01", "d02"],
            "count": [100, 200, 50, 60],
        })
        _, _, national_pool = build_geo_pools(df, "income_band")
        got = dict(zip(national_pool["income_band"].to_list(), national_pool["count"].to_list()))
        self.assertEqual(got, {"d01": 150, "d02": 260})


class TestSampleWeighted(unittest.TestCase):
    def test_only_draws_from_given_values(self):
        rng = np.random.default_rng(1)
        draws = sample_weighted(rng, np.array(["a", "b"]), np.array([1.0, 1.0]), 100)
        self.assertTrue(set(draws.tolist()) <= {"a", "b"})

    def test_reproducible_given_same_seed(self):
        d1 = sample_weighted(np.random.default_rng(7), np.array(["a", "b", "c"]), np.array([1, 2, 3]), 50)
        d2 = sample_weighted(np.random.default_rng(7), np.array(["a", "b", "c"]), np.array([1, 2, 3]), 50)
        self.assertTrue(np.array_equal(d1, d2))


class TestAssignGeoMarginal(unittest.TestCase):
    def test_deso_rung_used_when_exact_match_present(self):
        demand = pl.DataFrame({"_row_id": [0, 1], "census_tract_ID": ["0114A0010", "0114A0010"],
                                "kommun_id": ["0114", "0114"]})
        deso_pools = {"0114A0010": pl.DataFrame({"income_band": ["d01"], "count": [10]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_geo_marginal(rng, demand, deso_pools, {}, pl.DataFrame(
            {"income_band": ["d05"], "count": [1]}
        ), "income_band", "income_band", "income_band_tier")
        self.assertEqual(result["income_band"].unique().to_list(), ["d01"])
        self.assertEqual(tiers["deso_income_band"], 2)
        self.assertEqual(tiers["kommun_income_band"], 0)

    def test_falls_back_to_kommun_then_national(self):
        demand = pl.DataFrame({"_row_id": [0], "census_tract_ID": ["9999Z9999"], "kommun_id": ["9999"]})
        kommun_pools = {"9999": pl.DataFrame({"income_band": ["d03"], "count": [5]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_geo_marginal(rng, demand, {}, kommun_pools, pl.DataFrame(
            {"income_band": ["d09"], "count": [1]}
        ), "income_band", "income_band", "income_band_tier")
        self.assertEqual(result["income_band"].to_list(), ["d03"])
        self.assertEqual(tiers["kommun_income_band"], 1)

        demand2 = pl.DataFrame({"_row_id": [0], "census_tract_ID": ["8888Z8888"], "kommun_id": ["8888"]})
        national_pool = pl.DataFrame({"income_band": ["d10"], "count": [1]})
        result2, tiers2 = assign_geo_marginal(rng, demand2, {}, {}, national_pool,
                                                "income_band", "income_band", "income_band_tier")
        self.assertEqual(result2["income_band"].to_list(), ["d10"])
        self.assertEqual(tiers2["national_income_band_fallback"], 1)


class TestCheckEducationLevelFeasibility(unittest.TestCase):
    def test_reports_missing_child_age_bands_as_infeasible(self):
        ase = pl.DataFrame({"age_band": ["15-19", "20-24"]})
        pc = pl.DataFrame({
            "geo_level": ["deso", "deso", "deso"],
            "age_band": ["0-4", "15-19", "20-24"],
            "count": [100, 200, 300],
        })
        result = check_education_level_feasibility(ase, pc)
        self.assertFalse(result["feasible"])
        self.assertIn("0-4", result["missing_age_bands"])
        self.assertEqual(result["affected_population"], 100)

    def test_feasible_when_all_child_age_bands_present(self):
        ase = pl.DataFrame({"age_band": list(CHILD_AGE_BANDS) + ["15-19"]})
        pc = pl.DataFrame({
            "geo_level": ["deso"] * 4,
            "age_band": list(CHILD_AGE_BANDS) + ["15-19"],
            "count": [10, 10, 10, 10],
        })
        result = check_education_level_feasibility(ase, pc)
        self.assertTrue(result["feasible"])
        self.assertEqual(result["affected_population"], 0)


class TestCheckOccupationIndustryZeroCode(unittest.TestCase):
    def test_confirms_placeholder_when_ratio_above_threshold(self):
        occ = pl.DataFrame({"occupation_code": ["0", "111"], "count": [970, 30]})
        ind = pl.DataFrame({"industry_code": ["0", "12345"], "count": [970, 30]})
        result = check_occupation_industry_zero_code(occ, ind, block_b_total=2000, working_status_employed_total=1000)
        # expected_not_employed = 1000, zero_total = 970 -> ratio 0.97 >= 0.95 default threshold.
        self.assertEqual(result["occupation"]["outcome"], "confirmed placeholder")
        self.assertEqual(result["industry"]["outcome"], "confirmed placeholder")

    def test_flags_unexplained_when_ratio_below_threshold(self):
        occ = pl.DataFrame({"occupation_code": ["0", "111"], "count": [600, 400]})
        ind = pl.DataFrame({"industry_code": ["0", "12345"], "count": [600, 400]})
        result = check_occupation_industry_zero_code(occ, ind, block_b_total=2000, working_status_employed_total=1000)
        self.assertEqual(result["occupation"]["outcome"], "flagged as unexplained")
        self.assertEqual(result["occupation"]["shortfall"], 400)

    def test_matches_real_data_derived_outcome_this_session(self):
        # Real numbers re-verified this session (deso+kommun-summed convention, matching the
        # brief's own manifest.json-style figures): occupation 0-code=6,017,612, industry
        # 0-code=5,661,339, block_b_total=17,068,811, working_status_employed=10,381,188 ->
        # expected_not_employed=6,687,623, occupation ratio ~0.8998, industry ratio ~0.8466 --
        # both below the default 0.95 threshold, both flagged as unexplained.
        occ = pl.DataFrame({"occupation_code": ["0", "111"], "count": [6017612, 11051199]})
        ind = pl.DataFrame({"industry_code": ["0", "12345"], "count": [5661339, 11407472]})
        result = check_occupation_industry_zero_code(occ, ind, block_b_total=17068811,
                                                        working_status_employed_total=10381188)
        self.assertEqual(result["occupation"]["outcome"], "flagged as unexplained")
        self.assertEqual(result["industry"]["outcome"], "flagged as unexplained")
        self.assertAlmostEqual(result["occupation"]["ratio"], 0.8998, places=3)
        self.assertAlmostEqual(result["industry"]["ratio"], 0.8466, places=3)


class TestBuildAgeSexGeoPools(unittest.TestCase):
    def test_partitions_by_geo_age_band_sex(self):
        df = pl.DataFrame({
            "geo_level": ["deso", "deso", "kommun"],
            "geo_id": ["0114A0010", "0114A0010", "0114"],
            "age_band": ["15-19", "15-19", "15-19"],
            "sex": ["M", "M", "M"],
            "edu_level": ["2", "1", "3"],
            "count": [10, 5, 100],
        })
        deso_pools, kommun_pools, national_pools = build_age_sex_geo_pools(df, "edu_level")
        key = ("0114A0010", "15-19", "M")
        self.assertIn(key, deso_pools)
        self.assertEqual(deso_pools[key]["edu_level"].to_list(), ["1", "2"])  # sorted
        self.assertIn(("0114", "15-19", "M"), kommun_pools)
        self.assertIn(("15-19", "M"), national_pools)

    def test_national_pool_aggregates_across_kommun_rows_per_age_sex(self):
        df = pl.DataFrame({
            "geo_level": ["kommun", "kommun"],
            "geo_id": ["0114", "0180"],
            "age_band": ["15-19", "15-19"],
            "sex": ["M", "M"],
            "edu_level": ["2", "2"],
            "count": [10, 5],
        })
        _, _, national_pools = build_age_sex_geo_pools(df, "edu_level")
        pool = national_pools[("15-19", "M")]
        self.assertEqual(pool["count"].to_list(), [15])  # summed across both kommuns


class TestAssignEducationLevel(unittest.TestCase):
    def test_deso_rung_used_when_exact_match_present(self):
        demand = pl.DataFrame({
            "_row_id": [0, 1], "census_tract_ID": ["0114A0010", "0114A0010"],
            "kommun_id": ["0114", "0114"], "age_band": ["15-19", "15-19"], "sex": ["M", "M"],
        })
        deso_pools = {("0114A0010", "15-19", "M"): pl.DataFrame({"edu_level": ["3"], "count": [10]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_education_level(rng, demand, deso_pools, {}, {})
        self.assertEqual(result["education_level"].unique().to_list(), ["3"])
        self.assertEqual(tiers[EDU_TIER_DESO], 2)

    def test_falls_back_kommun_then_national(self):
        demand = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["9999Z9999"], "kommun_id": ["9999"],
            "age_band": ["20-24"], "sex": ["F"],
        })
        kommun_pools = {("9999", "20-24", "F"): pl.DataFrame({"edu_level": ["4"], "count": [1]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_education_level(rng, demand, {}, kommun_pools, {})
        self.assertEqual(result["education_level"].to_list(), ["4"])
        self.assertEqual(tiers[EDU_TIER_KOMMUN], 1)

        demand2 = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["8888Z8888"], "kommun_id": ["8888"],
            "age_band": ["25-29"], "sex": ["M"],
        })
        national_pools = {("25-29", "M"): pl.DataFrame({"edu_level": ["5"], "count": [1]})}
        result2, tiers2 = assign_education_level(rng, demand2, {}, {}, national_pools)
        self.assertEqual(result2["education_level"].to_list(), ["5"])
        self.assertEqual(tiers2[EDU_TIER_NATIONAL], 1)

    def test_raises_when_even_national_pool_missing(self):
        demand = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["9999Z9999"], "kommun_id": ["9999"],
            "age_band": ["99-99"], "sex": ["M"],
        })
        rng = np.random.default_rng(1)
        with self.assertRaises(AssertionError):
            assign_education_level(rng, demand, {}, {}, {})


class TestVerifyEducationNullPattern(unittest.TestCase):
    def test_passes_when_pattern_matches_exactly(self):
        final = pl.DataFrame({
            "education_level": ["1", "2", None],
            "education_level_tier": ["deso_edu", "deso_edu", None],
        })
        verify_education_null_pattern(final, n_adult_expected=2, n_child_expected=1)  # no raise

    def test_raises_when_non_null_count_is_off(self):
        final = pl.DataFrame({
            "education_level": ["1", "2", None],
            "education_level_tier": ["deso_edu", "deso_edu", None],
        })
        with self.assertRaises(AssertionError):
            verify_education_null_pattern(final, n_adult_expected=3, n_child_expected=0)


class TestAssignGeoMarginalTierPrefix(unittest.TestCase):
    def test_custom_tier_prefix_used_instead_of_value_col(self):
        demand = pl.DataFrame({"_row_id": [0], "census_tract_ID": ["0114A0010"], "kommun_id": ["0114"]})
        deso_pools = {"0114A0010": pl.DataFrame({"occupation_code": ["111"], "count": [10]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_geo_marginal(
            rng, demand, deso_pools, {}, pl.DataFrame({"occupation_code": ["222"], "count": [1]}),
            "occupation_code", "occupation_code", "occupation_tier", tier_prefix="occ",
        )
        self.assertIn("deso_occ", tiers)
        self.assertNotIn("deso_occupation_code", tiers)
        self.assertEqual(result["occupation_tier"].to_list(), ["deso_occ"])

    def test_default_tier_prefix_still_uses_value_col(self):
        demand = pl.DataFrame({"_row_id": [0], "census_tract_ID": ["0114A0010"], "kommun_id": ["0114"]})
        deso_pools = {"0114A0010": pl.DataFrame({"income_band": ["d01"], "count": [10]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_geo_marginal(
            rng, demand, deso_pools, {}, pl.DataFrame({"income_band": ["d02"], "count": [1]}),
            "income_band", "income_band", "income_band_tier",
        )
        self.assertIn("deso_income_band", tiers)


class TestVerifyEmployedOnlyNullPattern(unittest.TestCase):
    def test_passes_when_pattern_matches_exactly(self):
        final = pl.DataFrame({
            "occupation_code": ["111", "222", None],
            "occupation_tier": ["deso_occ", "deso_occ", None],
        })
        verify_employed_only_null_pattern(final, "occupation_code", "occupation_tier",
                                            n_employed_expected=2, n_non_employed_expected=1)

    def test_raises_when_null_count_is_off(self):
        final = pl.DataFrame({
            "occupation_code": ["111", "222", None],
            "occupation_tier": ["deso_occ", "deso_occ", None],
        })
        with self.assertRaises(AssertionError):
            verify_employed_only_null_pattern(final, "occupation_code", "occupation_tier",
                                                n_employed_expected=3, n_non_employed_expected=0)


class TestVerifyPlaceholderExcluded(unittest.TestCase):
    def test_passes_when_zero_code_absent(self):
        final = pl.DataFrame({"occupation_code": ["111", "222", None]})
        verify_placeholder_excluded(final, "occupation_code")  # no raise

    def test_raises_when_zero_code_present(self):
        final = pl.DataFrame({"occupation_code": ["111", PLACEHOLDER_CODE]})
        with self.assertRaises(AssertionError):
            verify_placeholder_excluded(final, "occupation_code")


class TestDeriveSsyk1(unittest.TestCase):
    def test_first_char_of_occupation_code_when_non_null(self):
        df = pl.DataFrame({"occupation_code": ["351", "111", "227"], "age": [35, 22, 61]})
        out = derive_ssyk1(df)
        self.assertEqual(out["ssyk1_derived"].to_list(), ["3", "1", "2"])

    def test_placeholder_code_when_occupation_code_null_and_age_ge_15(self):
        """Corrected this session (not the brief's literal 'none'-unconditionally text): J2's own
        ssyk1=='none' only ever occurs on the under-15 age bands; not-employed *adults* are coded
        ssyk1=='0' (PLACEHOLDER_CODE) there -- re-verified directly against the real file. See
        derive_ssyk1's docstring and PMD-020's run summary for the full before/after numbers."""
        df = pl.DataFrame({"occupation_code": [None, None], "age": [16, 70]}, schema={"occupation_code": pl.Utf8, "age": pl.Int64})
        out = derive_ssyk1(df)
        self.assertEqual(out["ssyk1_derived"].to_list(), [PLACEHOLDER_CODE, PLACEHOLDER_CODE])

    def test_none_when_occupation_code_null_and_age_lt_15(self):
        df = pl.DataFrame({"occupation_code": [None, None], "age": [3, 14]}, schema={"occupation_code": pl.Utf8, "age": pl.Int64})
        out = derive_ssyk1(df)
        self.assertEqual(out["ssyk1_derived"].to_list(), ["none", "none"])


class TestDeriveEduLevelJ2(unittest.TestCase):
    def test_unchanged_when_education_level_non_null(self):
        df = pl.DataFrame({"education_level": ["0", "3", "6"]})
        out = derive_edu_level_j2(df)
        self.assertEqual(out["edu_level_j2"].to_list(), ["0", "3", "6"])

    def test_na_when_education_level_null(self):
        df = pl.DataFrame({"education_level": ["3", None]})
        out = derive_edu_level_j2(df)
        self.assertEqual(out["edu_level_j2"].to_list(), ["3", "NA"])


class TestBuildJ2Pools(unittest.TestCase):
    def test_partitions_by_geo_age_sex_edu_ssyk(self):
        df = pl.DataFrame({
            "geo_level": ["deso", "deso", "kommun"],
            "geo_id": ["0114A0010", "0114A0010", "0114"],
            "age_band": ["35-39", "35-39", "35-39"],
            "sex": ["M", "M", "M"],
            "edu_level": ["3", "3", "3"],
            "ssyk1": ["1", "1", "1"],
            "emp_income_band": ["d05", "d04", "d06"],
            "count": [10, 5, 100],
        })
        deso_pools, kommun_pools, national_pools, national_no_ssyk_pools = build_j2_pools(df, "emp_income_band")
        key = ("0114A0010", "35-39", "M", "3", "1")
        self.assertIn(key, deso_pools)
        self.assertEqual(deso_pools[key]["emp_income_band"].to_list(), ["d04", "d05"])  # sorted
        self.assertIn(("0114", "35-39", "M", "3", "1"), kommun_pools)
        self.assertIn(("35-39", "M", "3", "1"), national_pools)
        self.assertIn(("35-39", "M", "3"), national_no_ssyk_pools)

    def test_national_pool_aggregates_across_kommun_rows_per_key(self):
        df = pl.DataFrame({
            "geo_level": ["kommun", "kommun"],
            "geo_id": ["0114", "0180"],
            "age_band": ["35-39", "35-39"],
            "sex": ["M", "M"],
            "edu_level": ["3", "3"],
            "ssyk1": ["1", "1"],
            "emp_income_band": ["d05", "d05"],
            "count": [10, 5],
        })
        _, _, national_pools, _ = build_j2_pools(df, "emp_income_band")
        pool = national_pools[("35-39", "M", "3", "1")]
        self.assertEqual(pool["count"].to_list(), [15])  # summed across both kommuns

    def test_national_no_ssyk_pool_aggregates_across_ssyk_and_kommun(self):
        """PMD-020's own added 4th rung (build_j2_pools's docstring): dropping ssyk1 from the key
        must still sum counts correctly across both distinct ssyk1 values and both kommuns."""
        df = pl.DataFrame({
            "geo_level": ["kommun", "kommun", "kommun"],
            "geo_id": ["0114", "0114", "0180"],
            "age_band": ["35-39", "35-39", "35-39"],
            "sex": ["M", "M", "M"],
            "edu_level": ["3", "3", "3"],
            "ssyk1": ["1", "2", "1"],
            "emp_income_band": ["d05", "d06", "d05"],
            "count": [10, 7, 5],
        })
        _, _, _, national_no_ssyk_pools = build_j2_pools(df, "emp_income_band")
        pool = national_no_ssyk_pools[("35-39", "M", "3")]
        self.assertEqual(pool["count"].sum(), 22)  # 10 + 7 + 5, ssyk1 and geo_id both collapsed


class TestAssignIncomeBandJ2(unittest.TestCase):
    def test_deso_rung_used_when_exact_match_present(self):
        demand = pl.DataFrame({
            "_row_id": [0, 1], "census_tract_ID": ["0114A0010", "0114A0010"],
            "kommun_id": ["0114", "0114"], "age_band": ["35-39", "35-39"], "sex": ["M", "M"],
            "edu_level_j2": ["3", "3"], "ssyk1_derived": ["1", "1"],
        })
        deso_pools = {("0114A0010", "35-39", "M", "3", "1"): pl.DataFrame(
            {"emp_income_band": ["d05"], "count": [10]}
        )}
        rng = np.random.default_rng(1)
        result, tiers = assign_income_band_j2(rng, demand, deso_pools, {}, {}, {})
        self.assertEqual(result["income_band"].unique().to_list(), ["d05"])
        self.assertEqual(tiers[J2_TIER_DESO], 2)

    def test_falls_back_kommun_then_national(self):
        demand = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["9999Z9999"], "kommun_id": ["9999"],
            "age_band": ["20-24"], "sex": ["F"], "edu_level_j2": ["2"], "ssyk1_derived": ["0"],
        })
        kommun_pools = {("9999", "20-24", "F", "2", "0"): pl.DataFrame(
            {"emp_income_band": ["d02"], "count": [1]}
        )}
        rng = np.random.default_rng(1)
        result, tiers = assign_income_band_j2(rng, demand, {}, kommun_pools, {}, {})
        self.assertEqual(result["income_band"].to_list(), ["d02"])
        self.assertEqual(tiers[J2_TIER_KOMMUN], 1)

        demand2 = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["8888Z8888"], "kommun_id": ["8888"],
            "age_band": ["0-4"], "sex": ["M"], "edu_level_j2": ["NA"], "ssyk1_derived": ["none"],
        })
        national_pools = {("0-4", "M", "NA", "none"): pl.DataFrame(
            {"emp_income_band": ["none"], "count": [1]}
        )}
        result2, tiers2 = assign_income_band_j2(rng, demand2, {}, {}, national_pools, {})
        self.assertEqual(result2["income_band"].to_list(), ["none"])
        self.assertEqual(tiers2[J2_TIER_NATIONAL], 1)

    def test_falls_back_to_national_no_ssyk_when_5key_national_missing(self):
        """PMD-020's own added 4th rung: a small real-data residual (small-cell-suppressed
        combinations) has no match even at the full-key national rung -- verified this session
        against the real age_sex_edu_occ_income.parquet (2,281 of 10,365,111 rows, 0.022%)."""
        demand = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["7777Z7777"], "kommun_id": ["7777"],
            "age_band": ["30-34"], "sex": ["F"], "edu_level_j2": ["5"], "ssyk1_derived": ["7"],
        })
        national_pools = {}  # no exact (age_band, sex, edu_level_j2, ssyk1_derived) match anywhere
        national_no_ssyk_pools = {("30-34", "F", "5"): pl.DataFrame(
            {"emp_income_band": ["d06"], "count": [1]}
        )}
        rng = np.random.default_rng(1)
        result, tiers = assign_income_band_j2(rng, demand, {}, {}, national_pools, national_no_ssyk_pools)
        self.assertEqual(result["income_band"].to_list(), ["d06"])
        self.assertEqual(tiers[J2_TIER_NATIONAL_NO_SSYK], 1)

    def test_raises_when_even_national_no_ssyk_pool_missing(self):
        demand = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["9999Z9999"], "kommun_id": ["9999"],
            "age_band": ["99-99"], "sex": ["M"], "edu_level_j2": ["9"], "ssyk1_derived": ["9"],
        })
        rng = np.random.default_rng(1)
        with self.assertRaises(AssertionError):
            assign_income_band_j2(rng, demand, {}, {}, {}, {})


class TestRunIntegration(unittest.TestCase):
    """Small end-to-end fixture exercising run() directly -- same discipline as
    PMD-012/PMD-013's own integration tests, covering the identical two bug
    classes found while building assign_destination.py (join row-order
    stability, idempotent re-run against the script's own in-place output)."""

    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.pop_path = Path(self.tmpdir) / "pop.parquet"
        self.income_path = Path(self.tmpdir) / "income.parquet"
        self.employment_path = Path(self.tmpdir) / "employment.parquet"
        self.education_path = Path(self.tmpdir) / "education.parquet"
        self.ase_path = Path(self.tmpdir) / "ase.parquet"
        self.occupation_path = Path(self.tmpdir) / "occupation.parquet"
        self.industry_path = Path(self.tmpdir) / "industry.parquet"
        self.working_status_path = Path(self.tmpdir) / "working_status.parquet"
        self.j2_path = Path(self.tmpdir) / "age_sex_edu_occ_income.parquet"
        self.out_path = Path(self.tmpdir) / "out.parquet"

        pl.DataFrame({
            "census_tract_ID": ["0114A0010"] * 4,
            "household_id": [0, 0, 1, 1],
            "person_id": [0, 1, 0, 1],
            "age": [35, 3, 40, 45],
            "sex": ["M", "F", "M", "F"],
            "activity": ["employed", "unemployed", "employed", "unemployed"],
        }).write_parquet(self.pop_path)

        pl.DataFrame({
            "geo_level": ["deso", "deso", "kommun", "kommun"],
            "geo_id": ["0114A0010", "0114A0010", "0114", "0114"],
            "income_band": ["d01", "d02", "d01", "d02"],
            "count": [10, 20, 100, 200],
        }).write_parquet(self.income_path)

        pl.DataFrame({
            "geo_level": ["deso", "deso", "kommun", "kommun"],
            "geo_id": ["0114A0010", "0114A0010", "0114", "0114"],
            "employment_status": ["1", "5", "1", "5"],
            "count": [10, 20, 100, 200],
        }).write_parquet(self.employment_path)

        # education/working_status feed the §1/§B-style diagnostics only -- minimal fixtures, just
        # enough to exercise the code path.
        pl.DataFrame({
            "geo_level": ["deso"], "geo_id": ["0114A0010"], "edu_level": ["3"], "count": [30],
        }).write_parquet(self.education_path)
        # age_sex_education.parquet is the real ladder source for education_level (PMD-017 §A) --
        # needs deso-level coverage for every (age_band, sex) the fixture population's age>=15
        # rows (35/M, 40/M, 45/F) actually bucket into.
        pl.DataFrame({
            "geo_level": ["deso"] * 3,
            "geo_id": ["0114A0010"] * 3,
            "age_band": ["35-39", "40-44", "45-49"],
            "sex": ["M", "M", "F"],
            "edu_level": ["3", "4", "2"],
            "count": [10, 10, 10],  # sums to 30, matching the other §1-checked fixture tables
        }).write_parquet(self.ase_path)
        # occupation/industry now feed PMD-018's real ladder too -- '0' plus at least one real
        # code, so pool-exclusion still leaves something to draw from.
        pl.DataFrame({
            "geo_level": ["deso", "deso"], "geo_id": ["0114A0010", "0114A0010"],
            "occupation_code": ["0", "111"], "count": [20, 10],
        }).write_parquet(self.occupation_path)
        pl.DataFrame({
            "geo_level": ["deso", "deso"], "geo_id": ["0114A0010", "0114A0010"],
            "industry_code": ["0", "54321"], "count": [20, 10],
        }).write_parquet(self.industry_path)
        pl.DataFrame({
            "geo_level": ["deso"], "geo_id": ["0114A0010"], "sector": ["ms_01"], "count": [10],
        }).write_parquet(self.working_status_path)

        # age_sex_edu_occ_income.parquet (J2, PMD-020) -- deso-level exact match for all 4 fixture
        # rows: the child (age=3 -> '0-4'/F/edu 'NA'/ssyk1 'none') deterministically gets 'none'
        # (mirroring §0's real-data finding); the three age>=15 rows get real d0x codes keyed on
        # their already-assigned education_level/occupation_code (35/M -> edu '3', occupation
        # '111' -> ssyk1 '1'; 40/M -> edu '4', ssyk1 '1'; 45/F -> edu '2', unemployed -> ssyk1 '0'
        # -- PLACEHOLDER_CODE, per derive_ssyk1's corrected null-handling, NOT 'none': J2 itself
        # only ever uses 'none' on the under-15 age bands, confirmed against the real file).
        pl.DataFrame({
            "geo_level": ["deso"] * 4,
            "geo_id": ["0114A0010"] * 4,
            "age_band": ["0-4", "35-39", "40-44", "45-49"],
            "sex": ["F", "M", "M", "F"],
            "edu_level": ["NA", "3", "4", "2"],
            "ssyk1": ["none", "1", "1", "0"],
            "emp_income_band": ["none", "d05", "d07", "d03"],
            "count": [100, 10, 10, 10],
        }).write_parquet(self.j2_path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _args(self, use_j2=False):
        argv = [
            "--seed", "1",
            "--population-input", str(self.pop_path),
            "--income-band-parquet", str(self.income_path),
            "--employment-status-parquet", str(self.employment_path),
            "--education-parquet", str(self.education_path),
            "--age-sex-education-parquet", str(self.ase_path),
            "--occupation-parquet", str(self.occupation_path),
            "--industry-parquet", str(self.industry_path),
            "--working-status-parquet", str(self.working_status_path),
            "--professional-condition-parquet", str(Path(self.tmpdir) / "does_not_exist.parquet"),
            "--output", str(self.out_path),
        ]
        if use_j2:
            argv += ["--age-sex-edu-occ-income-parquet", str(self.j2_path)]
        return parse_args(argv)

    def test_run_produces_expected_columns_and_row_count(self):
        run(self._args())
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 4)
        for col in ("income_band", "income_band_tier", "employment_status", "employment_status_tier",
                     "education_level", "education_level_tier"):
            self.assertIn(col, out.columns)
        self.assertEqual(out.filter(pl.col("income_band").is_null()).height, 0)
        self.assertEqual(out.filter(pl.col("employment_status").is_null()).height, 0)
        # education_level: adults-only (PMD-017 §A) -- null exactly on the age<15 row (age=3).
        self.assertEqual(out.filter(pl.col("age") < 15)["education_level"].null_count(), 1)
        self.assertEqual(out.filter(pl.col("age") >= 15)["education_level"].null_count(), 0)
        # occupation_code/industry_code (PMD-018): employed-only, '0'-excluded.
        for col in ("occupation_code", "occupation_tier", "industry_code", "industry_tier"):
            self.assertIn(col, out.columns)
        employed = out.filter(pl.col("activity") == "employed")
        non_employed = out.filter(pl.col("activity") != "employed")
        self.assertEqual(employed.height, 2)
        self.assertEqual(employed["occupation_code"].null_count(), 0)
        self.assertEqual(employed["industry_code"].null_count(), 0)
        self.assertEqual(non_employed["occupation_code"].null_count(), non_employed.height)
        self.assertEqual(non_employed["industry_code"].null_count(), non_employed.height)
        self.assertEqual(out.filter(pl.col("occupation_code") == "0").height, 0)
        self.assertEqual(out.filter(pl.col("industry_code") == "0").height, 0)
        self.assertEqual(employed["occupation_code"].unique().to_list(), ["111"])
        self.assertEqual(employed["industry_code"].unique().to_list(), ["54321"])

    def test_output_row_order_reproducible_across_separate_calls(self):
        run(self._args())
        first = pl.read_parquet(self.out_path)
        run(self._args())
        second = pl.read_parquet(self.out_path)
        self.assertTrue(first.equals(second))

    def test_rerun_against_own_output_does_not_crash_or_duplicate_columns(self):
        run(self._args())
        run(self._args())  # population-input now already carries PMD-016 columns
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 4)
        self.assertFalse(any(c.endswith("_right") for c in out.columns))

    def test_run_with_j2_flag_uses_richer_ladder_and_matches_fixture(self):
        """PMD-020: --age-sex-edu-occ-income-parquet wires in the richer 5-key ladder, computed
        after education_level/occupation_code -- exercises the reordered run() sequence end to
        end, not just the pure ladder functions above."""
        run(self._args(use_j2=True))
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 4)
        self.assertEqual(out.filter(pl.col("income_band").is_null()).height, 0)
        # every row's income_band_tier is the PMD-020 J2 vocabulary, never the old PMD-016 one.
        self.assertEqual(set(out["income_band_tier"].unique().to_list()), {J2_TIER_DESO})
        by_age = {r["age"]: r["income_band"] for r in out.iter_rows(named=True)}
        # deterministic "none" for the under-15 row -- mirrors §0's real-data finding that J2's
        # under-15 cell is degenerate (edu_level_j2="NA", ssyk1_derived="none" -> emp_income_band
        # always "none"), instead of the old ladder's real d01..d10 extrapolated draw.
        self.assertEqual(by_age[3], "none")
        # age>=15 rows get the fixture's own edu/occupation-keyed bands, not just any d0x value.
        self.assertEqual(by_age[35], "d05")
        self.assertEqual(by_age[40], "d07")
        self.assertEqual(by_age[45], "d03")

    def test_run_without_j2_flag_keeps_old_geo_only_ladder(self):
        """Default (flag omitted) behavior must stay exactly PMD-016's -- required by the brief so
        v0.1.1-shaped runs (no J2 table to point at) are unaffected."""
        run(self._args(use_j2=False))
        out = pl.read_parquet(self.out_path)
        # old ladder's tier vocabulary (build_geo_pools/assign_geo_marginal's default
        # tier_prefix="income_band"), never the PMD-020 J2 one.
        self.assertEqual(set(out["income_band_tier"].unique().to_list()), {"deso_income_band"})
        # the old geo-only ladder draws from {d01, d02} regardless of age, including the under-15
        # row -- exactly the extrapolation §0/§3 document (contrast with the J2-flag test above,
        # where the same row deterministically gets "none" instead).
        child_income = out.filter(pl.col("age") == 3)["income_band"].item()
        self.assertIn(child_income, {"d01", "d02"})

    def test_rerun_with_j2_flag_against_own_output_does_not_crash_or_duplicate_columns(self):
        run(self._args(use_j2=True))
        run(self._args(use_j2=True))  # population-input now already carries income_band etc.
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 4)
        self.assertFalse(any(c.endswith("_right") for c in out.columns))
        self.assertEqual(set(out["income_band_tier"].unique().to_list()), {J2_TIER_DESO})


if __name__ == "__main__":
    unittest.main()
