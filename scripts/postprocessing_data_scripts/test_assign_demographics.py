#!/usr/bin/env python3
"""Unit tests for assign_demographics.py (PMD-016, extended by PMD-017 §A, PMD-018, PMD-020, PMD-027, PMD-028).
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
    derive_activity_class, j2_with_activity_class, build_joint_pools, assign_joint_ssyk1_income,
    build_occ_within_ssyk1_pools, assign_occupation_within_ssyk1, verify_joint_coding,
    JOINT_TIER_DESO, JOINT_TIER_KOMMUN, JOINT_TIER_NATIONAL, JOINT_TIER_NATIONAL_NO_EDU,
    OCC_SSYK1_TIER_DESO, OCC_SSYK1_TIER_KOMMUN, OCC_SSYK1_TIER_NATIONAL, OCC_SSYK1_TIER_UNKNOWN,
    derive_activity3_class, j2_v023_with_activity_class, verify_no_none_income_adults,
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



# ── PMD-027: joint (ssyk1, income_band) draw + occupation_code within ssyk1 ──────────────────────

def _j2(rows):
    """rows: (geo_level, geo_id, age_band, sex, edu_level, ssyk1, emp_income_band, count)."""
    cols = ["geo_level", "geo_id", "age_band", "sex", "edu_level", "ssyk1", "emp_income_band", "count"]
    return pl.DataFrame([dict(zip(cols, r)) for r in rows])


def _joint_demand(rows):
    """rows: (_row_id, census_tract_ID, age_band, sex, edu_level_j2, activity_class)."""
    cols = ["_row_id", "census_tract_ID", "age_band", "sex", "edu_level_j2", "activity_class"]
    return pl.DataFrame([dict(zip(cols, r)) for r in rows])


class TestDeriveActivityClass(unittest.TestCase):
    def test_employed_only_when_activity_employed_and_adult(self):
        df = pl.DataFrame({"activity": ["employed", "student", "unemployed", "employed"],
                           "age": [30, 20, 40, 14]})
        got = derive_activity_class(df)["activity_class"].to_list()
        self.assertEqual(got, ["employed", "not_employed", "not_employed", "not_employed"])


class TestJ2WithActivityClass(unittest.TestCase):
    def test_maps_digits_and_unknown_to_employed_none_to_not_employed(self):
        df = _j2([("deso", "X", "30-34", "M", "3", s, "d01", 1) for s in ("1", "9", "unknown", "none")])
        got = j2_with_activity_class(df)["activity_class"].to_list()
        self.assertEqual(got, ["employed", "employed", "employed", "not_employed"])

    def test_raises_on_legacy_zero_code(self):
        df = _j2([("deso", "X", "30-34", "M", "3", "0", "none", 5)])
        with self.assertRaises(AssertionError):
            j2_with_activity_class(df)


class TestBuildJointPools(unittest.TestCase):
    def setUp(self):
        self.j2 = _j2([
            ("deso", "0114A0010", "30-34", "M", "3", "2", "d05", 10),
            ("deso", "0114A0010", "30-34", "M", "3", "none", "none", 7),
            ("kommun", "0114", "30-34", "M", "3", "2", "d05", 100),
            ("kommun", "0114", "30-34", "M", "3", "unknown", "d02", 20),
            ("kommun", "0180", "30-34", "M", "3", "2", "d06", 50),
            ("kommun", "0180", "30-34", "M", "4", "2", "d06", 30),
            ("kommun", "0180", "30-34", "M", "4", "none", "none", 9),
            ("national", "SE", "30-34", "M", "3", "2", "d05", 999),  # ignored: national from kommun
        ])

    def test_pools_are_split_by_activity_class(self):
        deso, _, _, _ = build_joint_pools(self.j2)
        emp = deso[("0114A0010", "30-34", "M", "3", "employed")]
        not_emp = deso[("0114A0010", "30-34", "M", "3", "not_employed")]
        self.assertEqual(emp["ssyk1"].to_list(), ["2"])
        self.assertEqual(not_emp["ssyk1"].to_list(), ["none"])

    def test_national_and_no_edu_pools_aggregate_kommun_rows(self):
        _, _, national, no_edu = build_joint_pools(self.j2)
        nat = national[("30-34", "M", "3", "employed")]
        self.assertEqual(dict(zip(zip(nat["ssyk1"].to_list(), nat["emp_income_band"].to_list()),
                                  nat["count"].to_list())),
                         {("2", "d05"): 100, ("2", "d06"): 50, ("unknown", "d02"): 20})
        ne = no_edu[("30-34", "M", "employed")]
        self.assertEqual(ne["count"].sum(), 200)
        self.assertEqual(no_edu[("30-34", "M", "not_employed")]["count"].sum(), 9)


class TestAssignJointSsyk1Income(unittest.TestCase):
    def setUp(self):
        self.j2 = _j2([
            # DeSO A: employed and not-employed rows in the same (age, sex, edu) cell
            ("deso", "0114A0010", "30-34", "M", "3", "2", "d05", 10),
            ("deso", "0114A0010", "30-34", "M", "3", "none", "none", 1000),
            ("kommun", "0114", "30-34", "M", "3", "2", "d05", 10),
            ("kommun", "0114", "30-34", "M", "3", "none", "none", 1000),
            # kommun 0114 has (40-44, F, 5, employed) only at kommun level
            ("kommun", "0114", "40-44", "F", "5", "7", "d08", 5),
            # national-only cell (kommun 0180) for (50-54, M, 1, employed)
            ("kommun", "0180", "50-54", "M", "1", "unknown", "d03", 5),
            # no-edu: (60-64, F, *, employed) exists only with edu '6'
            ("kommun", "0180", "60-64", "F", "6", "9", "d01", 5),
        ])
        self.pools = build_joint_pools(self.j2)

    def test_activity_class_restricts_ssyk1(self):
        demand = _joint_demand([(i, "0114A0010", "30-34", "M", "3", "employed") for i in range(50)]
                               + [(50 + i, "0114A0010", "30-34", "M", "3", "not_employed") for i in range(50)])
        out, tiers = assign_joint_ssyk1_income(np.random.default_rng(3), demand, *self.pools)
        emp = out.filter(pl.col("_row_id") < 50)
        not_emp = out.filter(pl.col("_row_id") >= 50)
        self.assertEqual(set(emp["ssyk1"].to_list()), {"2"})
        self.assertEqual(set(emp["income_band"].to_list()), {"d05"})
        self.assertEqual(set(not_emp["ssyk1"].to_list()), {"none"})
        self.assertEqual(set(not_emp["income_band"].to_list()), {"none"})
        self.assertEqual(tiers[JOINT_TIER_DESO], 100)

    def test_ladder_order_and_tiers(self):
        demand = _joint_demand([
            (0, "0114A0010", "30-34", "M", "3", "employed"),   # deso
            (1, "0114A0020", "40-44", "F", "5", "employed"),   # kommun 0114
            (2, "0114A0010", "50-54", "M", "1", "employed"),   # national (only in 0180)
            (3, "0114A0010", "60-64", "F", "2", "employed"),   # national without edu
        ])
        out, tiers = assign_joint_ssyk1_income(np.random.default_rng(1), demand, *self.pools)
        got = {r["_row_id"]: (r["ssyk1"], r["income_band"], r["income_band_tier"])
               for r in out.iter_rows(named=True)}
        self.assertEqual(got[0], ("2", "d05", JOINT_TIER_DESO))
        self.assertEqual(got[1], ("7", "d08", JOINT_TIER_KOMMUN))
        self.assertEqual(got[2], ("unknown", "d03", JOINT_TIER_NATIONAL))
        self.assertEqual(got[3], ("9", "d01", JOINT_TIER_NATIONAL_NO_EDU))
        self.assertEqual(tiers, {JOINT_TIER_DESO: 1, JOINT_TIER_KOMMUN: 1, JOINT_TIER_NATIONAL: 1,
                                 JOINT_TIER_NATIONAL_NO_EDU: 1})
        self.assertTrue(out["ssyk1_tier"].equals(out["income_band_tier"].alias("ssyk1_tier")))

    def test_ladder_never_crosses_activity_class(self):
        # not_employed (60-64, F) has no J2 rows on any rung -- must raise, not borrow employed rows.
        demand = _joint_demand([(0, "0114A0010", "60-64", "F", "6", "not_employed")])
        with self.assertRaises(AssertionError) as cm:
            assign_joint_ssyk1_income(np.random.default_rng(1), demand, *self.pools)
        msg = str(cm.exception)
        for part in ("0114A0010", "60-64", "not_employed"):
            self.assertIn(part, msg)


class TestBuildOccWithinSsyk1Pools(unittest.TestCase):
    def test_excludes_none_unknown_zero_and_groups_by_digit(self):
        occ = pl.DataFrame({
            "geo_level": ["deso"] * 6 + ["kommun"] * 2,
            "geo_id": ["0114A0010"] * 6 + ["0114", "0180"],
            "occupation_code": ["none", "unknown", "0", "111", "112", "251", "111", "111"],
            "count": [50, 5, 9, 3, 4, 6, 10, 20],
        })
        deso, kommun, national = build_occ_within_ssyk1_pools(occ)
        self.assertEqual(sorted(deso.keys()), [("0114A0010", "1"), ("0114A0010", "2")])
        self.assertEqual(deso[("0114A0010", "1")]["occupation_code"].to_list(), ["111", "112"])
        self.assertEqual(national[("1",)]["count"].to_list(), [30])


class TestAssignOccupationWithinSsyk1(unittest.TestCase):
    def setUp(self):
        occ = pl.DataFrame({
            "geo_level": ["deso", "deso", "deso", "kommun", "kommun"],
            "geo_id": ["0114A0010", "0114A0010", "0114A0010", "0114", "0180"],
            "occupation_code": ["111", "251", "unknown", "713", "911"],
            "count": [5, 5, 5, 5, 5],
        })
        self.pools = build_occ_within_ssyk1_pools(occ)

    def test_code_starts_with_drawn_digit_and_ladder(self):
        demand = pl.DataFrame({
            "_row_id": list(range(40)) + [40, 41],
            "census_tract_ID": ["0114A0010"] * 40 + ["0114A0010", "0114A0010"],
            "ssyk1": ["1"] * 20 + ["2"] * 20 + ["7", "9"],
        })
        out, tiers = assign_occupation_within_ssyk1(np.random.default_rng(2), demand, *self.pools)
        got = {r["_row_id"]: (r["occupation_code"], r["occupation_tier"]) for r in out.iter_rows(named=True)}
        self.assertTrue(all(got[i] == ("111", OCC_SSYK1_TIER_DESO) for i in range(20)))
        self.assertTrue(all(got[i] == ("251", OCC_SSYK1_TIER_DESO) for i in range(20, 40)))
        self.assertEqual(got[40], ("713", OCC_SSYK1_TIER_KOMMUN))
        self.assertEqual(got[41], ("911", OCC_SSYK1_TIER_NATIONAL))
        self.assertEqual(tiers[OCC_SSYK1_TIER_UNKNOWN], 0)

    def test_unknown_gets_unknown_without_consuming_rng(self):
        demand = pl.DataFrame({"_row_id": [0, 1], "census_tract_ID": ["0114A0010"] * 2,
                               "ssyk1": ["unknown", "unknown"]})
        rng = np.random.default_rng(5)
        out, tiers = assign_occupation_within_ssyk1(rng, demand, *self.pools)
        self.assertEqual(out["occupation_code"].to_list(), ["unknown", "unknown"])
        self.assertEqual(set(out["occupation_tier"].to_list()), {OCC_SSYK1_TIER_UNKNOWN})
        self.assertEqual(tiers[OCC_SSYK1_TIER_UNKNOWN], 2)
        self.assertEqual(rng.random(), np.random.default_rng(5).random())

    def test_raises_on_not_employed_or_zero_ssyk1(self):
        for bad in ("none", "0"):
            demand = pl.DataFrame({"_row_id": [0], "census_tract_ID": ["0114A0010"], "ssyk1": [bad]})
            with self.assertRaises(AssertionError):
                assign_occupation_within_ssyk1(np.random.default_rng(1), demand, *self.pools)

    def test_raises_when_digit_has_no_codes_anywhere(self):
        demand = pl.DataFrame({"_row_id": [0], "census_tract_ID": ["0114A0010"], "ssyk1": ["3"]})
        with self.assertRaises(AssertionError):
            assign_occupation_within_ssyk1(np.random.default_rng(1), demand, *self.pools)


class TestVerifyJointCoding(unittest.TestCase):
    def _df(self, **over):
        d = {"activity": ["employed", "employed", "student"], "ssyk1": ["2", "unknown", "none"],
             "occupation_code": ["251", "unknown", None]}
        d.update(over)
        return pl.DataFrame(d)

    def test_passes_on_consistent_coding(self):
        verify_joint_coding(self._df())

    def test_raises_on_each_violation(self):
        for over in ({"ssyk1": ["0", "unknown", "none"], "occupation_code": ["0", "unknown", None]},
                     {"ssyk1": ["2", "unknown", "3"]},
                     {"occupation_code": ["251", "unknown", "111"]},
                     {"occupation_code": ["351", "unknown", None]},
                     {"ssyk1": ["none", "unknown", "none"]}):
            with self.assertRaises(AssertionError, msg=str(over)):
                verify_joint_coding(self._df(**over))


class TestRunIntegrationJoint(unittest.TestCase):
    """PMD-027 end to end: v0.2.2-coded J2 (no '0', none/unknown) and occupation tables. Reuses
    TestRunIntegration's fixture files (without re-running its tests)."""

    def tearDown(self):
        TestRunIntegration.tearDown(self)

    def setUp(self):
        TestRunIntegration.setUp(self)
        self.j2_v022_path = Path(self.tmpdir) / "j2_v022.parquet"
        self.occ_v022_path = Path(self.tmpdir) / "occupation_v022.parquet"
        # each adult cell carries both classes, so the activity-class restriction decides the draw.
        _j2([
            ("deso", "0114A0010", "0-4", "F", "NA", "none", "none", 100),
            ("deso", "0114A0010", "35-39", "M", "3", "2", "d05", 10),
            ("deso", "0114A0010", "35-39", "M", "3", "none", "none", 50),
            ("deso", "0114A0010", "40-44", "M", "4", "unknown", "d07", 10),
            ("deso", "0114A0010", "40-44", "M", "4", "none", "d01", 50),
            ("deso", "0114A0010", "45-49", "F", "2", "none", "d03", 10),
            ("deso", "0114A0010", "45-49", "F", "2", "5", "d09", 50),
        ]).write_parquet(self.j2_v022_path)
        pl.DataFrame({
            "geo_level": ["deso"] * 4, "geo_id": ["0114A0010"] * 4,
            "occupation_code": ["none", "unknown", "111", "222"], "count": [10, 5, 5, 10],
        }).write_parquet(self.occ_v022_path)

    def _joint_args(self, j2_path=None):
        argv = [
            "--seed", "1",
            "--population-input", str(self.pop_path),
            "--income-band-parquet", str(self.income_path),
            "--employment-status-parquet", str(self.employment_path),
            "--education-parquet", str(self.education_path),
            "--age-sex-education-parquet", str(self.ase_path),
            "--occupation-parquet", str(self.occ_v022_path),
            "--industry-parquet", str(self.industry_path),
            "--working-status-parquet", str(self.working_status_path),
            "--professional-condition-parquet", str(Path(self.tmpdir) / "does_not_exist.parquet"),
            "--output", str(self.out_path),
            "--age-sex-edu-occ-income-parquet", str(j2_path or self.j2_v022_path),
            "--joint-occ-income",
        ]
        return parse_args(argv)

    def test_run_joint_flag_end_to_end(self):
        run(self._joint_args())
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 4)
        got = {r["age"]: (r["ssyk1"], r["income_band"], r["occupation_code"], r["income_band_tier"],
                          r["ssyk1_tier"], r["occupation_tier"]) for r in out.iter_rows(named=True)}
        self.assertEqual(got[3], ("none", "none", None, JOINT_TIER_DESO, JOINT_TIER_DESO, None))
        self.assertEqual(got[35], ("2", "d05", "222", JOINT_TIER_DESO, JOINT_TIER_DESO, OCC_SSYK1_TIER_DESO))
        self.assertEqual(got[40], ("unknown", "d07", "unknown", JOINT_TIER_DESO, JOINT_TIER_DESO,
                                   OCC_SSYK1_TIER_UNKNOWN))
        self.assertEqual(got[45], ("none", "d03", None, JOINT_TIER_DESO, JOINT_TIER_DESO, None))
        self.assertEqual(out.filter((pl.col("ssyk1") == "0") | (pl.col("occupation_code") == "0")).height, 0)
        # industry_code logic unchanged: employed-only.
        self.assertEqual(out.filter(pl.col("activity") == "employed")["industry_code"].null_count(), 0)
        self.assertEqual(out.filter(pl.col("activity") != "employed")["industry_code"].null_count(), 2)

    def test_rerun_joint_against_own_output(self):
        run(self._joint_args())
        first = pl.read_parquet(self.out_path)
        self.pop_path = self.out_path
        run(self._joint_args())
        second = pl.read_parquet(self.out_path)
        self.assertFalse(any(c.endswith("_right") for c in second.columns))
        self.assertTrue(first.equals(second))

    def test_joint_flag_rejects_legacy_j2_with_zero_code(self):
        with self.assertRaises(AssertionError):
            run(self._joint_args(j2_path=self.j2_path))

    def test_joint_flag_requires_j2_path(self):
        with self.assertRaises(SystemExit):
            parse_args(["--joint-occ-income"])


# ── PMD-028: 3-class activity conditioning + total-income income_band (v0.2.3 J2) ───────────────

def _j2_v023(rows):
    """rows: (geo_level, geo_id, age_band, sex, edu_level, activity, ssyk1, income_band, count)."""
    cols = ["geo_level", "geo_id", "age_band", "sex", "edu_level", "activity", "ssyk1", "income_band", "count"]
    return pl.DataFrame([dict(zip(cols, r)) for r in rows])


def _v023_pools(j2):
    return build_joint_pools(j2, income_col="income_band", classify=j2_v023_with_activity_class)


class TestDeriveActivity3Class(unittest.TestCase):
    def test_activity_class_is_activity_itself(self):
        df = pl.DataFrame({"activity": ["employed", "student", "unemployed", "student"], "age": [30, 20, 40, 7]})
        self.assertEqual(derive_activity3_class(df)["activity_class"].to_list(),
                         ["employed", "student", "unemployed", "student"])

    def test_raises_on_unknown_or_null_activity_and_employed_child(self):
        for act, age in (("retired", 70), (None, 30), ("employed", 12)):
            df = pl.DataFrame({"activity": [act], "age": [age]}, schema={"activity": pl.String, "age": pl.Int64})
            with self.assertRaises(AssertionError, msg=f"{act}/{age}"):
                derive_activity3_class(df)


class TestJ2V023WithActivityClass(unittest.TestCase):
    def test_maps_activity_column(self):
        df = _j2_v023([("deso", "X", "30-34", "M", "3", "employed", "2", "d05", 1),
                       ("deso", "X", "30-34", "M", "3", "student", "none", "d01", 1),
                       ("deso", "X", "30-34", "M", "3", "unemployed", "none", "d02", 1)])
        self.assertEqual(j2_v023_with_activity_class(df)["activity_class"].to_list(),
                         ["employed", "student", "unemployed"])

    def test_rejects_legacy_j2_with_emp_income_band(self):
        legacy = _j2([("deso", "X", "30-34", "M", "3", "2", "d05", 1)])
        with self.assertRaises(AssertionError) as cm:
            j2_v023_with_activity_class(legacy)
        self.assertIn("emp_income_band", str(cm.exception))
        self.assertIn("pre-v0.2.3", str(cm.exception))

    def test_rejects_inconsistent_ssyk1_activity(self):
        for row in (("deso", "X", "30-34", "M", "3", "student", "2", "d05", 1),
                    ("deso", "X", "30-34", "M", "3", "employed", "none", "d05", 1),
                    ("deso", "X", "30-34", "M", "3", "employed", "0", "d05", 1),
                    ("deso", "X", "30-34", "M", "3", "retired", "none", "d05", 1)):
            with self.assertRaises(AssertionError, msg=str(row)):
                j2_v023_with_activity_class(_j2_v023([row]))


class TestBuildJointPoolsV023(unittest.TestCase):
    def test_pools_split_by_three_activity_classes_and_read_income_band(self):
        j2 = _j2_v023([
            ("deso", "0114A0010", "20-24", "F", "3", "employed", "5", "d04", 10),
            ("deso", "0114A0010", "20-24", "F", "3", "student", "none", "d01", 20),
            ("deso", "0114A0010", "20-24", "F", "3", "unemployed", "none", "d02", 30),
            ("kommun", "0114", "20-24", "F", "3", "student", "none", "d01", 40),
        ])
        deso, _, national, no_edu = _v023_pools(j2)
        self.assertEqual(sorted(k[-1] for k in deso), ["employed", "student", "unemployed"])
        cols = deso[("0114A0010", "20-24", "F", "3", "student")].columns
        self.assertIn("income_band", cols)
        self.assertNotIn("emp_income_band", cols)
        self.assertEqual(national[("20-24", "F", "3", "student")]["count"].to_list(), [40])
        self.assertEqual(sorted(no_edu.keys()), [("20-24", "F", "student")])


class TestAssignJointThreeClass(unittest.TestCase):
    def setUp(self):
        # one (DeSO, age, sex, edu) cell holding all three activities, each with a distinct income,
        # plus kommun/national rows for the student class only.
        self.j2 = _j2_v023([
            ("deso", "0114A0010", "20-24", "M", "3", "employed", "4", "d06", 10),
            ("deso", "0114A0010", "20-24", "M", "3", "employed", "unknown", "d07", 10),
            ("deso", "0114A0010", "20-24", "M", "3", "student", "none", "d01", 1000),
            ("deso", "0114A0010", "20-24", "M", "3", "unemployed", "none", "d02", 1000),
            ("kommun", "0114", "20-24", "M", "3", "employed", "4", "d06", 10),
            ("kommun", "0114", "20-24", "M", "3", "student", "none", "d01", 1000),
            ("kommun", "0114", "60-64", "F", "4", "student", "none", "d03", 5),
            ("kommun", "0180", "70-74", "M", "1", "unemployed", "none", "d09", 5),
        ])
        self.pools = _v023_pools(self.j2)

    def test_student_never_gets_employed_row_and_vice_versa(self):
        demand = _joint_demand([(i, "0114A0010", "20-24", "M", "3", "student") for i in range(100)]
                               + [(100 + i, "0114A0010", "20-24", "M", "3", "employed") for i in range(100)]
                               + [(200 + i, "0114A0010", "20-24", "M", "3", "unemployed") for i in range(100)])
        out, tiers = assign_joint_ssyk1_income(np.random.default_rng(7), demand, *self.pools,
                                               income_col="income_band")
        stu = out.filter(pl.col("_row_id") < 100)
        emp = out.filter((pl.col("_row_id") >= 100) & (pl.col("_row_id") < 200))
        une = out.filter(pl.col("_row_id") >= 200)
        self.assertEqual(set(stu["ssyk1"].to_list()), {"none"})
        self.assertEqual(set(stu["income_band"].to_list()), {"d01"})
        self.assertEqual(set(une["income_band"].to_list()), {"d02"})
        self.assertTrue(set(emp["ssyk1"].to_list()) <= {"4", "unknown"})
        self.assertTrue(set(emp["income_band"].to_list()) <= {"d06", "d07"})
        self.assertEqual(tiers[JOINT_TIER_DESO], 300)

    def test_ladder_stays_within_activity(self):
        demand = _joint_demand([
            (0, "0114A0020", "20-24", "M", "3", "student"),      # kommun (DeSO A0020 absent)
            (1, "0114A0010", "60-64", "F", "4", "student"),      # kommun
            (2, "0114A0010", "70-74", "M", "1", "unemployed"),   # national (only kommun 0180)
            (3, "0114A0010", "70-74", "M", "6", "unemployed"),   # national without edu
        ])
        out, tiers = assign_joint_ssyk1_income(np.random.default_rng(1), demand, *self.pools,
                                               income_col="income_band")
        got = {r["_row_id"]: (r["income_band"], r["income_band_tier"]) for r in out.iter_rows(named=True)}
        self.assertEqual(got[0], ("d01", JOINT_TIER_KOMMUN))
        self.assertEqual(got[1], ("d03", JOINT_TIER_KOMMUN))
        self.assertEqual(got[2], ("d09", JOINT_TIER_NATIONAL))
        self.assertEqual(got[3], ("d09", JOINT_TIER_NATIONAL_NO_EDU))
        # an unemployed 60-64 F has only student rows anywhere -> must raise, not borrow them.
        with self.assertRaises(AssertionError) as cm:
            assign_joint_ssyk1_income(np.random.default_rng(1),
                                      _joint_demand([(0, "0114A0010", "60-64", "F", "4", "unemployed")]),
                                      *self.pools, income_col="income_band")
        self.assertIn("unemployed", str(cm.exception))


class TestVerifyNoNoneIncomeAdults(unittest.TestCase):
    def test_passes_when_none_only_under_15(self):
        verify_no_none_income_adults(pl.DataFrame({"age": [3, 14, 15, 80], "income_band": ["none", "none", "d01", "d10"]}))

    def test_raises_on_adult_none(self):
        with self.assertRaises(AssertionError):
            verify_no_none_income_adults(pl.DataFrame({"age": [3, 15], "income_band": ["none", "none"]}))


class TestRunIntegrationJointActivity(unittest.TestCase):
    """PMD-028 end to end with a v0.2.3-coded J2 (activity + total-income income_band)."""

    def tearDown(self):
        TestRunIntegration.tearDown(self)

    def setUp(self):
        TestRunIntegration.setUp(self)
        # population: 35/M employed, 3/F unemployed, 40/M employed, 45/F unemployed -> make 45/F a
        # student so all three classes appear.
        pop = pl.read_parquet(self.pop_path).with_columns(
            pl.when(pl.col("age") == 45).then(pl.lit("student")).otherwise(pl.col("activity")).alias("activity"))
        pop.write_parquet(self.pop_path)
        self.j2_v023_path = Path(self.tmpdir) / "j2_v023.parquet"
        self.occ_v023_path = Path(self.tmpdir) / "occupation_v023.parquet"
        _j2_v023([
            ("deso", "0114A0010", "0-4", "F", "NA", "unemployed", "none", "none", 100),
            ("deso", "0114A0010", "35-39", "M", "3", "employed", "2", "d05", 10),
            ("deso", "0114A0010", "35-39", "M", "3", "unemployed", "none", "d01", 50),
            ("deso", "0114A0010", "40-44", "M", "4", "employed", "unknown", "d07", 10),
            ("deso", "0114A0010", "40-44", "M", "4", "student", "none", "d02", 50),
            ("deso", "0114A0010", "45-49", "F", "2", "student", "none", "d03", 10),
            ("deso", "0114A0010", "45-49", "F", "2", "unemployed", "none", "d04", 50),
            ("deso", "0114A0010", "45-49", "F", "2", "employed", "5", "d09", 50),
        ]).write_parquet(self.j2_v023_path)
        pl.DataFrame({
            "geo_level": ["deso"] * 4, "geo_id": ["0114A0010"] * 4,
            "occupation_code": ["none", "unknown", "111", "222"], "count": [10, 5, 5, 10],
        }).write_parquet(self.occ_v023_path)

    def _args(self, j2_path=None, extra=("--joint-occ-income-activity",)):
        argv = [
            "--seed", "1",
            "--population-input", str(self.pop_path),
            "--income-band-parquet", str(self.income_path),
            "--employment-status-parquet", str(self.employment_path),
            "--education-parquet", str(self.education_path),
            "--age-sex-education-parquet", str(self.ase_path),
            "--occupation-parquet", str(self.occ_v023_path),
            "--industry-parquet", str(self.industry_path),
            "--working-status-parquet", str(self.working_status_path),
            "--professional-condition-parquet", str(Path(self.tmpdir) / "does_not_exist.parquet"),
            "--output", str(self.out_path),
            "--age-sex-edu-occ-income-parquet", str(j2_path or self.j2_v023_path),
        ] + list(extra)
        return parse_args(argv)

    def test_end_to_end(self):
        run(self._args())
        out = pl.read_parquet(self.out_path)
        got = {r["age"]: (r["ssyk1"], r["income_band"], r["occupation_code"], r["income_band_tier"])
               for r in out.iter_rows(named=True)}
        self.assertEqual(got[3], ("none", "none", None, JOINT_TIER_DESO))
        self.assertEqual(got[35], ("2", "d05", "222", JOINT_TIER_DESO))
        self.assertEqual(got[40], ("unknown", "d07", "unknown", JOINT_TIER_DESO))
        self.assertEqual(got[45], ("none", "d03", None, JOINT_TIER_DESO))  # student row, not unemployed/employed
        self.assertTrue(out["ssyk1_tier"].equals(out["income_band_tier"].alias("ssyk1_tier")))

    def test_rerun_against_own_output_is_identical(self):
        run(self._args())
        first = pl.read_parquet(self.out_path)
        self.pop_path = self.out_path
        run(self._args())
        self.assertTrue(first.equals(pl.read_parquet(self.out_path)))

    def test_rejects_legacy_j2(self):
        legacy = Path(self.tmpdir) / "legacy_v022.parquet"
        _j2([("deso", "0114A0010", "35-39", "M", "3", "2", "d05", 10)]).write_parquet(legacy)
        with self.assertRaises(AssertionError) as cm:
            run(self._args(j2_path=legacy))
        self.assertIn("pre-v0.2.3", str(cm.exception))

    def test_adult_none_income_in_j2_is_caught(self):
        bad = Path(self.tmpdir) / "bad.parquet"
        pl.read_parquet(self.j2_v023_path).with_columns(
            pl.when(pl.col("age_band") == "35-39").then(pl.lit("none")).otherwise(pl.col("income_band"))
            .alias("income_band")).write_parquet(bad)
        with self.assertRaises(AssertionError) as cm:
            run(self._args(j2_path=bad))
        self.assertIn("15+", str(cm.exception))

    def test_flag_requires_j2_and_excludes_joint_occ_income(self):
        with self.assertRaises(SystemExit):
            parse_args(["--joint-occ-income-activity"])
        with self.assertRaises(SystemExit):
            self._args(extra=("--joint-occ-income-activity", "--joint-occ-income"))


if __name__ == "__main__":
    unittest.main()
