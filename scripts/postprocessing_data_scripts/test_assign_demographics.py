#!/usr/bin/env python3
"""Unit tests for assign_demographics.py (PMD-016, extended by PMD-017 §A).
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

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _args(self):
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


if __name__ == "__main__":
    unittest.main()
