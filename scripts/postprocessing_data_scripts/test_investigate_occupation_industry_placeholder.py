#!/usr/bin/env python3
"""Unit tests for investigate_occupation_industry_placeholder.py (PMD-017
§B). Stdlib unittest only -- no pytest, no scipy (not in this venv, hence
the from-scratch Spearman implementation under test here).

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_investigate_occupation_industry_placeholder.py -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from investigate_occupation_industry_placeholder import (  # noqa: E402
    compute_per_deso_excess, summarize_excess, compute_unemployed_share_15plus,
    spearman_correlation, code_breadth_and_totals, find_second_placeholder_candidates,
)


class TestComputePerDesoExcess(unittest.TestCase):
    def test_excludes_zero_code_and_computes_excess(self):
        code_df = pl.DataFrame({
            "geo_id": ["d1", "d1", "d2"],
            "occupation_code": ["0", "111", "111"],
            "count": [100, 20, 30],
        })
        ws_df = pl.DataFrame({"geo_id": ["d1", "d2"], "count": [15, 40]})
        result = compute_per_deso_excess(code_df, "occupation_code", ws_df)
        row_d1 = result.filter(pl.col("geo_id") == "d1")
        self.assertEqual(row_d1["nonzero_total"].to_list(), [20])
        self.assertEqual(row_d1["employed_total"].to_list(), [15])
        self.assertEqual(row_d1["excess"].to_list(), [5])
        row_d2 = result.filter(pl.col("geo_id") == "d2")
        self.assertEqual(row_d2["excess"].to_list(), [30 - 40])  # negative excess

    def test_inner_join_drops_desos_missing_from_either_side(self):
        code_df = pl.DataFrame({"geo_id": ["d1", "d3"], "occupation_code": ["111", "111"], "count": [10, 10]})
        ws_df = pl.DataFrame({"geo_id": ["d1", "d2"], "count": [5, 5]})
        result = compute_per_deso_excess(code_df, "occupation_code", ws_df)
        self.assertEqual(result["geo_id"].to_list(), ["d1"])  # only d1 present in both


class TestSummarizeExcess(unittest.TestCase):
    def test_reports_min_median_max_and_negative_count(self):
        excess_df = pl.DataFrame({"geo_id": ["d1", "d2", "d3"], "nonzero_total": [1, 1, 1],
                                    "employed_total": [1, 1, 1], "excess": [-5, 0, 10]})
        summary = summarize_excess(excess_df)
        self.assertEqual(summary["n_deso"], 3)
        self.assertEqual(summary["national_total_excess"], 5)
        self.assertEqual(summary["min"], -5)
        self.assertEqual(summary["max"], 10)
        self.assertEqual(summary["n_negative"], 1)


class TestComputeUnemployedShare15Plus(unittest.TestCase):
    def test_excludes_child_age_bands_and_computes_share(self):
        pc = pl.DataFrame({
            "geo_id": ["d1", "d1", "d1", "d1"],
            "age_band": ["0-4", "15-19", "15-19", "20-24"],
            "activity": ["student", "unemployed", "employed", "employed"],
            "count": [100, 10, 20, 30],
        })
        result = compute_unemployed_share_15plus(pc)
        # 0-4 excluded -> total = 10+20+30 = 60, unemployed = 10 -> share = 10/60
        self.assertAlmostEqual(result["unemployed_share"].to_list()[0], 10 / 60)

    def test_zero_unemployed_gives_zero_share_not_null(self):
        pc = pl.DataFrame({
            "geo_id": ["d1"], "age_band": ["15-19"], "activity": ["employed"], "count": [10],
        })
        result = compute_unemployed_share_15plus(pc)
        self.assertEqual(result["unemployed_share"].to_list(), [0.0])


class TestSpearmanCorrelation(unittest.TestCase):
    def test_perfect_positive_monotonic_relationship(self):
        x = [1, 2, 3, 4, 5]
        y = [10, 20, 30, 40, 50]
        self.assertAlmostEqual(spearman_correlation(x, y), 1.0, places=6)

    def test_perfect_negative_monotonic_relationship(self):
        x = [1, 2, 3, 4, 5]
        y = [50, 40, 30, 20, 10]
        self.assertAlmostEqual(spearman_correlation(x, y), -1.0, places=6)

    def test_handles_ties_without_crashing(self):
        x = [1, 1, 2, 2, 3]
        y = [5, 4, 3, 2, 1]
        rho = spearman_correlation(x, y)
        self.assertTrue(-1.0 <= rho <= 1.0)

    def test_constant_input_returns_zero_not_nan(self):
        x = [1, 1, 1, 1]
        y = [5, 4, 3, 2]
        self.assertEqual(spearman_correlation(x, y), 0.0)

    def test_matches_known_reference_value(self):
        # Reference value independently computed via numpy rank + corrcoef (not scipy, not
        # available in this venv) on this fixed series -- pins the implementation, not a
        # published constant.
        x = [86, 97, 99, 100, 101, 103, 106, 110, 112, 113]
        y = [0, 20, 28, 27, 50, 29, 7, 17, 6, 12]
        rho = spearman_correlation(x, y)
        self.assertAlmostEqual(rho, -0.175757, places=4)


class TestCodeBreadthAndTotals(unittest.TestCase):
    def test_computes_breadth_and_total_per_code(self):
        df = pl.DataFrame({
            "geo_id": ["d1", "d2", "d1"],
            "occupation_code": ["0", "0", "111"],
            "count": [10, 20, 5],
        })
        result = code_breadth_and_totals(df, "occupation_code")
        zero_row = result.filter(pl.col("occupation_code") == "0")
        self.assertEqual(zero_row["n_deso"].to_list(), [2])
        self.assertEqual(zero_row["total"].to_list(), [30])


class TestFindSecondPlaceholderCandidates(unittest.TestCase):
    def test_reports_zero_as_only_full_breadth_code_when_true(self):
        breadth_df = pl.DataFrame({
            "occupation_code": ["0", "111", "222"],
            "n_deso": [10, 10, 8],
            "total": [1000, 100, 50],
        })
        result = find_second_placeholder_candidates(breadth_df, "occupation_code")
        self.assertEqual(result["zero_code_n_deso"], 10)
        self.assertEqual(result["n_codes_with_full_breadth_excluding_zero"], 1)  # code 111
        self.assertEqual(result["ratio_zero_to_runner_up"], 10.0)

    def test_reports_zero_full_breadth_codes_when_no_other_universal_code_exists(self):
        breadth_df = pl.DataFrame({
            "occupation_code": ["0", "111", "222"],
            "n_deso": [10, 9, 8],
            "total": [1000, 100, 50],
        })
        result = find_second_placeholder_candidates(breadth_df, "occupation_code")
        self.assertEqual(result["n_codes_with_full_breadth_excluding_zero"], 0)


if __name__ == "__main__":
    unittest.main()
