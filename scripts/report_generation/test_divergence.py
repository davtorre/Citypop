#!/usr/bin/env python3
"""Unit tests for population_data.distribution_divergences (PMD-024 S3):
KL divergence D_KL(P||Q) and Jensen-Shannon distance, both base 2.

Run:
    scripts/report_generation/.venv/bin/python3 -m unittest \\
        scripts/report_generation/test_divergence.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from population_data import count_comparison_stats, distribution_divergences  # noqa: E402


class TestDistributionDivergences(unittest.TestCase):
    def test_identical_distributions_are_zero(self):
        d = distribution_divergences([10, 20, 30, 0], [1, 2, 3, 0])  # same P after normalising
        self.assertAlmostEqual(d["kl_bits"], 0.0, places=12)
        self.assertAlmostEqual(d["js_distance"], 0.0, places=6)
        self.assertEqual(d["kl_absent_categories"], 0)

    def test_disjoint_supports(self):
        d = distribution_divergences([5, 5, 0, 0], [0, 0, 3, 7])
        self.assertTrue(math.isinf(d["kl_bits"]))
        self.assertEqual(d["kl_absent_categories"], 2)
        self.assertAlmostEqual(d["js_distance"], 1.0, places=12)

    def test_absent_count_only_counts_truth_mass(self):
        # category 2 is synthetic-only (P = 0): does not make KL infinite;
        # category 1 is truth-only: does.
        d = distribution_divergences([4, 1, 0], [4, 0, 1])
        self.assertTrue(math.isinf(d["kl_bits"]))
        self.assertEqual(d["kl_absent_categories"], 1)
        d2 = distribution_divergences([4, 0], [4, 1])
        self.assertTrue(math.isfinite(d2["kl_bits"]))
        self.assertEqual(d2["kl_absent_categories"], 0)

    def test_js_symmetric(self):
        p, q = [0.1, 0.4, 0.5, 0.0], [0.3, 0.3, 0.2, 0.2]
        self.assertAlmostEqual(distribution_divergences(p, q)["js_distance"],
                               distribution_divergences(q, p)["js_distance"], places=14)

    def test_hand_computed_case(self):
        # P = (1/2, 1/2), Q = (3/4, 1/4):
        # D_KL = 1/2 log2((1/2)/(3/4)) + 1/2 log2((1/2)/(1/4))
        #      = 1/2 log2(2/3) + 1/2 log2(2) = 1 - 1/2 log2(3) = 0.20751874963...
        expected_kl = 1.0 - 0.5 * math.log2(3.0)
        # M = (5/8, 3/8):
        # D_KL(P||M) = 1/2 log2(4/5) + 1/2 log2(4/3)
        # D_KL(Q||M) = 3/4 log2(6/5) + 1/4 log2(2/3)
        jsd = 0.5 * (0.5 * math.log2(4 / 5) + 0.5 * math.log2(4 / 3)) \
            + 0.5 * (0.75 * math.log2(6 / 5) + 0.25 * math.log2(2 / 3))
        d = distribution_divergences([2, 2], [3, 1])
        self.assertAlmostEqual(expected_kl, 0.2075187496, places=9)
        self.assertAlmostEqual(d["kl_bits"], expected_kl, places=12)
        self.assertAlmostEqual(d["js_distance"], math.sqrt(jsd), places=12)

    def test_bounds(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            p, q = rng.random(7), rng.random(7)
            d = distribution_divergences(p, q)
            self.assertGreaterEqual(d["kl_bits"], 0.0)
            self.assertTrue(0.0 <= d["js_distance"] <= 1.0)

    def test_empty_totals(self):
        d = distribution_divergences([0, 0], [1, 2])
        self.assertIsNone(d["kl_bits"])
        self.assertIsNone(d["js_distance"])

    def test_count_comparison_stats_keys(self):
        # aggregates per category before normalising; chi2/p-value keys gone.
        s = count_comparison_stats(["a", "a", "b", "b"], [1, 2, 2, 1], [3, 0, 0, 1])
        self.assertNotIn("chi2", s)
        self.assertNotIn("p_value", s)
        self.assertNotIn("dof", s)
        self.assertAlmostEqual(s["kl_bits"], 1.0 - 0.5 * math.log2(3.0), places=12)
        for k in ("n_categories", "total_expected", "total_error_pct", "worst_category",
                  "worst_rel_error_pct", "pearson_r", "spearman_rho", "js_distance",
                  "kl_absent_categories"):
            self.assertIn(k, s)


if __name__ == "__main__":
    unittest.main()
