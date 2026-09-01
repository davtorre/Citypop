#!/usr/bin/env python3
"""Unit tests for assign_age.py's tiered assignment core (PMD-006 S4).
Stdlib unittest only -- no pytest, no new deps (same discipline as
test_assign_family_type.py).

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_assign_age.py -v
"""
import collections
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_age import assign_ages_for_group  # noqa: E402

CHILD_RANGE = (0, 14)
ADULT_RANGE = (25, 64)


class TestTier1And2Deso(unittest.TestCase):
    """deso_pairs non-empty: deso exact up to min(demand, supply), deso
    bootstrap (same-group, same-pool) for any excess."""

    def test_deso_supply_covers_demand_exactly(self):
        rng = np.random.default_rng(1)
        deso_pairs = [(30, 5), (40, 3)]  # supply_n = 8
        ages, tiers = assign_ages_for_group(rng, 8, deso_pairs, [], [], "adult", ADULT_RANGE)
        self.assertEqual(tiers, ["deso_exact"] * 8)
        self.assertEqual(collections.Counter(ages), {30: 5, 40: 3})

    def test_deso_shortfall_splits_exact_and_bootstrap(self):
        rng = np.random.default_rng(2)
        deso_pairs = [(30, 3), (40, 2)]  # supply_n = 5, demand = 20
        ages, tiers = assign_ages_for_group(rng, 20, deso_pairs, [], [], "adult", ADULT_RANGE)
        tier_counts = collections.Counter(tiers)
        self.assertEqual(tier_counts["deso_exact"], 5)
        self.assertEqual(tier_counts["deso_bootstrap"], 15)
        self.assertTrue(set(ages) <= {30, 40})

    def test_zero_demand(self):
        rng = np.random.default_rng(3)
        ages, tiers = assign_ages_for_group(rng, 0, [(30, 5)], [], [], "adult", ADULT_RANGE)
        self.assertEqual(ages, [])
        self.assertEqual(tiers, [])


class TestNonGoalNoEscapeOnPartialDeso(unittest.TestCase):
    """Non-goals: a group with ANY deso supply, however small, must never
    route its excess through kommun -- only a genuinely-zero-deso group
    escapes (Tier 3)."""

    def test_partial_deso_never_touches_kommun_pool(self):
        rng = np.random.default_rng(4)
        deso_pairs = [(30, 1)]  # supply_n = 1, demand = 50
        kommun_pairs = [(99, 1000)]  # should be unreachable -- age 99 is a sentinel
        ages, tiers = assign_ages_for_group(
            rng, 50, deso_pairs, kommun_pairs, [], "adult", ADULT_RANGE
        )
        self.assertNotIn(99, ages)
        self.assertEqual(collections.Counter(tiers)["deso_exact"], 1)
        self.assertEqual(collections.Counter(tiers)["deso_bootstrap"], 49)


class TestTier3Kommun(unittest.TestCase):
    """Zero deso supply, non-empty kommun supply: same exact+bootstrap
    two-step one geography level up."""

    def test_zero_deso_uses_kommun_exact_and_bootstrap(self):
        rng = np.random.default_rng(5)
        kommun_pairs = [(30, 3), (40, 2)]  # supply_n = 5, demand = 12
        ages, tiers = assign_ages_for_group(
            rng, 12, [], kommun_pairs, [], "adult", ADULT_RANGE
        )
        tier_counts = collections.Counter(tiers)
        self.assertEqual(tier_counts["kommun_exact"], 5)
        self.assertEqual(tier_counts["kommun_bootstrap"], 7)
        self.assertTrue(set(ages) <= {30, 40})

    def test_kommun_supply_covers_demand_exactly_no_bootstrap(self):
        rng = np.random.default_rng(6)
        kommun_pairs = [(30, 5), (40, 3)]
        ages, tiers = assign_ages_for_group(rng, 8, [], kommun_pairs, [], "adult", ADULT_RANGE)
        self.assertEqual(tiers, ["kommun_exact"] * 8)


class TestTier4National(unittest.TestCase):
    """Zero deso AND zero kommun supply for this (agegroup, sex): bootstrap
    from the self-derived national pool."""

    def test_both_local_levels_empty_uses_national(self):
        rng = np.random.default_rng(7)
        national_pairs = [(30, 900), (40, 100)]
        ages, tiers = assign_ages_for_group(
            rng, 10, [], [], national_pairs, "adult", ADULT_RANGE
        )
        self.assertEqual(tiers, ["national_bootstrap"] * 10)
        self.assertTrue(set(ages) <= {30, 40})

    def test_national_pool_weighting_roughly_matches(self):
        rng = np.random.default_rng(8)
        national_pairs = [(30, 900), (40, 100)]
        ages, _ = assign_ages_for_group(rng, 5000, [], [], national_pairs, "adult", ADULT_RANGE)
        frac_30 = ages.count(30) / len(ages)
        self.assertGreater(frac_30, 0.80)
        self.assertLess(frac_30, 0.98)


class TestTier5Uniform(unittest.TestCase):
    """All three pools empty: uniform draw within the agegroup's integer
    range -- must not crash or silently drop the agent."""

    def test_all_pools_empty_falls_back_to_uniform(self):
        rng = np.random.default_rng(9)
        ages, tiers = assign_ages_for_group(
            rng, 200, [], [], [], "child", CHILD_RANGE, group_label=("fictitious", "child", "F")
        )
        self.assertEqual(tiers, ["uniform_fallback"] * 200)
        lo, hi = CHILD_RANGE
        self.assertTrue(all(lo <= a <= hi for a in ages))
        # sanity: with 200 draws over a 15-value range, every value should
        # plausibly appear at least once (not a strict guarantee, but a
        # deterministic-seed regression check).
        self.assertGreater(len(set(ages)), 1)

    def test_uniform_range_respects_agegroup_bounds(self):
        rng = np.random.default_rng(10)
        ages, _ = assign_ages_for_group(rng, 500, [], [], [], "adult", ADULT_RANGE)
        lo, hi = ADULT_RANGE
        self.assertTrue(all(lo <= a <= hi for a in ages))


class TestRowOrderAndReproducibility(unittest.TestCase):
    def test_output_length_matches_demand(self):
        rng = np.random.default_rng(11)
        ages, tiers = assign_ages_for_group(rng, 37, [(30, 100)], [], [], "adult", ADULT_RANGE)
        self.assertEqual(len(ages), 37)
        self.assertEqual(len(tiers), 37)
        self.assertNotIn(None, ages)
        self.assertNotIn(None, tiers)

    def test_same_seed_same_output(self):
        deso_pairs = [(30, 5), (40, 3), (50, 2)]
        kommun_pairs = [(30, 50)]
        rng1 = np.random.default_rng(42)
        a1, t1 = assign_ages_for_group(rng1, 25, deso_pairs, kommun_pairs, [], "adult", ADULT_RANGE)
        rng2 = np.random.default_rng(42)
        a2, t2 = assign_ages_for_group(rng2, 25, deso_pairs, kommun_pairs, [], "adult", ADULT_RANGE)
        self.assertEqual(a1, a2)
        self.assertEqual(t1, t2)

    def test_different_seed_can_differ(self):
        deso_pairs = [(30, 50), (40, 50)]
        rng1 = np.random.default_rng(1)
        a1, _ = assign_ages_for_group(rng1, 100, deso_pairs, [], [], "adult", ADULT_RANGE)
        rng2 = np.random.default_rng(2)
        a2, _ = assign_ages_for_group(rng2, 100, deso_pairs, [], [], "adult", ADULT_RANGE)
        self.assertNotEqual(a1, a2)


if __name__ == "__main__":
    unittest.main()
