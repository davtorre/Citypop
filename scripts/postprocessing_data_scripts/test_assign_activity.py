#!/usr/bin/env python3
"""Unit tests for assign_activity.py's deterministic pre-filter (PMD-007
S2), age_band edge parsing (S1), and tiered ladder core (S5). Stdlib
unittest only -- no pytest, no new deps (same discipline as
test_assign_family_type.py / test_assign_age.py).

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_assign_activity.py -v
"""
import collections
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_activity import (          # noqa: E402
    assign_activities_for_group, codebook_rule_activity, parse_age_band_edges,
    ACTIVITY_VALUES,
)


class TestCodebookRule(unittest.TestCase):
    def test_age_zero_is_unemployed(self):
        self.assertEqual(codebook_rule_activity(0), "unemployed")

    def test_ages_1_to_18_are_student(self):
        for age in range(1, 19):
            self.assertEqual(codebook_rule_activity(age), "student", f"age={age}")

    def test_age_19_and_up_falls_through_to_ladder(self):
        for age in (19, 25, 64, 105):
            self.assertIsNone(codebook_rule_activity(age), f"age={age}")


class TestParseAgeBandEdges(unittest.TestCase):
    def test_plain_bands(self):
        edges = parse_age_band_edges(["5-9", "10-14"])
        self.assertEqual(edges["5-9"], (5, 9))
        self.assertEqual(edges["10-14"], (10, 14))

    def test_open_ended_band(self):
        edges = parse_age_band_edges(["85+"])
        self.assertEqual(edges["85+"], (85, float("inf")))

    def test_full_18_band_set(self):
        labels = ["0-4", "5-9", "10-14", "15-19", "20-24", "25-29", "30-34", "35-39",
                  "40-44", "45-49", "50-54", "55-59", "60-64", "65-69", "70-74",
                  "75-79", "80-84", "85+"]
        edges = parse_age_band_edges(labels)
        self.assertEqual(len(edges), 18)
        self.assertEqual(edges["0-4"], (0, 4))
        self.assertEqual(edges["85+"][0], 85)

    def test_malformed_label_raises(self):
        with self.assertRaises(ValueError):
            parse_age_band_edges(["not-a-band"])


class TestTier1And2Deso(unittest.TestCase):
    def test_deso_supply_covers_demand_exactly(self):
        rng = np.random.default_rng(1)
        deso_pairs = [("employed", 5), ("student", 3)]
        activities, tiers = assign_activities_for_group(rng, 8, deso_pairs, [], [])
        self.assertEqual(tiers, ["deso_exact"] * 8)
        self.assertEqual(collections.Counter(activities), {"employed": 5, "student": 3})

    def test_deso_shortfall_splits_exact_and_bootstrap(self):
        rng = np.random.default_rng(2)
        deso_pairs = [("employed", 3), ("unemployed", 2)]  # supply_n=5, demand=20
        activities, tiers = assign_activities_for_group(rng, 20, deso_pairs, [], [])
        tier_counts = collections.Counter(tiers)
        self.assertEqual(tier_counts["deso_exact"], 5)
        self.assertEqual(tier_counts["deso_bootstrap"], 15)
        self.assertTrue(set(activities) <= {"employed", "unemployed"})

    def test_zero_demand(self):
        rng = np.random.default_rng(3)
        activities, tiers = assign_activities_for_group(rng, 0, [("employed", 5)], [], [])
        self.assertEqual(activities, [])
        self.assertEqual(tiers, [])


class TestNonGoalNoEscapeOnPartialDeso(unittest.TestCase):
    def test_partial_deso_never_touches_kommun_pool(self):
        rng = np.random.default_rng(4)
        deso_pairs = [("employed", 1)]  # supply_n=1, demand=50
        kommun_pairs = [("student", 1000)]  # should be unreachable
        activities, tiers = assign_activities_for_group(rng, 50, deso_pairs, kommun_pairs, [])
        # deso_pairs never declares "student" -- if Tier 2 ever leaked into
        # kommun_pairs, "student" would show up in the output.
        self.assertNotIn("student", activities)
        self.assertEqual(collections.Counter(tiers)["deso_exact"], 1)
        self.assertEqual(collections.Counter(tiers)["deso_bootstrap"], 49)


class TestTier3Kommun(unittest.TestCase):
    def test_zero_deso_uses_kommun_exact_and_bootstrap(self):
        rng = np.random.default_rng(5)
        kommun_pairs = [("employed", 3), ("unemployed", 2)]  # supply_n=5, demand=12
        activities, tiers = assign_activities_for_group(rng, 12, [], kommun_pairs, [])
        tier_counts = collections.Counter(tiers)
        self.assertEqual(tier_counts["kommun_exact"], 5)
        self.assertEqual(tier_counts["kommun_bootstrap"], 7)
        self.assertTrue(set(activities) <= {"employed", "unemployed"})


class TestTier4National(unittest.TestCase):
    def test_both_local_levels_empty_uses_national(self):
        rng = np.random.default_rng(6)
        national_pairs = [("employed", 900), ("student", 100)]
        activities, tiers = assign_activities_for_group(rng, 10, [], [], national_pairs)
        self.assertEqual(tiers, ["national_bootstrap"] * 10)
        self.assertTrue(set(activities) <= {"employed", "student"})


class TestTier5UniformCategorical(unittest.TestCase):
    """PMD-007's Tier 5 must be a categorical draw over the 3 activity
    values, NOT a numeric range like PMD-006's Tier 5."""

    def test_all_pools_empty_falls_back_to_categorical_uniform(self):
        rng = np.random.default_rng(7)
        activities, tiers = assign_activities_for_group(
            rng, 300, [], [], [], group_label=("fictitious", "20-24", "F")
        )
        self.assertEqual(tiers, ["uniform_fallback"] * 300)
        self.assertTrue(set(activities) <= set(ACTIVITY_VALUES))
        # every value is an activity string, never a number.
        self.assertTrue(all(isinstance(a, str) for a in activities))
        # with 300 draws over 3 categories, every category should plausibly
        # appear at least once (deterministic-seed regression check).
        self.assertEqual(set(activities), set(ACTIVITY_VALUES))

    def test_uniform_is_roughly_even_across_three_categories(self):
        rng = np.random.default_rng(8)
        activities, _ = assign_activities_for_group(rng, 6000, [], [], [])
        counts = collections.Counter(activities)
        for v in ACTIVITY_VALUES:
            frac = counts[v] / 6000
            self.assertGreater(frac, 0.28)
            self.assertLess(frac, 0.38)


class TestRowOrderAndReproducibility(unittest.TestCase):
    def test_output_length_matches_demand(self):
        rng = np.random.default_rng(9)
        activities, tiers = assign_activities_for_group(rng, 37, [("employed", 100)], [], [])
        self.assertEqual(len(activities), 37)
        self.assertEqual(len(tiers), 37)
        self.assertNotIn(None, activities)
        self.assertNotIn(None, tiers)

    def test_same_seed_same_output(self):
        deso_pairs = [("employed", 5), ("unemployed", 3), ("student", 2)]
        kommun_pairs = [("employed", 50)]
        rng1 = np.random.default_rng(42)
        a1, t1 = assign_activities_for_group(rng1, 25, deso_pairs, kommun_pairs, [])
        rng2 = np.random.default_rng(42)
        a2, t2 = assign_activities_for_group(rng2, 25, deso_pairs, kommun_pairs, [])
        self.assertEqual(a1, a2)
        self.assertEqual(t1, t2)

    def test_different_seed_can_differ(self):
        deso_pairs = [("employed", 50), ("unemployed", 50)]
        rng1 = np.random.default_rng(1)
        a1, _ = assign_activities_for_group(rng1, 100, deso_pairs, [], [])
        rng2 = np.random.default_rng(2)
        a2, _ = assign_activities_for_group(rng2, 100, deso_pairs, [], [])
        self.assertNotEqual(a1, a2)


if __name__ == "__main__":
    unittest.main()
