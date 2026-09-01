#!/usr/bin/env python3
"""Unit tests for assign_family_type.py's tiered assignment core
(PMD-005 S4). Stdlib unittest only -- no pytest, per PMD-005 S0's "do not
pip install anything" and the repo's system Python having neither pandas
nor pyarrow.

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_assign_family_type.py -v
"""
import collections
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_family_type import (       # noqa: E402
    assign_family_types_for_group, family_size_of, UNKNOWN_FAMILY_TYPE,
)


class TestFamilySizeOf(unittest.TestCase):
    def test_single_token(self):
        self.assertEqual(family_size_of("adult_F"), 1)

    def test_multi_token(self):
        self.assertEqual(family_size_of("adult_F|adult_M|child_M"), 3)

    def test_custom_separator(self):
        self.assertEqual(family_size_of("a,b,c", separator=","), 3)


class TestTier1Exact(unittest.TestCase):
    """Supply >= demand: every household should get an exact-tier
    assignment drawn from the supply pool, without replacement."""

    def test_supply_covers_demand_exactly(self):
        rng = np.random.default_rng(1)
        supply_pairs = [("11", 5), ("50", 3)]  # supply_n = 8
        family_types, tiers = assign_family_types_for_group(rng, 8, supply_pairs, [])
        self.assertEqual(tiers, ["exact"] * 8)
        counts = collections.Counter(family_types)
        self.assertEqual(counts, {"11": 5, "50": 3})

    def test_supply_exceeds_demand(self):
        rng = np.random.default_rng(2)
        supply_pairs = [("11", 5), ("50", 3)]  # supply_n = 8, demand = 4
        family_types, tiers = assign_family_types_for_group(rng, 4, supply_pairs, [])
        self.assertEqual(tiers, ["exact"] * 4)
        counts = collections.Counter(family_types)
        # every draw came from the declared pool
        self.assertTrue(set(counts) <= {"11", "50"})
        self.assertEqual(sum(counts.values()), 4)

    def test_zero_demand(self):
        rng = np.random.default_rng(3)
        family_types, tiers = assign_family_types_for_group(rng, 0, [("11", 5)], [])
        self.assertEqual(family_types, [])
        self.assertEqual(tiers, [])


class TestTier2Bootstrap(unittest.TestCase):
    """Supply < demand: min(demand, supply) households get exact-tier
    assignments exhausting the pool; the rest get within-group bootstrap
    draws, weighted by the same group's supply distribution."""

    def test_shortfall_splits_exact_and_bootstrap(self):
        rng = np.random.default_rng(4)
        supply_pairs = [("11", 3), ("50", 2)]  # supply_n = 5, demand = 20
        family_types, tiers = assign_family_types_for_group(rng, 20, supply_pairs, [])
        tier_counts = collections.Counter(tiers)
        self.assertEqual(tier_counts["exact"], 5)
        self.assertEqual(tier_counts["bootstrap"], 15)
        # every assignment (exact or bootstrap) still only uses declared
        # family_types for this group -- Tier 2 must not widen the pool.
        self.assertTrue(set(family_types) <= {"11", "50"})

    def test_bootstrap_never_touches_family_size_pool(self):
        # family_size_pairs deliberately contains a family_type absent from
        # supply_pairs -- if Tier 2 ever leaked into it, this would show up
        # in the output.
        rng = np.random.default_rng(5)
        supply_pairs = [("11", 1)]  # supply_n = 1, demand = 50
        family_size_pairs = [("99", 1000)]  # should be unreachable here
        family_types, tiers = assign_family_types_for_group(
            rng, 50, supply_pairs, family_size_pairs
        )
        self.assertNotIn("99", family_types)
        self.assertEqual(collections.Counter(tiers)["exact"], 1)
        self.assertEqual(collections.Counter(tiers)["bootstrap"], 49)


class TestTier3FamilySizeFallback(unittest.TestCase):
    """Zero supply for this household_conf, but the family-size-pooled
    distribution (across other confs of the same token count) is
    non-empty."""

    def test_zero_supply_uses_family_size_pool(self):
        rng = np.random.default_rng(6)
        family_size_pairs = [("21", 7), ("42", 3)]
        family_types, tiers = assign_family_types_for_group(
            rng, 10, [], family_size_pairs, conf="youth_F|youth_M"
        )
        self.assertEqual(tiers, ["family_size_fallback"] * 10)
        self.assertTrue(set(family_types) <= {"21", "42"})

    def test_family_size_pool_weighting_roughly_matches(self):
        # Large-n sanity check that the draw is actually weighted, not
        # uniform -- not a strict statistical test, just a sanity bound.
        rng = np.random.default_rng(7)
        family_size_pairs = [("11", 900), ("50", 100)]
        family_types, _ = assign_family_types_for_group(rng, 5000, [], family_size_pairs)
        frac_11 = family_types.count("11") / len(family_types)
        self.assertGreater(frac_11, 0.80)
        self.assertLess(frac_11, 0.98)


class TestTier4LastResort(unittest.TestCase):
    """Zero supply AND an empty family-size-pooled distribution -- must not
    crash or silently drop the household."""

    def test_both_pools_empty_falls_back_to_unknown(self):
        rng = np.random.default_rng(8)
        family_types, tiers = assign_family_types_for_group(
            rng, 6, [], [], conf="fictitious_conf_engineered_for_test"
        )
        self.assertEqual(tiers, ["unknown_no_data"] * 6)
        self.assertEqual(family_types, [UNKNOWN_FAMILY_TYPE] * 6)

    def test_mixed_partial_supply_then_both_pools_empty_for_remainder(self):
        # supply covers 2 of 6 households exactly; nothing left to bootstrap
        # from (supply_n > 0 here so this actually still exercises Tier 2,
        # not Tier 4 -- included to pin down the boundary between the two).
        rng = np.random.default_rng(9)
        family_types, tiers = assign_family_types_for_group(rng, 6, [("11", 2)], [])
        self.assertEqual(collections.Counter(tiers), {"exact": 2, "bootstrap": 4})


class TestRowOrderAndReproducibility(unittest.TestCase):
    def test_output_length_matches_demand(self):
        rng = np.random.default_rng(10)
        family_types, tiers = assign_family_types_for_group(rng, 37, [("11", 100)], [])
        self.assertEqual(len(family_types), 37)
        self.assertEqual(len(tiers), 37)
        self.assertNotIn(None, family_types)
        self.assertNotIn(None, tiers)

    def test_same_seed_same_output(self):
        supply_pairs = [("11", 5), ("50", 3), ("42", 2)]
        rng1 = np.random.default_rng(42)
        ft1, tiers1 = assign_family_types_for_group(rng1, 25, supply_pairs, [("50", 1)])
        rng2 = np.random.default_rng(42)
        ft2, tiers2 = assign_family_types_for_group(rng2, 25, supply_pairs, [("50", 1)])
        self.assertEqual(ft1, ft2)
        self.assertEqual(tiers1, tiers2)

    def test_different_seed_can_differ(self):
        supply_pairs = [("11", 50), ("50", 50)]
        rng1 = np.random.default_rng(1)
        ft1, _ = assign_family_types_for_group(rng1, 100, supply_pairs, [])
        rng2 = np.random.default_rng(2)
        ft2, _ = assign_family_types_for_group(rng2, 100, supply_pairs, [])
        self.assertNotEqual(ft1, ft2)


if __name__ == "__main__":
    unittest.main()
