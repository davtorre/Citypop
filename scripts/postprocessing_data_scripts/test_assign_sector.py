#!/usr/bin/env python3
"""Unit tests for assign_sector.py's age_band edge parsing (S1) and tiered
ladder core (S4), plus the "NA"-is-a-literal-string discipline (S1's
implementation caution). Stdlib unittest only -- no pytest, no new deps.

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_assign_sector.py -v
"""
import collections
import sys
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_sector import (            # noqa: E402
    assign_sectors_for_group, parse_age_band_edges, build_pair_maps, SECTOR_VALUES,
)


class TestParseAgeBandEdges(unittest.TestCase):
    def test_15_bin_set_starts_at_15_19(self):
        labels = ["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
                  "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-84", "85+"]
        edges = parse_age_band_edges(labels)
        self.assertEqual(len(edges), 15)
        self.assertEqual(edges["15-19"], (15, 19))
        self.assertNotIn("0-4", edges)
        self.assertNotIn("10-14", edges)

    def test_open_ended_band(self):
        edges = parse_age_band_edges(["85+"])
        self.assertEqual(edges["85+"], (85, float("inf")))

    def test_malformed_label_raises(self):
        with self.assertRaises(ValueError):
            parse_age_band_edges(["bogus"])


class TestNALiteralSurvival(unittest.TestCase):
    """S1's implementation caution: "NA" is a valid sector VALUE, not a
    missing-data marker -- must never become an actual null anywhere in the
    pipeline."""

    def test_na_survives_build_pair_maps_as_a_string_category(self):
        ws_df = pl.DataFrame({
            "geo_level": ["deso", "deso", "kommun"],
            "geo_id": ["0114A0010", "0114A0010", "0114"],
            "age_band": ["15-19", "15-19", "15-19"],
            "sex": ["F", "F", "F"],
            "sector": ["NA", "ms_01", "NA"],
            "count": [7, 3, 10],
        })
        deso_pairs, kommun_pairs, _ = build_pair_maps(ws_df)
        deso_group = deso_pairs[("0114A0010", "15-19", "F")]
        self.assertIn(("NA", 7), deso_group)
        # "NA" must be a real Python str "NA", not a null/None sentinel.
        values = [v for v, _ in deso_group]
        self.assertIn("NA", values)
        self.assertNotIn(None, values)

    def test_na_is_a_valid_domain_member(self):
        self.assertIn("NA", SECTOR_VALUES)
        self.assertEqual(len(SECTOR_VALUES), 7)


class TestTier1And2Deso(unittest.TestCase):
    def test_deso_supply_covers_demand_exactly(self):
        rng = np.random.default_rng(1)
        deso_pairs = [("ms_01", 5), ("NA", 3)]
        sectors, tiers = assign_sectors_for_group(rng, 8, deso_pairs, [], [])
        self.assertEqual(tiers, ["deso_exact"] * 8)
        self.assertEqual(collections.Counter(sectors), {"ms_01": 5, "NA": 3})

    def test_deso_shortfall_splits_exact_and_bootstrap(self):
        rng = np.random.default_rng(2)
        deso_pairs = [("ms_01", 3), ("ms_02", 2)]  # supply_n=5, demand=20
        sectors, tiers = assign_sectors_for_group(rng, 20, deso_pairs, [], [])
        tier_counts = collections.Counter(tiers)
        self.assertEqual(tier_counts["deso_exact"], 5)
        self.assertEqual(tier_counts["deso_bootstrap"], 15)
        self.assertTrue(set(sectors) <= {"ms_01", "ms_02"})

    def test_zero_demand(self):
        rng = np.random.default_rng(3)
        sectors, tiers = assign_sectors_for_group(rng, 0, [("ms_01", 5)], [], [])
        self.assertEqual(sectors, [])
        self.assertEqual(tiers, [])


class TestNonGoalNoEscapeOnPartialDeso(unittest.TestCase):
    def test_partial_deso_never_touches_kommun_pool(self):
        rng = np.random.default_rng(4)
        deso_pairs = [("ms_01", 1)]  # supply_n=1, demand=50
        kommun_pairs = [("ms_06", 1000)]  # should be unreachable
        sectors, tiers = assign_sectors_for_group(rng, 50, deso_pairs, kommun_pairs, [])
        self.assertNotIn("ms_06", sectors)
        self.assertEqual(collections.Counter(tiers)["deso_exact"], 1)
        self.assertEqual(collections.Counter(tiers)["deso_bootstrap"], 49)


class TestTier3Kommun(unittest.TestCase):
    def test_zero_deso_uses_kommun_exact_and_bootstrap(self):
        rng = np.random.default_rng(5)
        kommun_pairs = [("ms_01", 3), ("ms_02", 2)]  # supply_n=5, demand=12
        sectors, tiers = assign_sectors_for_group(rng, 12, [], kommun_pairs, [])
        tier_counts = collections.Counter(tiers)
        self.assertEqual(tier_counts["kommun_exact"], 5)
        self.assertEqual(tier_counts["kommun_bootstrap"], 7)


class TestTier4NationalLoadBearing(unittest.TestCase):
    """Unlike PMD-006/PMD-007, Tier 4 is expected to actually fire on real
    data for this brief (41 groups / 206 people, PMD-008 S2) -- tested here
    the same way as the others, but worth calling out it's not purely
    defensive this time."""

    def test_both_local_levels_empty_uses_national(self):
        rng = np.random.default_rng(6)
        national_pairs = [("ms_05", 900), ("ms_06", 100)]
        sectors, tiers = assign_sectors_for_group(rng, 10, [], [], national_pairs)
        self.assertEqual(tiers, ["national_bootstrap"] * 10)
        self.assertTrue(set(sectors) <= {"ms_05", "ms_06"})


class TestTier5UniformCategorical(unittest.TestCase):
    """7-way categorical draw over SECTOR_VALUES -- its own domain, not
    copied from PMD-006's numeric range or PMD-007's 3-way wording."""

    def test_all_pools_empty_falls_back_to_7way_uniform(self):
        rng = np.random.default_rng(7)
        sectors, tiers = assign_sectors_for_group(
            rng, 700, [], [], [], group_label=("fictitious", "20-24", "F")
        )
        self.assertEqual(tiers, ["uniform_fallback"] * 700)
        self.assertTrue(set(sectors) <= set(SECTOR_VALUES))
        self.assertTrue(all(isinstance(s, str) for s in sectors))
        # with 700 draws over 7 categories, every category should
        # plausibly appear (deterministic-seed regression check).
        self.assertEqual(set(sectors), set(SECTOR_VALUES))


class TestRowOrderAndReproducibility(unittest.TestCase):
    def test_output_length_matches_demand(self):
        rng = np.random.default_rng(8)
        sectors, tiers = assign_sectors_for_group(rng, 37, [("ms_01", 100)], [], [])
        self.assertEqual(len(sectors), 37)
        self.assertEqual(len(tiers), 37)
        self.assertNotIn(None, sectors)
        self.assertNotIn(None, tiers)

    def test_same_seed_same_output(self):
        deso_pairs = [("ms_01", 5), ("ms_02", 3), ("NA", 2)]
        kommun_pairs = [("ms_01", 50)]
        rng1 = np.random.default_rng(42)
        s1, t1 = assign_sectors_for_group(rng1, 25, deso_pairs, kommun_pairs, [])
        rng2 = np.random.default_rng(42)
        s2, t2 = assign_sectors_for_group(rng2, 25, deso_pairs, kommun_pairs, [])
        self.assertEqual(s1, s2)
        self.assertEqual(t1, t2)

    def test_different_seed_can_differ(self):
        deso_pairs = [("ms_01", 50), ("ms_02", 50)]
        rng1 = np.random.default_rng(1)
        s1, _ = assign_sectors_for_group(rng1, 100, deso_pairs, [], [])
        rng2 = np.random.default_rng(2)
        s2, _ = assign_sectors_for_group(rng2, 100, deso_pairs, [], [])
        self.assertNotEqual(s1, s2)


if __name__ == "__main__":
    unittest.main()
