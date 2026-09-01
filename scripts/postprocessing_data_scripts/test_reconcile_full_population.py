#!/usr/bin/env python3
"""Unit tests for reconcile_full_population.py's Stage 0 identity-minting,
the generic exact-count pairing core (pair_exact), and the household
round-trip check. Stdlib unittest only -- no pytest, no new deps.

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_reconcile_full_population.py -v
"""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconcile_full_population import (  # noqa: E402
    build_stage0, pair_exact, verify_household_roundtrip,
    MEMBER_ID_MULTIPLIER,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)


def make_family_type_df():
    return pl.DataFrame({
        "census_tract_ID": ["T1", "T1", "T2"],
        "household_conf": ["adult_F|adult_M|child_F", "adult_F|senior_M", "adult_M"],
        "family_type": ["12", "42", "50"],
        "assignment_tier": ["exact", "exact", "bootstrap"],
    })


class TestBuildStage0(unittest.TestCase):
    def test_member_slot_count_matches_token_count(self):
        member_slots, households = build_stage0(make_family_type_df())
        # 3 + 2 + 1 = 6 tokens total across the 3 households.
        self.assertEqual(member_slots.height, 6)
        self.assertEqual(households.height, 3)

    def test_household_id_and_person_id_are_dense_and_zero_based(self):
        member_slots, households = build_stage0(make_family_type_df())
        self.assertEqual(sorted(households["household_id"].to_list()), [0, 1, 2])
        for hh_id in households["household_id"].to_list():
            sub = member_slots.filter(pl.col("household_id") == hh_id).sort("person_id")
            self.assertEqual(sub["person_id"].to_list(), list(range(sub.height)))

    def test_member_id_is_collision_free(self):
        member_slots, _ = build_stage0(make_family_type_df())
        self.assertEqual(member_slots["member_id"].n_unique(), member_slots.height)
        # matches the documented formula.
        for row in member_slots.iter_rows(named=True):
            self.assertEqual(row["member_id"], row["household_id"] * MEMBER_ID_MULTIPLIER + row["person_id"])

    def test_agegroup_sex_parsed_correctly(self):
        member_slots, _ = build_stage0(make_family_type_df())
        tokens = set(zip(member_slots["agegroup"].to_list(), member_slots["sex"].to_list()))
        self.assertIn(("adult", "F"), tokens)
        self.assertIn(("child", "F"), tokens)
        self.assertIn(("senior", "M"), tokens)

    def test_family_type_and_tier_carried_per_household(self):
        member_slots, _ = build_stage0(make_family_type_df())
        t1_members = member_slots.filter(pl.col("census_tract_ID") == "T2")
        self.assertEqual(t1_members["family_type"].unique().to_list(), ["50"])
        self.assertEqual(t1_members["family_type_tier"].unique().to_list(), ["bootstrap"])

    def test_deterministic_across_repeated_calls(self):
        df = make_family_type_df()
        a, ah = build_stage0(df)
        b, bh = build_stage0(df)
        self.assertTrue(a.equals(b))
        self.assertTrue(ah.equals(bh))

    def test_shared_household_conf_does_not_fan_out(self):
        # two DIFFERENT households sharing the same household_conf string --
        # the join-then-explode pattern must not cross-multiply rows.
        df = pl.DataFrame({
            "census_tract_ID": ["T1", "T2"],
            "household_conf": ["adult_F|adult_M", "adult_F|adult_M"],
            "family_type": ["12", "12"],
            "assignment_tier": ["exact", "exact"],
        })
        member_slots, households = build_stage0(df)
        self.assertEqual(households.height, 2)
        self.assertEqual(member_slots.height, 4)  # 2 households x 2 tokens each


class TestHouseholdRoundtrip(unittest.TestCase):
    def test_roundtrip_matches_by_construction(self):
        member_slots, households = build_stage0(make_family_type_df())
        # simulate the final table needing only household_id/agegroup/sex.
        mismatches = verify_household_roundtrip(member_slots, households)
        self.assertEqual(mismatches.height, 0)

    def test_roundtrip_catches_a_deliberately_corrupted_token(self):
        member_slots, households = build_stage0(make_family_type_df())
        corrupted = member_slots.with_columns(
            pl.when((pl.col("household_id") == 0) & (pl.col("person_id") == 0))
            .then(pl.lit("senior"))  # was "adult" -- deliberately wrong
            .otherwise(pl.col("agegroup"))
            .alias("agegroup")
        )
        mismatches = verify_household_roundtrip(corrupted, households)
        self.assertEqual(mismatches.height, 1)
        self.assertEqual(mismatches["household_id"].to_list(), [0])


class TestPairExact(unittest.TestCase):
    def test_matching_groups_pair_bijectively(self):
        left = pl.DataFrame({"g": ["a", "a", "b"], "lid": [10, 11, 12]})
        right = pl.DataFrame({"g": ["a", "a", "b"], "rid": [100, 101, 102]})
        rng = np.random.default_rng(1)
        pairs = pair_exact(rng, left, right, ["g"], "lid", "rid", "test-stage")
        self.assertEqual(pairs.height, 3)
        # bijective: every lid paired exactly once, every rid used exactly once.
        self.assertEqual(sorted(pairs["lid"].to_list()), [10, 11, 12])
        self.assertEqual(sorted(pairs["rid"].to_list()), [100, 101, 102])
        # pairing respects group membership: group "b" (lid=12) must pair with rid=102.
        row_b = pairs.filter(pl.col("lid") == 12)
        self.assertEqual(row_b["rid"].to_list(), [102])

    def test_mismatched_group_sizes_raise(self):
        left = pl.DataFrame({"g": ["a", "a"], "lid": [1, 2]})
        right = pl.DataFrame({"g": ["a"], "rid": [100]})
        rng = np.random.default_rng(2)
        with self.assertRaises(AssertionError):
            pair_exact(rng, left, right, ["g"], "lid", "rid", "test-stage")

    def test_group_present_only_on_one_side_raises(self):
        left = pl.DataFrame({"g": ["a", "b"], "lid": [1, 2]})
        right = pl.DataFrame({"g": ["a"], "rid": [100]})
        rng = np.random.default_rng(3)
        with self.assertRaises(AssertionError):
            pair_exact(rng, left, right, ["g"], "lid", "rid", "test-stage")

    def test_reproducible_given_same_seed(self):
        left = pl.DataFrame({"g": ["a"] * 20, "lid": list(range(20))})
        right = pl.DataFrame({"g": ["a"] * 20, "rid": list(range(100, 120))})
        rng1 = np.random.default_rng(42)
        p1 = pair_exact(rng1, left, right, ["g"], "lid", "rid", "s")
        rng2 = np.random.default_rng(42)
        p2 = pair_exact(rng2, left, right, ["g"], "lid", "rid", "s")
        self.assertTrue(p1.equals(p2))


if __name__ == "__main__":
    unittest.main()
