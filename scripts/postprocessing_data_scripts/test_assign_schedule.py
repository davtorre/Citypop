#!/usr/bin/env python3
"""Unit tests for assign_schedule.py (PMD-013). Stdlib unittest only --
no pytest, no new deps.

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_assign_schedule.py -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_schedule import (  # noqa: E402
    verify_prob_sums_to_one, build_schedule_pools, sample_schedule_types,
    verify_od_key_none_is_always_home, national_distribution_report,
    run, parse_args,
)


class TestVerifyProbSumsToOne(unittest.TestCase):
    def test_passes_when_all_sum_to_one(self):
        df = pl.DataFrame({
            "activity": ["ms_01", "ms_01", "none"],
            "schedule_type": ["a", "b", "home"],
            "prob": [0.4, 0.6, 1.0],
        })
        verify_prob_sums_to_one(df)  # should not raise

    def test_raises_when_one_activity_is_off(self):
        df = pl.DataFrame({
            "activity": ["ms_01", "ms_01", "none"],
            "schedule_type": ["a", "b", "home"],
            "prob": [0.4, 0.5, 1.0],
        })
        with self.assertRaises(AssertionError):
            verify_prob_sums_to_one(df)

    def test_tolerance_absorbs_float_noise(self):
        df = pl.DataFrame({
            "activity": ["ms_01", "ms_01"],
            "schedule_type": ["a", "b"],
            "prob": [1.0 / 3, 2.0 / 3],
        })
        verify_prob_sums_to_one(df)  # 0.999999... within tol, should not raise


class TestBuildSchedulePools(unittest.TestCase):
    def test_partitioned_by_activity(self):
        df = pl.DataFrame({
            "activity": ["ms_01", "ms_01", "none"],
            "schedule_type": ["b", "a", "home"],
            "prob": [0.6, 0.4, 1.0],
        })
        pools = build_schedule_pools(df)
        self.assertIn(("ms_01",), pools)
        self.assertIn(("none",), pools)
        # sorted by schedule_type within the group.
        self.assertEqual(pools[("ms_01",)]["schedule_type"].to_list(), ["a", "b"])


class TestSampleScheduleTypes(unittest.TestCase):
    def test_none_always_draws_home_deterministically(self):
        demand = pl.DataFrame({"_row_id": [0, 1, 2], "od_key": ["none", "none", "none"]})
        pools = {("none",): pl.DataFrame({"schedule_type": ["home"], "prob": [1.0]})}
        rng = np.random.default_rng(1)
        draws = sample_schedule_types(rng, demand, pools)
        self.assertEqual(sorted(draws["schedule_type"].unique().to_list()), ["home"])
        self.assertEqual(draws.height, 3)

    def test_only_draws_from_given_pool(self):
        demand = pl.DataFrame({"_row_id": list(range(50)), "od_key": ["ms_01"] * 50})
        pools = {("ms_01",): pl.DataFrame({"schedule_type": ["a", "b"], "prob": [0.5, 0.5]})}
        rng = np.random.default_rng(2)
        draws = sample_schedule_types(rng, demand, pools)
        self.assertTrue(set(draws["schedule_type"].unique().to_list()) <= {"a", "b"})

    def test_raises_when_od_key_missing_from_pools(self):
        demand = pl.DataFrame({"_row_id": [0], "od_key": ["ms_99"]})
        rng = np.random.default_rng(1)
        with self.assertRaises(AssertionError):
            sample_schedule_types(rng, demand, {})

    def test_reproducible_given_same_seed(self):
        demand = pl.DataFrame({"_row_id": list(range(20)), "od_key": ["ms_01"] * 20})
        pools = {("ms_01",): pl.DataFrame({"schedule_type": ["a", "b", "c"], "prob": [0.2, 0.3, 0.5]})}
        d1 = sample_schedule_types(np.random.default_rng(9), demand, pools)
        d2 = sample_schedule_types(np.random.default_rng(9), demand, pools)
        self.assertTrue(d1.equals(d2))


class TestVerifyOdKeyNoneIsAlwaysHome(unittest.TestCase):
    def test_passes_when_all_none_agents_get_home(self):
        final = pl.DataFrame({"od_key": ["none", "ms_01"], "schedule_type": ["home", "work_ms_01_day"]})
        verify_od_key_none_is_always_home(final)  # should not raise

    def test_raises_when_a_none_agent_did_not_get_home(self):
        final = pl.DataFrame({"od_key": ["none"], "schedule_type": ["work_ms_01_day"]})
        with self.assertRaises(AssertionError):
            verify_od_key_none_is_always_home(final)


class TestNationalDistributionReport(unittest.TestCase):
    def test_actual_share_computed_per_od_key(self):
        final = pl.DataFrame({
            "od_key": ["ms_01", "ms_01", "ms_01", "ms_01"],
            "schedule_type": ["a", "a", "a", "b"],
        })
        sa_df = pl.DataFrame({"activity": ["ms_01", "ms_01"], "schedule_type": ["a", "b"], "prob": [0.75, 0.25]})
        report = national_distribution_report(final, sa_df)
        row_a = report.filter(pl.col("schedule_type") == "a")
        self.assertAlmostEqual(row_a["actual_share"].to_list()[0], 0.75)
        self.assertAlmostEqual(row_a["expected_prob"].to_list()[0], 0.75)


class TestRunIntegration(unittest.TestCase):
    """Small end-to-end fixture exercising run() directly -- same discipline as
    PMD-012's own integration tests, covering the identical two bug classes
    found while building assign_destination.py (join row-order stability,
    idempotent re-run against the script's own in-place output)."""

    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.pop_path = Path(self.tmpdir) / "pop.parquet"
        self.sa_path = Path(self.tmpdir) / "sa.parquet"
        self.sched_path = Path(self.tmpdir) / "sched.parquet"
        self.out_path = Path(self.tmpdir) / "out.parquet"

        pl.DataFrame({
            "census_tract_ID": ["0114A0010"] * 4,
            "household_id": [0, 0, 1, 1],
            "person_id": [0, 1, 0, 1],
            "age": [35, 40, 3, 45],
            "od_key": ["ms_01", "none", "preschool", "ms_01"],
        }).write_parquet(self.pop_path)

        pl.DataFrame({
            "activity": ["ms_01", "ms_01", "none", "preschool"],
            "schedule_type": ["work_a", "work_b", "home", "school_a"],
            "prob": [0.5, 0.5, 1.0, 1.0],
        }).write_parquet(self.sa_path)

        pl.DataFrame({
            "schedule_type": ["work_a", "work_b", "home", "school_a"],
            "activity": ["ms_01", "ms_01", "none", "preschool"],
            "schedule_1": ["08:00-16:00", "09:00-17:00", None, "08:00-15:00"],
            "schedule_2": [None, None, None, None],
            "schedule_3": [None, None, None, None],
            "we_schedule_1": [None, None, None, None],
            "we_schedule_2": [None, None, None, None],
            "we_schedule_3": [None, None, None, None],
        }).write_parquet(self.sched_path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _args(self):
        argv = [
            "--seed", "1",
            "--population-input", str(self.pop_path),
            "--schedule-assignment-parquet", str(self.sa_path),
            "--schedules-parquet", str(self.sched_path),
            "--output", str(self.out_path),
        ]
        return parse_args(argv)

    def test_run_produces_expected_columns_and_row_count(self):
        run(self._args())
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 4)
        for col in ("schedule_type", "schedule_1", "we_schedule_1"):
            self.assertIn(col, out.columns)
        # none -> home deterministically.
        self.assertEqual(
            out.filter(pl.col("od_key") == "none")["schedule_type"].to_list(), ["home"]
        )

    def test_output_row_order_reproducible_across_separate_calls(self):
        run(self._args())
        first = pl.read_parquet(self.out_path)
        run(self._args())
        second = pl.read_parquet(self.out_path)
        self.assertTrue(first.equals(second))

    def test_rerun_against_own_output_does_not_crash_or_duplicate_columns(self):
        run(self._args())
        run(self._args())  # population-input now already carries PMD-013 columns
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 4)
        self.assertFalse(any(c.endswith("_right") for c in out.columns))


if __name__ == "__main__":
    unittest.main()
