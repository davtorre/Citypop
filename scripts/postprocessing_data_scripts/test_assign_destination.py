#!/usr/bin/env python3
"""Unit tests for assign_destination.py (PMD-012). Stdlib unittest only --
no pytest, no new deps.

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_assign_destination.py -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_destination import (  # noqa: E402
    activity_detail_expr, od_key_expr, verify_activity_detail_coverage,
    verify_od_reconciliation, build_od_pools, sample_weighted,
    assign_destination_geo, build_building_pools, assign_buildings,
    oversubscription_report, check_null_deso_buildings_kommun_completeness,
    SCHOOL_LEVELS, run, parse_args,
)


def base_pop_rows():
    return [
        {"activity": "employed", "sector": "ms_01", "age": 30},
        {"activity": "employed", "sector": "NA", "age": 40},
        {"activity": "student", "sector": None, "age": 1},
        {"activity": "student", "sector": None, "age": 5},
        {"activity": "student", "sector": None, "age": 6},
        {"activity": "student", "sector": None, "age": 15},
        {"activity": "student", "sector": None, "age": 16},
        {"activity": "student", "sector": None, "age": 19},
        {"activity": "student", "sector": None, "age": 20},
        {"activity": "student", "sector": None, "age": 60},
        {"activity": "unemployed", "sector": None, "age": 0},
        {"activity": "unemployed", "sector": None, "age": 45},
    ]


class TestActivityDetailExpr(unittest.TestCase):
    def _derive(self, rows):
        df = pl.DataFrame(rows)
        return df.with_columns(activity_detail_expr()).with_columns(od_key_expr())

    def test_employed_sector_category_passes_through(self):
        out = self._derive([{"activity": "employed", "sector": "ms_03", "age": 33}])
        self.assertEqual(out["activity_detail"].to_list(), ["ms_03"])
        self.assertEqual(out["od_key"].to_list(), ["ms_03"])

    def test_employed_unknown_industry(self):
        out = self._derive([{"activity": "employed", "sector": "NA", "age": 33}])
        self.assertEqual(out["activity_detail"].to_list(), ["unknown_industry"])
        self.assertEqual(out["od_key"].to_list(), ["none"])

    def test_student_age_bands(self):
        cases = [(1, "preschool"), (5, "preschool"), (6, "compulsory"), (15, "compulsory"),
                 (16, "upper_secondary"), (19, "upper_secondary"), (20, "higher"), (97, "higher")]
        for age, expected in cases:
            out = self._derive([{"activity": "student", "sector": None, "age": age}])
            self.assertEqual(out["activity_detail"].to_list(), [expected], f"age={age}")
            self.assertEqual(out["od_key"].to_list(), [expected])

    def test_unemployed_is_none(self):
        out = self._derive([{"activity": "unemployed", "sector": None, "age": 45}])
        self.assertEqual(out["activity_detail"].to_list(), ["none"])
        self.assertEqual(out["od_key"].to_list(), ["none"])

    def test_age_zero_student_falls_to_null_not_a_level(self):
        # the contradiction case -- must NOT be silently assigned a level.
        out = self._derive([{"activity": "student", "sector": None, "age": 0}])
        self.assertIsNone(out["activity_detail"].to_list()[0])

    def test_full_table_100pct_coverage(self):
        out = self._derive(base_pop_rows())
        self.assertEqual(out.filter(pl.col("activity_detail").is_null()).height, 0)


class TestVerifyActivityDetailCoverage(unittest.TestCase):
    def test_passes_on_clean_data(self):
        df = pl.DataFrame(base_pop_rows()).with_columns(activity_detail_expr()).with_columns(od_key_expr())
        verify_activity_detail_coverage(df)  # should not raise

    def test_raises_on_null_coverage(self):
        rows = base_pop_rows() + [{"activity": "student", "sector": None, "age": 0}]
        df = pl.DataFrame(rows).with_columns(activity_detail_expr()).with_columns(od_key_expr())
        with self.assertRaises(AssertionError):
            verify_activity_detail_coverage(df)

    def test_raises_on_age0_student_contradiction_directly(self):
        # bypass activity_detail entirely -- the check is on (age, activity) raw columns.
        df = pl.DataFrame([{"activity": "student", "age": 0, "sector": None, "activity_detail": "preschool"}])
        with self.assertRaises(AssertionError):
            verify_activity_detail_coverage(df)


class TestVerifyOdReconciliation(unittest.TestCase):
    def _pop(self, counts):
        rows = []
        for level, n in counts.items():
            rows += [{"activity_detail": level}] * n
        return pl.DataFrame(rows)

    def _od(self, counts):
        return pl.DataFrame([
            {"geo_level": "kommun", "activity": level, "count": n} for level, n in counts.items()
        ])

    def test_passes_within_2x(self):
        pop = self._pop({lvl: 100 for lvl in SCHOOL_LEVELS})
        od = self._od({lvl: 150 for lvl in SCHOOL_LEVELS})
        verify_od_reconciliation(pop, od)  # should not raise

    def test_raises_when_off_by_more_than_2x(self):
        pop = self._pop({lvl: 100 for lvl in SCHOOL_LEVELS})
        od = self._od({lvl: 500 for lvl in SCHOOL_LEVELS})
        with self.assertRaises(AssertionError):
            verify_od_reconciliation(pop, od)

    def test_raises_when_level_missing_from_od(self):
        pop = self._pop({lvl: 100 for lvl in SCHOOL_LEVELS})
        partial = {lvl: 100 for lvl in SCHOOL_LEVELS if lvl != "higher"}
        od = self._od(partial)
        with self.assertRaises(AssertionError):
            verify_od_reconciliation(pop, od)


class TestBuildOdPools(unittest.TestCase):
    def test_deso_and_kommun_and_national_pools(self):
        od = pl.DataFrame({
            "geo_level": ["deso", "deso", "kommun", "kommun"],
            "origin_geo_id": ["0114A0010", "0114A0010", "0114", "0180"],
            "dest_geo_id": ["0180C3680", "0114A0010", "0114", "0180"],
            "activity": ["ms_01", "ms_01", "ms_01", "ms_01"],
            "count": [3, 1, 10, 5],
        })
        deso_pools, kommun_pools, national_pools = build_od_pools(od)
        self.assertIn(("0114A0010", "ms_01"), deso_pools)
        self.assertEqual(deso_pools[("0114A0010", "ms_01")].height, 2)
        self.assertIn(("0114", "ms_01"), kommun_pools)
        self.assertIn(("ms_01",), national_pools)
        # national pool sums count over origin, grouped by dest_geo_id.
        nat = national_pools[("ms_01",)]
        self.assertEqual(sorted(nat["count"].to_list()), [5, 10])


class TestSampleWeighted(unittest.TestCase):
    def test_only_samples_from_given_ids(self):
        rng = np.random.default_rng(1)
        ids = np.array(["a", "b", "c"])
        weights = np.array([1.0, 1.0, 1.0])
        out = sample_weighted(rng, ids, weights, 100)
        self.assertEqual(len(out), 100)
        self.assertTrue(set(out.tolist()) <= {"a", "b", "c"})

    def test_zero_weight_never_sampled(self):
        rng = np.random.default_rng(2)
        ids = np.array(["a", "b"])
        weights = np.array([1.0, 0.0])
        out = sample_weighted(rng, ids, weights, 200)
        self.assertTrue((out == "a").all())

    def test_reproducible_given_same_seed(self):
        ids = np.array(["a", "b", "c", "d"])
        weights = np.array([1.0, 2.0, 3.0, 4.0])
        r1 = sample_weighted(np.random.default_rng(7), ids, weights, 50)
        r2 = sample_weighted(np.random.default_rng(7), ids, weights, 50)
        self.assertTrue((r1 == r2).all())


class TestAssignDestinationGeo(unittest.TestCase):
    def _od(self, rows):
        return pl.DataFrame(rows)

    def test_deso_rung_used_when_available(self):
        demand = pl.DataFrame({
            "_row_id": [0, 1], "census_tract_ID": ["0114A0010", "0114A0010"],
            "kommun_id": ["0114", "0114"], "od_key": ["ms_01", "ms_01"],
        })
        deso_pools = {("0114A0010", "ms_01"): pl.DataFrame({"dest_geo_id": ["X"], "count": [5]})}
        kommun_pools = {}
        national_pools = {}
        rng = np.random.default_rng(1)
        result, tiers = assign_destination_geo(rng, demand, deso_pools, kommun_pools, national_pools)
        self.assertEqual(result.height, 2)
        self.assertTrue((result["activity_detail_tier"] == "deso_od").all())
        self.assertEqual(tiers["deso_od"], 2)

    def test_falls_back_to_kommun_when_deso_empty(self):
        demand = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["0114A0010"],
            "kommun_id": ["0114"], "od_key": ["ms_01"],
        })
        deso_pools = {}
        kommun_pools = {("0114", "ms_01"): pl.DataFrame({"dest_geo_id": ["Y"], "count": [1]})}
        national_pools = {}
        rng = np.random.default_rng(1)
        result, tiers = assign_destination_geo(rng, demand, deso_pools, kommun_pools, national_pools)
        self.assertEqual(result["activity_detail_tier"].to_list(), ["kommun_od"])
        self.assertEqual(result["dest_geo_id"].to_list(), ["Y"])

    def test_falls_back_to_national_when_both_empty(self):
        demand = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["0114A0010"],
            "kommun_id": ["0114"], "od_key": ["ms_01"],
        })
        national_pools = {("ms_01",): pl.DataFrame({"dest_geo_id": ["Z"], "count": [1]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_destination_geo(rng, demand, {}, {}, national_pools)
        self.assertEqual(result["activity_detail_tier"].to_list(), ["national_od_fallback"])

    def test_raises_when_national_pool_also_missing(self):
        demand = pl.DataFrame({
            "_row_id": [0], "census_tract_ID": ["0114A0010"],
            "kommun_id": ["0114"], "od_key": ["ms_01"],
        })
        rng = np.random.default_rng(1)
        with self.assertRaises(AssertionError):
            assign_destination_geo(rng, demand, {}, {}, {})


class TestBuildBuildingPools(unittest.TestCase):
    def _buildings(self):
        return pl.DataFrame({
            "building_id": ["b1", "b2", "b3", "b4"],
            "category": ["local_unit", "school", "local_unit", "dwelling"],
            "subtype": [None, "preschool", None, None],
            "sector": ["ms_01", None, "ms_02", None],
            "capacity": [10, 20, 5, 100],
            "deso": ["0114A0010", "0114A0010", None, "0114A0010"],
            "kommun": ["0114", "0114", "0114", "0114"],
        })

    def test_dwelling_rows_excluded(self):
        deso_pools, kommun_pools, national_pools = build_building_pools(self._buildings())
        all_ids = set()
        for df in national_pools.values():
            all_ids |= set(df["building_id"].to_list())
        self.assertNotIn("b4", all_ids)

    def test_supply_key_unifies_sector_and_subtype(self):
        deso_pools, kommun_pools, national_pools = build_building_pools(self._buildings())
        self.assertIn(("ms_01",), national_pools)
        self.assertIn(("preschool",), national_pools)

    def test_null_deso_row_excluded_from_deso_pool_but_present_in_kommun(self):
        deso_pools, kommun_pools, national_pools = build_building_pools(self._buildings())
        deso_ids = set()
        for df in deso_pools.values():
            deso_ids |= set(df["building_id"].to_list())
        self.assertNotIn("b3", deso_ids)  # null deso
        kommun_ids = set()
        for df in kommun_pools.values():
            kommun_ids |= set(df["building_id"].to_list())
        self.assertIn("b3", kommun_ids)  # still has kommun


class TestAssignBuildings(unittest.TestCase):
    def test_exact_geo_used_when_available(self):
        dest = pl.DataFrame({
            "_row_id": [0], "od_key": ["ms_01"], "dest_geo_id": ["0114A0010"],
            "activity_detail_tier": ["deso_od"],
        })
        deso_pools = {("ms_01", "0114A0010"): pl.DataFrame({"building_id": ["b1"], "capacity": [10]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_buildings(rng, dest, deso_pools, {}, {})
        self.assertEqual(result["building_tier"].to_list(), ["exact_geo"])
        self.assertEqual(result["building_id"].to_list(), ["b1"])

    def test_falls_back_to_kommun_when_deso_geo_empty(self):
        dest = pl.DataFrame({
            "_row_id": [0], "od_key": ["ms_02"], "dest_geo_id": ["0114A0010"],
            "activity_detail_tier": ["deso_od"],
        })
        kommun_pools = {("ms_02", "0114"): pl.DataFrame({"building_id": ["b3"], "capacity": [5]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_buildings(rng, dest, {}, kommun_pools, {})
        self.assertEqual(result["building_tier"].to_list(), ["kommun_fallback"])
        self.assertEqual(tiers["kommun_fallback"], 1)

    def test_kommun_level_destination_falls_back_to_national_when_empty(self):
        dest = pl.DataFrame({
            "_row_id": [0], "od_key": ["higher"], "dest_geo_id": ["0114"],
            "activity_detail_tier": ["kommun_od"],
        })
        national_pools = {("higher",): pl.DataFrame({"building_id": ["b9"], "capacity": [50]})}
        rng = np.random.default_rng(1)
        result, tiers = assign_buildings(rng, dest, {}, {}, national_pools)
        self.assertEqual(result["building_tier"].to_list(), ["national_fallback"])

    def test_raises_when_national_pool_also_missing(self):
        dest = pl.DataFrame({
            "_row_id": [0], "od_key": ["ms_01"], "dest_geo_id": ["0114A0010"],
            "activity_detail_tier": ["deso_od"],
        })
        rng = np.random.default_rng(1)
        with self.assertRaises(AssertionError):
            assign_buildings(rng, dest, {}, {}, {})


class TestOversubscriptionReport(unittest.TestCase):
    def test_ratio_computed_and_sorted_desc(self):
        final = pl.DataFrame({"building_id": ["b1", "b1", "b1", "b2"]})
        buildings = pl.DataFrame({"building_id": ["b1", "b2"], "capacity": [1, 10]})
        report = oversubscription_report(final, buildings, top_n=5)
        self.assertEqual(report["building_id"].to_list()[0], "b1")
        self.assertAlmostEqual(report["ratio"].to_list()[0], 3.0)

    def test_null_building_id_rows_excluded(self):
        final = pl.DataFrame({"building_id": ["b1", None]})
        buildings = pl.DataFrame({"building_id": ["b1"], "capacity": [1]})
        report = oversubscription_report(final, buildings, top_n=5)
        self.assertEqual(report.height, 1)


class TestNullDesoBuildingsKommunCompleteness(unittest.TestCase):
    def test_counts_correct(self):
        buildings = pl.DataFrame({
            "building_id": ["a", "b", "c"],
            "deso": [None, "0114A0010", None],
            "kommun": ["0114", "0114", None],
        })
        null_deso, total, null_both = check_null_deso_buildings_kommun_completeness(buildings)
        self.assertEqual((null_deso, total, null_both), (2, 3, 1))


class TestRunIntegration(unittest.TestCase):
    """Small end-to-end fixture exercising run() directly -- catches the two real bugs
    found while building this script against real data: (1) the final join's row order
    wasn't stable across process runs (byte-for-byte reproducibility requires an explicit
    sort before writing, not just correct values), and (2) re-running against the script's
    own prior output (the in-place --output convention) must not crash on column collision."""

    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.pop_path = Path(self.tmpdir) / "pop.parquet"
        self.od_path = Path(self.tmpdir) / "od.parquet"
        self.buildings_path = Path(self.tmpdir) / "buildings.parquet"
        self.out_path = Path(self.tmpdir) / "out.parquet"

        pl.DataFrame({
            "census_tract_ID": ["0114A0010"] * 6,
            "household_id": [0, 0, 1, 1, 2, 2],
            "person_id": [0, 1, 0, 1, 0, 1],
            "age": [35, 40, 3, 45, 0, 33],
            "family_type": ["1"] * 6,
            "sex": ["M", "F", "M", "F", "M", "F"],
            "activity": ["employed", "employed", "student", "employed", "unemployed", "employed"],
            "sector": ["ms_01", "NA", None, "ms_01", None, "ms_01"],
            "age_tier": ["exact"] * 6,
            "activity_tier": ["exact"] * 6,
            "sector_tier": ["exact"] * 6,
            "family_type_tier": ["exact"] * 6,
        }).write_parquet(self.pop_path)

        pl.DataFrame({
            "geo_level": ["deso"] * 2 + ["kommun"] * 2,
            "origin_geo_id": ["0114A0010", "0114A0010", "0114", "0114"],
            "dest_geo_id": ["0114A0010", "0180C3680", "0114", "0180"],
            "activity": ["ms_01", "preschool", "ms_01", "preschool"],
            "count": [5, 2, 10, 1],  # preschool kommun count matches the fixture's 1 preschooler
        }).write_parquet(self.od_path)

        pl.DataFrame({
            "building_id": ["b1", "b2"],
            "category": ["local_unit", "school"],
            "subtype": [None, "preschool"],
            "sector": ["ms_01", None],
            "capacity": [10, 5],
            "footprint_m2": [100.0, 100.0],
            "lon": [0.0, 0.0], "lat": [0.0, 0.0],
            "kommun": ["0114", "0114"],
            "deso": ["0114A0010", "0114A0010"],
            "source": ["x", "x"],
        }).write_parquet(self.buildings_path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _args(self, **overrides):
        argv = [
            "--seed", "1",
            "--population-input", str(self.pop_path),
            "--od-by-activity-parquet", str(self.od_path),
            "--buildings-parquet", str(self.buildings_path),
            "--output", str(self.out_path),
        ]
        return parse_args(argv)

    def test_run_produces_output_with_expected_columns(self):
        run(self._args())
        out = pl.read_parquet(self.out_path)
        for col in ("activity_detail", "od_key", "dest_geo_id", "building_id", "building_tier"):
            self.assertIn(col, out.columns)
        self.assertEqual(out.height, 6)

    def test_output_row_order_reproducible_across_separate_calls(self):
        run(self._args())
        first = pl.read_parquet(self.out_path)
        run(self._args())  # re-run against its own output (population-input == output)
        second = pl.read_parquet(self.out_path)
        self.assertTrue(first.equals(second))

    def test_rerun_against_own_output_does_not_crash_on_column_collision(self):
        run(self._args())
        # population-input now already carries PMD-012 columns -- must not raise.
        run(self._args())
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 6)
        self.assertFalse(any(c.endswith("_right") for c in out.columns))

    def test_stale_right_suffixed_columns_are_also_dropped_on_reload(self):
        # simulate a population file corrupted by an earlier join collision (a real failure
        # mode hit once while developing this script) -- the idempotency guard must strip
        # these too, not just the plain PMD-012 column names.
        run(self._args())
        corrupted = pl.read_parquet(self.out_path).rename({"dest_geo_id": "dest_geo_id_right"})
        corrupted.write_parquet(self.pop_path)
        run(self._args())  # population-input (self.pop_path) now has the corrupted column name
        out = pl.read_parquet(self.out_path)
        self.assertFalse(any(c.endswith("_right") for c in out.columns))


if __name__ == "__main__":
    unittest.main()
