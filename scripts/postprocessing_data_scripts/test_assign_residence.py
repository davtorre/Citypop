#!/usr/bin/env python3
"""Unit tests for assign_residence.py (PMD-015). Stdlib unittest only --
no pytest, no new deps (geopandas/shapely already ship in
scripts/report_generation/.venv per the brief).

Run with:
    scripts/report_generation/.venv/bin/python3 \\
        scripts/postprocessing_data_scripts/test_assign_residence.py -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_residence import (  # noqa: E402
    build_dwelling_pools, sample_weighted_row, compute_deso_centroids,
    assign_residences, verify_household_consistency, oversubscription_report,
    run, parse_args, SHAPEFILE_CRS,
)


class TestBuildDwellingPools(unittest.TestCase):
    def test_filters_to_dwelling_category_and_excludes_null_deso(self):
        df = pl.DataFrame({
            "building_id": ["d1", "d2", "w1", "d3"],
            "category": ["dwelling", "dwelling", "local_unit", "dwelling"],
            "capacity": [4, 6, 100, 2],
            "lon": [18.0, 18.1, 18.2, 18.3],
            "lat": [59.0, 59.1, 59.2, 59.3],
            "deso": ["0114A0010", "0114A0010", "0114A0010", None],
        })
        pools = build_dwelling_pools(df)
        self.assertIn("0114A0010", pools)
        self.assertEqual(pools["0114A0010"].height, 2)
        # sorted by building_id within the group.
        self.assertEqual(pools["0114A0010"]["building_id"].to_list(), ["d1", "d2"])
        # the null-deso dwelling row (d3) must not appear anywhere.
        all_ids = set()
        for pool in pools.values():
            all_ids.update(pool["building_id"].to_list())
        self.assertNotIn("d3", all_ids)


class TestSampleWeightedRow(unittest.TestCase):
    def test_only_draws_from_given_pool(self):
        pool = pl.DataFrame({"building_id": ["a", "b"], "capacity": [1, 1], "lon": [1.0, 2.0], "lat": [1.0, 2.0]})
        rng = np.random.default_rng(1)
        for _ in range(20):
            row = sample_weighted_row(rng, pool)
            self.assertIn(row["building_id"], ("a", "b"))


class TestComputeDesoCentroids(unittest.TestCase):
    def setUp(self):
        import geopandas as gpd
        from shapely.geometry import Polygon
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.gpkg_path = Path(self.tmpdir) / "deso.gpkg"
        # A small square in SWEREF99 TM (EPSG:3006), roughly central Sweden.
        square = Polygon([(600000, 6580000), (601000, 6580000), (601000, 6581000), (600000, 6581000)])
        gdf = gpd.GeoDataFrame({"desokod": ["TEST0001"]}, geometry=[square], crs=SHAPEFILE_CRS)
        gdf.to_file(self.gpkg_path, driver="GPKG")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_computes_and_reprojects_centroid_within_sweden_bounds(self):
        centroids = compute_deso_centroids(self.gpkg_path, ["TEST0001"])
        lon, lat = centroids["TEST0001"]
        self.assertTrue(10.0 < lon < 24.0, f"lon {lon} outside plausible Sweden bounds")
        self.assertTrue(55.0 < lat < 69.0, f"lat {lat} outside plausible Sweden bounds")

    def test_raises_when_needed_code_missing_from_shapefile(self):
        with self.assertRaises(AssertionError):
            compute_deso_centroids(self.gpkg_path, ["TEST0001", "NOT_PRESENT"])


class TestAssignResidences(unittest.TestCase):
    def test_household_grain_one_draw_per_household_not_per_person(self):
        households = pl.DataFrame({"census_tract_ID": ["0114A0010", "0114A0010"], "household_id": [0, 1]})
        pool = pl.DataFrame({"building_id": ["d1"], "capacity": [10], "lon": [18.0], "lat": [59.0]})
        rng = np.random.default_rng(1)
        result, tiers = assign_residences(rng, households, {"0114A0010": pool}, {})
        self.assertEqual(result.height, 2)  # one row per household, not per person
        self.assertEqual(tiers["deso_dwelling"], 2)
        self.assertEqual(tiers["deso_centroid_fallback"], 0)

    def test_falls_back_to_centroid_when_deso_has_no_dwelling_pool(self):
        households = pl.DataFrame({"census_tract_ID": ["9999Z9999"], "household_id": [0]})
        rng = np.random.default_rng(1)
        result, tiers = assign_residences(rng, households, {}, {"9999Z9999": (18.5, 59.5)})
        self.assertEqual(result["residence_building_id"].to_list(), ["deso_fallback:9999Z9999"])
        self.assertEqual(result["residence_lon"].to_list(), [18.5])
        self.assertEqual(tiers["deso_centroid_fallback"], 1)


class TestVerifyHouseholdConsistency(unittest.TestCase):
    def test_passes_when_all_members_agree(self):
        final = pl.DataFrame({
            "household_id": [0, 0, 1],
            "residence_building_id": ["d1", "d1", "d2"],
            "residence_lon": [18.0, 18.0, 19.0],
            "residence_lat": [59.0, 59.0, 60.0],
            "residence_building_tier": ["deso_dwelling", "deso_dwelling", "deso_dwelling"],
        })
        verify_household_consistency(final)  # should not raise

    def test_raises_when_a_household_disagrees(self):
        final = pl.DataFrame({
            "household_id": [0, 0],
            "residence_building_id": ["d1", "d2"],  # disagreement -- regression to per-person grain
            "residence_lon": [18.0, 18.0],
            "residence_lat": [59.0, 59.0],
            "residence_building_tier": ["deso_dwelling", "deso_dwelling"],
        })
        with self.assertRaises(AssertionError):
            verify_household_consistency(final)


class TestOversubscriptionReport(unittest.TestCase):
    def test_excludes_centroid_fallback_rows(self):
        final = pl.DataFrame({
            "household_id": [0, 1, 2],
            "residence_building_id": ["d1", "d1", "deso_fallback:9999Z9999"],
            "residence_building_tier": ["deso_dwelling", "deso_dwelling", "deso_centroid_fallback"],
        })
        buildings = pl.DataFrame({"building_id": ["d1"], "capacity": [1]})
        report = oversubscription_report(final, buildings, top_n=20)
        self.assertEqual(report["residence_building_id"].to_list(), ["d1"])
        self.assertEqual(report["assigned_household_count"].to_list(), [2])


class TestRunIntegration(unittest.TestCase):
    """Small end-to-end fixture exercising run() directly -- same discipline as
    every prior brief's own integration tests: household-grain correctness,
    row-order reproducibility, idempotent re-run against the script's own
    in-place output."""

    def setUp(self):
        import geopandas as gpd
        from shapely.geometry import Polygon
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.pop_path = Path(self.tmpdir) / "pop.parquet"
        self.buildings_path = Path(self.tmpdir) / "buildings.parquet"
        self.gpkg_path = Path(self.tmpdir) / "deso.gpkg"
        self.out_path = Path(self.tmpdir) / "out.parquet"

        # Two households in a deso WITH dwelling supply, one household in a deso WITHOUT
        # (forcing the centroid fallback).
        pl.DataFrame({
            "census_tract_ID": ["0114A0010", "0114A0010", "0114A0010", "0114A0010", "9999Z9999"],
            "household_id": [0, 0, 1, 1, 2],
            "person_id": [0, 1, 0, 1, 0],
            "age": [35, 40, 30, 32, 50],
        }).write_parquet(self.pop_path)

        pl.DataFrame({
            "building_id": ["d1", "d2", "w1"],
            "category": ["dwelling", "dwelling", "local_unit"],
            "capacity": [4, 6, 100],
            "lon": [18.0, 18.1, 18.2],
            "lat": [59.0, 59.1, 59.2],
            "kommun": ["0114", "0114", "0114"],
            "deso": ["0114A0010", "0114A0010", "0114A0010"],
        }).write_parquet(self.buildings_path)

        square = Polygon([(600000, 6580000), (601000, 6580000), (601000, 6581000), (600000, 6581000)])
        gdf = gpd.GeoDataFrame({"desokod": ["9999Z9999"]}, geometry=[square], crs=SHAPEFILE_CRS)
        gdf.to_file(self.gpkg_path, driver="GPKG")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _args(self):
        argv = [
            "--seed", "1",
            "--population-input", str(self.pop_path),
            "--buildings-parquet", str(self.buildings_path),
            "--deso-shapefile", str(self.gpkg_path),
            "--output", str(self.out_path),
        ]
        return parse_args(argv)

    def test_run_produces_expected_columns_and_row_count(self):
        run(self._args())
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 5)
        for col in ("residence_building_id", "residence_lon", "residence_lat", "residence_building_tier"):
            self.assertIn(col, out.columns)
            self.assertEqual(out.filter(pl.col(col).is_null()).height, 0)
        fallback_row = out.filter(pl.col("census_tract_ID") == "9999Z9999")
        self.assertEqual(fallback_row["residence_building_id"].to_list(), ["deso_fallback:9999Z9999"])
        self.assertEqual(fallback_row["residence_building_tier"].to_list(), ["deso_centroid_fallback"])

    def test_household_members_share_identical_residence(self):
        run(self._args())
        out = pl.read_parquet(self.out_path)
        hh0 = out.filter(pl.col("household_id") == 0)
        self.assertEqual(hh0["residence_building_id"].n_unique(), 1)
        self.assertEqual(hh0["residence_lon"].n_unique(), 1)

    def test_output_row_order_reproducible_across_separate_calls(self):
        run(self._args())
        first = pl.read_parquet(self.out_path)
        run(self._args())
        second = pl.read_parquet(self.out_path)
        self.assertTrue(first.equals(second))

    def test_rerun_against_own_output_does_not_crash_or_duplicate_columns(self):
        run(self._args())
        run(self._args())  # population-input now already carries PMD-015 columns
        out = pl.read_parquet(self.out_path)
        self.assertEqual(out.height, 5)
        self.assertFalse(any(c.endswith("_right") for c in out.columns))


if __name__ == "__main__":
    unittest.main()
