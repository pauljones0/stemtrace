"""End-to-end tests for `stemtrace` CLI (`python -m stemtrace`, `run`, `calibrate`, `bench`) & all outputs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import laspy
import numpy as np
import pyarrow.parquet as pq
from pyproj import CRS, Transformer
import rasterio
import shapely

from stemtrace.io.writers import CSV_COLUMNS
from stemtrace.models.inference import torch_available
from stemtrace.physics.kernels import _load_v11_kernels


REPO_ROOT = Path(__file__).resolve().parents[2]
CQR_CAL_PATH = REPO_ROOT / 'outputs' / 'phase7_v11' / 'normalized_cqr_v11.json'
WEISER_CROP_PATH = REPO_ROOT / 'outputs' / 'phase7_v11' / 'weiser_als_crops_tmp' / 'AcePse_BR08_01.npz'


def _make_synthetic_multitree_cloud(
    origin_x: float = 480000.0,
    origin_y: float = 5400000.0,
    seed: int = 123,
) -> np.ndarray:
    """Create a 3-tree forested point cloud in EPSG:3157 with a steep 30-deg slope and multi-pass GPS rays."""
    rng = np.random.default_rng(seed)
    slope_rad = math.radians(30.0)
    gx, gy = np.meshgrid(np.linspace(-22.0, 22.0, 48), np.linspace(-22.0, 22.0, 48))
    gx = gx.ravel()
    gy = gy.ravel()
    gz = 250.0 + gx * math.tan(slope_rad) + rng.normal(0.0, 0.05, size=len(gx))

    rows: list[list[float]] = []
    for i in range(len(gx)):
        ps = 201.0 if (i % 2 == 0) else 202.0
        t = (5000.0 if ps == 201.0 else 6000.0) + 0.002 * i
        sx_ac = origin_x - 160.0 + 80.0 * (0.002 * i) if ps == 201.0 else origin_x + 70.0
        sy_ac = origin_y - 50.0 if ps == 201.0 else origin_y - 160.0 + 80.0 * (0.002 * i)
        sz_ac = 1400.0
        p0x, p0y, p0z = origin_x + gx[i], origin_y + gy[i], gz[i]
        rows.append([p0x, p0y, p0z, 2.0, 2.0, 2.0, ps, t])
        lam = rng.uniform(0.012, 0.025)
        rows.append([p0x + lam * (sx_ac - p0x), p0y + lam * (sy_ac - p0y), p0z + lam * (sz_ac - p0z), 1.0, 2.0, 1.0, ps, t])

    trees = [
        (0.0, 0.0, 40.0, 3.8),
        (-9.0, 8.0, 34.0, 2.0),
        (10.0, -8.0, 28.0, 0.6),
    ]
    for ti, (au, av, h_m, lean_u) in enumerate(trees):
        root_u = au + lean_u
        root_z = 250.0 + root_u * math.tan(slope_rad)
        apex_z = root_z + h_m
        for k, tv in enumerate(np.linspace(0.05, 0.94, 150)):
            sx = origin_x + au * tv + root_u * (1.0 - tv) + rng.normal(0.0, 0.05)
            sy = origin_y + av + rng.normal(0.0, 0.05)
            sz = root_z + tv * h_m
            rows.append([sx, sy, sz, 1.0, 3.0, 2.0, 201.0 + (k % 2), 5010.0 + ti * 5.0 + 0.002 * k])
        for k in range(280):
            tv = rng.uniform(0.55, 0.998)
            r_max = max(0.25, 2.8 * (1.0 - tv) + 0.25)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rr = rng.uniform(0.0, r_max)
            cx = origin_x + au * tv + root_u * (1.0 - tv) + rr * math.cos(ang)
            cy = origin_y + av + rr * math.sin(ang)
            cz = root_z + tv * h_m
            rows.append([cx, cy, cz, 1.0, 3.0, 1.0, 201.0 + (k % 2), 5011.0 + ti * 5.0 + 0.002 * k])
        rows.append([origin_x + au, origin_y + av, apex_z, 1.0, 2.0, 1.0, 201.0, 5012.0 + ti * 5.0])

    return np.asarray(rows, dtype=np.float64)


def _write_laz(path: Path, pts: np.ndarray, epsg: int = 3157, intensity: np.ndarray | None = None) -> None:
    """Write `(N, 8)` points to compressed `.laz` with standard EPSG CRS VLR."""
    hdr = laspy.LasHeader(point_format=6, version='1.4')
    hdr.offsets = np.floor(np.min(pts[:, :3], axis=0))
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.add_crs(CRS.from_epsg(epsg))
    las = laspy.LasData(hdr)
    las.x = pts[:, 0]
    las.y = pts[:, 1]
    las.z = pts[:, 2]
    las.classification = np.clip(pts[:, 3], 0, 255).astype(np.uint8)
    las.number_of_returns = np.clip(pts[:, 4], 1, 15).astype(np.uint8)
    las.return_number = np.clip(pts[:, 5], 1, 15).astype(np.uint8)
    las.point_source_id = np.clip(pts[:, 6], 0, 65535).astype(np.uint16)
    las.gps_time = pts[:, 7]
    las.intensity = (
        np.clip(intensity, 0, 65535).astype(np.uint16)
        if intensity is not None
        else np.full(len(pts), 100, dtype=np.uint16)
    )
    las.write(str(path))


def _cli_exe() -> list[str]:
    exe = Path(sys.executable).with_name('stemtrace')
    if exe.exists():
        return [str(exe)]
    return [sys.executable, '-m', 'stemtrace']


class StemtraceCliE2ETests(unittest.TestCase):
    def test_01_cpu_env_torch_optional_and_c99_ready(self) -> None:
        _ = torch_available()
        lib = _load_v11_kernels()
        self.assertTrue(hasattr(lib, 'c_march_conical_bl_v11'))

    def test_02_cli_module_bench_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, '-m', 'stemtrace', 'bench', '--seed', '7'],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            self.assertEqual(data['n_cases'], 3)
            self.assertLess(data['mae_m'], 1.5)

    def test_03_cli_calibrate_csv_and_predictions_field_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cal_csv = td / 'cal.csv'
            rng = np.random.default_rng(99)
            rows = []
            for s_regime in (8.0, 22.0, 35.0):
                for _ in range(25):
                    h_true = rng.uniform(25.0, 65.0)
                    sig = rng.uniform(0.35, 1.10)
                    err = rng.normal(0.0, sig * (1.2 + 0.02 * s_regime))
                    rows.append({
                        'y_true': f'{h_true:.3f}',
                        'height_m': f'{h_true + err:.3f}',
                        'sigma_phys_m': f'{sig:.3f}',
                        'slope_deg': f'{s_regime:.1f}',
                    })
            with cal_csv.open('w', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['y_true', 'height_m', 'sigma_phys_m', 'slope_deg'])
                w.writeheader()
                w.writerows(rows)

            out_json = td / 'cqr.json'
            proc = subprocess.run(
                [*_cli_exe(), 'calibrate', str(cal_csv), '--out', str(out_json)],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            cal = json.loads(proc.stdout)
            self.assertEqual(cal['n_cal'], 75)
            self.assertEqual(cal['regime_n'], {'lt15': 25, '15_30': 25, 'ge30': 25})
            self.assertGreaterEqual(cal['emp_coverage'], 0.90)

            # Test --predictions + --field local bias estimation & CQR calibration using real Parquet output
            from stemtrace.io.writers import write_parquet

            synth_trees = [
                {
                    'tree_id': f'T{i:03d}',
                    'height_m': 40.0 + 0.3 * i,
                    'sigma_phys_m': 0.55 + 0.01 * (i % 5),
                    'slope_deg': [8.0, 22.0, 36.0][i % 3],
                    'posterior_height_ci95_m': [39.0 + 0.3 * i, 41.0 + 0.3 * i],
                    'apex_xy': [480000.0 + i, 5400000.0],
                    'root_xy': [480001.0 + i, 5400000.0],
                }
                for i in range(30)
            ]
            pq_path = write_parquet(td / 'trees.parquet', synth_trees, epsg=3157)
            fld_csv = td / 'field.csv'
            with fld_csv.open('w', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['tree_id', 'field_height_m'])
                w.writeheader()
                for tr in synth_trees:
                    noise = float(rng.normal(0.65, 0.35))
                    w.writerow({'tree_id': tr['tree_id'], 'field_height_m': f"{tr['height_m'] + noise:.3f}"})

            local_cal_json = td / 'local_cal.json'
            proc2 = subprocess.run(
                [*_cli_exe(), 'calibrate', '--predictions', str(pq_path), '--field', str(fld_csv), '--out', str(local_cal_json)],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            lcal = json.loads(proc2.stdout)
            self.assertEqual(lcal['n_matched'], 30)
            self.assertGreater(lcal['bias_correction_m'], 0.3)
            self.assertGreaterEqual(lcal['emp_coverage'], 0.90)

    def test_04_cli_run_tile_dir_epochs_candidates_all_deliverables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tile_dir = td / 'tiles_base'
            tile_dir.mkdir()
            ep2_laz = td / 'epoch_2023.laz'
            cand_gj = td / 'candidates.geojson'
            out_dir = td / 'out_full'

            pts1 = _make_synthetic_multitree_cloud(seed=123)
            # Split across 2 files inside a directory to exercise directory tile merging
            _write_laz(tile_dir / 'part_a.laz', pts1[::2], epsg=3157)
            _write_laz(tile_dir / 'part_b.laz', pts1[1::2], epsg=3157)
            pts2 = _make_synthetic_multitree_cloud(seed=456)
            _write_laz(ep2_laz, pts2, epsg=3157)

            # Build WGS84 GeoJSON candidates for the 3 synthetic trees
            tr_wgs = Transformer.from_crs(CRS.from_epsg(3157), CRS.from_epsg(4326), always_xy=True)
            cand_feats = []
            for tid, dx, dy in (('C_Main', 0.0, 0.0), ('C_NorthWest', -9.0, 8.0), ('C_SouthEast', 10.0, -8.0)):
                lon, lat = tr_wgs.transform(480000.0 + dx, 5400000.0 + dy)
                cand_feats.append({
                    'type': 'Feature',
                    'geometry': {'type': 'Point', 'coordinates': [lon, lat]},
                    'properties': {'tree_id': tid},
                })
            cand_gj.write_text(json.dumps({'type': 'FeatureCollection', 'features': cand_feats}), encoding='utf-8')

            cmd = [
                sys.executable, '-m', 'stemtrace', 'run', str(tile_dir),
                '--epochs', str(ep2_laz),
                '--candidates', str(cand_gj),
                '--device', 'cpu',
                '--weights', 'none',
                '--out', str(out_dir),
            ]
            if CQR_CAL_PATH.exists():
                cmd += ['--cqr', str(CQR_CAL_PATH)]
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=True)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary['n_trees'], 3)
            self.assertEqual(summary['n_epochs'], 2)

            expected = (
                'trees.parquet', 'trees.geojson', 'trees_wgs84.geojson',
                'stems_3d.geojson', 'stems_3d.ply', 'trees.gpkg', 'trees.csv',
                'chm.tif', 'dtm.tif', 'dtm_sigma.tif', 'qa_report.html', 'qc_report.html',
            )
            for fname in expected:
                fp = out_dir / fname
                self.assertTrue(fp.exists(), f'Missing {fname}')
                self.assertGreater(fp.stat().st_size, 0, f'Empty {fname}')

            # Verify Parquet table + Bayesian EIG & dual-epoch fusion
            pq_tbl = pq.read_table(str(out_dir / 'trees.parquet'))
            self.assertEqual(pq_tbl.num_rows, 3)
            pq_rows = pq_tbl.to_pylist()
            self.assertIn('bayesian_eig_score', pq_rows[0])
            self.assertIn('p_record_ge95m', pq_rows[0])
            self.assertEqual(pq_rows[0]['n_epochs'], 2)

            # Verify GeoJSON reprojection & rich attributes
            gj = json.loads((out_dir / 'trees.geojson').read_text(encoding='utf-8'))
            self.assertEqual(gj['type'], 'FeatureCollection')
            self.assertEqual(len(gj['features']), 12)
            first_pt = next(f for f in gj['features'] if f['properties']['layer'] == 'apex')
            lon, lat = first_pt['geometry']['coordinates'][:2]
            self.assertTrue(-130.0 < lon < -120.0, f'Unexpected lon={lon}')
            self.assertTrue(45.0 < lat < 55.0, f'Unexpected lat={lat}')
            self.assertIn('h_high_side_m', first_pt['properties'])
            self.assertIn('bayesian_eig_score', first_pt['properties'])

            # Verify 3D stems GeoJSON & PLY
            sgj = json.loads((out_dir / 'stems_3d.geojson').read_text(encoding='utf-8'))
            self.assertEqual(len(sgj['features']), 3)
            self.assertEqual(len(sgj['features'][0]['geometry']['coordinates'][0]), 3)
            ply_txt = (out_dir / 'stems_3d.ply').read_text(encoding='utf-8')
            self.assertTrue(ply_txt.startswith('ply\nformat ascii 1.0\n'))
            self.assertIn('element edge ', ply_txt)

            # Verify GeoPackage 4 layers & CRS 3157
            conn = sqlite3.connect(str(out_dir / 'trees.gpkg'))
            try:
                layers = {r[0]: r[1] for r in conn.execute('SELECT table_name, geometry_type_name FROM gpkg_geometry_columns')}
                self.assertEqual(
                    layers,
                    {'trees_apices': 'POINT', 'trees_bases': 'POINT', 'trees_stems': 'LINESTRING', 'trees_crowns': 'POLYGON'},
                )
                for tbl in layers:
                    blobs = [r[0] for r in conn.execute(f'SELECT geom FROM {tbl}')]
                    self.assertEqual(len(blobs), 3)
                    for b in blobs:
                        env_type = (b[3] >> 1) & 0x07
                        env_bytes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env_type]
                        geom = shapely.from_wkb(bytes(b[8 + env_bytes:]))
                        self.assertTrue(geom.is_valid)
                srs_ids = {r[0] for r in conn.execute('SELECT srs_id FROM gpkg_spatial_ref_sys')}
                self.assertIn(3157, srs_ids)
            finally:
                conn.close()

            # Verify CSV schema
            with (out_dir / 'trees.csv').open('r', encoding='utf-8', newline='') as f:
                rdr = csv.DictReader(f)
                self.assertEqual(rdr.fieldnames, CSV_COLUMNS)
                self.assertEqual(len(list(rdr)), 3)

            # Verify GeoTIFFs
            for tname in ('chm.tif', 'dtm.tif', 'dtm_sigma.tif'):
                with rasterio.open(out_dir / tname) as src:
                    self.assertEqual(src.crs.to_epsg(), 3157)
                    self.assertEqual(src.dtypes, ('float32',))
                    self.assertEqual(src.compression.name.upper(), 'LZW')

            html_txt = (out_dir / 'qc_report.html').read_text(encoding='utf-8')
            self.assertIn('data:image/png;base64,', html_txt)

    def test_05_cli_run_real_weiser_laz_with_apices(self) -> None:
        if not WEISER_CROP_PATH.exists():
            self.skipTest('Local Weiser crop not present')
        with np.load(WEISER_CROP_PATH, allow_pickle=False) as z:
            pts = np.asarray(z['points'], dtype=np.float64)
            inten = np.asarray(z['intensity'], dtype=np.float64)
            apex_xyz = np.asarray(z['apex_xyz'], dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            laz_path = td / 'AcePse_BR08_01.laz'
            apices_csv = td / 'apices.csv'
            out_dir = td / 'out_weiser'
            _write_laz(laz_path, pts, epsg=25832, intensity=inten)
            apices_csv.write_text(
                f'tree_id,x,y,z\nAcePse_BR08_01,{apex_xyz[0]:.3f},{apex_xyz[1]:.3f},{apex_xyz[2]:.3f}\n',
                encoding='utf-8',
            )
            cmd = [
                *_cli_exe(), 'run', str(laz_path),
                '--out', str(out_dir),
                '--apices', str(apices_csv),
                '--tile-size', '120',
                '--buffer', '8',
            ]
            if CQR_CAL_PATH.exists():
                cmd += ['--cqr', str(CQR_CAL_PATH)]
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=True)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary['n_trees'], 1)
            pq_rows = pq.read_table(str(out_dir / 'trees.parquet')).to_pylist()
            self.assertEqual(pq_rows[0]['tree_id'], 'AcePse_BR08_01')
            self.assertGreater(float(pq_rows[0]['height_m']), 20.0)


if __name__ == '__main__':
    unittest.main()
