"""End-to-end tests for `stemtrace v0.2.0` (SylvaPTv3-Lite ONNX CPU without torch, joint multi-epoch volume, and streaming LAS/LAZ parity)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import laspy
import numpy as np
import pyarrow.parquet as pq
from pyproj import CRS, Transformer

from stemtrace.io.las_reader import (
    iter_point_cloud_chunks,
    read_point_cloud,
    read_point_cloud_header_bounds,
    read_point_cloud_tile_bbox,
)
from stemtrace import __version__
from stemtrace.pipeline import default_cqr_json_path, default_lite_onnx_path, run_pipeline


REPO_ROOT = Path(__file__).resolve().parents[2]
WEISER_CROP_PATH = REPO_ROOT / 'outputs' / 'phase7_v11' / 'weiser_als_crops_tmp' / 'AcePse_BR08_01.npz'


def _make_steep_multitree_cloud(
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
    return [str(exe)] if exe.exists() else [sys.executable, '-m', 'stemtrace']


def _write_candidates_geojson(
    path: Path,
    origin_x: float = 480000.0,
    origin_y: float = 5400000.0,
) -> Path:
    """Write WGS84 GeoJSON candidates for the 3 planted synthetic trees."""
    tr_wgs = Transformer.from_crs(CRS.from_epsg(3157), CRS.from_epsg(4326), always_xy=True)
    cand_feats = []
    for tid, dx, dy in (('T_Main', 0.0, 0.0), ('T_NW', -9.0, 8.0), ('T_SE', 10.0, -8.0)):
        lon, lat = tr_wgs.transform(origin_x + dx, origin_y + dy)
        cand_feats.append({
            'type': 'Feature',
            'geometry': {'type': 'Point', 'coordinates': [lon, lat]},
            'properties': {'tree_id': tid},
        })
    path.write_text(json.dumps({'type': 'FeatureCollection', 'features': cand_feats}), encoding='utf-8')
    return path


class StemtraceV02CliE2ETests(unittest.TestCase):
    def test_01_cli_physics_mode_and_no_torch_imported(self) -> None:
        pts = _make_steep_multitree_cloud(seed=101)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            laz_path = td / 'scene_phys.laz'
            cand_gj = _write_candidates_geojson(td / 'candidates.geojson')
            _write_laz(laz_path, pts, epsg=3157)

            out_api = td / 'out_api_phys'
            summary_api = run_pipeline(
                laz_path,
                out_api,
                candidates_path=cand_gj,
                model='physics',
                weights='none',
                device='cpu',
            )
            self.assertEqual(summary_api['version'], __version__)
            self.assertEqual(summary_api['mode_used'], 'physics')
            self.assertNotIn('torch', sys.modules)
            self.assertEqual(summary_api['n_trees'], 3)

            out_cli = td / 'out_cli_phys'
            proc = subprocess.run(
                [
                    *_cli_exe(), 'run', str(laz_path),
                    '--candidates', str(cand_gj),
                    '--model', 'physics',
                    '--weights', 'none',
                    '--out', str(out_cli),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            summary_cli = json.loads(proc.stdout)
            self.assertEqual(summary_cli['mode_used'], 'physics')
            self.assertEqual(summary_cli['n_trees'], 3)
            pq_rows = pq.read_table(str(out_cli / 'trees.parquet')).to_pylist()
            self.assertTrue(all(int(r['ptv3_used']) == 0 for r in pq_rows))

    def test_02_cli_sylva_lite_onnx_cpu_without_torch(self) -> None:
        self.assertTrue(default_lite_onnx_path().exists())
        self.assertTrue(default_cqr_json_path().exists())

        pts = _make_steep_multitree_cloud(seed=202)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            laz_path = td / 'scene_onnx.laz'
            cand_gj = _write_candidates_geojson(td / 'candidates.geojson')
            _write_laz(laz_path, pts, epsg=3157)

            out_api = td / 'out_api_onnx'
            summary_api = run_pipeline(
                laz_path,
                out_api,
                candidates_path=cand_gj,
                model='sylva-lite',
                backend='onnx',
                device='cpu',
                tta_folds=1,
            )
            self.assertNotIn('torch', sys.modules)
            self.assertEqual(summary_api['mode_used'], 'sylva-lite-onnx')
            self.assertTrue(summary_api['cqr_used'])
            self.assertEqual(summary_api['n_trees'], 3)
            pq_rows = pq.read_table(str(out_api / 'trees.parquet')).to_pylist()
            self.assertEqual(len(pq_rows), 3)
            self.assertTrue(any(int(r['ptv3_used']) == 1 for r in pq_rows))
            for r in pq_rows:
                self.assertTrue(float(r['ci95_lo_m']) < float(r['height_m']) < float(r['ci95_hi_m']))

            out_cli = td / 'out_cli_onnx'
            proc = subprocess.run(
                [
                    *_cli_exe(), 'run', str(laz_path),
                    '--candidates', str(cand_gj),
                    '--mode', 'neural',
                    '--backend', 'onnx',
                    '--out', str(out_cli),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            summary_cli = json.loads(proc.stdout)
            self.assertIn(summary_cli['mode_used'], ('sylva-lite-onnx', 'sylva-omni-lite-onnx', 'sylva-omni-v2-onnx', 'sylva-omni-v3-onnx'))
            self.assertEqual(summary_cli['n_trees'], 3)

            if WEISER_CROP_PATH.exists():
                with np.load(WEISER_CROP_PATH, allow_pickle=False) as z:
                    w_pts = np.asarray(z['points'], dtype=np.float64)
                    w_int = np.asarray(z['intensity'], dtype=np.float64)
                    w_apx = np.asarray(z['apex_xyz'], dtype=np.float64)
                w_laz = td / 'AcePse_BR08_01.laz'
                w_csv = td / 'apices.csv'
                w_out = td / 'out_weiser_onnx'
                _write_laz(w_laz, w_pts, epsg=25832, intensity=w_int)
                w_csv.write_text(
                    f'tree_id,x,y,z\nAcePse_BR08_01,{w_apx[0]:.3f},{w_apx[1]:.3f},{w_apx[2]:.3f}\n',
                    encoding='utf-8',
                )
                w_proc = subprocess.run(
                    [
                        *_cli_exe(), 'run', str(w_laz),
                        '--apices', str(w_csv),
                        '--model', 'sylva-lite',
                        '--backend', 'onnx',
                        '--tile-size', '120',
                        '--buffer', '8',
                        '--out', str(w_out),
                    ],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                w_sum = json.loads(w_proc.stdout)
                self.assertEqual(w_sum['mode_used'], 'sylva-lite-onnx')
                w_rows = pq.read_table(str(w_out / 'trees.parquet')).to_pylist()
                self.assertEqual(len(w_rows), 1)
                self.assertEqual(int(w_rows[0]['ptv3_used']), 1)
                self.assertGreater(float(w_rows[0]['height_m']), 20.0)

    def test_03_cli_joint_multiepoch_volume_and_deliverables(self) -> None:
        pts1 = _make_steep_multitree_cloud(seed=123)
        pts2 = _make_steep_multitree_cloud(seed=456)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ep1_laz = td / 'ep1.laz'
            ep2_laz = td / 'ep2.laz'
            cand_gj = _write_candidates_geojson(td / 'candidates.geojson')
            out_dir = td / 'out_joint'

            _write_laz(ep1_laz, pts1, epsg=3157)
            _write_laz(ep2_laz, pts2, epsg=3157)

            proc = subprocess.run(
                [
                    *_cli_exe(), 'run', str(ep1_laz),
                    '--epochs', str(ep2_laz),
                    '--joint-volume',
                    '--candidates', str(cand_gj),
                    '--model', 'sylva-lite',
                    '--backend', 'onnx',
                    '--tile-overlap', '16',
                    '--out', str(out_dir),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertTrue(summary['joint_volume_used'])
            self.assertEqual(summary['mode_used'], 'sylva-lite-onnx')
            self.assertEqual(summary['n_epochs'], 2)
            self.assertEqual(summary['n_trees'], 3)

            expected = (
                'trees.parquet', 'trees.geojson', 'trees_wgs84.geojson',
                'stems_3d.geojson', 'stems_3d.ply', 'trees.gpkg', 'trees.csv',
                'chm.tif', 'dtm.tif', 'dtm_sigma.tif', 'qa_report.html', 'qc_report.html',
            )
            for fname in expected:
                fp = out_dir / fname
                self.assertTrue(fp.exists(), f'Missing {fname}')
                self.assertGreater(fp.stat().st_size, 0, f'Empty {fname}')

            pq_rows = pq.read_table(str(out_dir / 'trees.parquet')).to_pylist()
            self.assertEqual(len(pq_rows), 3)
            self.assertTrue(all(int(r['n_epochs']) == 2 for r in pq_rows))
            self.assertTrue(all(int(r['ptv3_used']) == 1 for r in pq_rows))

    def test_04_streaming_las_chunk_readers_and_cli_parity(self) -> None:
        pts = _make_steep_multitree_cloud(seed=777)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            laz_path = td / 'stream_scene.laz'
            _write_laz(laz_path, pts, epsg=3157)

            hdr = read_point_cloud_header_bounds(laz_path)
            full = read_point_cloud(laz_path)
            self.assertEqual(hdr['n_points'], len(pts))
            self.assertEqual(hdr['epsg'], 3157)

            chunks = list(iter_point_cloud_chunks(laz_path, chunk_size=1200))
            self.assertGreater(len(chunks), 2)
            streamed_pts = np.vstack([c[0] for c in chunks])
            self.assertEqual(len(streamed_pts), full['n_points'])

            bbox = (479988.0, 5399988.0, 480012.0, 5400012.0)
            sub_pc = read_point_cloud_tile_bbox(laz_path, bbox, chunk_size=1200)
            m_full = (
                (full['points'][:, 0] >= bbox[0]) & (full['points'][:, 0] <= bbox[2])
                & (full['points'][:, 1] >= bbox[1]) & (full['points'][:, 1] <= bbox[3])
            )
            self.assertEqual(sub_pc['n_points'], int(m_full.sum()))
            self.assertTrue(np.allclose(sub_pc['points'][:, :3], full['points'][m_full, :3], atol=1e-4))

            out_ram = td / 'out_ram'
            out_stream = td / 'out_stream'
            cand_gj = _write_candidates_geojson(td / 'candidates.geojson')
            proc_ram = subprocess.run(
                [
                    *_cli_exe(), 'run', str(laz_path),
                    '--candidates', str(cand_gj),
                    '--model', 'physics',
                    '--streaming-threshold', '1000000',
                    '--out', str(out_ram),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            proc_stream = subprocess.run(
                [
                    *_cli_exe(), 'run', str(laz_path),
                    '--candidates', str(cand_gj),
                    '--model', 'physics',
                    '--streaming-threshold', '500',
                    '--out', str(out_stream),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            s_ram = json.loads(proc_ram.stdout)
            s_str = json.loads(proc_stream.stdout)
            self.assertFalse(s_ram['streaming_used'])
            self.assertTrue(s_str['streaming_used'])
            self.assertEqual(s_ram['n_trees'], s_str['n_trees'])

            h_ram = sorted(float(r['height_m']) for r in pq.read_table(str(out_ram / 'trees.parquet')).to_pylist())
            h_str = sorted(float(r['height_m']) for r in pq.read_table(str(out_stream / 'trees.parquet')).to_pylist())
            for a, b in zip(h_ram, h_str):
                self.assertAlmostEqual(a, b, delta=0.05)


if __name__ == '__main__':
    unittest.main()
