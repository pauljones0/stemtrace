"""End-to-end tests for `stemtrace v1.0.0` (`stemtrace tallest` and `stemtrace scan`) using shipped ONNX."""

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
from pyproj import CRS

from stemtrace import __version__
from stemtrace.models.onnx_runtime import default_cqr_v13_json_path, default_lite_v13_onnx_path
from stemtrace.physics.synthetic_structures_v13 import (
    _apply_als_ray_attributes_to_structs,
    make_building,
    make_fire_lookout_tower,
)
from stemtrace.pipeline import run_tallest_tree


def _cli_exe() -> list[str]:
    exe = Path(sys.executable).with_name('stemtrace')
    return [str(exe)] if exe.exists() else [sys.executable, '-m', 'stemtrace']


def _make_stand_with_taller_lookout_tower(
    origin_x: float = 480000.0,
    origin_y: float = 5400000.0,
    seed: int = 913,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an EPSG:3157 forest stand with a 34m real conifer (west) and a taller 46m lookout tower (east)."""
    rng = np.random.default_rng(seed)
    slope_rad = math.radians(12.0)
    tan_sl = math.tan(slope_rad)
    gx, gy = np.meshgrid(np.linspace(-26.0, 26.0, 48), np.linspace(-26.0, 26.0, 48))
    gx, gy = gx.ravel(), gy.ravel()
    gz = 250.0 + gx * tan_sl + rng.normal(0.0, 0.04, size=len(gx))
    g_xyz = np.column_stack((gx, gy, gz))

    trees = [
        (-14.0, -8.0, 34.0, 1.2),
        (-14.0, 12.0, 25.0, 0.8),
    ]
    tr_xyz_l, tr_sem_l, tr_rn_l, tr_nr_l, tr_int_l = [], [], [], [], []
    for ti, (ax, ay, h_m, lean_u) in enumerate(trees, start=1):
        root_u = ax + lean_u
        root_z = 250.0 + root_u * tan_sl
        apex_z = root_z + h_m

        tv_b = np.linspace(0.02, 0.78, 360)
        bx = ax * tv_b + root_u * (1.0 - tv_b) + rng.normal(0.0, 0.14, size=len(tv_b))
        by = ay + rng.normal(0.0, 0.14, size=len(tv_b))
        bz = root_z + tv_b * h_m
        tr_xyz_l.append(np.column_stack((bx, by, bz)))
        tr_sem_l.append(np.ones(len(tv_b), dtype=np.int8))
        tr_rn_l.append(rng.choice([2.0, 3.0], size=len(tv_b)).astype(np.float32))
        tr_nr_l.append(np.full(len(tv_b), 3.0, dtype=np.float32))
        tr_int_l.append(rng.uniform(0.45, 0.72, size=len(tv_b)).astype(np.float32))

        n_c = 2600 if ti == 1 else 1600
        tv_c = rng.uniform(0.24, 0.996, size=n_c)
        r_max = np.maximum(0.85, 4.6 * np.sin(np.pi * np.clip((tv_c - 0.18) / 0.85, 0.0, 1.0)) + 0.65)
        ang = rng.uniform(0.0, 2.0 * math.pi, size=n_c)
        rr = (rng.uniform(0.10, 1.0, size=n_c) ** 0.65) * r_max
        cx = np.append(ax * tv_c + root_u * (1.0 - tv_c) + rr * np.cos(ang), ax)
        cy = np.append(ay + rr * np.sin(ang), ay)
        cz = np.append(np.minimum(root_z + tv_c * h_m + rng.normal(0.0, 0.25, size=n_c), apex_z), apex_z)
        tr_xyz_l.append(np.column_stack((cx, cy, cz)))
        tr_sem_l.append(np.full(len(cx), 2, dtype=np.int8))
        tr_rn_l.append(np.ones(len(cx), dtype=np.float32))
        tr_nr_l.append(rng.choice([1.0, 2.0, 3.0], size=len(cx)).astype(np.float32))
        tr_int_l.append(rng.uniform(0.32, 0.56, size=len(cx)).astype(np.float32))

    host_xyz = np.vstack([g_xyz] + tr_xyz_l)
    host_sem = np.concatenate([np.zeros(len(g_xyz), dtype=np.int8)] + tr_sem_l)
    host_rn = np.concatenate([np.full(len(g_xyz), 2.0, dtype=np.float32)] + tr_rn_l)
    host_nr = np.concatenate([np.full(len(g_xyz), 2.0, dtype=np.float32)] + tr_nr_l)
    host_int = np.concatenate([rng.uniform(0.18, 0.38, size=len(g_xyz)).astype(np.float32)] + tr_int_l)

    tower = make_fire_lookout_tower(13.0, 9.0, 250.0 + 13.0 * tan_sl, height_m=45.0, density_scale=0.50, rng=rng)
    bldg = make_building(13.0, -11.0, 250.0 + 13.0 * tan_sl, width_x_m=9.0, width_y_m=7.5, wall_h_m=5.5, roof_h_m=3.2, density_scale=0.50, rng=rng)
    s_xyz = np.vstack((tower['xyz'], bldg['xyz']))
    s_sem = np.concatenate((tower['sem'], bldg['sem']))
    is_solid = np.concatenate((np.zeros(len(tower['xyz']), dtype=bool), np.ones(len(bldg['xyz']), dtype=bool)))
    rn_s, nr_s, inten_s, keep_h = _apply_als_ray_attributes_to_structs(
        s_xyz, host_xyz, host_sem, is_solid_footprint_mask=is_solid, scan_angle_deg=12.0, fly_az_rad=0.0, rng=rng,
    )

    all_xyz = np.vstack((host_xyz[keep_h], s_xyz))
    all_sem = np.concatenate((host_sem[keep_h], s_sem))
    all_rn = np.concatenate((host_rn[keep_h], rn_s))
    all_nr = np.concatenate((host_nr[keep_h], nr_s))
    all_int = np.concatenate((host_int[keep_h], inten_s))
    n_pts = len(all_xyz)

    cls_las = np.where(all_sem == 0, 2, np.where(all_sem >= 4, 6, 1)).astype(np.float64)
    rn = np.clip(all_rn.astype(np.float64), 1.0, 4.0)
    nr = np.clip(np.maximum(all_nr.astype(np.float64), rn), 1.0, 4.0)
    ps_id = np.where((np.arange(n_pts) % 2) == 0, 301.0, 302.0)
    gps_t = np.where(ps_id == 301.0, 7000.0, 8000.0) + np.arange(n_pts, dtype=np.float64) * 0.001
    inten = np.clip(all_int.astype(np.float64) * 1000.0, 10.0, 1000.0)

    pts8 = np.column_stack((
        all_xyz[:, 0] + origin_x,
        all_xyz[:, 1] + origin_y,
        all_xyz[:, 2],
        cls_las,
        nr,
        rn,
        ps_id,
        gps_t,
    ))
    return pts8, inten


def _write_laz(path: Path, pts: np.ndarray, inten: np.ndarray, epsg: int = 3157) -> None:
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
    las.intensity = np.clip(inten, 0, 65535).astype(np.uint16)
    las.write(str(path))


class StemtraceV1CliE2ETests(unittest.TestCase):
    def test_01_tallest_and_scan_reject_taller_tower_using_shipped_omni_onnx(self) -> None:
        self.assertTrue(default_lite_v13_onnx_path().exists())
        self.assertTrue(default_cqr_v13_json_path().exists())
        self.assertNotIn('torch', sys.modules)

        pts8, inten = _make_stand_with_taller_lookout_tower(seed=913)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            laz_path = td / 'wui_stand_with_tower.laz'
            _write_laz(laz_path, pts8, inten, epsg=3157)

            # 1) Python API run_tallest_tree (zero PyTorch imported)
            out_api = td / 'out_tallest_api'
            json_api = td / 'tallest_api.json'
            res_api = run_tallest_tree(
                laz_path,
                out_dir=out_api,
                json_out=json_api,
                model='omni',
                backend='onnx',
                detect='panoptic',
                crop_half_xy_m=22.0,
                min_height_m=18.0,
            )
            self.assertNotIn('torch', sys.modules)
            self.assertEqual(res_api['version'], __version__)
            self.assertEqual(res_api['mode_used'], 'sylva-omni-lite-onnx')
            self.assertEqual(res_api['status'], 'verified_tree_found')
            self.assertGreaterEqual(int(res_api['n_rejected_structures']), 1)
            self.assertTrue(res_api['false_tree_prevented'])

            t_best = res_api['tallest_tree']
            self.assertIsNotNone(t_best)
            # Reported tallest tree must correspond to ~34m conifer, NOT 46m+ lookout tower
            self.assertGreater(float(t_best['height_m']), 26.0)
            self.assertLess(float(t_best['height_m']), 40.5)
            self.assertLess(float(t_best['height_m']), float(res_api['max_rejected_structure_height_m']))
            ci_lo, ci_hi = t_best['ci95_m']
            self.assertLess(float(ci_lo), float(t_best['height_m']))
            self.assertGreater(float(ci_hi), float(t_best['height_m']))

            rej_gj = out_api / 'rejected_structures.geojson'
            self.assertTrue(rej_gj.exists())
            rej_fc = json.loads(rej_gj.read_text(encoding='utf-8'))
            self.assertGreaterEqual(len(rej_fc['features']), 1)

            # 2) CLI `stemtrace tallest`
            out_cli_tall = td / 'out_tallest_cli'
            json_cli = td / 'tallest_cli.json'
            proc_t = subprocess.run(
                [
                    *_cli_exe(), 'tallest', str(laz_path),
                    '--out', str(out_cli_tall),
                    '--json-out', str(json_cli),
                    '--model', 'omni',
                    '--backend', 'onnx',
                    '--detect', 'panoptic',
                    '--min-height', '18.0',
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            tall_cli = json.loads(proc_t.stdout)
            self.assertEqual(tall_cli['mode_used'], 'sylva-omni-lite-onnx')
            self.assertEqual(tall_cli['status'], 'verified_tree_found')
            self.assertTrue(tall_cli['false_tree_prevented'])
            self.assertLess(float(tall_cli['tallest_tree']['height_m']), 40.5)
            self.assertTrue(json_cli.exists())
            self.assertTrue((out_cli_tall / 'rejected_structures.geojson').exists())

            # 3) CLI `stemtrace scan`
            out_cli_scan = td / 'out_scan_cli'
            proc_s = subprocess.run(
                [
                    *_cli_exe(), 'scan', str(laz_path),
                    '--out', str(out_cli_scan),
                    '--model', 'omni',
                    '--backend', 'onnx',
                    '--detect', 'panoptic',
                    '--min-height', '18.0',
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            scan_cli = json.loads(proc_s.stdout)
            self.assertEqual(scan_cli['mode_used'], 'sylva-omni-lite-onnx')
            self.assertGreaterEqual(int(scan_cli['n_trees']), 1)
            self.assertGreaterEqual(int(scan_cli['n_rejected_structures']), 1)
            self.assertLess(float(scan_cli['tallest_verified_tree']['height_m']), 40.5)

            for fname in (
                'trees.parquet', 'trees.geojson', 'rejected_structures.geojson',
                'stems_3d.geojson', 'trees.csv', 'chm.tif', 'dtm.tif', 'qa_report.html',
            ):
                fp = out_cli_scan / fname
                self.assertTrue(fp.exists(), f'Missing scan deliverable: {fname}')
                self.assertGreater(fp.stat().st_size, 0, f'Empty scan deliverable: {fname}')

            pq_rows = pq.read_table(str(out_cli_scan / 'trees.parquet')).to_pylist()
            self.assertGreaterEqual(len(pq_rows), 1)
            for row in pq_rows:
                self.assertLess(float(row['height_m']), 40.5)
                self.assertTrue(float(row['ci95_lo_m']) < float(row['height_m']) < float(row['ci95_hi_m']))


if __name__ == '__main__':
    unittest.main()
