"""v3.0.0 (`v15`) end-to-end integration tests: `run_scan_v15`, GIS/HTML outputs, JS syntax, and Class-12 noise veto."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import unittest

import numpy as np
import pyarrow.parquet as pq

from stemtrace import __version__, run_scan_v15, run_tallest_tree
from stemtrace.demo import DEMO_ORIGIN_X, DEMO_ORIGIN_Y, DEMO_SLOPE_DEG, DEMO_Z_BASE, demo_scene_path
from stemtrace.io.writers import CSV_COLUMNS


class TestV15E2E(unittest.TestCase):
    def test_run_scan_v15_and_class12_noise_veto_e2e(self) -> None:
        scene = demo_scene_path()
        with tempfile.TemporaryDirectory(prefix='stemtrace_v15_e2e_') as tmp:
            td = Path(tmp)
            out_dir = td / 'scan_v15_out'
            summary = run_scan_v15(
                scene,
                out_dir,
                device='cpu',
                min_height_m=12.0,
                crop_half_xy_m=22.0,
                min_apex_sep_m=8.0,
                dxy=0.75,
            )
            self.assertEqual(summary['version'], __version__)
            self.assertEqual(__version__, '3.0.0')
            self.assertEqual(summary['n_trees'], 3)
            self.assertEqual(summary['n_rejected_structures'], 2)
            self.assertEqual(summary['noise_veto_flagged_pts'], 0)

            for fname in (
                'trees.parquet', 'trees.csv', 'trees.geojson', 'trees.gpkg',
                'run_summary.json', 'qa_report.html',
            ):
                fp = out_dir / fname
                self.assertTrue(fp.is_file(), f'Missing {fname}')
                self.assertGreater(fp.stat().st_size, 0, f'Empty {fname}')

            pq_rows = pq.read_table(str(out_dir / 'trees.parquet')).to_pylist()
            self.assertEqual(len(pq_rows), 3)
            for row in pq_rows:
                self.assertGreater(float(row['dbh_cm']), 0.0)
                self.assertTrue(math.isfinite(float(row['dbh_cm'])))
                self.assertLessEqual(float(row['dbh_ci95_lo_cm']), float(row['dbh_cm']))
                self.assertLessEqual(float(row['dbh_cm']), float(row['dbh_ci95_hi_cm']))
                self.assertGreater(float(row['crown_eq_diam_m']), 0.0)
                self.assertGreater(float(row['crown_area_m2']), 0.0)
                self.assertGreater(float(row['crown_volume_m3']), 0.0)
                self.assertGreater(float(row['agb_kg']), 0.0)
                self.assertGreater(float(row['carbon_kg']), 0.0)

            with (out_dir / 'trees.csv').open('r', encoding='utf-8', newline='') as f:
                rdr = csv.DictReader(f)
                self.assertEqual(rdr.fieldnames, CSV_COLUMNS)
                csv_rows = list(rdr)
                self.assertEqual(len(csv_rows), 3)
                for crow in csv_rows:
                    self.assertGreater(float(crow['dbh_cm']), 0.0)
                    self.assertGreater(float(crow['agb_kg']), 0.0)

            gj = json.loads((out_dir / 'trees.geojson').read_text(encoding='utf-8'))
            apex_props = next(f['properties'] for f in gj['features'] if f['properties']['layer'] == 'apex')
            for key in ('species_class', 'dbh_cm', 'crown_area_m2', 'agb_kg', 'carbon_kg'):
                self.assertIn(key, apex_props)

            conn = sqlite3.connect(str(out_dir / 'trees.gpkg'))
            try:
                cols = {r[1] for r in conn.execute('PRAGMA table_info(trees_apices)')}
                for key in ('species_class', 'dbh_cm', 'crown_eq_diam_m', 'crown_area_m2', 'agb_kg', 'carbon_kg'):
                    self.assertIn(key, cols)
            finally:
                conn.close()

            qa_txt = (out_dir / 'qa_report.html').read_text(encoding='utf-8')
            for tok in ('data-sort="species"', 'data-sort="dbh"', 'data-sort="crown"', 'data-sort="agb"'):
                self.assertIn(tok, qa_txt)
            m_js = re.search(r'<script>([\s\S]*?)</script>', qa_txt)
            self.assertIsNotNone(m_js)
            assert m_js is not None
            node_bin = shutil.which('node')
            if node_bin:
                js_file = td / 'qa_inline.js'
                js_file.write_text(m_js.group(1), encoding='utf-8')
                proc_js = subprocess.run([node_bin, '--check', str(js_file)], capture_output=True, text=True, check=False)
                self.assertEqual(proc_js.returncode, 0, proc_js.stderr)

            # Inject a 24-pt single-pass ASPRS Class-12 floating aerial blob 32 m above tallest conifer apex
            with np.load(scene, allow_pickle=False) as z:
                pts = np.asarray(z['points'], dtype=np.float64)
                inten = np.asarray(z['intensity'], dtype=np.float64)
                wh = np.asarray(z['withheld'], dtype=bool)
                epsg = int(z['epsg'].item())

            rng = np.random.default_rng(1509)
            n_c12 = 24
            conifer_ax = DEMO_ORIGIN_X - 12.0
            conifer_ay = DEMO_ORIGIN_Y - 6.0
            conifer_root_z = DEMO_Z_BASE + (-12.0 + 1.2) * math.tan(math.radians(DEMO_SLOPE_DEG))
            blob_z0 = conifer_root_z + 38.0 + 32.0
            blob_pts = np.column_stack((
                conifer_ax + rng.normal(0.0, 0.4, n_c12),
                conifer_ay + rng.normal(0.0, 0.4, n_c12),
                np.linspace(blob_z0, blob_z0 + 4.0, n_c12),
                np.full(n_c12, 12.0),
                np.ones(n_c12),
                np.ones(n_c12),
                np.full(n_c12, 401.0),
                np.linspace(9000.00, 9000.04, n_c12),
            ))
            noisy_npz = td / 'noisy_c12_scene.npz'
            np.savez_compressed(
                noisy_npz,
                points=np.vstack((pts, blob_pts)),
                intensity=np.concatenate((inten, np.full(n_c12, 500.0))),
                withheld=np.concatenate((wh, np.zeros(n_c12, dtype=bool))),
                epsg=np.int64(epsg),
            )
            res_tall = run_tallest_tree(
                noisy_npz,
                model='auto',
                backend='onnx',
                detect='panoptic',
                min_height_m=12.0,
                crop_half_xy_m=22.0,
                device='cpu',
            )
            self.assertGreaterEqual(int(res_tall['noise_veto_flagged_pts']), 24)
            self.assertIn('single_pass_class12_floating_noise', res_tall['noise_veto_reasons'])
            self.assertIsNotNone(res_tall['tallest_tree'])
            self.assertGreater(float(res_tall['tallest_tree']['height_m']), 34.0)
            self.assertLess(float(res_tall['tallest_tree']['height_m']), 43.0)


if __name__ == '__main__':
    unittest.main()