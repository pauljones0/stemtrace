"""Offline demo CLI, bundled scene, deliverable, and interactive QA regression tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pyarrow.parquet as pq

from stemtrace.cli import _build_parser
from stemtrace.demo import DEMO_SCENE_NAME, demo_scene_path
from stemtrace.io.writers import write_qa_html


ROOT = Path(__file__).resolve().parents[2]


class StemtraceDemoCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix='stemtrace_demo_test_')
        cls.out = Path(cls.tmp.name) / 'demo'
        cls.proc = subprocess.run(
            [sys.executable, '-m', 'stemtrace', 'demo', '--out', str(cls.out)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if cls.proc.returncode != 0:
            raise AssertionError(f'Demo failed:\nSTDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}')
        cls.summary = json.loads((cls.out / 'run_summary.json').read_text(encoding='utf-8'))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_01_bundled_scene_is_small_finite_and_local(self) -> None:
        scene = demo_scene_path()
        self.assertEqual(scene.name, DEMO_SCENE_NAME)
        self.assertTrue(scene.is_file())
        self.assertLess(scene.stat().st_size, 400 * 1024)
        with np.load(scene, allow_pickle=False) as data:
            self.assertIn('points', data.files)
            self.assertIn('intensity', data.files)
            self.assertNotIn('crs_wkt', data.files)
            self.assertNotIn('epsg', data.files)
            points = np.asarray(data['points'])
            intensity = np.asarray(data['intensity'])
        self.assertEqual(points.shape, (7800, 8))
        self.assertLessEqual(len(points), 8000)
        self.assertEqual(intensity.shape, (7800,))
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue(np.isfinite(intensity).all())
        self.assertLess(float(np.abs(points[:, :2]).max()), 100.0)

    def test_02_cli_reports_verified_tree_interval_lean_and_rejections(self) -> None:
        self.assertIn('Tallest verified tree:', self.proc.stdout)
        self.assertIn('95% uncertainty interval:', self.proc.stdout)
        self.assertIn('Lean:', self.proc.stdout)
        self.assertIn('Rejected fake-tree structures: 2', self.proc.stdout)
        self.assertIn('The tallest object was rejected as a structure', self.proc.stdout)
        self.assertIn('Synthetic demonstration only', self.proc.stdout)

        summary = self.summary
        self.assertEqual(summary['mode_used'], 'sylva-omni-v2-onnx')
        self.assertEqual(summary['n_points'], 7800)
        self.assertEqual(summary['n_trees'], 2)
        self.assertEqual(summary['n_rejected_structures'], 2)
        self.assertTrue(summary['cqr_used'])
        self.assertTrue(summary['demo_scene']['synthetic'])
        self.assertFalse(summary['demo_scene']['real_world_coordinates'])
        tallest = summary['tallest_verified_tree']
        self.assertIsNotNone(tallest)
        self.assertGreater(float(tallest['height_m']), 35.0)
        self.assertLess(float(tallest['height_m']), 42.0)
        self.assertGreaterEqual(float(tallest['slope_deg']), 30.0)
        ci_lo, ci_hi = map(float, tallest['ci95_m'])
        self.assertLess(ci_lo, float(tallest['height_m']))
        self.assertGreater(ci_hi, float(tallest['height_m']))
        rejected = summary['rejected_structures']
        self.assertEqual({s['class_name'] for s in rejected}, {'Tower', 'Building'})
        self.assertGreater(max(float(s['height_m']) for s in rejected), float(tallest['height_m']))

    def test_03_demo_writes_complete_nonempty_deliverables(self) -> None:
        expected = (
            'trees.parquet', 'trees.geojson', 'trees_wgs84.geojson', 'trees.gpkg', 'trees.csv',
            'stems_3d.geojson', 'stems_3d.ply', 'chm.tif', 'dtm.tif', 'dtm_sigma.tif',
            'rejected_structures.geojson', 'qa_report.html', 'qc_report.html', 'run_summary.json',
        )
        for name in expected:
            path = self.out / name
            self.assertTrue(path.is_file(), f'Missing {name}')
            self.assertGreater(path.stat().st_size, 0, f'Empty {name}')

        rows = pq.read_table(str(self.out / 'trees.parquet')).to_pylist()
        self.assertEqual(len(rows), 2)
        self.assertTrue(any(abs(float(row['lean_deg'])) >= 5.0 for row in rows))
        for row in rows:
            self.assertLess(float(row['ci95_lo_m']), float(row['height_m']))
            self.assertGreater(float(row['ci95_hi_m']), float(row['height_m']))
        rejected = json.loads((self.out / 'rejected_structures.geojson').read_text(encoding='utf-8'))
        self.assertEqual(len(rejected['features']), 2)
        self.assertEqual({f['properties']['class_name'] for f in rejected['features']}, {'Tower', 'Building'})

    def test_04_interactive_qa_is_self_contained_and_has_filters(self) -> None:
        qa = (self.out / 'qa_report.html').read_text(encoding='utf-8')
        qc = (self.out / 'qc_report.html').read_text(encoding='utf-8')
        self.assertEqual(qa, qc)
        self.assertIn('data:image/png;base64,', qa)
        self.assertIn('id="tree-search"', qa)
        self.assertIn('data-filter="steep"', qa)
        self.assertIn('data-filter="lean"', qa)
        self.assertEqual(qa.count('<tr data-tree-row'), 2)
        self.assertIn('Rejected fake-tree structures', qa)
        self.assertIn('<strong>Tower</strong>', qa)
        self.assertIn('<strong>Building</strong>', qa)
        self.assertIn('search.addEventListener', qa)
        self.assertNotIn('<script src=', qa)
        self.assertNotIn('http://', qa)
        self.assertNotIn('https://', qa)

    def test_05_qa_writer_escapes_source_tree_and_structure_text(self) -> None:
        with tempfile.TemporaryDirectory(prefix='stemtrace_qa_escape_') as tmp:
            report = write_qa_html(
                Path(tmp) / 'qa.html',
                [{
                    'tree_id': 'tree"><script>alert(1)</script>',
                    'height_m': 30.0,
                    'posterior_height_ci95_m': [28.0, 32.0],
                    'posterior_height_ci95_width_m': 4.0,
                    'apex_xy': [0.0, 0.0],
                    'root_xy': [0.0, 0.0],
                    'apex_z': 30.0,
                    'root_gz_m': 0.0,
                    'slope_deg': 35.0,
                    'lean_deg': 6.0,
                    'tomography_verdict': 'test<verdict>',
                }],
                source_name='<script>alert(2)</script>',
                runtime_s=0.1,
                n_tiles=1,
                bounds_xy=(-2.0, -2.0, 2.0, 2.0),
                rejected_structures=[{
                    'structure_id': 'struct<script>',
                    'class_name': '<img src=x onerror=alert(3)>',
                    'height_m': 40.0,
                }],
            )
            text = report.read_text(encoding='utf-8')
            self.assertNotIn('<script>alert(1)</script>', text)
            self.assertNotIn('<script>alert(2)</script>', text)
            self.assertNotIn('<img src=x onerror=alert(3)>', text)
            self.assertIn('&lt;script&gt;alert(2)&lt;/script&gt;', text)
            self.assertIn('&lt;img src=x onerror=alert(3)&gt;', text)
            self.assertIn('test&lt;verdict&gt;', text)

    def test_06_existing_cli_commands_and_demo_default_still_parse(self) -> None:
        parser = _build_parser()
        cases = (
            ('run', ['run', 'input.npz', '--out', 'out']),
            ('calibrate', ['calibrate', '--out', 'calibration.json']),
            ('bench', ['bench']),
            ('tallest', ['tallest', 'input.npz']),
            ('scan', ['scan', 'input.npz', '--out', 'out']),
            ('demo', ['demo']),
        )
        for expected, argv in cases:
            with self.subTest(command=expected):
                args = parser.parse_args(argv)
                self.assertEqual(args.command, expected)
                if expected == 'demo':
                    self.assertEqual(args.out, 'stemtrace_demo_output')


if __name__ == '__main__':
    unittest.main()
