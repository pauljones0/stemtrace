"""Offline demo CLI, deterministic scene, deliverable, and interactive QA regression tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

import stemtrace
from stemtrace.cli import _build_parser
from stemtrace.demo import (
    DEFAULT_DEMO_OUT,
    DEMO_EPSG,
    DEMO_SCENE_NAME,
    demo_scene_path,
    run_demo,
)
from stemtrace.io.writers import write_qa_html


ROOT = Path(__file__).resolve().parents[2]


def _cli_exe() -> list[str]:
    executable = Path(sys.executable).with_name('stemtrace')
    return [str(executable)] if executable.exists() else [sys.executable, '-m', 'stemtrace']


def _demo_env() -> dict[str, str]:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*_cli_exe(), *args],
        cwd=cwd,
        env=_demo_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _qa_tree(tree_id: str, height_m: float, lean_deg: float | None = 0.0) -> dict[str, object]:
    return {
        'tree_id': tree_id,
        'height_m': height_m,
        'posterior_height_ci95_m': [height_m - 1.0, height_m + 1.0],
        'posterior_height_ci95_width_m': 2.0,
        'apex_xy': [500000.0, 5000000.0],
        'root_xy': [500000.0, 5000000.0],
        'apex_z': 250.0 + height_m,
        'root_gz_m': 250.0,
        'slope_deg': 32.0,
        'lean_deg': lean_deg,
        'tomography_verdict': 'plumb_consistent_observed',
    }


class StemtraceDemoCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix='stemtrace_demo_test_')
        cls.default_cwd = Path(cls.tmp.name) / 'default_command'
        cls.default_cwd.mkdir()
        cls.out = cls.default_cwd / DEFAULT_DEMO_OUT
        cls.proc = _run_cli(['demo'], cls.default_cwd)
        if cls.proc.returncode != 0:
            raise AssertionError(f'Default demo failed:\nSTDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}')
        cls.summary = json.loads((cls.out / 'run_summary.json').read_text(encoding='utf-8'))

        cls.int8_out = Path(cls.tmp.name) / 'int8_demo'
        cls.int8_proc = _run_cli([
            'demo',
            '--out', str(cls.int8_out),
            '--json',
            '--onnx', str(ROOT / 'stemtrace' / 'weights' / 'sylva_omni_lite_v15_int8.onnx'),
            '--device', 'cpu',
        ], ROOT)
        if cls.int8_proc.returncode != 0:
            raise AssertionError(f'INT8 demo failed:\nSTDOUT:\n{cls.int8_proc.stdout}\nSTDERR:\n{cls.int8_proc.stderr}')
        cls.int8_summary = json.loads(cls.int8_proc.stdout)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_01_scene_is_float64_compact_fictional_utm_and_byte_reproducible(self) -> None:
        scene = demo_scene_path()
        self.assertEqual(scene.name, DEMO_SCENE_NAME)
        self.assertTrue(scene.is_file())
        self.assertLess(scene.stat().st_size, 400 * 1024)
        with np.load(scene, allow_pickle=False) as data:
            self.assertEqual({'points', 'intensity', 'withheld', 'epsg', 'description'}, set(data.files))
            points = np.asarray(data['points'])
            intensity = np.asarray(data['intensity'])
            withheld = np.asarray(data['withheld'])
            self.assertEqual(int(data['epsg'].item()), DEMO_EPSG)
            self.assertIn('synthetic', str(data['description'].item()).lower())
        self.assertEqual(points.dtype, np.float64)
        self.assertEqual(intensity.dtype, np.float64)
        self.assertEqual(points.ndim, 2)
        self.assertEqual(points.shape[1], 8)
        self.assertLessEqual(len(points), 8000)
        self.assertEqual(intensity.shape, (len(points),))
        self.assertEqual(withheld.shape, (len(points),))
        self.assertFalse(withheld.any())
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue(np.isfinite(intensity).all())
        self.assertTrue(np.all(np.abs(points[:, 0] - 500000.0) < 100.0))
        self.assertTrue(np.all(np.abs(points[:, 1] - 5000000.0) < 100.0))

        with tempfile.TemporaryDirectory(prefix='stemtrace_scene_regen_') as tmp:
            regenerated = Path(tmp) / DEMO_SCENE_NAME
            proc = subprocess.run(
                [sys.executable, str(ROOT / 'examples' / 'make_demo_scene.py'), '--out', str(regenerated)],
                cwd=ROOT,
                env=_demo_env(),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(regenerated.read_bytes(), scene.read_bytes())

    def test_02_default_command_recovers_three_trees_and_rejects_both_structures(self) -> None:
        self.assertEqual(self.out, self.default_cwd / 'stemtrace_demo_output')
        self.assertIn('Tallest verified tree:', self.proc.stdout)
        self.assertIn('95% uncertainty interval:', self.proc.stdout)
        self.assertIn('Verified trees: 3', self.proc.stdout)
        self.assertIn('Rejected fake-tree structures: 2', self.proc.stdout)
        self.assertIn('The tallest object was rejected as a structure', self.proc.stdout)
        self.assertIn(f"Runtime: {float(self.summary['runtime_s']):.1f} s (CPU ONNX)", self.proc.stdout)
        self.assertIn('Trees GeoJSON:', self.proc.stdout)
        self.assertIn('trees.geojson', self.proc.stdout)
        self.assertIn('Rejected structures GeoJSON:', self.proc.stdout)
        self.assertIn('rejected_structures.geojson', self.proc.stdout)
        self.assertIn('3D stems PLY:', self.proc.stdout)
        self.assertIn('stems_3d.ply', self.proc.stdout)
        self.assertIn('Next: stemtrace tallest', self.proc.stdout)
        self.assertIn('Synthetic demonstration only', self.proc.stdout)
        self.assertIn('Traits:', self.proc.stdout)

        summary = self.summary
        self.assertEqual(summary['mode_used'], 'sylva-omni-v3-onnx')
        self.assertEqual(summary['device'], 'cpu')
        self.assertEqual(summary['epsg'], DEMO_EPSG)
        self.assertEqual(summary['n_points'], 7673)
        self.assertEqual(summary['n_trees'], 3)
        self.assertEqual(summary['n_rejected_structures'], 2)
        self.assertTrue(summary['cqr_used'])
        self.assertTrue(summary['demo_scene']['synthetic'])
        self.assertFalse(summary['demo_scene']['real_world_coordinates'])
        self.assertFalse(summary['demo_scene']['regenerated_fallback'])
        tallest = summary['tallest_verified_tree']
        self.assertIsNotNone(tallest)
        self.assertGreater(float(tallest['height_m']), 35.0)
        self.assertLess(float(tallest['height_m']), 42.0)
        self.assertLessEqual(abs(float(tallest['lean_deg'])), 3.0)
        self.assertGreaterEqual(float(tallest['slope_deg']), 30.0)
        ci_lo, ci_hi = map(float, tallest['ci95_m'])
        self.assertLess(ci_lo, 38.0)
        self.assertGreater(ci_hi, 38.0)
        rejected = summary['rejected_structures']
        self.assertEqual({s['class_name'] for s in rejected}, {'Tower', 'Building'})
        self.assertGreater(max(float(s['height_m']) for s in rejected), float(tallest['height_m']))
        self.assertGreater(float(tallest['dbh_cm']), 0.0)
        self.assertGreater(float(tallest['crown_eq_diam_m']), 0.0)
        self.assertGreater(float(tallest['agb_kg']), 0.0)

    def test_03_demo_writes_complete_deliverables_and_valid_wgs84(self) -> None:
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
        self.assertEqual(len(rows), 3)
        self.assertTrue(any(abs(float(row['lean_deg'])) >= 6.0 for row in rows))
        for row, planted_height in zip(rows, (38.0, 26.0, 24.0)):
            self.assertLess(float(row['ci95_lo_m']), planted_height)
            self.assertGreater(float(row['ci95_hi_m']), planted_height)
            self.assertLess(float(row['ci95_lo_m']), float(row['height_m']))
            self.assertGreater(float(row['ci95_hi_m']), float(row['height_m']))

        trees_geojson = json.loads((self.out / 'trees.geojson').read_text(encoding='utf-8'))
        self.assertEqual(trees_geojson['crs_source'], f'EPSG:{DEMO_EPSG}')
        for feature in trees_geojson['features']:
            lon, lat = feature['geometry']['coordinates'][:2] if feature['geometry']['type'] == 'Point' else (9.0, 45.15)
            self.assertTrue(-180.0 <= lon <= 180.0)
            self.assertTrue(-90.0 <= lat <= 90.0)
        apex = next(f for f in trees_geojson['features'] if f['properties']['layer'] == 'apex')
        self.assertAlmostEqual(apex['geometry']['coordinates'][0], 9.0, delta=0.02)
        self.assertAlmostEqual(apex['geometry']['coordinates'][1], 45.15, delta=0.02)
        self.assertAlmostEqual(apex['properties']['apex_lon'], apex['geometry']['coordinates'][0], places=6)
        self.assertAlmostEqual(apex['properties']['apex_lat'], apex['geometry']['coordinates'][1], places=6)

        rejected = json.loads((self.out / 'rejected_structures.geojson').read_text(encoding='utf-8'))
        self.assertEqual(len(rejected['features']), 2)
        self.assertEqual({f['properties']['class_name'] for f in rejected['features']}, {'Tower', 'Building'})
        for feature in rejected['features']:
            lon, lat, _height = feature['geometry']['coordinates']
            self.assertAlmostEqual(lon, 9.0, delta=0.02)
            self.assertAlmostEqual(lat, 45.15, delta=0.02)
            self.assertGreater(feature['properties']['top_xyz'][0], 499900.0)

    def test_04_interactive_qa_is_self_contained_and_has_filter_sort_and_legend(self) -> None:
        qa = (self.out / 'qa_report.html').read_text(encoding='utf-8')
        qc = (self.out / 'qc_report.html').read_text(encoding='utf-8')
        self.assertEqual(qa, qc)
        self.assertIn('<title>stemtrace QA Report', qa)
        self.assertIn('data:image/png;base64,', qa)
        self.assertIn('Yellow squares label rejected structures', qa)
        self.assertIn('id="tree-search"', qa)
        self.assertIn('data-filter="steep"', qa)
        self.assertIn('data-filter="lean"', qa)
        self.assertIn('data-sort="height"', qa)
        self.assertIn('const applySort', qa)
        self.assertEqual(qa.count('<tr data-tree-row'), 3)
        self.assertIn('3 of 3 shown', qa)
        self.assertIn('Rejected fake-tree structures', qa)
        self.assertIn('<strong>Tower</strong>', qa)
        self.assertIn('<strong>Building</strong>', qa)
        self.assertIn('DBH', qa)
        self.assertIn('Crown', qa)
        self.assertIn('search.addEventListener', qa)
        self.assertIn('plumb_consistent_observed plumb consistent observed', qa)
        self.assertIn('<span class="assessment-pill">plumb consistent observed</span>', qa)
        self.assertNotIn('<code>plumb_consistent_observed</code>', qa)
        self.assertIn('<th class="numeric" aria-sort="descending"><button class="sort-button" type="button" data-sort="height">', qa)
        self.assertIn("let sortKey = 'height';", qa)
        self.assertIn('let sortAscending = false;', qa)
        self.assertIn('th[aria-sort="ascending"] .sort-button::after { content: " ▲"; }', qa)
        self.assertIn('th[aria-sort="descending"] .sort-button::after { content: " ▼"; }', qa)
        self.assertIn('th.numeric, td.numeric { text-align:right; font-variant-numeric:tabular-nums; }', qa)
        self.assertIn('empty.hidden = rows.length === 0 || visible !== 0;', qa)
        self.assertIn('cross-tile conflicts resolved', qa)
        self.assertNotIn('<script src=', qa)
        self.assertNotIn('http://', qa)
        self.assertNotIn('https://', qa)

    def test_05_qa_writer_escapes_source_tree_and_structure_text(self) -> None:
        with tempfile.TemporaryDirectory(prefix='stemtrace_qa_escape_') as tmp:
            tree = _qa_tree('tree"><script>alert(1)</script>', 30.0, 6.0)
            tree['tomography_verdict'] = 'test<verdict>'
            report = write_qa_html(
                Path(tmp) / 'qa.html',
                [tree],
                source_name='<script>alert(2)</script>',
                runtime_s=0.1,
                n_tiles=1,
                bounds_xy=(499998.0, 4999998.0, 500002.0, 5000002.0),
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

    def test_06_qa_pagination_null_lean_sorted_rejections_and_empty_state(self) -> None:
        trees = [_qa_tree(f'tree_{index:04d}', 20.0 + index * 0.1, None) for index in range(260)]
        structures = [
            {'structure_id': 'low', 'class_name': 'Building', 'height_m': 10.0},
            {'structure_id': 'tall', 'class_name': 'Tower', 'height_m': 60.0, 'n_points': 3212},
            {'structure_id': 'middle', 'class_name': 'Tower', 'height_m': 30.0},
        ]
        with tempfile.TemporaryDirectory(prefix='stemtrace_qa_edges_') as tmp:
            report = write_qa_html(
                Path(tmp) / 'paginated.html',
                trees,
                source_name='synthetic',
                runtime_s=0.1,
                n_tiles=1,
                rejected_structures=structures,
            )
            text = report.read_text(encoding='utf-8')
            self.assertIn('Explore verified trees (Top 250 of 260)', text)
            self.assertIn('250 of 260 shown (top 250 loaded)', text)
            self.assertEqual(text.count('<tr data-tree-row'), 250)
            self.assertIn('data-lean="0.000"', text)
            self.assertLess(text.index('>tall</td>'), text.index('>middle</td>'))
            self.assertLess(text.index('>middle</td>'), text.index('>low</td>'))
            self.assertIn('<td class="numeric">3,212</td>', text)

            empty = write_qa_html(
                Path(tmp) / 'empty.html',
                [],
                source_name='empty synthetic scene',
                runtime_s=0.1,
                n_tiles=1,
                rejected_structures=[],
            ).read_text(encoding='utf-8')
            self.assertIn('0 rejected structures', empty)
            self.assertNotIn('tallest rejected: 0.00 m', empty)
            self.assertIn('0 of 0 shown', empty)
            self.assertIn('empty.hidden = rows.length === 0 || visible !== 0;', empty)

            from matplotlib.axes import Axes

            annotations = []
            original_annotate = Axes.annotate

            def capture_annotate(ax: Axes, *args: object, **kwargs: object) -> object:
                annotations.append((args, kwargs))
                return original_annotate(ax, *args, **kwargs)

            label_structures = [
                {
                    'structure_id': f'structure_{index}',
                    'class_name': 'Tower' if index % 2 else 'Building',
                    'height_m': float(index + 1),
                    'top_xyz': [9.0 if index % 2 else 1.0, 5.0, 20.0],
                }
                for index in range(10)
            ]
            with patch.object(Axes, 'annotate', new=capture_annotate):
                write_qa_html(
                    Path(tmp) / 'annotations.html',
                    [],
                    source_name='annotation test',
                    runtime_s=0.1,
                    n_tiles=1,
                    bounds_xy=(0.0, 0.0, 10.0, 10.0),
                    rejected_structures=label_structures,
                )
            self.assertEqual(len(annotations), 8)
            right = next(kwargs for args, kwargs in annotations if args[1][0] > 5.0)
            left = next(kwargs for args, kwargs in annotations if args[1][0] < 5.0)
            self.assertEqual(right['ha'], 'right')
            self.assertEqual(right['xytext'], (-6, 6))
            self.assertTrue(right['clip_on'])
            self.assertEqual(left['ha'], 'left')
            self.assertEqual(left['xytext'], (6, 6))
            self.assertTrue(all(kwargs['clip_on'] for _args, kwargs in annotations))

    def test_07_existing_commands_demo_flags_public_api_and_gitignore(self) -> None:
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
                    self.assertEqual(args.out, DEFAULT_DEMO_OUT)
                    self.assertFalse(args.json)
                    self.assertIsNone(args.onnx)
                    self.assertEqual(args.device, 'cpu')
        args = parser.parse_args(['demo', '--json', '--onnx', 'model.onnx', '--device', 'auto'])
        self.assertTrue(args.json)
        self.assertEqual(args.onnx, 'model.onnx')
        self.assertEqual(args.device, 'auto')
        self.assertTrue(callable(stemtrace.run_demo))
        self.assertIn('run_demo', stemtrace.__all__)
        self.assertIn('stemtrace_demo_output/', (ROOT / '.gitignore').read_text(encoding='utf-8'))

    def test_08_json_onnx_and_device_options_run_quantized_model(self) -> None:
        self.assertEqual(self.int8_summary['mode_used'], 'sylva-omni-v3-onnx')
        self.assertEqual(self.int8_summary['device'], 'cpu')
        self.assertEqual(self.int8_summary['n_points'], 7673)
        self.assertEqual(self.int8_summary['n_trees'], 3)
        self.assertEqual(self.int8_summary['n_rejected_structures'], 2)
        self.assertEqual(self.int8_summary['demo_scene']['epsg'], DEMO_EPSG)
        self.assertTrue((self.int8_out / 'qa_report.html').is_file())
        self.assertNotIn('stemtrace offline demo', self.int8_proc.stdout)

    def test_09_missing_bundled_scene_uses_temporary_float64_fallback(self) -> None:
        captured: dict[str, Path] = {}

        def fake_scan(scene: str | Path, out_dir: str | Path, **kwargs: object) -> dict[str, object]:
            del out_dir, kwargs
            captured['scene'] = Path(scene)
            with np.load(scene, allow_pickle=False) as data:
                self.assertEqual(data['points'].dtype, np.float64)
                self.assertEqual(int(data['epsg'].item()), DEMO_EPSG)
                n_points = len(data['points'])
            return {
                'n_points': n_points,
                'n_trees': 0,
                'n_rejected_structures': 0,
                'rejected_structures': [],
                'tallest_verified_tree': None,
            }

        with tempfile.TemporaryDirectory(prefix='stemtrace_wheel_fallback_') as tmp:
            with patch('stemtrace.demo.demo_scene_path', side_effect=FileNotFoundError), patch('stemtrace.demo.run_scan_v15', side_effect=fake_scan):
                summary = run_demo(Path(tmp) / 'out')
            self.assertTrue(summary['demo_scene']['regenerated_fallback'])
            self.assertEqual(summary['input_path'], f'generated:{DEMO_SCENE_NAME}')
            self.assertFalse(captured['scene'].exists())
            self.assertTrue((Path(tmp) / 'out' / 'run_summary.json').is_file())


if __name__ == '__main__':
    unittest.main()
