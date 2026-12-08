"""Phase 10 (`v14`) CPU unit tests covering synthetic 10-class structures, dense stand composer, cost ledger & HF guard."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROV = ROOT / 'province_scan'
SCRIPTS = ROOT / 'scripts'
for _p in (ROOT, PROV, SCRIPTS):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cost_ledger_v14 import assert_budget_available, record_cost_event  # noqa: E402
from hf_jobs_v14 import validate_flavor  # noqa: E402
from stemtrace.physics.synthetic_structures_v14 import (  # noqa: E402
    OMNI_CLASSES_V14,
    UNSPLIT_TREE_SEM_V14,
    compose_dense_multilayer_stand_v14,
    inject_synthetic_structures_v14,
    sem10_to_sem9_np,
)


class TestV14Core(unittest.TestCase):
    def test_synthetic_structures_10_class_and_collapse(self) -> None:
        rng = np.random.default_rng(42)
        gx = rng.uniform(-14.0, 14.0, 800)
        gy = rng.uniform(-14.0, 14.0, 800)
        gz = 0.25 * gx + rng.normal(0.0, 0.04, 800)
        tx = rng.uniform(-10.0, 10.0, 1200)
        ty = rng.uniform(-10.0, 10.0, 1200)
        tz = 0.25 * tx + rng.uniform(2.0, 32.0, 1200)
        xyz = np.vstack((np.column_stack((gx, gy, gz)), np.column_stack((tx, ty, tz))))
        sem = np.concatenate((np.zeros(800, dtype=np.int8), np.full(1200, 2, dtype=np.int8)))

        for st in ('wind_turbine', 'tower_crane', 'ski_lift_cable', 'highway_viaduct_bridge', 'semi_truck', 'car'):
            out = inject_synthetic_structures_v14(
                xyz, sem=sem, force_types=(st,), min_height_m=24.0, max_height_m=72.0, rng=np.random.default_rng(99),
            )
            s10 = out['sem']
            self.assertEqual(len(OMNI_CLASSES_V14), 10)
            self.assertTrue(np.all((s10 >= 0) & (s10 <= 9)))
            s9 = sem10_to_sem9_np(s10)
            self.assertTrue(np.all((s9 >= 0) & (s9 <= 8)))
            if st == 'semi_truck':
                self.assertIn(9, s10)
            if st == 'car':
                self.assertIn(8, s10)
            if st == 'wind_turbine':
                self.assertIn(5, s10)

        self.assertEqual(UNSPLIT_TREE_SEM_V14, 10)
        collapsed = sem10_to_sem9_np(np.array([0, 8, 9, UNSPLIT_TREE_SEM_V14], dtype=np.int8))
        self.assertEqual(collapsed.tolist(), [0, 8, 8, 10])

    def test_compose_dense_multilayer_stand(self) -> None:
        rng = np.random.default_rng(123)
        lib = []
        for idx in range(6):
            h = 26.0 if idx < 3 else 8.0
            n_t = 400 if idx < 3 else 180
            z_stem = np.linspace(0.0, h * 0.85, n_t // 3)
            w_xyz = np.column_stack((rng.normal(0.0, 0.14, len(z_stem)), rng.normal(0.0, 0.14, len(z_stem)), z_stem))
            l_z = rng.uniform(0.35 * h, h, n_t - len(z_stem))
            l_xyz = np.column_stack((rng.normal(0.0, 1.8 if idx < 3 else 0.7, len(l_z)), rng.normal(0.0, 1.8 if idx < 3 else 0.7, len(l_z)), l_z))
            xyz_t = np.vstack((w_xyz, l_xyz)).astype(np.float32)
            sem_t = np.concatenate((np.ones(len(w_xyz), dtype=np.int8), np.full(len(l_z), 2, dtype=np.int8)))
            knots = np.linspace(0.0, h, 9)
            spl = np.column_stack((np.zeros(9), np.zeros(9), knots)).astype(np.float32)
            lib.append({
                'xyz': xyz_t,
                'sem': sem_t,
                'base': np.array([0.0, 0.0, 0.0], dtype=np.float32),
                'apex': np.array([0.0, 0.0, h], dtype=np.float32),
                'stem_poly': spl,
                'height_m': h,
            })

        stand = compose_dense_multilayer_stand_v14(
            lib, span_m=28.0, n_overstory=24, n_understory=56, slope_deg=32.0, target_pts=32000, rng=rng,
        )
        self.assertEqual(len(stand['tree_ids']), 80)
        self.assertGreater(len(stand['xyz']), 15000)
        self.assertEqual(stand['stem_polylines'].shape, (80, 9, 3))
        self.assertEqual(int(stand['has_inst_gt']), 1)
        self.assertEqual(int(stand['has_wood_leaf_gt']), 1)

        # Regression test: wood-heavy trees (len(wood) > pts_per_tree) must still retain both wood (1) and leaf (2)
        heavy_lib = []
        for idx in range(2):
            h = 24.0 if idx == 0 else 8.0
            w_xyz = rng.normal(0.0, 0.15, size=(1200, 3)).astype(np.float32)
            w_xyz[:, 2] = np.linspace(0.0, h * 0.8, 1200, dtype=np.float32)
            l_xyz = rng.normal(0.0, 1.2, size=(800, 3)).astype(np.float32)
            l_xyz[:, 2] = rng.uniform(0.4 * h, h, 800).astype(np.float32)
            heavy_lib.append({
                'xyz': np.vstack((w_xyz, l_xyz)),
                'sem': np.concatenate((np.ones(1200, dtype=np.int8), np.full(800, 2, dtype=np.int8))),
                'base': np.zeros(3, dtype=np.float32),
                'apex': np.array([0.0, 0.0, h], dtype=np.float32),
                'stem_poly': np.column_stack((np.zeros(9), np.zeros(9), np.linspace(0.0, h, 9))).astype(np.float32),
                'height_m': h,
            })
        stand_heavy = compose_dense_multilayer_stand_v14(
            heavy_lib, span_m=28.0, n_overstory=20, n_understory=60, slope_deg=20.0, target_pts=24000, rng=rng,
        )
        self.assertIn(1, stand_heavy['sem'])
        self.assertIn(2, stand_heavy['sem'])

    def test_hf_flavor_guard_blocks_blackwell_and_ledger(self) -> None:
        with self.assertRaises(ValueError):
            validate_flavor('rtx-pro-6000')
        validate_flavor('a100-large')
        validate_flavor('h200')
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / 'ledger.json'
            record_cost_event(
                provider='hf_jobs', stage='test', job_name='j1', usd=40.0,
                meta={'HF_TOKEN': 'should_be_stripped', 'flavor': 'a100-large'}, path=lp,
            )
            txt = lp.read_text(encoding='utf-8')
            self.assertNotIn('should_be_stripped', txt)
            with self.assertRaises(RuntimeError):
                assert_budget_available('hf_jobs', 110.0, path=lp)

    def test_sylva_omni_v14_syntax_ast(self) -> None:
        src = (ROOT / 'stemtrace' / 'models' / 'sylva_omni_v14.py').read_text(encoding='utf-8')
        tree = ast.parse(src)
        fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn('build_phys_7ch_np', fn_names)
        self.assertIn('build_phys_7ch_from_npz_v14', fn_names)
        self.assertIn('sem10_logits_to_sem9_probs', fn_names)


if __name__ == '__main__':
    unittest.main()
