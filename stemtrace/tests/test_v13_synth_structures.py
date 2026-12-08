"""Unit tests for Phase 9 (`v13`) synthetic non-tree structure forge and multi-sensor cliff simulator."""

from __future__ import annotations

import unittest

import numpy as np

from stemtrace.physics.synthetic_structures_v13 import (
    OMNI_CLASSES_V13,
    inject_synthetic_structures_v13,
    simulate_multi_sensor_and_cliff_v13,
)


def _make_synthetic_stand(seed: int = 13) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.linspace(-24.0, 24.0, 32), np.linspace(-24.0, 24.0, 32))
    g_xyz = np.column_stack((gx.ravel(), gy.ravel(), 0.25 * gx.ravel() + rng.normal(0.0, 0.04, gx.size)))

    t_xyz, t_sem, t_inst = [], [], []
    centers = [(-13.0, -10.0), (14.0, -11.0), (-12.0, 12.0), (13.0, 13.0)]
    tids = np.array([1, 2, 3, 4], dtype=np.int32)
    bases = np.zeros((4, 3), dtype=np.float64)
    apices = np.zeros((4, 3), dtype=np.float64)
    for k, (tx, ty) in enumerate(centers):
        zb = 0.25 * tx
        h = 26.0 + 3.0 * k
        zz = rng.uniform(0.5, h, 450)
        r = np.where(zz < 0.35 * h, 0.25, 2.8 * (1.0 - zz / (h + 2.0)) + 0.25)
        th = rng.uniform(0.0, 2.0 * np.pi, 450)
        t_xyz.append(np.column_stack((tx + r * np.cos(th), ty + r * np.sin(th), zb + zz)))
        t_sem.append(np.where(zz < 0.35 * h, 1, 2))
        t_inst.append(np.full(450, k + 1, dtype=np.int32))
        bases[k] = [tx, ty, zb]
        apices[k] = [tx, ty, zb + h]

    xyz = np.vstack([g_xyz] + t_xyz)
    sem = np.concatenate([np.zeros(len(g_xyz), dtype=np.int8)] + t_sem)
    inst = np.concatenate([np.full(len(g_xyz), -1, dtype=np.int32)] + t_inst)
    return xyz, sem, inst, tids, bases, apices


class TestV13SynthStructures(unittest.TestCase):
    def test_01_all_fake_tree_structure_classes_valid(self):
        xyz, sem, inst, tids, bases, apices = _make_synthetic_stand(42)
        rng = np.random.default_rng(42)
        res = inject_synthetic_structures_v13(
            xyz, sem=sem, inst=inst, tree_ids=tids, tree_bases=bases, tree_apices=apices,
            force_types=('fire_lookout_tower', 'guyed_radio_mast', 'hv_pylon_powerline', 'building', 'utility_pole_wires', 'vehicle'),
            min_height_m=24.0, max_height_m=58.0, density_scale=0.35, rng=rng,
        )
        self.assertEqual(len(OMNI_CLASSES_V13), 9)
        for cid in (0, 1, 2, 4, 5, 6, 7, 8):
            self.assertGreater(int((res['sem'] == cid).sum()), 0, f'Missing class {OMNI_CLASSES_V13[cid]}')
        self.assertTrue(np.all(res['inst'][res['sem'] >= 4] == -1))
        self.assertTrue(np.all(res['inst'][res['sem'] == 0] == -1))
        self.assertGreaterEqual(len(res['injected_structures']), 6)

    def test_02_multi_sensor_and_height_scaled_cliff_sim(self):
        xyz, sem, inst, tids, bases, apices = _make_synthetic_stand(99)
        polys = np.stack(
            [bases + (apices - bases) * t for t in np.linspace(0.0, 1.0, 9)],
            axis=1,
        )
        rng = np.random.default_rng(99)
        sim = simulate_multi_sensor_and_cliff_v13(
            xyz, sem=sem, inst=inst, tree_ids=tids, tree_bases=bases, tree_apices=apices,
            tree_stem_polylines=polys,
            sensor_mode='als_sparse', slope_deg=42.0, lean_downslope_deg=-9.0, height_scale=2.1, rng=rng,
        )
        heights = sim['tree_apices'][:, 2] - sim['tree_bases'][:, 2]
        self.assertTrue(np.all(heights > 48.0))
        self.assertEqual(sim['tree_stem_polylines'].shape, (4, 9, 3))
        self.assertEqual(sim['points'].shape[1], 8)


if __name__ == '__main__':
    unittest.main()
