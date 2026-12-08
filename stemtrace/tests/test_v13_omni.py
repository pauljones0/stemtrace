"""Unit tests for shipped `SylvaOmni-Lite` static ONNX opset-17 runtime (no PyTorch dependency)."""

from __future__ import annotations

import sys
import unittest

import numpy as np

from stemtrace.models.inference import cluster_panoptic_lite_v13, predict_omni_tile
from stemtrace.models.onnx_runtime import (
    SylvaOmniLiteOnnxRunner,
    default_lite_v13_onnx_path,
    pack_onnx_feed_dict_v13,
)
from stemtrace.physics.synthetic_structures_v13 import inject_synthetic_structures_v13


def _build_norm_phys_flags(
    n: int,
    rn: np.ndarray | None = None,
    nr: np.ndarray | None = None,
    inten_pct: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    has_r = 1.0 if (nr is not None and float(np.max(nr)) > 1.01) else 0.0
    if has_r > 0.5 and rn is not None and nr is not None:
        nr_f = np.maximum(nr.astype(np.float32), 1.0)
        rn_f = np.clip(rn.astype(np.float32), 1.0, nr_f)
    else:
        rn_f = np.ones(n, dtype=np.float32)
        nr_f = np.ones(n, dtype=np.float32)
    has_i = 1.0 if (inten_pct is not None and float(np.ptp(inten_pct)) > 1e-4) else 0.0
    ip = (
        np.clip(inten_pct.astype(np.float32), 0.0, 1.0)
        if (has_i > 0.5 and inten_pct is not None)
        else np.full(n, 0.5, dtype=np.float32)
    )
    phys = np.column_stack((
        np.clip(rn_f / nr_f, 0.0, 1.0),
        np.clip(nr_f / 6.0, 0.0, 1.0),
        (rn_f >= nr_f).astype(np.float32),
        ip,
        np.full(n, 0.5, dtype=np.float32),
        np.zeros(n, dtype=np.float32),
        (rn_f <= 1.01).astype(np.float32),
    )).astype(np.float32)
    return phys, np.array([has_r, has_i], dtype=np.float32)


def _make_conifer_stand_with_structures(seed: int = 313) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.linspace(-24.0, 24.0, 38), np.linspace(-24.0, 24.0, 38))
    gx, gy = gx.ravel(), gy.ravel()
    gz = 0.06 * gx + rng.normal(0.0, 0.04, size=len(gx))
    g_xyz = np.column_stack((gx, gy, gz))

    # Dense 32 m conifer at (-10, -10) with realistic wood bole + multi-return conical foliage
    tx, ty = -10.0, -10.0
    zb = 0.06 * tx
    h = 32.0
    z_bole = np.linspace(0.4, 24.0, 420)
    th_b = rng.uniform(0.0, 2.0 * np.pi, size=len(z_bole))
    r_b = rng.uniform(0.05, 0.28, size=len(z_bole))
    bole_xyz = np.column_stack((tx + r_b * np.cos(th_b), ty + r_b * np.sin(th_b), zb + z_bole))

    n_leaf = 1600
    f_h = rng.uniform(0.24, 0.995, size=n_leaf)
    z_leaf = zb + f_h * h
    r_max = np.maximum(0.25, 3.2 * (1.0 - f_h) + 0.25)
    r_l = np.sqrt(rng.uniform(0.0, 1.0, size=n_leaf)) * r_max
    th_l = rng.uniform(0.0, 2.0 * np.pi, size=n_leaf)
    leaf_xyz = np.column_stack((tx + r_l * np.cos(th_l), ty + r_l * np.sin(th_l), z_leaf))

    xyz = np.vstack((g_xyz, bole_xyz, leaf_xyz))
    sem = np.concatenate((
        np.zeros(len(g_xyz), dtype=np.int8),
        np.ones(len(bole_xyz), dtype=np.int8),
        np.full(len(leaf_xyz), 2, dtype=np.int8),
    ))
    inst = np.concatenate((
        np.full(len(g_xyz), -1, dtype=np.int32),
        np.ones(len(bole_xyz) + len(leaf_xyz), dtype=np.int32),
    ))
    return inject_synthetic_structures_v13(
        xyz,
        sem=sem,
        inst=inst,
        tree_ids=np.array([1], dtype=np.int32),
        tree_bases=np.array([[tx, ty, zb]], dtype=np.float64),
        tree_apices=np.array([[tx, ty, zb + h]], dtype=np.float64),
        force_types=('fire_lookout_tower', 'building'),
        min_height_m=28.0,
        max_height_m=46.0,
        density_scale=0.55,
        rng=rng,
    )


class TestV13SylvaOmniOnnx(unittest.TestCase):
    def test_01_shipped_omni_lite_onnx_exists_under_45mb_and_zero_torch(self) -> None:
        self.assertNotIn('torch', sys.modules)
        onnx_path = default_lite_v13_onnx_path()
        self.assertTrue(onnx_path.exists(), f'Missing shipped ONNX: {onnx_path}')
        size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
        self.assertGreater(size_mb, 10.0)
        self.assertLessEqual(size_mb, 45.0)

        runner = SylvaOmniLiteOnnxRunner(onnx_path)
        self.assertEqual(len(runner.session.get_outputs()), 11)
        self.assertNotIn('torch', sys.modules)

        rng = np.random.default_rng(13)
        pts = np.column_stack((
            rng.uniform(0.0, 40.0, size=600),
            rng.uniform(0.0, 40.0, size=600),
            rng.uniform(0.0, 32.0, size=600),
        )).astype(np.float32)
        phys, flg = _build_norm_phys_flags(len(pts))
        out = runner.predict_crop(pts, phys, flg, apex_xyz=np.array([20.0, 20.0, 30.0]), has_prompt=1.0, tta_folds=1)
        self.assertNotIn('torch', sys.modules)

        expected_shapes = {
            'sem9_probs': (600, 9),
            'inst_prob': (600,),
            'seed_prob': (600,),
            'center_off_xyz': (600, 3),
            'emb16': (600, 16),
            'stem_xy': (600, 2),
            'sigma_stem': (600,),
            'base_xy': (600, 2),
            'sigma_base': (600,),
            'apex_xyz': (600, 3),
            'sigma_apex': (600,),
        }
        for key, shp in expected_shapes.items():
            arr = np.asarray(out[key])
            self.assertEqual(arr.shape, shp, f'Unexpected shape for {key}: {arr.shape}')
            self.assertTrue(np.all(np.isfinite(arr)), f'Non-finite values in {key}')

        sem_sums = out['sem9_probs'].sum(axis=-1)
        self.assertTrue(np.allclose(sem_sums, 1.0, atol=1e-4))
        emb_norms = np.linalg.norm(out['emb16'], axis=-1)
        self.assertTrue(np.allclose(emb_norms, 1.0, atol=1e-4))

    def test_02_11bit_quantization_handles_150m_spatial_span(self) -> None:
        rng = np.random.default_rng(77)
        # 150 m span along both X and Y exceeds old 10-bit 81.9m v0=0.08m range
        pts = np.column_stack((
            rng.uniform(0.0, 150.0, size=1800),
            rng.uniform(0.0, 150.0, size=1800),
            rng.uniform(0.0, 52.0, size=1800),
        )).astype(np.float32)
        phys, flg = _build_norm_phys_flags(len(pts))
        feed = pack_onnx_feed_dict_v13(pts, phys, flg, apex=np.array([75.0, 75.0, 50.0]), has_prompt=0.0, v0=0.08)
        self.assertEqual(len(feed), 64)
        for name, val in feed.items():
            self.assertTrue(np.all(np.isfinite(val)), f'Non-finite feed tensor {name}')

        runner = SylvaOmniLiteOnnxRunner()
        out = runner.predict_crop(pts, phys, flg, apex_xyz=np.array([75.0, 75.0, 50.0]), has_prompt=0.0, v0=0.08)
        self.assertNotIn('torch', sys.modules)
        self.assertEqual(out['sem9_probs'].shape, (1800, 9))
        self.assertTrue(np.all(np.isfinite(out['sem9_probs'])))
        self.assertTrue(np.all(np.isfinite(out['apex_xyz'])))

    def test_03_omni_discriminates_conifer_vs_tower_and_building(self) -> None:
        inj = _make_conifer_stand_with_structures(seed=313)
        xyz = np.asarray(inj['xyz'], dtype=np.float32)
        sem_gt = np.asarray(inj['sem'], dtype=np.int32)
        phys, flg = _build_norm_phys_flags(
            len(xyz),
            rn=np.asarray(inj['ret_num'], dtype=np.float32),
            nr=np.asarray(inj['num_ret'], dtype=np.float32),
            inten_pct=np.asarray(inj['inten_pct'], dtype=np.float32),
        )
        runner = SylvaOmniLiteOnnxRunner()
        out = predict_omni_tile(xyz, phys, flg, has_prompt=0.0, runner=runner, tta_folds=1, max_pts=45000)
        self.assertNotIn('torch', sys.modules)

        probs = out['sem9_probs']
        p_tree = probs[:, 1] + probs[:, 2]
        p_struct = probs[:, 4:9].sum(axis=-1)

        m_tree = np.isin(sem_gt, (1, 2))
        m_struct = sem_gt >= 4
        self.assertGreater(int(m_tree.sum()), 500)
        self.assertGreater(int(m_struct.sum()), 200)

        tree_on_conifer = float(p_tree[m_tree].mean())
        tree_on_struct = float(p_tree[m_struct].mean())
        struct_on_struct = float(p_struct[m_struct].mean())
        struct_on_conifer = float(p_struct[m_tree].mean())

        self.assertGreater(tree_on_conifer, tree_on_struct + 0.35)
        self.assertGreater(struct_on_struct, struct_on_conifer + 0.35)
        self.assertGreater(tree_on_conifer, 0.55)
        self.assertGreater(struct_on_struct, 0.55)

        pan = cluster_panoptic_lite_v13(xyz, probs, out['seed_prob'], out['center_off_xyz'], out['emb16'])
        self.assertGreaterEqual(len(pan['clusters']), 1)
        top_cl = pan['clusters'][0]
        # Top real conifer cluster apex should be near (-10, -10), not at the injected taller tower
        self.assertLess(np.hypot(top_cl['apex_xyz'][0] - (-10.0), top_cl['apex_xyz'][1] - (-10.0)), 6.0)


if __name__ == '__main__':
    unittest.main()
