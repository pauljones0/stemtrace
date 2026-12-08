"""Unit tests for Phase 9 (`v13`) Mondrian CQR, non-tree DTM/tomography exclusion & structure clustering."""

from __future__ import annotations

import unittest

import numpy as np

from stemtrace.physics.conformal_cqr_v13 import (
    apply_normalized_cqr_v13,
    compute_sigma_phys_v13,
    fit_mondrian_normalized_cqr_v13,
    fuse_multiepoch_fisher_v13,
    mondrian_stratum_v13,
)
from stemtrace.physics.dl_fusion_v13 import (
    adapt_omni_preds_for_fusion_v13,
    build_clean_pground_for_dtm_v13,
)
from stemtrace.physics.kernels import reconstruct_crop_rays
from stemtrace.physics.stem_tracer_v13 import (
    extract_rejected_structures_v13,
    trace_crop_with_neighbors_v13,
)
from stemtrace.physics.synthetic_structures_v13 import inject_synthetic_structures_v13


class TestV13Physics(unittest.TestCase):
    def test_01_mondrian_cqr_no_artificial_5_5m_floor(self):
        rng = np.random.default_rng(7)
        n = 160
        slp = np.concatenate([np.full(40, 5.0), np.full(40, 8.0), np.full(40, 22.0), np.full(40, 36.0)])
        vis = np.concatenate([np.full(40, 0.75), np.full(40, 0.15), np.full(40, 0.45), np.full(40, 0.40)])
        sigs = np.array([
            compute_sigma_phys_v13(slope_deg=s, sigma_dtm_m=0.10, posterior_std_m=0.18, lower_bole_vis_frac=v)
            for s, v in zip(slp, vis)
        ])
        self.assertLess(float(np.median(sigs[:40])), 0.6)
        yt = np.full(n, 32.0) + rng.normal(0.0, sigs)
        hp = np.full(n, 32.0)
        cal = fit_mondrian_normalized_cqr_v13(yt, hp, sigs, slp, lower_bole_vis_frac=vis, min_stratum_n=18)
        lo, hi, w = apply_normalized_cqr_v13(32.0, sigs[0], cal, slope_deg=5.0, lower_bole_vis_frac=0.75)
        self.assertLess(lo, 32.0)
        self.assertGreater(hi, 32.0)
        self.assertLess(w, 2.5)  # sharp interval without artificial 5.5m floor

        self.assertEqual(mondrian_stratum_v13(5.0, 0.8), 'flat_clean')
        self.assertEqual(mondrian_stratum_v13(5.0, 0.1), 'flat_occluded')
        self.assertEqual(mondrian_stratum_v13(20.0, 0.5), 'mod_15_30')
        self.assertEqual(mondrian_stratum_v13(35.0, 0.5), 'steep_gt30')

    def test_02_fisher_fusion_narrows_uncertainty(self):
        f1 = fuse_multiepoch_fisher_v13(
            [
                {'height_m': 45.2, 'sigma_phys_m': 0.9},
                {'height_m': 44.9, 'sigma_phys_m': 0.9},
            ],
            cqr_cal=None,
            slope_deg=12.0,
        )
        self.assertEqual(f1['n_epochs'], 2)
        self.assertLess(f1['sigma_fused_m'], 0.70)
        self.assertGreater(f1['height_m'], 44.5)

    def test_03_structure_exclusion_from_dtm_and_trace(self):
        rng = np.random.default_rng(123)
        # Build flat/gently sloped forest stand with a 35m target tree at (0, 0) + 46m lookout tower at (12, 0)
        gx, gy = np.meshgrid(np.linspace(-22.0, 22.0, 34), np.linspace(-22.0, 22.0, 34))
        g_xyz = np.column_stack((gx.ravel(), gy.ravel(), 0.1 * gx.ravel() + rng.normal(0.0, 0.03, gx.size)))

        zz = rng.uniform(0.6, 35.0, 750)
        r = np.where(zz < 14.0, 0.25, 2.5 * (1.0 - zz / 38.0) + 0.25)
        th = rng.uniform(0.0, 2.0 * np.pi, 750)
        tree_xyz = np.column_stack((r * np.cos(th), r * np.sin(th), zz))
        tree_sem = np.where(zz < 14.0, 1, 2)

        xyz = np.vstack((g_xyz, tree_xyz))
        sem = np.concatenate((np.zeros(len(g_xyz), dtype=np.int8), tree_sem.astype(np.int8)))
        inst = np.concatenate((np.full(len(g_xyz), -1, dtype=np.int32), np.ones(len(tree_xyz), dtype=np.int32)))

        inj = inject_synthetic_structures_v13(
            xyz, sem=sem, inst=inst,
            tree_ids=np.array([1], dtype=np.int32),
            tree_bases=np.array([[0.0, 0.0, 0.0]]),
            tree_apices=np.array([[0.0, 0.0, 35.0]]),
            force_types=('fire_lookout_tower', 'building'),
            min_height_m=42.0, max_height_m=48.0, density_scale=0.35, rng=rng,
        )
        all_xyz = inj['xyz']
        all_sem = inj['sem']
        # Oracle-like 9-class probabilities matching ground truth
        probs = np.full((len(all_xyz), 9), 0.005, dtype=np.float64)
        for i in range(len(all_xyz)):
            probs[i, int(all_sem[i])] = 0.96
        probs /= probs.sum(axis=1, keepdims=True)

        pts_in = np.column_stack((
            all_xyz,
            np.where(all_sem == 0, 2.0, 1.0),
            inj['ret_num'],
            inj['num_ret'],
            np.ones(len(all_xyz), dtype=np.float64),
            np.linspace(1.0, 2.0, len(all_xyz), dtype=np.float64),
        ))
        rays = reconstruct_crop_rays(pts_in, inj['inten_pct'])

        raw_pred = {
            'raw_xyz': all_xyz,
            'sem9_probs': probs,
            'inst_prob': np.where(all_sem >= 4, 0.9, (inj['inst'] == 1).astype(np.float64)),
            'stem_xy': np.zeros((len(all_xyz), 2), dtype=np.float64),
            'base_xy': np.zeros((len(all_xyz), 2), dtype=np.float64),
            'apex_xyz': np.tile([0.0, 0.0, 35.0], (len(all_xyz), 1)),
        }
        adapted = adapt_omni_preds_for_fusion_v13(raw_pred, raw_xyz=all_xyz, pts_metric=all_xyz, apex_metric=np.array([0.0, 0.0, 35.0]))
        self.assertTrue(np.all(adapted['p_inst'][all_sem >= 4] == 0.0))

        pg, vmask = build_clean_pground_for_dtm_v13(adapted, rays)
        self.assertFalse(bool(vmask[all_sem >= 4].any()))
        self.assertEqual(float(pg[all_sem >= 4].max()), 0.0)

        res = trace_crop_with_neighbors_v13(
            rays, (0.0, 0.0), 35.0, upslope_unit_en=np.array([1.0, 0.0]),
            omni_preds=adapted, conformal_cqr=None,
        )
        self.assertAlmostEqual(float(res['height_m']), 35.0, delta=1.5)
        self.assertGreater(res['n_nontree_excluded_pts'], 50)

        rejected = extract_rejected_structures_v13(all_xyz, probs, min_pts=20, cluster_radius_m=4.5)
        self.assertGreaterEqual(len(rejected), 2)
        cls_names = {r['class_name'] for r in rejected}
        self.assertIn('Tower', cls_names)
        self.assertIn('Building', cls_names)


if __name__ == '__main__':
    unittest.main()