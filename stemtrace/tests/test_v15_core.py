"""v3.0.0 (`v15`) CPU unit tests: floating-noise veto, crown isolation, RANSAC DBH/AGB, spire guard, and ONNX fallback."""

from __future__ import annotations

import unittest

import numpy as np

from stemtrace.models.onnx_runtime import SylvaOmniLiteV15OnnxRunner, default_lite_v14_onnx_path
from stemtrace.physics.crown_metrics_v15 import extract_crown_metrics_v15
from stemtrace.physics.dbh_biomass_v15 import (
    estimate_dbh_and_biomass_v15,
    fit_bole_dbh_ransac_v15,
)
from stemtrace.physics.noise_veto_v15 import filter_floating_aerial_noise_v15
from stemtrace.physics.stem_tracer_v15 import verify_tallest_tree_v15


class TestV15Core(unittest.TestCase):
    def test_noise_veto_flags_single_pass_class12_preserves_multipass_canopy(self) -> None:
        rng = np.random.default_rng(1501)
        # Ground + multi-pass canopy (0..45 m) across [-14, 14] m
        n_gnd = 500
        g_xyz = np.column_stack((
            rng.uniform(-14.0, 14.0, n_gnd),
            rng.uniform(-14.0, 14.0, n_gnd),
            rng.normal(0.0, 0.05, n_gnd),
        ))
        n_can = 1600
        c_xyz = np.column_stack((
            rng.uniform(-14.0, 14.0, n_can),
            rng.uniform(-14.0, 14.0, n_can),
            rng.uniform(2.0, 45.0, n_can),
        ))
        # Multi-pass canopy alternates flightline 1 and 2 over long continuous swaths
        can_fl = np.where(np.arange(n_can) % 2 == 0, 1, 2).astype(np.int64)
        can_gt = np.concatenate((
            np.linspace(10.0, 22.0, n_can // 2),
            np.linspace(60.0, 72.0, n_can - n_can // 2),
        ))

        # Sparse Renfrew-style ASPRS Class-12 single-pass floating blob (68..78 m, 0.05 s)
        n_c12 = 24
        c12_xyz = np.column_stack((
            rng.normal(0.0, 0.6, n_c12),
            rng.normal(0.0, 0.6, n_c12),
            rng.uniform(68.0, 78.0, n_c12),
        ))

        # Single-pass vertical-gap-isolated upper aerial blob in Class 1 (62..68 m, 0.04 s)
        n_gap = 20
        gap_xyz = np.column_stack((
            8.0 + rng.normal(0.0, 0.5, n_gap),
            8.0 + rng.normal(0.0, 0.5, n_gap),
            rng.uniform(62.0, 68.0, n_gap),
        ))

        pts = np.vstack((g_xyz, c_xyz, c12_xyz, gap_xyz))
        cls = np.concatenate((
            np.full(n_gnd, 2, dtype=np.int32),
            np.full(n_can, 1, dtype=np.int32),
            np.full(n_c12, 12, dtype=np.int32),
            np.full(n_gap, 1, dtype=np.int32),
        ))
        fl = np.concatenate((
            np.ones(n_gnd, dtype=np.int64),
            can_fl,
            np.ones(n_c12, dtype=np.int64),
            np.full(n_gap, 2, dtype=np.int64),
        ))
        gt = np.concatenate((
            np.linspace(10.0, 70.0, n_gnd),
            can_gt,
            np.linspace(100.00, 100.05, n_c12),
            np.linspace(200.00, 200.04, n_gap),
        ))

        res = filter_floating_aerial_noise_v15(
            pts, asprs_cls=cls, flightline_id=fl, gps_time=gt,
        )
        i_c12 = slice(n_gnd + n_can, n_gnd + n_can + n_c12)
        i_gap = slice(n_gnd + n_can + n_c12, len(pts))
        i_can = slice(n_gnd, n_gnd + n_can)

        self.assertTrue(bool(res['flagged_noise_mask'][i_c12].all()))
        self.assertTrue(bool(res['flagged_class12_mask'][i_c12].all()))
        self.assertTrue(bool(res['flagged_noise_mask'][i_gap].all()))
        self.assertGreaterEqual(float(res['clean_mask'][i_can].mean()), 0.99)
        self.assertIn('single_pass_class12_floating_noise', res['reasons'])

    def test_crown_metrics_isolates_touching_neighbor(self) -> None:
        rng = np.random.default_rng(1502)
        # Target conifer at (0, 0), radius 6.5 m -> expected eq diam ~13.0 m
        n_tgt = 1800
        th_t = rng.uniform(-np.pi, np.pi, n_tgt)
        r_t = 6.5 * np.sqrt(rng.random(n_tgt))
        z_t = rng.uniform(16.0, 41.5, n_tgt)
        tgt_pts = np.column_stack((r_t * np.cos(th_t), r_t * np.sin(th_t), z_t))

        # Adjacent conifer at (15.5, 0), radius 6.0 m -> 3.0 m radial gap beyond target edge
        n_nbr = 1400
        th_n = rng.uniform(-np.pi, np.pi, n_nbr)
        r_n = 6.0 * np.sqrt(rng.random(n_nbr))
        z_n = rng.uniform(15.0, 38.0, n_nbr)
        nbr_pts = np.column_stack((15.5 + r_n * np.cos(th_n), r_n * np.sin(th_n), z_n))

        pts = np.vstack((tgt_pts, nbr_pts))
        sem = np.zeros((len(pts), 10), dtype=np.float64)
        sem[:, 2] = 0.95  # canopy foliage

        metrics = extract_crown_metrics_v15(
            pts,
            apex_xy=(0.0, 0.0),
            apex_z=42.0,
            gz_m=0.0,
            sem_probs=sem,
            gap_thr_m=1.8,
            max_radius_m=24.0,
        )
        self.assertGreaterEqual(metrics['crown_eq_diam_m'], 10.5)
        self.assertLessEqual(metrics['crown_eq_diam_m'], 14.8)
        self.assertGreater(metrics['crown_area_m2'], 80.0)
        self.assertGreater(metrics['crown_volume_m3'], 500.0)
        self.assertGreater(metrics['crown_base_height_m'], 1.0)
        self.assertLess(metrics['crown_base_height_m'], 35.0)

    def test_dbh_ransac_and_biomass_ci_monotonic(self) -> None:
        rng = np.random.default_rng(1503)
        cx, cy = 1.2, -0.7
        radius_m = 0.425  # 85.0 cm DBH

        # 120 inlier bole slice points (z=0.5..3.0 m) + 40 outliers (25%)
        n_in = 120
        th = rng.uniform(-np.pi, np.pi, n_in)
        r_in = radius_m + rng.normal(0.0, 0.008, n_in)
        in_pts = np.column_stack((
            cx + r_in * np.cos(th),
            cy + r_in * np.sin(th),
            rng.uniform(0.5, 3.0, n_in),
        ))

        n_out = 40
        th_o = rng.uniform(-np.pi, np.pi, n_out)
        r_o = rng.uniform(0.9, 2.0, n_out)
        out_pts = np.column_stack((
            cx + r_o * np.cos(th_o),
            cy + r_o * np.sin(th_o),
            rng.uniform(0.5, 3.0, n_out),
        ))

        pts = np.vstack((in_pts, out_pts))
        wood_m = np.ones(len(pts), dtype=bool)
        fit = fit_bole_dbh_ransac_v15(
            pts,
            gz_m=0.0,
            tree_h_m=45.0,
            is_wood_mask=wood_m,
            stem_xy=(cx, cy),
            seed=15,
        )
        self.assertTrue(fit['valid'])
        self.assertLess(abs(fit['dbh_cm'] - 85.0), 3.0)

        bio = estimate_dbh_and_biomass_v15(
            45.0,
            species_cls=0,
            crown_eq_diam_m=12.5,
            ransac_fit=fit,
            neural_dbh_cm=84.0,
            neural_dbh_sigma_cm=8.0,
        )
        d_lo, d_hi = bio['dbh_ci95_cm']
        a_lo, a_hi = bio['agb_ci95_kg']
        c_lo, c_hi = bio['carbon_ci95_kg']
        self.assertLessEqual(d_lo, bio['dbh_cm'])
        self.assertLessEqual(bio['dbh_cm'], d_hi)
        self.assertLessEqual(a_lo, bio['agb_kg'])
        self.assertLessEqual(bio['agb_kg'], a_hi)
        self.assertLessEqual(c_lo, bio['carbon_kg'])
        self.assertLessEqual(bio['carbon_kg'], c_hi)
        self.assertGreater(bio['agb_kg'], 0.0)
        self.assertGreater(bio['carbon_kg'], 0.0)

    def test_emergent_spire_guard_rescues_conifer_rejects_tower(self) -> None:
        rng = np.random.default_rng(1504)

        # Case A: 92 m emergent conifer spire whose top 6 m (86..92 m) is mislabeled Tower (class 5)
        n_g = 600
        g_pts = np.column_stack((
            rng.uniform(-16.0, 16.0, n_g),
            rng.uniform(-16.0, 16.0, n_g),
            rng.normal(0.0, 0.05, n_g),
        ))
        n_skirt = 900
        fz = rng.uniform(22.0, 84.0, n_skirt)
        rr = 6.5 * np.sqrt(rng.random(n_skirt)) * (1.15 - 0.65 * (fz / 92.0))
        th = rng.uniform(-np.pi, np.pi, n_skirt)
        skirt_pts = np.column_stack((rr * np.cos(th), rr * np.sin(th), fz))

        n_spire = 45
        sz = np.linspace(86.2, 92.0, n_spire)
        sr = rng.uniform(0.1, 1.3, n_spire)
        sth = rng.uniform(-np.pi, np.pi, n_spire)
        spire_pts = np.column_stack((sr * np.cos(sth), sr * np.sin(sth), sz))

        pts_a = np.vstack((g_pts, skirt_pts, spire_pts))
        dtm_a = np.zeros(len(pts_a), dtype=np.float64)
        probs_a = np.zeros((len(pts_a), 10), dtype=np.float64)
        probs_a[:n_g, 0] = 0.95
        probs_a[n_g:n_g + n_skirt, 2] = 0.92
        probs_a[n_g + n_skirt:, 5] = 0.85  # False Tower logits on emergent spire tip
        nr_a = np.concatenate((
            np.ones(n_g, dtype=np.float64),
            rng.choice([1.0, 2.0, 3.0], size=n_skirt, p=[0.45, 0.35, 0.20]),
            np.ones(n_spire, dtype=np.float64),
        ))

        res_a = verify_tallest_tree_v15(
            pts_a,
            probs_a,
            dtm_gz=dtm_a,
            candidate_apices=[{'tree_id': 'spire_92m', 'x_m': 0.0, 'y_m': 0.0, 'z_apex_m': 92.0}],
            num_returns=nr_a,
            enable_noise_veto=False,
            enable_spire_guard=True,
        )
        self.assertEqual(len(res_a['verified_apices']), 1)
        self.assertTrue(bool(res_a['verified_apices'][0].get('spire_guard_rescued')))
        self.assertEqual(len(res_a['rejected_apices']), 0)

        # Case B: 55 m lattice steel tower rising out of surrounding 20 m forest -> stays rejected
        n_for = 600
        r_for = rng.uniform(4.2, 12.0, n_for)
        th_for = rng.uniform(-np.pi, np.pi, n_for)
        for_pts = np.column_stack((
            r_for * np.cos(th_for),
            r_for * np.sin(th_for),
            rng.uniform(4.0, 20.0, n_for),
        ))
        n_twr = 180
        tz = np.linspace(1.0, 55.0, n_twr)
        tr = rng.uniform(0.4, 1.7, n_twr)
        tth = rng.uniform(-np.pi, np.pi, n_twr)
        twr_pts = np.column_stack((tr * np.cos(tth), tr * np.sin(tth), tz))

        pts_b = np.vstack((g_pts, for_pts, twr_pts))
        dtm_b = np.zeros(len(pts_b), dtype=np.float64)
        probs_b = np.zeros((len(pts_b), 10), dtype=np.float64)
        probs_b[:n_g, 0] = 0.95
        probs_b[n_g:n_g + n_for, 2] = 0.92
        probs_b[n_g + n_for:, 5] = 0.85  # Tower down the entire shaft
        nr_b = np.ones(len(pts_b), dtype=np.float64)

        res_b = verify_tallest_tree_v15(
            pts_b,
            probs_b,
            dtm_gz=dtm_b,
            candidate_apices=[{'tree_id': 'tower_55m', 'x_m': 0.0, 'y_m': 0.0, 'z_apex_m': 55.0}],
            num_returns=nr_b,
            enable_noise_veto=False,
            enable_spire_guard=True,
        )
        self.assertEqual(len(res_b['verified_apices']), 0)
        self.assertGreaterEqual(len(res_b['rejected_apices']), 1)

    def test_onnx_v15_runner_fallback_to_v14(self) -> None:
        v14_p = default_lite_v14_onnx_path()
        if not v14_p.exists():
            self.skipTest(f'Missing bundled v14 ONNX fallback fixture: {v14_p}')

        runner = SylvaOmniLiteV15OnnxRunner(providers=['CPUExecutionProvider'], fallback_to_v14=True)
        self.assertTrue(runner.available)
        self.assertFalse(runner.has_v3_traits)

        rng = np.random.default_rng(1505)
        n = 256
        pts = np.column_stack((
            rng.uniform(-8.0, 8.0, n),
            rng.uniform(-8.0, 8.0, n),
            rng.uniform(0.0, 24.0, n),
        )).astype(np.float32)
        phys = np.tile(np.array([1.0, 1.0 / 6.0, 1.0, 0.35, 0.5, 0.0, 1.0], dtype=np.float32), (n, 1))
        flags = np.array([1.0, 1.0], dtype=np.float32)

        out = runner.predict_crop(pts, phys, flags, has_prompt=0.0, tta_folds=1)
        self.assertFalse(out['has_v3_traits'])
        self.assertEqual(out['sem10_probs'].shape, (n, 10))
        self.assertTrue(np.all(np.isfinite(out['sem10_probs'])))
        self.assertTrue(np.all(np.isfinite(out['stem_xy'])))
        self.assertTrue(np.all(np.isfinite(out['apex_xyz'])))


if __name__ == '__main__':
    unittest.main()
