"""v3.0.0 (`v15`) CPU unit tests: floating-noise veto, crown isolation, RANSAC DBH/AGB, spire guard, and ONNX fallback."""

from __future__ import annotations

import unittest

import numpy as np

from stemtrace.models.onnx_runtime import (
    SylvaOmniLiteV14OnnxRunner,
    SylvaOmniLiteV15OnnxRunner,
    default_lite_v14_onnx_path,
    default_lite_v15_int8_onnx_path,
    default_lite_v15_onnx_path,
)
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

        runner = SylvaOmniLiteV15OnnxRunner(onnx_path=v14_p, providers=['CPUExecutionProvider'], fallback_to_v14=True)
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

    def test_onnx_v15_runner_live_v15_traits_and_frozen_core_parity(self) -> None:
        v15_p = default_lite_v15_onnx_path()
        if not v15_p.exists():
            self.skipTest(f'Missing v15 FP32 ONNX weights: {v15_p}')

        rng = np.random.default_rng(1505)
        n = 256
        pts = np.column_stack((
            rng.uniform(-8.0, 8.0, n),
            rng.uniform(-8.0, 8.0, n),
            rng.uniform(0.0, 24.0, n),
        )).astype(np.float32)
        phys = np.tile(np.array([1.0, 1.0 / 6.0, 1.0, 0.35, 0.5, 0.0, 1.0], dtype=np.float32), (n, 1))
        flags = np.array([1.0, 1.0], dtype=np.float32)

        runner = SylvaOmniLiteV15OnnxRunner(providers=['CPUExecutionProvider'])
        self.assertTrue(runner.available)
        self.assertTrue(runner.has_v3_traits)

        out = runner.predict_crop(pts, phys, flags, has_prompt=0.0, tta_folds=1)
        self.assertTrue(out['has_v3_traits'])
        self.assertEqual(out['species_probs'].shape, (n, 2))
        self.assertTrue(np.all(np.isfinite(out['species_probs'])))
        self.assertTrue(np.allclose(out['species_probs'].sum(axis=-1), 1.0, atol=1e-4))
        self.assertEqual(out['dbh_cm_pt'].shape, (n,))
        self.assertTrue(np.all(np.isfinite(out['dbh_cm_pt'])))
        self.assertGreaterEqual(float(out['dbh_cm_pt'].min()), 2.5)
        self.assertLessEqual(float(out['dbh_cm_pt'].max()), 700.0)
        self.assertEqual(out['crown_eq_diam_m_pt'].shape, (n,))
        self.assertTrue(np.all(np.isfinite(out['crown_eq_diam_m_pt'])))
        self.assertGreater(float(out['crown_eq_diam_m_pt'].min()), 0.0)
        self.assertEqual(out['crown_area_m2_pt'].shape, (n,))
        self.assertTrue(np.all(np.isfinite(out['crown_area_m2_pt'])))
        self.assertGreater(float(out['crown_area_m2_pt'].min()), 0.0)

        v14_p = default_lite_v14_onnx_path()
        if v14_p.exists():
            runner14 = SylvaOmniLiteV14OnnxRunner(onnx_path=v14_p, providers=['CPUExecutionProvider'])
            out14 = runner14.predict_crop(pts, phys, flags, has_prompt=0.0, tta_folds=1)
            sem_diff = float(np.max(np.abs(out['sem10_probs'] - out14['sem10_probs'])))
            self.assertLess(sem_diff, 1e-4, f'Frozen-core parity drift: {sem_diff}')

        v15_i8_p = default_lite_v15_int8_onnx_path()
        if v15_i8_p.exists():
            runner_i8 = SylvaOmniLiteV15OnnxRunner(onnx_path=v15_i8_p, providers=['CPUExecutionProvider'])
            self.assertTrue(runner_i8.has_v3_traits)
            out_i8 = runner_i8.predict_crop(pts, phys, flags, has_prompt=0.0, tta_folds=1)
            self.assertTrue(out_i8['has_v3_traits'])
            self.assertTrue(np.all(np.isfinite(out_i8['sem10_probs'])))
            self.assertTrue(np.all(np.isfinite(out_i8['species_probs'])))
            self.assertTrue(np.all(np.isfinite(out_i8['dbh_cm_pt'])))
            self.assertTrue(np.all(np.isfinite(out_i8['crown_eq_diam_m_pt'])))

    def test_noise_veto_preserves_single_pass_high_cbh_conifer(self) -> None:
        rng = np.random.default_rng(1506)
        n_gnd = 200
        g_xyz = np.column_stack((
            rng.uniform(-12.0, 12.0, n_gnd),
            rng.uniform(-12.0, 12.0, n_gnd),
            rng.normal(0.0, 0.05, n_gnd),
        ))
        n_shrub = 40
        s_xyz = np.column_stack((
            rng.uniform(-3.0, 3.0, n_shrub),
            rng.uniform(-3.0, 3.0, n_shrub),
            rng.uniform(1.0, 2.0, n_shrub),
        ))
        n_crown = 140
        fz = rng.uniform(11.0, 34.0, n_crown)
        rr = 3.5 * np.sqrt(rng.random(n_crown))
        th = rng.uniform(-np.pi, np.pi, n_crown)
        c_xyz = np.column_stack((rr * np.cos(th), rr * np.sin(th), fz))

        pts = np.vstack((g_xyz, s_xyz, c_xyz))
        cls = np.concatenate((
            np.full(n_gnd, 2, dtype=np.int32),
            np.full(n_shrub + n_crown, 1, dtype=np.int32),
        ))
        fl = np.ones(len(pts), dtype=np.int64)
        gt = np.concatenate((
            np.linspace(10.0, 11.0, n_gnd),
            np.linspace(11.0, 11.15, n_shrub + n_crown),
        ))

        res = filter_floating_aerial_noise_v15(pts, asprs_cls=cls, flightline_id=fl, gps_time=gt)
        self.assertEqual(res['stats']['n_flagged'], 0)
        self.assertTrue(bool(res['clean_mask'].all()))

    def test_predict_omni_tile_subsampled_handles_bool_has_v3_traits(self) -> None:
        from stemtrace.models.inference import predict_omni_tile, predict_omni_tile_v14

        class _FakeV3Runner:
            def predict_crop(self, pts_rel, phys, flags, ap_rel, **kwargs):
                m = len(pts_rel)
                sem10 = np.zeros((m, 10), dtype=np.float32)
                sem10[:, 2] = 0.90
                sem10[:, 1] = 0.10
                return {
                    'sem10_probs': sem10,
                    'sem9_probs': sem10[:, :9].copy(),
                    'inst_prob': np.full(m, 0.85, dtype=np.float32),
                    'seed_prob': np.full(m, 0.50, dtype=np.float32),
                    'center_off_xyz': np.zeros((m, 3), dtype=np.float32),
                    'emb16': np.ones((m, 16), dtype=np.float32) / 4.0,
                    'stem_xy': np.zeros((m, 2), dtype=np.float32),
                    'base_xy': np.zeros((m, 2), dtype=np.float32),
                    'apex_xyz': np.tile(np.asarray(ap_rel, dtype=np.float32), (m, 1)),
                    'has_v3_traits': True,
                    'species_probs': np.tile(np.array([0.85, 0.15], dtype=np.float32), (m, 1)),
                    'dbh_cm_pt': np.full(m, 58.0, dtype=np.float32),
                    'dbh_sigma_cm_pt': np.full(m, 6.0, dtype=np.float32),
                    'crown_eq_diam_m_pt': np.full(m, 9.2, dtype=np.float32),
                    'crown_area_m2_pt': np.full(m, 66.5, dtype=np.float32),
                }

        n = 150
        rng = np.random.default_rng(1507)
        pts = rng.uniform(-5.0, 5.0, (n, 3)).astype(np.float32)
        phys = np.tile(np.array([1.0, 0.25, 1.0, 0.4, 0.5, 0.0, 1.0], dtype=np.float32), (n, 1))
        flags = np.array([1.0, 1.0], dtype=np.float32)

        runner = _FakeV3Runner()
        out14 = predict_omni_tile_v14(pts, phys, flags, has_prompt=0.0, runner=runner, max_pts=100)
        self.assertIs(out14['has_v3_traits'], True)
        self.assertEqual(len(out14['species_probs']), n)
        self.assertEqual(len(out14['dbh_cm_pt']), n)
        self.assertEqual(len(out14['crown_eq_diam_m_pt']), n)

        out13 = predict_omni_tile(pts, phys, flags, has_prompt=0.0, runner=runner, max_pts=100)
        self.assertIs(out13['has_v3_traits'], True)
        self.assertEqual(len(out13['species_probs']), n)

    def test_v3_neural_trait_aggregation_and_fusion(self) -> None:
        from stemtrace.physics.dl_fusion_v14 import adapt_omni_preds_for_fusion_v14
        from stemtrace.pipeline import _enrich_tree_v3_traits

        rng = np.random.default_rng(1508)
        n = 240
        pts = np.column_stack((
            rng.normal(0.0, 2.2, n),
            rng.normal(0.0, 2.2, n),
            rng.uniform(4.0, 35.5, n),
        ))
        sem10 = np.zeros((n, 10), dtype=np.float64)
        sem10[:, 2] = 0.85
        sem10[:, 1] = 0.15
        raw_pred = {
            'sem10_probs': sem10,
            'stem_xy': np.zeros((n, 2), dtype=np.float64),
            'base_xy': np.zeros((n, 2), dtype=np.float64),
            'apex_xyz': np.tile(np.array([[0.0, 0.0, 36.0]]), (n, 1)),
            'emb16': np.ones((n, 16), dtype=np.float64) / 4.0,
            'inst_prob': np.full(n, 0.90, dtype=np.float64),
            'seed_prob': np.full(n, 0.60, dtype=np.float64),
            'has_v3_traits': True,
            'species_probs': np.tile(np.array([[0.88, 0.12]]), (n, 1)),
            'dbh_cm_pt': np.full(n, 62.0, dtype=np.float64),
            'dbh_sigma_cm_pt': np.full(n, 7.0, dtype=np.float64),
            'crown_eq_diam_m_pt': np.full(n, 9.5, dtype=np.float64),
            'crown_area_m2_pt': np.full(n, 70.9, dtype=np.float64),
        }
        adapted = adapt_omni_preds_for_fusion_v14(
            raw_pred,
            raw_xyz=pts,
            pts_metric=pts,
            apex_metric=np.array([0.0, 0.0, 36.0]),
        )
        self.assertTrue(adapted['has_v3_traits'])
        sp_c = np.column_stack((pts, np.ones((n, 5), dtype=np.float64)))
        res_i = {'root_xy': [0.0, 0.0], 'root_gz_m': 0.0, 'height_m': 36.0}
        _enrich_tree_v3_traits(res_i, sp_c, adapted, (0.0, 0.0), 36.0)
        res_i.pop('_v3_bio_ctx', None)

        self.assertEqual(res_i['species_class'], 'conifer')
        self.assertGreater(res_i['species_prob_conifer'], 0.80)
        self.assertIn('neural_head', res_i['dbh_source'])
        self.assertLessEqual(res_i['dbh_ci95_cm'][0], res_i['dbh_cm'])
        self.assertLessEqual(res_i['dbh_cm'], res_i['dbh_ci95_cm'][1])
        self.assertLessEqual(res_i['agb_ci95_kg'][0], res_i['agb_kg'])
        self.assertLessEqual(res_i['agb_kg'], res_i['agb_ci95_kg'][1])
        self.assertLessEqual(res_i['carbon_ci95_kg'][0], res_i['carbon_kg'])
        self.assertLessEqual(res_i['carbon_kg'], res_i['carbon_ci95_kg'][1])

    def test_dbh_fusion_uncertainty_calibrated_without_ransac(self) -> None:
        bio = estimate_dbh_and_biomass_v15(
            55.0,
            species_cls=0,
            crown_eq_diam_m=15.0,
            ransac_fit=None,
            neural_dbh_cm=220.0,
            neural_dbh_sigma_cm=8.0,
        )
        self.assertGreaterEqual(bio['dbh_sigma_cm'], 35.0)
        self.assertLess(bio['dbh_ci95_cm'][0], bio['dbh_cm'])
        self.assertLess(bio['dbh_cm'], bio['dbh_ci95_cm'][1])

        bio_r = estimate_dbh_and_biomass_v15(
            55.0,
            species_cls=0,
            crown_eq_diam_m=15.0,
            ransac_fit={'valid': True, 'dbh_cm': 180.0, 'dbh_sigma_cm': 2.2},
            neural_dbh_cm=220.0,
            neural_dbh_sigma_cm=8.0,
        )
        self.assertLess(bio_r['dbh_sigma_cm'], 15.0)
        self.assertLess(abs(bio_r['dbh_cm'] - 180.0), 5.0)


if __name__ == '__main__':
    unittest.main()
