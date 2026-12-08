"""Stage 1 Gate 1 tests for Phase 8 (`v12`) physics: virtual cliff ALS sim, joint multi-epoch fusion, epistemic cliff unmuting, and neural DTM weighting."""

from __future__ import annotations

import math
import unittest

import numpy as np

from stemtrace.physics.dl_fusion_v12 import (
    attach_sylva_preds_v12,
    build_dl_llr_volumes_v12,
    compute_epistemic_ownership_v12,
)
from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11
from stemtrace.physics.kernels import reconstruct_crop_rays
from stemtrace.physics.multi_epoch_fusion_v12 import (
    build_joint_multiepoch_volume_v12,
    coregister_epochs_ground_v12,
)
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11, trace_stem_v11
from stemtrace.physics.stem_tracer_v12 import trace_stem_v12
from stemtrace.physics.virtual_als_sim import simulate_steep_als_crop


def _make_dense_plot(rng: np.random.Generator) -> dict:
    """Create a synthetic multi-tree TLS/ULS plot with exact semantic/instance/base/apex/spline ground truth."""
    gx, gy = np.meshgrid(np.linspace(-18.0, 18.0, 55), np.linspace(-18.0, 18.0, 55), indexing='ij')
    gnd_z = 100.0 + 0.12 * np.sin(0.2 * gx) * np.cos(0.2 * gy)
    g_xyz = np.column_stack((gx.ravel(), gy.ravel(), gnd_z.ravel()))
    xyz_list = [g_xyz]
    sem_list = [np.zeros(len(g_xyz), dtype=np.int32)]
    inst_list = [np.zeros(len(g_xyz), dtype=np.int32)]

    trees_spec = [
        (1, 0.0, 0.0, 42.0),
        (2, -7.5, 4.0, 35.0),
        (3, 6.5, -5.0, 38.0),
    ]
    t_ids, t_apx, t_bas, t_spl = [], [], [], []
    for tid, tx, ty, h_t in trees_spec:
        zb = 100.0 + 0.12 * math.sin(0.2 * tx) * math.cos(0.2 * ty)
        za = zb + h_t
        zs_s = np.linspace(zb + 0.2, za - 4.0, 400)
        xs_s = tx + rng.normal(0.0, 0.10, size=len(zs_s))
        ys_s = ty + rng.normal(0.0, 0.10, size=len(zs_s))
        s_xyz = np.column_stack((xs_s, ys_s, zs_s))

        zc = rng.uniform(zb + 0.35 * h_t, za, size=1800)
        f_c = (za - zc) / max(0.65 * h_t, 1.0)
        rad = 0.6 + 3.2 * np.sqrt(np.clip(f_c, 0.0, 1.0))
        th = rng.uniform(0.0, 2.0 * math.pi, size=len(zc))
        rr = np.sqrt(rng.random(len(zc))) * rad
        c_xyz = np.column_stack((tx + rr * np.cos(th), ty + rr * np.sin(th), zc))

        xyz_list.extend([s_xyz, c_xyz])
        sem_list.extend([np.ones(len(s_xyz), dtype=np.int32), np.full(len(c_xyz), 2, dtype=np.int32)])
        inst_list.extend([np.full(len(s_xyz), tid, dtype=np.int32), np.full(len(c_xyz), tid, dtype=np.int32)])
        t_ids.append(tid)
        t_bas.append([tx, ty, zb])
        t_apx.append([tx, ty, za])
        kn_z = np.linspace(zb, za, 6)
        t_spl.append(np.column_stack((np.full(6, tx), np.full(6, ty), kn_z)))

    return {
        'xyz': np.vstack(xyz_list),
        'sem': np.concatenate(sem_list),
        'inst': np.concatenate(inst_list),
        'tree_ids': np.asarray(t_ids, dtype=np.int32),
        'tree_bases': np.asarray(t_bas, dtype=np.float64),
        'tree_apices': np.asarray(t_apx, dtype=np.float64),
        'tree_stem_polylines': np.asarray(t_spl, dtype=np.float64),
    }


def _simulate_ray_epoch(
    rng: np.random.Generator,
    *,
    root_uv: tuple[float, float],
    slope_tan: float,
    z_base: float,
    apex_z: float,
    sensor_origin: np.ndarray,
    sensor_vel: np.ndarray,
    t0: float,
    psid: int,
    z_band_bole: tuple[float, float],
    shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a single calibrated flight pass illuminating a specified bole height band with valid 6-DOF rays."""
    rx, ry = root_uv
    ax, ay = 0.0, 0.0
    gz_r = z_base + slope_tan * rx
    h = max(10.0, apex_z - gz_r)
    pts_rows: list[list[float]] = []
    intens_rows: list[float] = []

    def gnd_z(x: float, y: float) -> float:
        return z_base + slope_tan * x

    gx = rng.uniform(-16.0, 16.0, size=600)
    gy = rng.uniform(-16.0, 16.0, size=600)
    ts = t0 + np.linspace(0.0, 0.9, len(gx))
    for k in range(len(gx)):
        t = float(ts[k])
        S = sensor_origin + (t - t0) * sensor_vel
        gx_k, gy_k = float(gx[k]), float(gy[k])
        gz_h = gnd_z(gx_k, gy_k)
        hits: list[tuple[float, float, float, int, float]] = []

        # Crown layer near apex
        for z_c in np.linspace(apex_z - 0.25 * h, apex_z - 0.5, 6):
            f = (apex_z - z_c) / h
            cx_f, cy_f = rx * f, ry * f
            frac = (z_c - S[2]) / (gz_h - S[2])
            px, py = S[0] + frac * (gx_k - S[0]), S[1] + frac * (gy_k - S[1])
            r_cr = 0.7 + 2.8 * min(1.0, (apex_z - z_c) / (0.30 * h))
            if math.hypot(px - cx_f, py - cy_f) <= r_cr and rng.random() < 0.45:
                hits.append((px, py, z_c, 5, 450.0))
                break

        # Physical opaque bole intercepts rays in its visible band; otherwise ground pass-through hits floor
        hit_bole = False
        for zc in np.linspace(z_band_bole[0], z_band_bole[1], 10):
            f = (apex_z - zc) / h
            bx, by = rx * f, ry * f
            frac = (zc - S[2]) / (gz_h - S[2])
            px, py = S[0] + frac * (gx_k - S[0]), S[1] + frac * (gy_k - S[1])
            if math.hypot(px - bx, py - by) <= 0.45:
                hits.append((px, py, zc, 5, 1400.0))
                hit_bole = True
                break
        if not hit_bole:
            hits.append((gx_k, gy_k, gz_h + float(rng.normal(0.0, 0.03)), 2, 1000.0))

        hits.sort(key=lambda it: -it[2])
        n_ret = len(hits)
        for ri, (hx, hy, hz, hc, hi) in enumerate(hits, start=1):
            pts_rows.append([hx, hy, hz, float(hc), float(n_ret), float(ri), float(psid), t])
            intens_rows.append(hi)

    # Calibrated multi-return apex + bole rays with collinear timestamps for 6-DOF solver
    for a_i in range(16):
        t = t0 + 0.92 + 0.02 * a_i
        S = sensor_origin + (t - t0) * sensor_vel
        z_a = apex_z - 0.10 * a_i
        px_a, py_a = ax + float(rng.normal(0.0, 0.20)), ay + float(rng.normal(0.0, 0.20))
        vx, vy, vz = px_a - S[0], py_a - S[1], z_a - S[2]
        s_g = (z_base + slope_tan * S[0] - S[2]) / (vz - slope_tan * vx)
        gx_h, gy_h = S[0] + s_g * vx, S[1] + s_g * vy
        pts_rows.append([px_a, py_a, z_a, 5.0, 2.0, 1.0, float(psid), t])
        intens_rows.append(650.0)
        pts_rows.append([gx_h, gy_h, gnd_z(gx_h, gy_h), 2.0, 2.0, 2.0, float(psid), t])
        intens_rows.append(1000.0)

    for b_i, zc in enumerate(np.linspace(z_band_bole[0], z_band_bole[1], 48)):
        t = t0 + 1.30 + 0.02 * b_i
        S = sensor_origin + (t - t0) * sensor_vel
        f = (apex_z - zc) / h
        bx = rx * f + float(rng.normal(0.0, 0.04))
        by = ry * f + float(rng.normal(0.0, 0.04))
        vx, vy, vz = bx - S[0], by - S[1], zc - S[2]
        # Paired 2-return bole+branch or bole+ground so trajectories stay strongly anchored
        pts_rows.append([bx + 0.12 * vx / abs(vz), by + 0.12 * vy / abs(vz), zc + 0.7, 5.0, 2.0, 1.0, float(psid), t])
        intens_rows.append(430.0)
        pts_rows.append([bx, by, zc, 5.0, 2.0, 2.0, float(psid), t])
        intens_rows.append(1450.0)

    arr = np.asarray(pts_rows, dtype=np.float64)
    arr[:, 0] += shift_xyz[0]
    arr[:, 1] += shift_xyz[1]
    arr[:, 2] += shift_xyz[2]
    return arr, np.asarray(intens_rows, dtype=np.float64)


class TestV12PhysicsStage1(unittest.TestCase):
    def test_01_virtual_steep_als_preserves_gt_height_and_stems(self) -> None:
        rng = np.random.default_rng(101)
        plot = _make_dense_plot(rng)
        h_orig = plot['tree_apices'][:, 2] - plot['tree_bases'][:, 2]

        for slope in (0.0, 35.0, 50.0):
            sim = simulate_steep_als_crop(
                plot['xyz'],
                sem=plot['sem'],
                inst=plot['inst'],
                tree_ids=plot['tree_ids'],
                tree_apices=plot['tree_apices'],
                tree_bases=plot['tree_bases'],
                tree_stem_polylines=plot['tree_stem_polylines'],
                slope_deg=slope,
                upslope_az_rad=0.45,
                ravine_curv=0.25,
                lean_downslope_deg=0.0,
                n_passes=2,
                target_density_pts_m2=18.0,
                rng=np.random.default_rng(1000 + int(slope)),
            )
            h_sim = sim['tree_apices'][:, 2] - sim['tree_bases'][:, 2]
            np.testing.assert_allclose(h_sim, h_orig, atol=1e-4)
            # Check splines connect exact base to exact apex
            np.testing.assert_allclose(sim['tree_stem_polylines'][:, 0, :], sim['tree_bases'], atol=1e-4)
            np.testing.assert_allclose(sim['tree_stem_polylines'][:, -1, :], sim['tree_apices'], atol=1e-4)
            self.assertGreater(len(sim['xyz']), 500)
            self.assertIsNotNone(sim['sem'])
            self.assertIsNotNone(sim['inst'])

    def test_02_joint_multiepoch_volume_recovers_occluded_45deg_stem(self) -> None:
        rng = np.random.default_rng(202)
        slope_tan = 1.0  # 45 deg
        z_base = 300.0
        apex_z = 365.0
        # 8-deg downslope leaner: root at u = +8.0 m (gz_r = 308.0, H_true = 57.0 m, plumb = 65.0 m)
        rx = 8.0
        gz_r = z_base + slope_tan * rx
        h_true = apex_z - gz_r  # 57.0 m

        # Epoch 0 sees upper bole (335..349 m); Epoch 1 sees lower bole (312..328 m) with rigid datum offset
        ep0_pts, ep0_int = _simulate_ray_epoch(
            rng, root_uv=(rx, 0.0), slope_tan=slope_tan, z_base=z_base, apex_z=apex_z,
            sensor_origin=np.array([-20.0, -30.0, z_base + 700.0]), sensor_vel=np.array([40.0, 2.0, 0.0]),
            t0=1000.0, psid=10, z_band_bole=(gz_r + 24.0, gz_r + 38.0),
        )
        ep1_pts, ep1_int = _simulate_ray_epoch(
            rng, root_uv=(rx, 0.0), slope_tan=slope_tan, z_base=z_base, apex_z=apex_z,
            sensor_origin=np.array([30.0, -25.0, z_base + 710.0]), sensor_vel=np.array([-2.0, 45.0, 0.0]),
            t0=2000.0, psid=20, z_band_bole=(gz_r + 4.0, gz_r + 20.0),
            shift_xyz=(0.50, -0.50, -0.85),
        )

        fused_rays, align_info = coregister_epochs_ground_v12([
            {'points': ep0_pts, 'intensity': ep0_int, 'epoch': 'base'},
            {'points': ep1_pts, 'intensity': ep1_int, 'epoch': 're_2023'},
        ])
        self.assertIsNotNone(fused_rays)
        self.assertAlmostEqual(align_info['epochs'][1]['dz_align_m'], 0.85, delta=0.45)

        joint = build_joint_multiepoch_volume_v12(
            [
                {'points': ep0_pts, 'intensity': ep0_int, 'epoch': 'base'},
                {'points': ep1_pts, 'intensity': ep1_int, 'epoch': 're_2023'},
            ],
            apex_xy=(0.0, 0.0),
            upslope_unit_en=np.array([1.0, 0.0]),
            apex_z=apex_z,
            half_xy_m=20.0,
        )
        res = trace_stem_v12(
            joint['vol'], joint['rays'], pass_vols=joint['pass_vols'],
            dtm_res=joint['dtm_res'], apply_tip_bias=False,
        )
        self.assertLess(abs(res['height_m'] - h_true), 2.2)
        self.assertGreater(res['root_uv'][0], 4.5)

    def test_03_epistemic_gating_unmutes_45deg_and_abstains_when_uncertain(self) -> None:
        rng = np.random.default_rng(303)
        slope_tan = 1.0  # 45 deg >= 30 deg threshold that used to hard-mute in v11!
        z_base = 200.0
        apex_z = 260.0
        rx = -7.0  # upslope leaner at u=-7m (gz_r = 193, wait u=+slope? z=200+1*(-7)=193 -> downslope? H=67 vs plumb=60)
        gz_r = z_base + slope_tan * rx
        pts, inten = _simulate_ray_epoch(
            rng, root_uv=(rx, 0.0), slope_tan=slope_tan, z_base=z_base, apex_z=apex_z,
            sensor_origin=np.array([-20.0, -30.0, z_base + 700.0]), sensor_vel=np.array([40.0, 2.0, 0.0]),
            t0=1000.0, psid=10, z_band_bole=(gz_r + 8.0, gz_r + 34.0),
        )
        rays = reconstruct_crop_rays(pts, inten)
        vol, pv = build_conical_beer_lambert_v11(rays, (0.0, 0.0), np.array([1.0, 0.0]), apex_z, float(pts[:, 2].min()), half_xy_m=18.0)
        sp = rays['points']
        n = len(sp)
        h_r = apex_z - gz_r
        f = np.clip((apex_z - sp[:, 2]) / max(h_r, 1.0), 0.0, 1.0)
        stem_x = rx * f
        stem_y = np.zeros(n)

        base_preds = {
            'raw_xyz': sp[:, :3].copy(),
            'p_wood': np.where(sp[:, 3] != 2, 0.90, 0.02),
            'p_ground': np.where(sp[:, 3] == 2, 0.95, 0.02),
            'p_leaf': np.where(sp[:, 3] != 2, 0.08, 0.03),
            'p_inst': np.where(sp[:, 3] != 2, 0.92, 0.0),
            'stem_offset_xy': np.column_stack((stem_x - sp[:, 0], stem_y - sp[:, 1])),
            'base_offset_xy': np.column_stack((np.full(n, rx) - sp[:, 0], np.zeros(n) - sp[:, 1])),
            'sigma_stem_m': np.full(n, 0.35),
            'sigma_base_m': np.full(n, 0.45),
        }

        # Confident neural predictions on 45-deg slope MUST activate (unlike v11)
        preds_low_std = dict(
            base_preds,
            p_wood_std=np.full(n, 0.04),
            p_inst_std=np.full(n, 0.04),
            p_ground_std=np.full(n, 0.04),
        )
        res_conf = trace_stem_v12(vol, rays, pass_vols=pv, ptv3_preds=preds_low_std, apply_tip_bias=False)
        self.assertTrue(res_conf['ptv3_used'])
        self.assertGreater(res_conf['epistemic_diag']['epistemic_wood_gate'], 0.80)
        self.assertGreater(res_conf['epistemic_diag']['epistemic_vote_gate'], 0.80)
        self.assertGreater(res_conf['als_stem_vote_peak'], 0.05)

        # High epistemic TTA uncertainty MUST gracefully abstain to ~0 neural weight
        preds_high_std = dict(
            base_preds,
            p_wood_std=np.full(n, 0.48),
            p_inst_std=np.full(n, 0.48),
            p_ground_std=np.full(n, 0.45),
            sigma_stem_m=np.full(n, 3.5),
            sigma_base_m=np.full(n, 4.0),
        )
        res_unc = trace_stem_v12(vol, rays, pass_vols=pv, ptv3_preds=preds_high_std, apply_tip_bias=False)
        self.assertLess(res_unc['epistemic_diag']['epistemic_wood_gate'], 0.05)
        self.assertLess(res_unc['als_stem_vote_peak'], 0.05)

    def test_04_neural_pground_cuts_cluttered_steep_ravine_dtm_rmse(self) -> None:
        rng = np.random.default_rng(404)
        uu, vv = np.meshgrid(np.linspace(-20.0, 20.0, 41), np.linspace(-20.0, 20.0, 41), indexing='ij')
        uu_f, vv_f = uu.ravel(), vv.ravel()
        # Steep 40 deg ravine terrain
        z_true = 500.0 + math.tan(math.radians(40.0)) * uu_f + 0.012 * (vv_f ** 2)

        # Corrupt ground class (cls==2): add dense low-shrub/boulder spikes labeled cls==2 (+1.5 to +3.5m)
        # AND mislabel half of true central ground hits (|u|<=5, |v|<=5) as cls==5 vegetation
        true_gnd_m = rng.random(len(uu_f)) < 0.70
        central_occl = (np.abs(uu_f) <= 5.5) & (np.abs(vv_f) <= 5.5)
        pts_true = np.column_stack((uu_f[true_gnd_m], vv_f[true_gnd_m], z_true[true_gnd_m] + rng.normal(0.0, 0.04, int(true_gnd_m.sum()))))
        cls_true = np.where(central_occl[true_gnd_m], 5, 2)

        # False cls==2 spikes inside center & slope (shrubs / fallen nurse logs / rootwads)
        n_sp = 260
        su = rng.uniform(-12.0, 12.0, n_sp)
        sv = rng.uniform(-12.0, 12.0, n_sp)
        sz = 500.0 + math.tan(math.radians(40.0)) * su + 0.012 * (sv ** 2) + rng.uniform(1.2, 3.4, n_sp)
        pts_sp = np.column_stack((su, sv, sz))
        cls_sp = np.full(n_sp, 2, dtype=np.int32)

        pts_all = np.vstack((pts_true, pts_sp))
        cls_all = np.concatenate((cls_true, cls_sp)).astype(np.int32)
        is_last = np.ones(len(pts_all), dtype=bool)
        p_ground = np.concatenate((np.full(len(pts_true), 0.94), np.full(n_sp, 0.06)))

        dtm_raw = invert_bare_earth_v11(pts_all, cls_all, half_xy_m=22.0, dxy=0.5, is_last_or_single=is_last, p_ground=None)
        dtm_neural = invert_bare_earth_v11(pts_all, cls_all, half_xy_m=22.0, dxy=0.5, is_last_or_single=is_last, p_ground=p_ground)

        eval_u = np.linspace(-8.0, 8.0, 17)
        ev_uu, ev_vv = np.meshgrid(eval_u, eval_u, indexing='ij')
        ev_u, ev_v = ev_uu.ravel(), ev_vv.ravel()
        z_ev_true = 500.0 + math.tan(math.radians(40.0)) * ev_u + 0.012 * (ev_v ** 2)

        gz_raw, _, _ = eval_dtm_at_uv(dtm_raw, ev_u, ev_v, respect_domain=False)
        gz_neu, _, _ = eval_dtm_at_uv(dtm_neural, ev_u, ev_v, respect_domain=False)
        rmse_raw = float(np.sqrt(np.mean((gz_raw - z_ev_true) ** 2)))
        rmse_neu = float(np.sqrt(np.mean((gz_neu - z_ev_true) ** 2)))
        self.assertLess(rmse_neu, 0.70 * rmse_raw, msg=f'Expected >=30% DTM RMSE reduction: raw={rmse_raw:.3f}, neural={rmse_neu:.3f}')

    def test_05_v11_regression_parity_when_pground_none(self) -> None:
        rng = np.random.default_rng(505)
        pts, inten = _simulate_ray_epoch(
            rng, root_uv=(0.0, 0.0), slope_tan=0.25, z_base=200.0, apex_z=245.0,
            sensor_origin=np.array([-20.0, -30.0, 900.0]), sensor_vel=np.array([40.0, 1.0, 0.0]),
            t0=1000.0, psid=10, z_band_bole=(205.0, 228.0),
        )
        rays = reconstruct_crop_rays(pts, inten)
        vol, pv = build_conical_beer_lambert_v11(rays, (0.0, 0.0), np.array([1.0, 0.0]), 245.0, float(pts[:, 2].min()), half_xy_m=18.0)
        res_v11 = trace_stem_v11(vol, rays, pass_vols=pv, ptv3_preds=None, apply_tip_bias=True)
        res_v12 = trace_stem_v12(vol, rays, pass_vols=pv, ptv3_preds=None, apply_tip_bias=True)
        self.assertEqual(res_v11['height_m'], res_v12['height_m'])
        self.assertEqual(res_v11['root_uv'], res_v12['root_uv'])


if __name__ == '__main__':
    unittest.main()
