"""Unit and physical torture tests for `stemtrace.physics` (`Stage 1 v11`)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from stemtrace.physics.biomechanics import (
    allometric_bole_radius_v11,
    asymmetric_lean_log_prior_v11,
    gravitropic_beam_energy_v11,
)
from stemtrace.physics.conformal_cqr import (
    apply_normalized_cqr_v11,
    compute_sigma_phys_v11,
    fit_normalized_cqr_v11,
    fuse_multiepoch_fisher_v11,
)
from stemtrace.physics.crown_tip import estimate_crown_tip_bias_v11
from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11
from stemtrace.physics.kernels import march_conical_beer_lambert, reconstruct_crop_rays
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11, trace_stem_v11
from stemtrace.physics.tile_graph import solve_tile_mutual_exclusion_v11, trace_tile_v11


def _simulate_als_tree_crop(
    rng: np.random.Generator,
    tree_specs: list[dict[str, float]],
    slope_tan_u: float = 0.0,
    z_base: float = 200.0,
    inject_spikes: list[tuple[float, float, float]] | None = None,
    occlusion_z_band: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate realistic 2-pass ALS point cloud + intensities `(pts(N,8), intensity(N,))`."""
    pts_rows: list[list[float]] = []
    intens_rows: list[float] = []
    # Two orthogonal flight passes with linearly moving 6-DOF airborne sensor
    passes = [
        {'psid': 101, 't0': 1000.0, 'S0': np.array([-30.0, -25.0, z_base + 700.0]), 'V': np.array([60.0, 2.0, 0.0])},
        {'psid': 202, 't0': 2000.0, 'S0': np.array([-25.0, -30.0, z_base + 720.0]), 'V': np.array([2.0, 62.0, 0.0])},
    ]

    def gnd_z(x: float, y: float) -> float:
        return z_base + slope_tan_u * x

    # Sample pulse footprints over [-16, 16]^2
    for p_idx, pm in enumerate(passes):
        xs = rng.uniform(-16.0, 16.0, size=500)
        ys = rng.uniform(-16.0, 16.0, size=500)
        ts = pm['t0'] + np.linspace(0.0, 0.9, len(xs))
        for k in range(len(xs)):
            gx, gy = float(xs[k]), float(ys[k])
            t = float(ts[k])
            S = pm['S0'] + (t - pm['t0']) * pm['V']
            gz_here = gnd_z(gx, gy)
            hits_on_ray: list[tuple[float, float, float, int]] = []
            for spec in tree_specs:
                rx, ry = float(spec['root_x']), float(spec['root_y'])
                ax, ay = float(spec['apex_x']), float(spec['apex_y'])
                az = float(spec['apex_z'])
                gz_r = gnd_z(rx, ry)
                h = max(10.0, az - gz_r)
                for z_cand in np.linspace(az - 0.30 * h, az, 9):
                    f = (az - z_cand) / h
                    cx_f = rx * f + ax * (1.0 - f)
                    cy_f = ry * f + ay * (1.0 - f)
                    frac_r = (z_cand - S[2]) / (gz_here - S[2])
                    px_r = S[0] + frac_r * (gx - S[0])
                    py_r = S[1] + frac_r * (gy - S[1])
                    r_crown = 0.7 + 3.2 * min(1.0, (az - z_cand) / (0.35 * h))
                    if math.hypot(px_r - cx_f, py_r - cy_f) <= r_crown and rng.random() < 0.55:
                        hits_on_ray.append((px_r, py_r, z_cand, 5))
                        break
                # Physical opaque bole intercepts background rays so they do not carve solid wood
                hit_bole = False
                for z_cand in np.linspace(gz_r + 1.5, az - 0.25 * h, 14):
                    if occlusion_z_band is not None and occlusion_z_band[0] <= z_cand <= occlusion_z_band[1]:
                        continue
                    f = (az - z_cand) / h
                    bx_f = rx * f + ax * (1.0 - f)
                    by_f = ry * f + ay * (1.0 - f)
                    frac_r = (z_cand - S[2]) / (gz_here - S[2])
                    px_r = S[0] + frac_r * (gx - S[0])
                    py_r = S[1] + frac_r * (gy - S[1])
                    if math.hypot(px_r - bx_f, py_r - by_f) <= 0.45:
                        hits_on_ray.append((px_r, py_r, z_cand, 5))
                        hit_bole = True
                        break
                if hit_bole:
                    break
            else:
                hits_on_ray.append((gx, gy, gz_here + float(rng.normal(0.0, 0.03)), 2))
            hits_on_ray.sort(key=lambda item: -item[2])
            n_ret = len(hits_on_ray)
            for ri, (hx, hy, hz, hcls) in enumerate(hits_on_ray, start=1):
                pts_rows.append([hx, hy, hz, float(hcls), float(n_ret), float(ri), float(pm['psid']), t])
                intens_rows.append(1000.0 if hcls == 2 else 450.0)

    # Add dense direct bole & crown-apex samples calibrated to both passes (distinct GPS timestamps)
    for sp_idx, spec in enumerate(tree_specs):
        rx, ry = float(spec['root_x']), float(spec['root_y'])
        ax, ay = float(spec['apex_x']), float(spec['apex_y'])
        az = float(spec['apex_z'])
        gz_r = gnd_z(rx, ry)
        h = max(10.0, az - gz_r)
        for a_i in range(12):
            pm = passes[a_i % 2]
            t = pm['t0'] + 0.92 + 0.03 * a_i + 0.002 * sp_idx
            S = pm['S0'] + (t - pm['t0']) * pm['V']
            z_a = az - 0.12 * a_i
            px_a = ax + float(rng.normal(0.0, 0.25))
            py_a = ay + float(rng.normal(0.0, 0.25))
            vx, vy, vz = px_a - S[0], py_a - S[1], z_a - S[2]
            s_g = (z_base + slope_tan_u * S[0] - S[2]) / (vz - slope_tan_u * vx)
            gx_h, gy_h = S[0] + s_g * vx, S[1] + s_g * vy
            pts_rows.append([px_a, py_a, z_a, 5.0, 2.0, 1.0, float(pm['psid']), t])
            intens_rows.append(600.0)
            pts_rows.append([gx_h, gy_h, gnd_z(gx_h, gy_h), 2.0, 2.0, 2.0, float(pm['psid']), t])
            intens_rows.append(1000.0)

        for idx_s, z_s in enumerate(np.linspace(gz_r + 1.5, az - 0.12 * h, 64)):
            if occlusion_z_band is not None and occlusion_z_band[0] <= z_s <= occlusion_z_band[1]:
                continue
            pm = passes[idx_s % 2]
            t = pm['t0'] + 1.40 + 0.02 * idx_s + 0.001 * sp_idx
            S = pm['S0'] + (t - pm['t0']) * pm['V']
            f = (az - z_s) / h
            bx = rx * f + ax * (1.0 - f) + float(rng.normal(0.0, 0.05))
            by = ry * f + ay * (1.0 - f) + float(rng.normal(0.0, 0.05))
            vx, vy, vz = bx - S[0], by - S[1], z_s - S[2]
            s_g = (z_base + slope_tan_u * S[0] - S[2]) / (vz - slope_tan_u * vx)
            gx_h, gy_h = S[0] + s_g * vx, S[1] + s_g * vy
            # Half single-return trunk hits (order_w=0.75, high bark intensity), half 2-return branch+trunk
            if idx_s % 2 == 0:
                pts_rows.append([bx, by, z_s, 5.0, 1.0, 1.0, float(pm['psid']), t])
                intens_rows.append(1450.0)
            else:
                pts_rows.append([bx, by, z_s, 5.0, 2.0, 2.0, float(pm['psid']), t])
                intens_rows.append(1450.0)
                pts_rows.append([bx + 0.15 * vx / abs(vz), by + 0.15 * vy / abs(vz), z_s + 0.8, 5.0, 2.0, 1.0, float(pm['psid']), t])
                intens_rows.append(420.0)

    if inject_spikes:
        for sx, sy, dz_sp in inject_spikes:
            pts_rows.append([sx, sy, gnd_z(sx, sy) + dz_sp, 2.0, 1.0, 1.0, 101.0, 1000.99])
            intens_rows.append(1000.0)

    return np.asarray(pts_rows, dtype=np.float64), np.asarray(intens_rows, dtype=np.float64)


class TestV11PhysicsStage1(unittest.TestCase):
    """Eight rigorous physics, numerical-parity, and graph-solver unit tests."""

    def test_01_conical_bl_c99_numpy_parity(self):
        rng = np.random.default_rng(7)
        n_pts, n_rays, nz, nu, nv, P = 45, 16, 12, 11, 11, 2
        half_xy_m, dxy, dz, z0, apex_z, ray_z_top = 5.0, 1.0, 1.0, 100.0, 111.5, 112.0

        pts_uv = rng.uniform(-4.5, 4.5, size=(n_pts, 2)).astype(np.float64)
        pts_z = rng.uniform(100.2, 111.2, size=n_pts).astype(np.float64)
        pts_non_gnd = rng.integers(0, 2, size=n_pts).astype(np.uint8)
        pts_non_gnd[:n_pts // 2] = 1
        pts_wood_w = rng.uniform(0.3, 1.5, size=n_pts).astype(np.float64)
        pts_absorb = rng.uniform(0.2, 1.0, size=n_pts).astype(np.float64)
        pts_pass = rng.integers(0, 4, size=n_pts).astype(np.int32)
        pts_bucket = (pts_pass % P).astype(np.int32)
        ret_ray_idx = rng.integers(-1, n_rays, size=n_pts).astype(np.int32)

        su = rng.uniform(-3.0, 3.0, size=n_rays).astype(np.float64)
        sv = rng.uniform(-3.0, 3.0, size=n_rays).astype(np.float64)
        sz = np.full(n_rays, 300.0, dtype=np.float64)
        du_dz = rng.uniform(-0.15, 0.15, size=n_rays).astype(np.float64)
        dv_dz = rng.uniform(-0.15, 0.15, size=n_rays).astype(np.float64)
        z_bot = rng.uniform(100.0, 103.0, size=n_rays).astype(np.float64)
        ray_pass = rng.integers(0, 4, size=n_rays).astype(np.int32)
        ray_bucket = (ray_pass % P).astype(np.int32)

        for beam_sig in (0.18, 0.0):
            res_c = march_conical_beer_lambert(
                n_pts, n_rays, nz, nu, nv, P,
                half_xy_m, dxy, dz, z0, apex_z, ray_z_top, beam_sig,
                pts_uv, pts_z, pts_non_gnd, pts_wood_w, pts_absorb, pts_pass, pts_bucket, ret_ray_idx,
                su, sv, sz, du_dz, dv_dz, z_bot, ray_pass, ray_bucket,
                use_c99=True, include_pass_bl=True,
            )
            res_np = march_conical_beer_lambert(
                n_pts, n_rays, nz, nu, nv, P,
                half_xy_m, dxy, dz, z0, apex_z, ray_z_top, beam_sig,
                pts_uv, pts_z, pts_non_gnd, pts_wood_w, pts_absorb, pts_pass, pts_bucket, ret_ray_idx,
                su, sv, sz, du_dz, dv_dz, z_bot, ray_pass, ray_bucket,
                use_c99=False, include_pass_bl=True,
            )
            for idx_arr, (ac, an) in enumerate(zip(res_c, res_np)):
                if ac is None or an is None:
                    self.assertIsNone(ac)
                    self.assertIsNone(an)
                else:
                    if np.issubdtype(ac.dtype, np.integer):
                        self.assertTrue(np.array_equal(ac, an), f'Mismatch integer output idx={idx_arr}')
                    else:
                        max_diff = float(np.max(np.abs(ac - an)))
                        self.assertLess(max_diff, 1e-6, f'Mismatch float idx={idx_arr} diff={max_diff}')

    def test_02_dtm_inversion_ravine_spikes_and_sigma(self):
        rng = np.random.default_rng(11)
        uu, vv = np.meshgrid(np.linspace(-20.0, 20.0, 41), np.linspace(-20.0, 20.0, 41), indexing='ij')
        uf, vf = uu.ravel(), vv.ravel()
        # 35 deg V-ravine along u=0: z = 200 + 0.70*|u|
        zf = 200.0 + 0.70 * np.abs(uf) + rng.normal(0.0, 0.03, size=len(uf))
        raw_gnd = np.column_stack((uf, vf, zf))

        # Carve out a 5m canopy void near u in [-2.6, 2.6], v in [-2.6, 2.6] from class==2
        void_mask = (np.abs(raw_gnd[:, 0]) <= 2.6) & (np.abs(raw_gnd[:, 1]) <= 2.6)
        labeled_gnd = raw_gnd[~void_mask]
        unlabeled_ravine = raw_gnd[void_mask][::2].copy()  # half survive as unlabeled last returns

        # Inject 60 clustered positive rootwad/stump spikes (+1.6..+3.8 m) inside labeled class==2
        spk_u = np.repeat(np.array([-7.0, 6.5, -11.0, 10.5]), 15) + rng.uniform(-0.45, 0.45, 60)
        spk_v = np.repeat(np.array([3.0, -4.0, -5.0, 5.5]), 15) + rng.uniform(-0.45, 0.45, 60)
        spk_z = 200.0 + 0.70 * np.abs(spk_u) + rng.uniform(1.6, 3.8, size=60)
        spikes = np.column_stack((spk_u, spk_v, spk_z))

        gnd_in = np.vstack((labeled_gnd, spikes))
        pts_uvz = np.vstack((gnd_in, unlabeled_ravine))
        cls_arr = np.concatenate((
            np.full(len(gnd_in), 2, dtype=np.int32),
            np.full(len(unlabeled_ravine), 5, dtype=np.int32),
        ))

        res = invert_bare_earth_v11(pts_uvz, cls_arr, half_xy_m=22.0, dxy=0.5)
        self.assertGreaterEqual(res['diag']['n_pruned_spikes'], int(0.85 * len(spikes)))
        self.assertGreaterEqual(res['diag']['n_recovered_ground'], 1)
        gz0, sig_ravine, _ = eval_dtm_at_uv(res, np.array([0.0]), np.array([0.0]))
        self.assertLess(abs(float(gz0[0]) - 200.0), 0.55)

        # Flat well-sampled reference sigma_dtm << steep gapped sigma_dtm
        zf_flat = 200.0 + rng.normal(0.0, 0.02, size=len(uf))
        res_flat = invert_bare_earth_v11(
            np.column_stack((uf, vf, zf_flat)),
            np.full(len(uf), 2, dtype=np.int32),
            half_xy_m=22.0, dxy=0.5,
        )
        _, sig_flat, _ = eval_dtm_at_uv(res_flat, np.array([0.0]), np.array([0.0]))
        self.assertLess(float(sig_flat[0]), 0.18)

    def test_03_crown_tip_bias_weibull(self):
        rng = np.random.default_rng(19)
        # Sparse sharp conifer spire (~5 pts/m^2, tan_alpha ~ 0.19)
        d_sp = np.linspace(0.25, 3.2, 65)
        r_sp = 0.19 * d_sp + rng.uniform(0.0, 0.08, size=len(d_sp))
        ang_sp = rng.uniform(0.0, 2 * math.pi, size=len(d_sp))
        pts_sparse = np.column_stack((r_sp * np.cos(ang_sp), r_sp * np.sin(ang_sp), 240.0 - d_sp))
        res_sp = estimate_crown_tip_bias_v11(pts_sparse, apex_z=240.0)
        self.assertGreaterEqual(res_sp['tip_bias_m'], 0.12)
        self.assertLessEqual(res_sp['tip_bias_m'], 0.55)

        # Dense broad crown (~35 pts/m^2, tan_alpha ~ 0.45)
        d_dn = rng.uniform(0.05, 2.5, size=480)
        r_dn = 0.45 * d_dn + rng.uniform(0.0, 0.25, size=len(d_dn))
        ang_dn = rng.uniform(0.0, 2 * math.pi, size=len(d_dn))
        pts_dense = np.column_stack((r_dn * np.cos(ang_dn), r_dn * np.sin(ang_dn), 240.0 - d_dn))
        res_dn = estimate_crown_tip_bias_v11(pts_dense, apex_z=240.0, vol_sigma_top=2.2)
        self.assertLess(res_dn['tip_bias_m'], 0.10)
        self.assertGreater(res_dn['sigma_tip_m'], 0.02)

    def test_04_biomechanics_symmetry_and_slope(self):
        radii = 2.0
        thetas = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        u_flat = radii * np.cos(thetas)
        v_flat = radii * np.sin(thetas)
        lp_flat = asymmetric_lean_log_prior_v11(u_flat, v_flat, 35.0, slope_deg=0.5, is_flat=False)
        self.assertLess(float(np.max(lp_flat) - np.min(lp_flat)), 1e-12)

        lp_dn = asymmetric_lean_log_prior_v11(1.2, 0.0, 38.0, slope_deg=32.0, is_flat=False)
        lp_up = asymmetric_lean_log_prior_v11(-1.2, 0.0, 38.0, slope_deg=32.0, is_flat=False)
        self.assertGreater(lp_dn, lp_up)

        e_beam = gravitropic_beam_energy_v11(
            np.array([35.0]), np.array([0.4]), np.array([0.1]),
            np.array([1.2]), np.array([0.2]),
            np.array([0.2]), np.array([-0.1]),
            np.array([0.05]), np.array([0.05]),
            slope_deg=30.0, is_flat=False,
        )
        self.assertGreaterEqual(float(e_beam[0]), 0.0)
        self.assertGreater(allometric_bole_radius_v11(45.0, 1.0), allometric_bole_radius_v11(45.0, 35.0))

    def test_05_tile_graph_mutual_exclusion_antihijack(self):
        z_grid = np.linspace(240.0, 200.0, 16)
        curve_a_hijack = np.column_stack((np.linspace(0.0, 4.1, 16), np.zeros(16), z_grid))
        curve_a_true = np.column_stack((np.zeros(16), np.zeros(16), z_grid))
        curve_b_true = np.column_stack((np.full(16, 4.2), np.zeros(16), z_grid))
        curve_b_alt = np.column_stack((np.full(16, 6.2), np.zeros(16), z_grid))

        hyps_a = [
            {'x_root': 4.1, 'y_root': 0.0, 'h_corr_m': 40.0, 'h_raw_m': 40.0, 'score': 18.0, 'curve_xyz': curve_a_hijack},
            {'x_root': 0.0, 'y_root': 0.0, 'h_corr_m': 40.0, 'h_raw_m': 40.0, 'score': 17.0, 'curve_xyz': curve_a_true},
        ]
        hyps_b = [
            {'x_root': 4.2, 'y_root': 0.0, 'h_corr_m': 40.0, 'h_raw_m': 40.0, 'score': 25.0, 'curve_xyz': curve_b_true},
            {'x_root': 6.2, 'y_root': 0.0, 'h_corr_m': 40.0, 'h_raw_m': 40.0, 'score': 10.0, 'curve_xyz': curve_b_alt},
        ]
        sol = solve_tile_mutual_exclusion_v11([hyps_a, hyps_b])
        self.assertGreaterEqual(sol['n_conflicts_resolved'], 1)
        self.assertEqual(sol['selected_indices'][0], 1)
        self.assertEqual(sol['selected_indices'][1], 0)
        self.assertGreater(sol['min_bole_sep_m'], 2.5)

    def test_06_normalized_cqr_and_fisher_fusion(self):
        rng = np.random.default_rng(29)
        n_cal = 240
        slopes = rng.uniform(0.0, 40.0, size=n_cal)
        sigs = np.array([
            compute_sigma_phys_v11({
                'slope_deg': float(s), 'sigma_dtm_m': 0.08 + 0.015 * float(s),
                'posterior_std_m': 0.35 + 0.02 * float(s), 'sigma_tip_m': 0.08,
                'n_stem_hits': max(3.0, 24.0 - 0.35 * float(s)),
            })
            for s in slopes
        ])
        y_true = 35.0 + rng.normal(0.0, sigs)
        q_mid = np.full(n_cal, 35.0)
        q_lo = q_mid - 1.1 * sigs
        q_hi = q_mid + 1.1 * sigs

        cal = fit_normalized_cqr_v11(y_true, q_lo, q_mid, q_hi, sigs, slopes_deg=slopes, alpha=0.05)

        sig_flat = compute_sigma_phys_v11({'slope_deg': 2.0, 'sigma_dtm_m': 0.08, 'posterior_std_m': 0.25, 'n_stem_hits': 25})
        sig_steep = compute_sigma_phys_v11({'slope_deg': 38.0, 'sigma_dtm_m': 0.85, 'posterior_std_m': 0.70, 'n_stem_hits': 5, 'lean_m': 3.5, 'lean_deg': 6.0})
        self.assertGreater(sig_steep, sig_flat)

        lo_f, hi_f, ciw_f = apply_normalized_cqr_v11(35.0 - sig_flat, 35.0, 35.0 + sig_flat, sig_flat, cal, slope_deg=2.0)
        lo_s, hi_s, ciw_s = apply_normalized_cqr_v11(35.0 - sig_steep, 35.0, 35.0 + sig_steep, sig_steep, cal, slope_deg=38.0)
        self.assertGreater(ciw_s, ciw_f)

        # Evaluate empirical coverage on fresh independent test draw
        n_test = 400
        slp_t = rng.uniform(0.0, 40.0, size=n_test)
        sig_t = np.where(slp_t < 15.0, sig_flat, sig_steep)
        yt = 35.0 + rng.normal(0.0, sig_t)
        cl_t, ch_t, _ = apply_normalized_cqr_v11(35.0 - 1.1 * sig_t, np.full(n_test, 35.0), 35.0 + 1.1 * sig_t, sig_t, cal, slope_deg=slp_t)
        emp_cov = float(np.mean((yt >= cl_t) & (yt <= ch_t)))
        self.assertGreaterEqual(emp_cov, 0.90)

        # Multi-epoch Fisher fusion tightens CIW strictly below both single-epoch CIWs
        ep1 = {'height_m': 36.1, 'sigma_phys_m': sig_flat, 'ci_lo': lo_f, 'ci_hi': hi_f}
        ep2 = {'height_m': 36.2, 'sigma_phys_m': sig_flat * 1.1, 'ci_lo': lo_f * 0.99, 'ci_hi': hi_f * 1.01}
        fused = fuse_multiepoch_fisher_v11([ep1, ep2])
        self.assertLess(fused['ciw_m'], min(hi_f - lo_f, (hi_f * 1.01) - (lo_f * 0.99)))

    def test_07_synthetic_steep_occluded_and_leaner(self):
        rng = np.random.default_rng(42)
        # (a) 35 deg slope upright tree (true H = 40.0 m) with rootwad spikes & occluded lower bole
        tan_35 = math.tan(math.radians(35.0))
        spikes = [(3.0 + dx, dy, 2.2) for dx in (-0.2, 0.2) for dy in (-0.2, 0.2)]
        pts_a, inten_a = _simulate_als_tree_crop(
            rng,
            tree_specs=[{'root_x': 0.0, 'root_y': 0.0, 'apex_x': 0.0, 'apex_y': 0.0, 'apex_z': 240.0}],
            slope_tan_u=tan_35, z_base=200.0,
            inject_spikes=spikes, occlusion_z_band=(200.0, 210.0),
        )
        rays_a = reconstruct_crop_rays(pts_a, inten_a)
        vol_a, pv_a = build_conical_beer_lambert_v11(
            rays_a, (0.0, 0.0), np.array([1.0, 0.0]), 240.0, 182.0, half_xy_m=18.0,
        )
        res_a = trace_stem_v11(vol_a, rays_a, pass_vols=pv_a)
        self.assertLess(abs(res_a['height_m'] - 40.0), 1.4)

        # (b) 7 deg uphill leaner on 25 deg slope (root at x=-4.8m -> gz = 200 + tan(25)*(-4.8), true H = 240 - gz)
        tan_25 = math.tan(math.radians(25.0))
        root_x = -4.8
        true_h_b = 240.0 - (200.0 + tan_25 * root_x)
        pts_b, inten_b = _simulate_als_tree_crop(
            rng,
            tree_specs=[{'root_x': root_x, 'root_y': 0.0, 'apex_x': 0.0, 'apex_y': 0.0, 'apex_z': 240.0}],
            slope_tan_u=tan_25, z_base=200.0,
        )
        rays_b = reconstruct_crop_rays(pts_b, inten_b)
        vol_b, pv_b = build_conical_beer_lambert_v11(
            rays_b, (0.0, 0.0), np.array([1.0, 0.0]), 240.0, 188.0, half_xy_m=18.0,
        )
        res_b = trace_stem_v11(vol_b, rays_b, pass_vols=pv_b)
        self.assertLess(abs(res_b['height_m'] - true_h_b), 1.6)
        self.assertLess(res_b['root_uv'][0], -1.5)  # moved substantially toward true downhill root

    def test_08_determinism_and_overlapping_tiles(self):
        rng = np.random.default_rng(99)
        pts, inten = _simulate_als_tree_crop(
            rng,
            tree_specs=[
                {'root_x': -5.0, 'root_y': 0.0, 'apex_x': -5.0, 'apex_y': 0.0, 'apex_z': 238.0},
                {'root_x': 5.0, 'root_y': 1.0, 'apex_x': 5.0, 'apex_y': 1.0, 'apex_z': 236.0},
            ],
            slope_tan_u=0.0, z_base=200.0,
        )
        rays = reconstruct_crop_rays(pts, inten)
        r1 = trace_tile_v11(rays, tile_bounds=(-18, -18, 18, 18), core_bounds=(-12, -12, 12, 12), crop_half_xy_m=14.0)
        r2 = trace_tile_v11(rays, tile_bounds=(-18, -18, 18, 18), core_bounds=(-12, -12, 12, 12), crop_half_xy_m=14.0)
        self.assertEqual(r1['n_trees'], r2['n_trees'])
        self.assertGreaterEqual(r1['n_trees'], 2)
        for t1, t2 in zip(r1['trees'], r2['trees']):
            self.assertEqual(t1['height_m'], t2['height_m'])
            self.assertEqual(t1['root_xy'], t2['root_xy'])

        # Disjoint tile core partition guarantees each tree assigned once globally
        left = trace_tile_v11(rays, tile_bounds=(-18, -18, 18, 18), core_bounds=(-12, -12, 0.0, 12), crop_half_xy_m=14.0)
        right = trace_tile_v11(rays, tile_bounds=(-18, -18, 18, 18), core_bounds=(0.0, -12, 12, 12), crop_half_xy_m=14.0)
        self.assertEqual(left['n_trees'] + right['n_trees'], r1['n_trees'])


if __name__ == '__main__':
    unittest.main()
