"""Virtual Steep-Cliff ALS Simulator transforming dense TLS/ULS forest plots into realistic 0-55 deg airborne LiDAR."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


def _estimate_native_ground_z(xyz: np.ndarray, sem: np.ndarray | None = None) -> np.ndarray:
    """Estimate smooth native ground elevation at every point XY without leaking non-ground vegetation."""
    n = len(xyz)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if sem is not None and int((sem == 0).sum()) >= 16:
        g_xyz = xyz[sem == 0]
    else:
        # 2.5m macro-cell 5th-percentile fallback when explicit ground labels are absent
        cx = np.floor((xyz[:, 0] - xyz[:, 0].min()) / 2.5).astype(np.int64)
        cy = np.floor((xyz[:, 1] - xyz[:, 1].min()) / 2.5).astype(np.int64)
        keys = cx * 100003 + cy
        order = np.argsort(keys, kind='mergesort')
        ks = keys[order]
        first = np.r_[True, ks[1:] != ks[:-1]]
        starts = np.flatnonzero(first)
        ends = np.r_[starts[1:], len(ks)]
        pts_g = []
        for s_i, e_i in zip(starts, ends):
            idx = order[s_i:e_i]
            p_sub = xyz[idx]
            zi = float(np.percentile(p_sub[:, 2], 5.0))
            pts_g.append([float(np.mean(p_sub[:, 0])), float(np.mean(p_sub[:, 1])), zi])
        g_xyz = np.asarray(pts_g, dtype=np.float64)
        if len(g_xyz) < 4:
            return np.full(n, float(np.min(xyz[:, 2])), dtype=np.float64)

    stride = max(1, len(g_xyz) // 4000)
    g_ref = g_xyz[::stride]
    tree = cKDTree(g_ref[:, :2])
    k = min(6, len(g_ref))
    dists, idx = tree.query(xyz[:, :2], k=k)
    if k == 1:
        return g_ref[idx, 2]
    w = 1.0 / np.maximum(dists, 0.25) ** 2
    return np.sum(w * g_ref[idx, 2], axis=1) / np.sum(w, axis=1)


def simulate_steep_als_crop(
    xyz: np.ndarray,
    *,
    sem: np.ndarray | None = None,
    inst: np.ndarray | None = None,
    tree_ids: np.ndarray | None = None,
    tree_apices: np.ndarray | None = None,
    tree_bases: np.ndarray | None = None,
    tree_stem_polylines: np.ndarray | None = None,
    slope_deg: float = 35.0,
    upslope_az_rad: float = 0.0,
    ravine_curv: float = 0.0,
    lean_downslope_deg: float = 0.0,
    lean_crossslope_deg: float = 0.0,
    n_passes: int = 2,
    scan_angle_deg: float = 18.0,
    target_density_pts_m2: float = 14.0,
    bole_shadow_strength: float = 0.45,
    ground_gap_prob: float = 0.25,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Synthesize a steep-slope multi-pass ALS crop with exact analytical 3D ground-truth tree targets.

    Every non-ground tree moves rigidly with its root anchor along the warped slope plus smooth
    quadratic cantilever lean (preserving exact `H_true = z_apex' - z_base'` when upright and exact
    transformed base/apex/spline targets under arbitrary slope/lean), then undergoes multi-pass
    off-nadir Beer-Lambert ray-casting occlusion and realistic ALS point thinning.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    pts = np.asarray(xyz, dtype=np.float64)[:, :3].copy()
    n_in = len(pts)
    if n_in == 0:
        raise ValueError('Empty point cloud passed to simulate_steep_als_crop')

    sem_arr = None if sem is None else np.asarray(sem, dtype=np.int32).copy()
    inst_arr = None if inst is None else np.asarray(inst, dtype=np.int32).copy()
    z_gnd_0 = _estimate_native_ground_z(pts, sem_arr)
    cx = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
    cy = float(0.5 * (pts[:, 1].min() + pts[:, 1].max()))

    c_az = math.cos(float(upslope_az_rad))
    s_az = math.sin(float(upslope_az_rad))
    tan_slp = math.tan(math.radians(float(slope_deg)))

    def _warp_dz(x_a: np.ndarray | float, y_a: np.ndarray | float) -> np.ndarray | float:
        dx = np.asarray(x_a, dtype=np.float64) - cx
        dy = np.asarray(y_a, dtype=np.float64) - cy
        # Negative sign aligns positive slope Gradient with downhill u>0? Use +u upslope or arbitrary azimuth
        u = dx * c_az + dy * s_az
        v = -dx * s_az + dy * c_az
        return tan_slp * u + float(ravine_curv) * (v ** 2) * 0.015

    # Map each point's root anchor for rigid terrain-elevation shifting
    pts_dz_warp = _warp_dz(pts[:, 0], pts[:, 1])
    root_u_shift = np.zeros(n_in, dtype=np.float64)
    root_v_shift = np.zeros(n_in, dtype=np.float64)
    pts_z_warp = np.asarray(pts_dz_warp, dtype=np.float64)

    # Identify per-tree height above root and root shift
    h_above_root = np.maximum(0.0, pts[:, 2] - z_gnd_0)
    t_apx_out = None if tree_apices is None else np.asarray(tree_apices, dtype=np.float64).copy()
    t_bas_out = None if tree_bases is None else np.asarray(tree_bases, dtype=np.float64).copy()
    t_spl_out = None if tree_stem_polylines is None else np.asarray(tree_stem_polylines, dtype=np.float64).copy()

    tan_lu = math.tan(math.radians(float(lean_downslope_deg)))
    tan_lv = math.tan(math.radians(float(lean_crossslope_deg)))
    lean_u_world = tan_lu * (-c_az) + tan_lv * (-s_az)  # local (u, v) mapped to (x, y)
    lean_v_world = tan_lu * (-s_az) + tan_lv * (c_az)

    def _apply_cantilever_lean(x0: np.ndarray, y0: np.ndarray, hag: np.ndarray, h_tot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = np.clip(hag / np.maximum(h_tot, 1.0), 0.0, 1.0)
        # Quadratic beam sweep matching cantilever mechanics while preserving exact H_vert
        sweep = 0.55 * f + 0.45 * (f ** 2)
        dx_l = sweep * hag * lean_u_world
        dy_l = sweep * hag * lean_v_world
        # Keep vertical projection strictly consistent when upright, slight geometric foreshortening on strong leaners
        cos_l = math.sqrt(max(0.85, 1.0 / (1.0 + tan_lu ** 2 + tan_lv ** 2)))
        z_drop = (1.0 - cos_l) * hag * 0.25
        return x0 + dx_l, y0 + dy_l, -z_drop

    h_tot_pt = np.maximum(h_above_root.max() if n_in else 10.0, 1.0) * np.ones(n_in, dtype=np.float64)
    is_gnd = (sem_arr == 0) if sem_arr is not None else (h_above_root < 0.35)

    if inst_arr is not None and t_bas_out is not None and tree_ids is not None and len(tree_ids) > 0:
        id_to_idx = {int(tid): k for k, tid in enumerate(tree_ids)}
        for k_t, tid_val in enumerate(tree_ids):
            xb, yb, zb = t_bas_out[k_t]
            dz_root = float(_warp_dz(xb, yb))
            t_bas_out[k_t, 2] = zb + dz_root

            if t_apx_out is not None and k_t < len(t_apx_out):
                h_t = max(float(t_apx_out[k_t, 2] - zb), 1.0)
                t_apx_out[k_t, 2] = t_apx_out[k_t, 2] + dz_root
                ax_l, ay_l, az_drop = _apply_cantilever_lean(
                    np.array([t_apx_out[k_t, 0]]), np.array([t_apx_out[k_t, 1]]),
                    np.array([h_t]), np.array([h_t]),
                )
                t_apx_out[k_t, 0], t_apx_out[k_t, 1], t_apx_out[k_t, 2] = float(ax_l[0]), float(ay_l[0]), float(t_apx_out[k_t, 2] + az_drop[0])
            else:
                h_t = 25.0

            if t_spl_out is not None and k_t < len(t_spl_out):
                hag_s = np.maximum(0.0, t_spl_out[k_t, :, 2] - zb)
                sx_l, sy_l, sz_drop = _apply_cantilever_lean(
                    t_spl_out[k_t, :, 0], t_spl_out[k_t, :, 1], hag_s, np.full_like(hag_s, h_t),
                )
                t_spl_out[k_t, :, 0] = sx_l
                t_spl_out[k_t, :, 1] = sy_l
                t_spl_out[k_t, :, 2] = t_spl_out[k_t, :, 2] + dz_root + sz_drop

            m_t = (inst_arr == int(tid_val)) & (~is_gnd)
            if m_t.any():
                pts_z_warp[m_t] = dz_root
                hag_t = np.maximum(0.0, pts[m_t, 2] - zb)
                h_above_root[m_t] = hag_t
                h_tot_pt[m_t] = h_t
                px_l, py_l, pz_drop = _apply_cantilever_lean(
                    pts[m_t, 0], pts[m_t, 1], hag_t, np.full_like(hag_t, h_t),
                )
                pts[m_t, 0] = px_l
                pts[m_t, 1] = py_l
                pts[m_t, 2] = pts[m_t, 2] + pz_drop
        # Apply lean/warp only cleanly once for unregistered veg if any
        unreg_veg = (~is_gnd) & (~np.isin(inst_arr, list(id_to_idx.keys())))
        if unreg_veg.any():
            pts_z_warp[unreg_veg] = np.asarray(_warp_dz(pts[unreg_veg, 0], pts[unreg_veg, 1]))
    else:
        # Unsegmented plot: transform bases/apices if provided, warp vegetation smoothly via macro-cell root
        if t_bas_out is not None and len(t_bas_out) > 0:
            dz_b = np.asarray(_warp_dz(t_bas_out[:, 0], t_bas_out[:, 1]), dtype=np.float64)
            t_bas_out[:, 2] += dz_b
            if t_apx_out is not None and len(t_apx_out) == len(t_bas_out):
                h_b = np.maximum(t_apx_out[:, 2] - (t_bas_out[:, 2] - dz_b), 1.0)
                t_apx_out[:, 2] += dz_b
                ax_l, ay_l, az_d = _apply_cantilever_lean(t_apx_out[:, 0], t_apx_out[:, 1], h_b, h_b)
                t_apx_out[:, 0], t_apx_out[:, 1], t_apx_out[:, 2] = ax_l, ay_l, t_apx_out[:, 2] + az_d
        non_g = ~is_gnd
        if non_g.any():
            px_l, py_l, pz_d = _apply_cantilever_lean(pts[non_g, 0], pts[non_g, 1], h_above_root[non_g], h_tot_pt[non_g])
            pts[non_g, 0], pts[non_g, 1], pts[non_g, 2] = px_l, py_l, pts[non_g, 2] + pz_d

    pts[:, 2] = pts[:, 2] + pts_z_warp

    # Multi-pass airborne Beer-Lambert ray-casting & ALS thinning
    area_m2 = max(100.0, float((pts[:, 0].max() - pts[:, 0].min()) * (pts[:, 1].max() - pts[:, 1].min())))
    n_passes = max(1, int(n_passes))
    pass_angles = (
        np.linspace(-float(scan_angle_deg), float(scan_angle_deg), n_passes)
        if n_passes > 1
        else np.array([rng.uniform(-float(scan_angle_deg), float(scan_angle_deg))])
    )
    z_top_scene = float(pts[:, 2].max()) + 20.0
    sensor_z = float(pts[:, 2].max()) + 450.0

    # Fast beam-aligned 0.75 m bin cumulative overhead attenuation proxy per pass
    pass_keep = np.zeros(n_in, dtype=bool)
    pass_idx_out = np.zeros(n_in, dtype=np.int32)
    ret_num_out = np.ones(n_in, dtype=np.float64)
    num_ret_out = np.ones(n_in, dtype=np.float64)
    sensor_azs = rng.uniform(0.0, 2.0 * math.pi, size=n_passes)
    base_prob_per_pass = min(1.0, (float(target_density_pts_m2) * area_m2) / max(float(n_in) * n_passes * 0.45, 1.0))

    for p_i, (ang_deg, fly_az) in enumerate(zip(pass_angles, sensor_azs)):
        tan_b = math.tan(math.radians(float(ang_deg)))
        # Project each point down along slant ray to reference elevation z=cx_z=0 so colinear canopy aligns cleanly
        ray_dx_dz = tan_b * math.cos(float(fly_az))
        ray_dy_dz = tan_b * math.sin(float(fly_az))
        px_proj = pts[:, 0] - ray_dx_dz * pts[:, 2]
        py_proj = pts[:, 1] - ray_dy_dz * pts[:, 2]
        bu = np.floor(px_proj / 0.80).astype(np.int64)
        bv = np.floor(py_proj / 0.80).astype(np.int64)
        bkey = bu * 100003 + bv

        # Sort descending in Z along each beam column to accumulate overhead canopy transmittance
        order_b = np.lexsort((-pts[:, 2], bkey))
        bk_s = bkey[order_b]
        first_b = np.r_[True, bk_s[1:] != bk_s[:-1]]
        starts_b = np.flatnonzero(first_b)
        ends_b = np.r_[starts_b[1:], len(bk_s)]

        # Overhead point count along beam relative to total column density normalized by area
        rank_down = np.zeros(n_in, dtype=np.float64)
        col_tot = np.ones(n_in, dtype=np.float64)
        for s_i, e_i in zip(starts_b, ends_b):
            cnt = e_i - s_i
            idx_c = order_b[s_i:e_i]
            rank_down[idx_c] = np.arange(cnt, dtype=np.float64) / max(float(cnt), 1.0)
            col_tot[idx_c] = float(cnt)

        # Beer-Lambert overhead occlusion: wood & ground under thick canopy lose survival probability
        is_bole_low = (~is_gnd) & (h_above_root <= 0.35 * h_tot_pt)
        tau_col = 0.7 + 1.8 * rank_down + np.where(is_bole_low, float(bole_shadow_strength) * 1.4, 0.0)
        p_surv = base_prob_per_pass * np.exp(-0.55 * tau_col)
        if float(ground_gap_prob) > 0.0 and is_gnd.any():
            # Spatially correlated canopy-shadow ground voids
            gap_noise = np.sin(0.28 * pts[:, 0] + 1.3) * np.cos(0.28 * pts[:, 1] - 0.7)
            in_gap = is_gnd & (gap_noise > (1.0 - 2.0 * float(ground_gap_prob)))
            p_surv = np.where(in_gap, p_surv * 0.08, p_surv)

        hit_p = rng.random(n_in) < np.clip(p_surv, 0.005, 1.0)
        new_hits = hit_p & (~pass_keep)
        pass_keep |= hit_p
        pass_idx_out[new_hits] = p_i
        # Realistic ALS return rank along dense beam
        est_nr = np.clip(np.rint(1.0 + 3.0 * rank_down[new_hits] * (col_tot[new_hits] > 8)), 1.0, 5.0)
        est_rn = np.where(is_gnd[new_hits], est_nr, np.clip(np.ceil(est_nr * np.clip(rank_down[new_hits] + 0.15, 0.1, 1.0)), 1.0, est_nr))
        num_ret_out[new_hits] = est_nr
        ret_num_out[new_hits] = est_rn

    if int(pass_keep.sum()) < max(256, int(0.02 * n_in)):
        # Safety density floor if source cloud was already ultra-sparse
        extra_n = min(n_in, max(512, int(float(target_density_pts_m2) * area_m2)))
        extra_idx = rng.choice(n_in, size=extra_n, replace=False)
        pass_keep[extra_idx] = True

    sel = np.flatnonzero(pass_keep)
    xyz_sim = pts[sel]
    cls_sim = np.where(is_gnd[sel], 2, 5).astype(np.float64)
    # Minimal 8-column LAS-compatible point array `[x, y, z, cls, num_ret, ret_num, psid, gps_time]`
    psid_sim = (pass_idx_out[sel] + 1).astype(np.float64)
    gps_sim = (1000.0 + pass_idx_out[sel] * 100.0 + np.linspace(0.0, 10.0, len(sel))).astype(np.float64)
    las_pts = np.column_stack((
        xyz_sim[:, 0], xyz_sim[:, 1], xyz_sim[:, 2],
        cls_sim, num_ret_out[sel], ret_num_out[sel], psid_sim, gps_sim,
    ))

    return {
        'xyz': xyz_sim.astype(np.float32),
        'points': las_pts,
        'sem': None if sem_arr is None else sem_arr[sel],
        'inst': None if inst_arr is None else inst_arr[sel],
        'tree_apices': t_apx_out,
        'tree_bases': t_bas_out,
        'tree_stem_polylines': t_spl_out,
        'slope_deg': float(slope_deg),
        'sensor_z': sensor_z,
        'keep_indices': sel,
    }
