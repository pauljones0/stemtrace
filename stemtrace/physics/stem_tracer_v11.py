"""Phase 7 (`v11`) single-tree conical Beer-Lambert tracer with DTM inversion & biomechanical spline."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label, maximum_filter

from stemtrace.physics.biomechanics import (
    allometric_bole_radius_v11,
    asymmetric_lean_log_prior_v11,
    gravitropic_beam_energy_v11,
)
from stemtrace.physics.conformal_cqr import apply_normalized_cqr_v11, compute_sigma_phys_v11
from stemtrace.physics.crown_tip import estimate_crown_tip_bias_v11
from stemtrace.physics.dl_fusion import (
    attach_ptv3v2_preds_v11,
    build_dl_llr_volumes_v11,
    compute_prompt_native_ownership_v11,
)
from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11
from stemtrace.physics.kernels import (
    bin_geom_wood,
    build_local_rotation,
    build_llr_volume,
    compress_pass_buckets,
    compute_return_absorption,
    corridor_viterbi_batch,
    disk_sum_rvox,
    eval_split_normalized,
    fit_elastic_projections,
    march_conical_beer_lambert,
    stage1_screen,
)


def build_conical_beer_lambert_v11(
    rays: dict[str, Any],
    apex_xy: np.ndarray | tuple[float, float],
    upslope_unit_en: np.ndarray | None,
    apex_z: float,
    z_min: float,
    half_xy_m: float = 22.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    *,
    beam_sigma_m: float = 0.18,
    use_c99: bool = True,
    include_pass_bl: bool = True,
    max_pass_buckets: int = 6,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Rotate rays to local fall-line frame and march conical Beer-Lambert attenuation volume."""
    axy, R_uv = build_local_rotation(apex_xy, upslope_unit_en)
    sp = rays['points']
    pts_rel_xy = sp[:, :2] - axy[None, :]
    pts_uv = np.ascontiguousarray(pts_rel_xy @ R_uv, dtype=np.float64)
    pts_z = np.ascontiguousarray(sp[:, 2], dtype=np.float64)
    pts_non_gnd = np.ascontiguousarray(sp[:, 3] != 2, dtype=np.uint8)
    wood_w = np.ascontiguousarray(rays['wood_weight_ret'], dtype=np.float64)
    pts_absorb = compute_return_absorption(sp, pts_non_gnd.astype(bool))
    pts_pass = np.ascontiguousarray(rays['pass_idx_ret'], dtype=np.int32)
    ret_ray_idx = np.ascontiguousarray(rays['ret_ray_idx'], dtype=np.int32)

    S_cal = rays['ray_sensor_xyz']
    n_rays = int(len(S_cal))
    s_rel_xy = (S_cal[:, :2] - axy[None, :]) @ R_uv if n_rays else np.zeros((0, 2), dtype=np.float64)
    su = np.ascontiguousarray(s_rel_xy[:, 0] if n_rays else np.zeros(0), dtype=np.float64)
    sv = np.ascontiguousarray(s_rel_xy[:, 1] if n_rays else np.zeros(0), dtype=np.float64)
    sz = np.ascontiguousarray(S_cal[:, 2] if n_rays else np.zeros(0), dtype=np.float64)
    dxy_dz_en = (
        np.column_stack((rays['ray_dx_dz'], rays['ray_dy_dz'])) @ R_uv
        if n_rays else np.zeros((0, 2), dtype=np.float64)
    )
    du_dz = np.ascontiguousarray(dxy_dz_en[:, 0] if n_rays else np.zeros(0), dtype=np.float64)
    dv_dz = np.ascontiguousarray(dxy_dz_en[:, 1] if n_rays else np.zeros(0), dtype=np.float64)
    z_bot = np.ascontiguousarray(rays['ray_bot_z'] if n_rays else np.zeros(0), dtype=np.float64)
    ray_pass = np.ascontiguousarray(rays['ray_pass_idx'] if n_rays else np.zeros(0), dtype=np.int32)

    P, pass_to_bucket, ret_bucket, ray_bucket = compress_pass_buckets(
        pts_pass, ray_pass, max_buckets=max_pass_buckets
    )

    z0 = float(math.floor(float(z_min) - 2.0))
    z_top = float(math.ceil(float(apex_z) + 2.0))
    if z_top <= z0 + 4.0:
        z_top = z0 + 12.0
    nz = max(4, int(round((z_top - z0) / float(dz))))
    z_edges = z0 + np.arange(nz + 1, dtype=np.float64) * float(dz)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    nu = int(round((2.0 * float(half_xy_m)) / float(dxy))) + 1
    u_centers = np.linspace(-float(half_xy_m), float(half_xy_m), nu, dtype=np.float64)
    v_centers = u_centers.copy()
    ray_z_top = float(min(float(apex_z) + 1.0, float(z_edges[-1])))

    (
        n_free, free_pm, n_hit, hit_wood, hit_pm, L_free, A_hit, sigma_bl, T_pt,
        n_free_p, L_free_p, n_hit_p, A_hit_p, hit_pm_p,
    ) = march_conical_beer_lambert(
        len(sp), n_rays, nz, nu, nu, P,
        float(half_xy_m), float(dxy), float(dz), z0, float(apex_z), ray_z_top,
        float(beam_sigma_m),
        pts_uv, pts_z, pts_non_gnd, wood_w, pts_absorb, pts_pass, ret_bucket, ret_ray_idx,
        su, sv, sz, du_dz, dv_dz, z_bot, ray_pass, ray_bucket,
        use_c99=use_c99, include_pass_bl=include_pass_bl,
    )

    vol = {
        'half_xy_m': float(half_xy_m),
        'dxy': float(dxy),
        'dz': float(dz),
        'beam_sigma_m': float(beam_sigma_m),
        'z_edges': z_edges,
        'z_centers': z_centers,
        'u_centers': u_centers,
        'v_centers': v_centers,
        'apex_z': float(apex_z),
        'apex_xy': axy,
        'R_uv': R_uv,
        'n_free': n_free,
        'free_pass_mask': free_pm,
        'n_hit': n_hit,
        'hit_wood': hit_wood,
        'hit_pass_mask': hit_pm,
        'ext_sigma': sigma_bl,
        'sigma_bl': sigma_bl,
        'L_free': L_free,
        'A_hit': A_hit,
        'T_pt': T_pt,
        'pts_uv': pts_uv,
        'pts_z': pts_z,
        'pts_non_gnd': pts_non_gnd,
        'pts_wood_w': wood_w,
        'pts_pass': pts_pass,
        'ret_ray_idx': ret_ray_idx,
        'n_rays': n_rays,
        'ray_du_dz': du_dz,
        'ray_dv_dz': dv_dz,
    }
    pass_vols = None
    if P >= 2 and n_free_p is not None:
        pass_vols = {
            'P': int(P),
            'pass_to_bucket': pass_to_bucket,
            'ret_bucket': ret_bucket,
            'ray_bucket': ray_bucket,
            'n_free_p': n_free_p,
            'n_hit_p': n_hit_p,
            'hit_pm_p': hit_pm_p,
            'L_free_p': L_free_p,
            'A_hit_p': A_hit_p,
        }
    return vol, pass_vols


def _detect_neighbors_from_dtm(
    pts_uvz_veg: np.ndarray,
    dtm_res: dict[str, Any],
    apex_z: float,
    nadir_h: float,
    vol: dict[str, Any],
    external_neighbors: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Identify competing neighbor trunks via pure-SciPy CHM peak detection + valley drop test."""
    u_vec = vol['u_centers']
    v_vec = vol['v_centers']
    zc = vol['z_centers']
    dxy = float(vol['dxy'])
    half_xy_m = float(vol['half_xy_m'])
    nz, nu, nv = len(zc), len(u_vec), len(v_vec)

    z_top_raw = np.full((nu, nv), -np.inf, dtype=np.float64)
    if len(pts_uvz_veg):
        iu = np.rint((pts_uvz_veg[:, 0] + half_xy_m) / dxy).astype(np.int32)
        iv = np.rint((pts_uvz_veg[:, 1] + half_xy_m) / dxy).astype(np.int32)
        ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv) & np.isfinite(pts_uvz_veg[:, 2])
        if ok.any():
            np.maximum.at(z_top_raw, (iu[ok], iv[ok]), pts_uvz_veg[ok, 2])

    gz_grid = dtm_res['gz_grid']
    has_z = np.isfinite(z_top_raw)
    chm_raw = np.where(has_z & np.isfinite(gz_grid), np.maximum(0.0, z_top_raw - gz_grid), 0.0)
    chm_sm = gaussian_filter(chm_raw, sigma=1.2)
    z_max_1m = maximum_filter(np.where(has_z, z_top_raw, -1e9), size=3)

    min_pk_h = max(12.0, 0.45 * float(nadir_h))
    loc_max = (chm_sm >= maximum_filter(chm_sm, size=13)) & (chm_sm >= min_pk_h)
    p_iu_arr, p_iv_arr = np.nonzero(loc_max)

    z_min_nb = float(apex_z) - 0.48 * float(nadir_h)
    neighbors: list[dict[str, float]] = []
    for p_iu, p_iv in zip(p_iu_arr, p_iv_arr):
        uj = float(u_vec[p_iu])
        vj = float(v_vec[p_iv])
        dist_j = math.hypot(uj, vj)
        if dist_j < 3.25:
            continue
        zj = float(z_max_1m[p_iu, p_iv])
        if not np.isfinite(zj) or zj < z_min_nb:
            continue
        ts = np.linspace(0.15, 0.85, 19)
        siu = np.clip(np.rint((ts * uj + half_xy_m) / dxy).astype(np.int32), 0, nu - 1)
        siv = np.clip(np.rint((ts * vj + half_xy_m) / dxy).astype(np.int32), 0, nv - 1)
        z_valley = float(np.min(z_max_1m[siu, siv]))
        z_lo = min(float(apex_z), zj)
        if (z_valley <= z_lo - 2.0) or (dist_j >= 5.0 and z_valley <= z_lo - 1.2):
            neighbors.append({
                'u_m': round(uj, 3),
                'v_m': round(vj, 3),
                'z_apex_m': round(zj, 3),
                'dist_m': round(dist_j, 3),
            })

    if external_neighbors:
        for nb in external_neighbors:
            uj = float(nb['u_m'])
            vj = float(nb['v_m'])
            dist_j = math.hypot(uj, vj)
            if dist_j < 2.2:
                continue
            if any(math.hypot(uj - x['u_m'], vj - x['v_m']) < 1.8 for x in neighbors):
                continue
            neighbors.append({
                'u_m': round(uj, 3),
                'v_m': round(vj, 3),
                'z_apex_m': round(float(nb.get('z_apex_m', apex_z)), 3),
                'dist_m': round(dist_j, 3),
            })

    owner_mask = np.ones((nz, nu, nv), dtype=np.float64)
    neighbor_core = np.zeros((nz, nu, nv), dtype=np.uint8)
    if neighbors:
        UU, VV = np.meshgrid(u_vec, v_vec, indexing='ij')
        r0 = np.hypot(UU, VV)
        for nb in neighbors:
            rj = np.hypot(UU - nb['u_m'], VV - nb['v_m'])
            closer = rj < 0.70 * r0
            for iz, zk in enumerate(zc):
                if zk > nb['z_apex_m']:
                    continue
                cyl_rad = min(1.35, 1.0 + 0.008 * max(0.0, nb['z_apex_m'] - float(zk)))
                in_c = (rj <= cyl_rad) & closer
                if in_c.any():
                    owner_mask[iz, in_c] = 0.0
                    neighbor_core[iz, in_c] = 1

    return {'neighbors': neighbors, 'owner_mask': owner_mask, 'neighbor_core': neighbor_core}


def _compute_point_stemness_and_bark_shift_v11(
    rays: dict[str, Any],
    vol: dict[str, Any],
    apex_z: float,
    gz_min: float,
    nadir_h: float,
    *,
    pass_vols: dict[str, Any] | None = None,
    sat_owner_pt: np.ndarray | None = None,
    sem_wood_mult: np.ndarray | None = None,
    use_bark_shift: bool = True,
    use_transmittance_comp: bool = True,
    use_c99: bool = True,
) -> dict[str, Any]:
    """Compute bark-shifted, transmittance-compensated wood tensors (exact v10 physics superset)."""
    nz = len(vol['z_centers'])
    nu, nv = len(vol['u_centers']), len(vol['v_centers'])
    dxy, dz = float(vol['dxy']), float(vol['dz'])
    half_xy_m = float(vol['half_xy_m'])
    z0 = float(vol['z_edges'][0])

    sp = rays['points']
    n_pts = len(sp)
    n_rays = int(vol['n_rays'])
    has_p = pass_vols is not None and int(pass_vols.get('P', 0)) >= 2
    P = int(pass_vols['P']) if has_p else 1
    ret_bucket = pass_vols['ret_bucket'] if has_p else None

    veg_m = sp[:, 3] != 2
    if not veg_m.any():
        return {
            'geom_wood': np.zeros((nz, nu, nv), dtype=np.float64),
            'geom_wood_p': np.zeros((P, nz, nu, nv), dtype=np.float64) if has_p else None,
            'raw_wood': np.zeros((nz, nu, nv), dtype=np.float64),
            'raw_wood_p': np.zeros((P, nz, nu, nv), dtype=np.float64) if has_p else None,
            'oblique_mult': np.ones((nz, nu, nv), dtype=np.float64),
            'n_bark_shifted': 0,
        }

    veg_idx = np.flatnonzero(veg_m)
    uv_v = vol['pts_uv'][veg_idx].copy()
    z_v = sp[veg_idx, 2]
    ww_base_v = np.asarray(rays['wood_weight_ret'][veg_idx], dtype=np.float64)
    ww_raw_v = ww_base_v.copy()
    if sem_wood_mult is not None and len(sem_wood_mult) == n_pts:
        ww_raw_v = ww_raw_v * np.asarray(sem_wood_mult[veg_idx], dtype=np.float64)
    if sat_owner_pt is not None and len(sat_owner_pt) == n_pts:
        ww_raw_v = ww_raw_v * np.asarray(sat_owner_pt[veg_idx], dtype=np.float64)
    rr_v = np.asarray(rays['ret_ray_idx'][veg_idx], dtype=np.int32)
    rb_v = ret_bucket[veg_idx] if has_p else None

    oblique_mult = np.ones((nz, nu, nv), dtype=np.float64)
    n_shifted = 0
    uv_geom = uv_v
    h_tot = float(nadir_h)
    z_lo = float(gz_min) + 1.5
    z_hi = float(apex_z) - 0.25 * h_tot

    if n_rays > 0:
        du_dz = np.asarray(vol['ray_du_dz'], dtype=np.float64)
        dv_dz = np.asarray(vol['ray_dv_dz'], dtype=np.float64)
        tan_ray = np.hypot(du_dz, dv_dz)
        theta_ray = np.degrees(np.arctan(tan_ray))

        has_r = rr_v >= 0
        if has_r.any():
            th_pt = np.zeros(len(veg_idx), dtype=np.float64)
            th_pt[has_r] = theta_ray[rr_v[has_r]]
            obl_pt = has_r & (th_pt >= 10.0)
            if obl_pt.any():
                iz_o = np.floor((z_v[obl_pt] - z0) / dz).astype(np.int32)
                iu_o = np.rint((uv_v[obl_pt, 0] + half_xy_m) / dxy).astype(np.int32)
                iv_o = np.rint((uv_v[obl_pt, 1] + half_xy_m) / dxy).astype(np.int32)
                ok_o = (iz_o >= 0) & (iz_o < nz) & (iu_o >= 0) & (iu_o < nu) & (iv_o >= 0) & (iv_o < nv)
                if ok_o.any():
                    n_obl = np.zeros((nz, nu, nv), dtype=np.float64)
                    np.add.at(n_obl, (iz_o[ok_o], iu_o[ok_o], iv_o[ok_o]), 1.0)
                    shell_obl = disk_sum_rvox(n_obl, 1.0, use_c99=use_c99)
                    oblique_mult = 1.0 + 0.25 * np.clip(shell_obl / 4.0, 0.0, 1.0)

            if use_bark_shift:
                shift_ok = has_r & (ww_base_v >= 0.90) & (z_v >= z_lo) & (z_v <= z_hi)
                if shift_ok.any():
                    idx_s = np.flatnonzero(shift_ok)
                    r_ids = rr_v[idx_s]
                    th = theta_ray[r_ids]
                    keep_th = th >= 8.0
                    if keep_th.any():
                        idx_s = idx_s[keep_th]
                        r_ids = r_ids[keep_th]
                        th = th[keep_th]
                        r_est = np.clip(0.18 + 0.0045 * np.maximum(0.0, float(apex_z) - z_v[idx_s]), 0.18, 0.55)
                        obl_ramp = np.clip((th - 5.0) / 7.0, 0.0, 1.0)
                        norm_d = np.maximum(tan_ray[r_ids], 1e-6)
                        ux = du_dz[r_ids] / norm_d
                        vy = dv_dz[r_ids] / norm_d
                        step_m = 0.75 * r_est * obl_ramp
                        uv_geom = uv_v.copy()
                        uv_geom[idx_s, 0] -= step_m * ux
                        uv_geom[idx_s, 1] -= step_m * vy
                        n_shifted = int(len(idx_s))

    w_geom_pt = ww_raw_v
    if use_transmittance_comp and 'T_pt' in vol and len(vol['T_pt']) == n_pts:
        T_v = np.asarray(vol['T_pt'][veg_idx], dtype=np.float64)
        stem_tc = (
            (z_v <= float(apex_z) - 0.35 * max(h_tot, 20.0))
            & (z_v >= float(gz_min) + 2.5)
            & (ww_base_v >= 0.85)
            & (T_v < 0.26)
        )
        t_comp = np.where(stem_tc, np.clip(1.0 + 0.20 * (-np.log(np.maximum(T_v, 0.20))), 1.0, 1.28), 1.0)
        w_geom_pt = ww_raw_v * t_comp

    geom_wood, geom_wood_p = bin_geom_wood(
        uv_geom, z_v, w_geom_pt, rr_v, rb_v, n_rays, vol, P if has_p else 1, use_c99=use_c99,
    )
    if has_p:
        raw_wood, raw_wood_p = bin_geom_wood(
            uv_v, z_v, ww_raw_v, rr_v, rb_v, n_rays, vol, P, use_c99=use_c99,
        )
    else:
        raw_wood = vol['hit_wood'].astype(np.float64)
        raw_wood_p = None

    return {
        'geom_wood': geom_wood,
        'geom_wood_p': geom_wood_p,
        'raw_wood': raw_wood,
        'raw_wood_p': raw_wood_p,
        'oblique_mult': oblique_mult,
        'n_bark_shifted': n_shifted,
    }


def _compute_crown_radial_axis_v11(
    pts_uvz_veg: np.ndarray,
    owner_mask: np.ndarray,
    vol: dict[str, Any],
    apex_z: float,
    nadir_h: float,
) -> np.ndarray:
    """Connected-component EDT crown radial trunk prior in `[apex_z - 0.45*H, apex_z - 0.05*H]`."""
    u_vec, v_vec, zc = vol['u_centers'], vol['v_centers'], vol['z_centers']
    dxy, half_xy_m = float(vol['dxy']), float(vol['half_xy_m'])
    nz, nu, nv = len(zc), len(u_vec), len(v_vec)
    llr_radial = np.zeros((nz, nu, nv), dtype=np.float64)
    if len(pts_uvz_veg) < 20 or nadir_h < 15.0:
        return llr_radial

    z_lo = max(float(zc[0]), float(apex_z) - 0.45 * float(nadir_h))
    z_hi = min(float(zc[-1]), float(apex_z) - 0.05 * float(nadir_h))
    if z_hi <= z_lo + 2.0:
        return llr_radial

    pts_u, pts_v, pts_z = pts_uvz_veg[:, 0], pts_uvz_veg[:, 1], pts_uvz_veg[:, 2]
    iu_all = np.rint((pts_u + half_xy_m) / dxy).astype(np.int32)
    iv_all = np.rint((pts_v + half_xy_m) / dxy).astype(np.int32)
    pre = (iu_all >= 0) & (iu_all < nu) & (iv_all >= 0) & (iv_all < nv) & (pts_z >= z_lo - 1.5) & (pts_z < z_hi + 1.5)
    if not pre.any():
        return llr_radial

    p_idx = np.flatnonzero(pre)
    p_ord = p_idx[np.argsort(pts_z[p_idx], kind='mergesort')]
    cz = pts_z[p_ord]
    cu_arr, cv_arr = pts_u[p_ord], pts_v[p_ord]
    iu_p, iv_p = iu_all[p_ord], iv_all[p_ord]

    UU, VV = np.meshgrid(u_vec, v_vec, indexing='ij')
    cu, cv = 0.0, 0.0
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    for zb in np.arange(z_hi - 1.0, z_lo - 0.5, -2.0):
        iz_mid = int(np.argmin(np.abs(zc - zb)))
        lo = int(np.searchsorted(cz, zb - 1.0, side='left'))
        hi = int(np.searchsorted(cz, zb + 1.0, side='left'))
        if hi - lo < 10:
            continue
        bu, bv = cu_arr[lo:hi], cv_arr[lo:hi]
        sel = np.hypot(bu - cu, bv - cv) <= 12.0
        if int(sel.sum()) < 10:
            continue
        occ = np.zeros((nu, nv), dtype=bool)
        occ[iu_p[lo:hi][sel], iv_p[lo:hi][sel]] = True
        if owner_mask is not None:
            occ &= owner_mask[iz_mid] > 0.5

        lbl, n_comp = label(occ)
        best_c, best_dist = None, 5.0
        for cid in range(1, n_comp + 1):
            cm = lbl == cid
            if int(cm.sum()) < 4:
                continue
            dd = math.hypot(float(UU[cm].mean()) - cu, float(VV[cm].mean()) - cv)
            if dd < best_dist:
                best_dist, best_c = dd, cm
        if best_c is None:
            occ_dil = binary_dilation(occ, structure=cross)
            if owner_mask is not None:
                occ_dil &= owner_mask[iz_mid] > 0.5
            lbl, n_comp = label(occ_dil)
            for cid in range(1, n_comp + 1):
                cm = lbl == cid
                if int(cm.sum()) < 6:
                    continue
                dd = math.hypot(float(UU[cm].mean()) - cu, float(VV[cm].mean()) - cv)
                if dd < best_dist:
                    best_dist, best_c = dd, cm
        if best_c is None:
            continue
        edt = distance_transform_edt(best_c) * dxy
        rad_max = float(edt.max())
        if rad_max < 1.0 or rad_max > 9.0:
            continue
        pk_u, pk_v = np.unravel_index(int(np.argmax(edt)), edt.shape)
        u_rad = 0.6 * float(u_vec[pk_u]) + 0.4 * float(UU[best_c].mean())
        v_rad = 0.6 * float(v_vec[pk_v]) + 0.4 * float(VV[best_c].mean())
        if math.hypot(u_rad - cu, v_rad - cv) <= 3.5:
            cu = 0.7 * u_rad + 0.3 * cu
            cv = 0.7 * v_rad + 0.3 * cv
        bump = 0.015 * np.exp(-0.5 * ((UU - u_rad) ** 2 + (VV - v_rad) ** 2) / (1.25 ** 2))
        sl_m = (zc >= zb - 1.0) & (zc < zb + 1.0) & (zc >= z_lo) & (zc <= z_hi)
        llr_radial[sl_m] = np.maximum(llr_radial[sl_m], bump[None, :, :])
    return llr_radial


def _score_spline_samples_v11(
    spline_samples: np.ndarray,
    cand_u: np.ndarray,
    cand_v: np.ndarray,
    cand_prior: np.ndarray,
    llr_act: np.ndarray,
    zc_act: np.ndarray,
    u0: float,
    v0: float,
    dxy: float,
    dz: float,
    n_stem_ref: float,
    n_floor: float,
    is_stem_act: np.ndarray,
    alpha_ln: float,
    dtm_res: dict[str, Any],
    apex_z: float,
    llr_als_base: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score Stage-3 conditional 3D B-spline flow samples against conical Beer-Lambert LLR."""
    arr = np.asarray(spline_samples, dtype=np.float64)
    M = arr.shape[0]
    S = len(zc_act)
    u_eval = np.empty((S, M), dtype=np.float64)
    v_eval = np.empty((S, M), dtype=np.float64)
    act_mask = np.zeros((S, M), dtype=bool)
    h_m = np.empty(M, dtype=np.float64)
    prior_m = np.empty(M, dtype=np.float64)
    grid_uv = np.column_stack((cand_u, cand_v))

    roots_uv = np.array([arr[m][int(np.argmin(arr[m, :, 2])), :2] for m in range(M)], dtype=np.float64)
    dtm_gz, _, _ = eval_dtm_at_uv(dtm_res, roots_uv[:, 0], roots_uv[:, 1], respect_domain=True)
    nu, nv = llr_act.shape[1], llr_act.shape[2]

    for m in range(M):
        pts_m = arr[m][np.argsort(arr[m, :, 2])]
        gz_i = float(dtm_gz[m]) if np.isfinite(dtm_gz[m]) else float(pts_m[0, 2])
        h_val = max(1.0, float(apex_z) - gz_i)
        h_m[m] = h_val
        u_eval[:, m] = np.interp(zc_act, pts_m[:, 2], pts_m[:, 0])
        v_eval[:, m] = np.interp(zc_act, pts_m[:, 2], pts_m[:, 1])
        act_mask[:, m] = zc_act >= (gz_i + 1.5)
        if len(grid_uv):
            d2 = np.sum((grid_uv - pts_m[0, :2]) ** 2, axis=1)
            pr = float(cand_prior[int(np.argmin(d2))])
        else:
            pr = 0.0
        if llr_als_base is not None:
            iu = int(np.clip(round((pts_m[0, 0] - u0) / dxy), 0, nu - 1))
            iv = int(np.clip(round((pts_m[0, 1] - v0) / dxy), 0, nv - 1))
            pr += float(llr_als_base[iu, iv])
        prior_m[m] = pr

    llr_scores = eval_split_normalized(
        llr_act, u_eval, v_eval, u0, v0, dxy,
        act_mask.astype(np.uint8), is_stem_act.astype(np.uint8),
        use_length_norm=True, alpha_ln=alpha_ln, n_stem_ref=n_stem_ref, n_floor=n_floor,
        bilinear_pos=True, trilinear_z=True, z_eval=zc_act, zc0=float(zc_act[0]), dz=dz,
    ) + prior_m
    sc = (llr_scores - float(np.max(llr_scores))) / 3.0
    weights = np.exp(np.maximum(sc, -60.0))
    weights /= float(np.sum(weights))
    best_m = int(np.argmax(llr_scores))
    h_mean = float(np.sum(weights * h_m))
    h_sd = float(math.sqrt(max(0.0, float(np.sum(weights * (h_m - h_mean) ** 2)))))
    n_eff = float(1.0 / max(float(np.sum(weights ** 2)), 1e-9))
    return {
        'mode_scores': llr_scores,
        'mode_weights': weights,
        'mode_heights_m': h_m,
        'best_mode': best_m,
        'h_mean_m': h_mean,
        'h_sd_m': h_sd,
        'n_eff': n_eff,
        'h_map_m': float(h_m[best_m]),
    }


def _build_top_k_hypotheses(
    cand_llr: np.ndarray,
    cand_u: np.ndarray,
    cand_v: np.ndarray,
    cand_gz: np.ndarray,
    cand_h: np.ndarray,
    cand_sig_dtm: np.ndarray,
    cand_slp: np.ndarray,
    w_full: np.ndarray,
    best_idx: int,
    u_map: float,
    v_map: float,
    gz_map: float,
    h_map: float,
    rtu_m: float,
    rtv_m: float,
    a1u_m: float,
    a1v_m: float,
    a2u_m: float,
    a2v_m: float,
    apex_z: float,
    tip_bias_m: float,
    sigma_tip_m: float,
    combined_post_std: float,
    n_stem_hits: int,
    margin: float,
    n_neighbors: int,
    R_uv: np.ndarray,
    axy: np.ndarray,
    dtm_res: dict[str, Any],
    top_save_hyps: int = 8,
) -> list[dict[str, Any]]:
    """Construct spatially diverse top-K candidate trunk modes (`hyp[0]` = refined MAP)."""
    f_samp = np.linspace(0.0, 1.0, 16, dtype=np.float64)
    s1_s = np.sin(math.pi * f_samp)
    s2_s = np.sin(2.0 * math.pi * f_samp)

    def _make_hyp(u_r: float, v_r: float, gz_r: float, h_r: float, sig_dtm_r: float, slp_r: float,
                  score_r: float, prob_r: float, rtu_i: float, rtv_i: float, a1u_i: float, a1v_i: float,
                  a2u_i: float, a2v_i: float) -> dict[str, Any]:
        u_c = u_r * f_samp + rtu_i * (1.0 - f_samp) + a1u_i * s1_s + a2u_i * s2_s
        v_c = v_r * f_samp + rtv_i * (1.0 - f_samp) + a1v_i * s1_s + a2v_i * s2_s
        z_c = apex_z - f_samp * h_r
        xy_c = axy[None, :] + np.column_stack((u_c, v_c)) @ R_uv.T
        r_uv_i = math.hypot(u_r, v_r)
        l_deg_i = math.degrees(math.atan2(r_uv_i, max(h_r, 5.0)))
        sig_i = compute_sigma_phys_v11({
            'slope_deg': slp_r,
            'sigma_dtm_m': sig_dtm_r,
            'posterior_std_m': combined_post_std,
            'sigma_tip_m': sigma_tip_m,
            'lean_m': r_uv_i,
            'lean_deg': l_deg_i,
            'n_stem_hits': n_stem_hits,
            'best_margin': margin,
            'n_neighbors': n_neighbors,
        })
        root_xy_i = axy + np.array([u_r, v_r]) @ R_uv.T
        return {
            'u_root': round(u_r, 3),
            'v_root': round(v_r, 3),
            'x_root': round(float(root_xy_i[0]), 3),
            'y_root': round(float(root_xy_i[1]), 3),
            'gz_m': round(gz_r, 3),
            'sig_dtm_m': round(sig_dtm_r, 4),
            'slope_deg': round(slp_r, 2),
            'h_raw_m': round(h_r, 4),
            'h_corr_m': round(h_r + tip_bias_m, 4),
            'score': round(score_r, 4),
            'posterior_prob': round(prob_r, 5),
            'sigma_phys_m': round(sig_i, 4),
            'curve_xyz': np.column_stack((xy_c, z_c)),
            'curve_uvz': np.column_stack((u_c, v_c, z_c)),
            'bole_radius_base_m': round(float(allometric_bole_radius_v11(h_r + tip_bias_m, 0.5)), 4),
        }

    _, sig_map, slp_map = eval_dtm_at_uv(dtm_res, u_map, v_map, respect_domain=False)
    hyps = [
        _make_hyp(
            u_map, v_map, gz_map, h_map, float(sig_map[0]), float(slp_map[0]),
            float(cand_llr[best_idx]), float(w_full[best_idx]),
            rtu_m, rtv_m, a1u_m, a1v_m, a2u_m, a2v_m,
        )
    ]

    top64 = np.argsort(-cand_llr)[:min(64, len(cand_llr))]
    for ii in top64:
        if len(hyps) >= int(top_save_hyps):
            break
        idx = int(ii)
        ui, vi = float(cand_u[idx]), float(cand_v[idx])
        if all(math.hypot(ui - float(h['u_root']), vi - float(h['v_root'])) >= 1.0 for h in hyps):
            hyps.append(
                _make_hyp(
                    ui, vi, float(cand_gz[idx]), float(cand_h[idx]),
                    float(cand_sig_dtm[idx]), float(cand_slp[idx]),
                    float(cand_llr[idx]), float(w_full[idx]),
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            )
    return hyps


def trace_stem_v11(
    vol: dict[str, Any],
    rays: dict[str, Any],
    *,
    pass_vols: dict[str, Any] | None = None,
    dtm_res: dict[str, Any] | None = None,
    neighbor_info: dict[str, Any] | None = None,
    external_neighbors: list[dict[str, float]] | None = None,
    ptv3_preds: dict[str, Any] | None = None,
    dl_preds: dict[str, np.ndarray] | None = None,
    spline_samples: np.ndarray | None = None,
    conformal_cqr: dict[str, Any] | None = None,
    apply_tip_bias: bool = True,
    fast_neighbor_mode: bool = False,
    use_c99: bool = True,
    k_hyps: int = 48,
    top_save_hyps: int = 8,
    max_lean_deg: float = 14.0,
    sigma_lean_deg: float = 5.5,
) -> dict[str, Any]:
    """Trace optimal 3D curved bole posterior + conformal physics uncertainty for one tree crop."""
    apex_z = float(vol['apex_z'])
    pts_uv = vol['pts_uv']
    pts_z = vol['pts_z']
    pts_non_gnd = vol['pts_non_gnd'].astype(bool)
    sp = rays['points']
    pts_uvz = np.column_stack((pts_uv, pts_z))
    u_vec, v_vec, zc = vol['u_centers'], vol['v_centers'], vol['z_centers']
    dxy, dz = float(vol['dxy']), float(vol['dz'])
    u0, v0 = float(u_vec[0]), float(v_vec[0])
    nu, nv, nz = len(u_vec), len(v_vec), len(zc)

    gz_approx = float(np.percentile(pts_z[~pts_non_gnd], 5.0)) if (~pts_non_gnd).any() else float(np.percentile(pts_z, 5.0))
    nadir_approx = max(6.0, apex_z - gz_approx)
    als_aligned = (
        attach_ptv3v2_preds_v11(ptv3_preds, rays, vol, apex_z, nadir_approx)
        if ptv3_preds is not None
        else None
    )
    gnd_clean_mask = None

    if dtm_res is None:
        is_last_or_single = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
        dtm_res = invert_bare_earth_v11(
            pts_uvz, sp[:, 3], half_xy_m=float(vol['half_xy_m']), dxy=dxy,
            is_last_or_single=is_last_or_single, valid_ground_mask=gnd_clean_mask,
        )

    gz_nadir, sig_dtm_nadir, _ = eval_dtm_at_uv(dtm_res, 0.0, 0.0, respect_domain=False)
    gz_nadir_f = float(gz_nadir[0]) if np.isfinite(gz_nadir[0]) else float(np.percentile(pts_z, 5.0))
    sig_dtm_nadir_f = float(sig_dtm_nadir[0])
    nadir_h = max(6.0, apex_z - gz_nadir_f)
    local_slope_deg = float(dtm_res['local_slope_deg'])
    is_flat = local_slope_deg < 2.0
    alpha_ln = float(np.clip((local_slope_deg - 15.0) / 15.0, 0.0, 1.0))

    # Analytical Beer-Lambert / Weibull crown-tip bias estimation
    top_slice_mask = zc >= apex_z - 2.5
    if top_slice_mask.any():
        uc, vc = nu // 2, nv // 2
        sig_top_patch = vol['sigma_bl'][top_slice_mask, max(0, uc - 4):uc + 5, max(0, vc - 4):vc + 5]
        sig_top = float(np.mean(sig_top_patch[sig_top_patch > 0])) if (sig_top_patch > 0).any() else None
    else:
        sig_top = None
    tip_res = estimate_crown_tip_bias_v11(
        pts_uvz[pts_non_gnd], apex_z, vol_sigma_top=sig_top,
        return_num=sp[pts_non_gnd, 5], num_returns=sp[pts_non_gnd, 4],
    )
    tip_bias_raw = float(tip_res['tip_bias_m'])
    tip_bias_m = tip_bias_raw if apply_tip_bias else 0.0
    sigma_tip_m = float(tip_res['sigma_tip_m'])

    if neighbor_info is None:
        neighbor_info = _detect_neighbors_from_dtm(
            pts_uvz[pts_non_gnd], dtm_res, apex_z, nadir_h, vol,
            external_neighbors=external_neighbors,
        )

    owner_mask = np.array(neighbor_info['owner_mask'], dtype=np.float64, copy=True)
    nbr_core = np.array(neighbor_info['neighbor_core'], dtype=bool, copy=True)
    native_own = None
    if als_aligned is not None:
        native_own = compute_prompt_native_ownership_v11(
            als_aligned, rays, vol, nadir_h, slope_deg_est=local_slope_deg,
        )
        if native_own is not None:
            owner_mask = np.minimum(owner_mask, native_own['native_owner_mask'])
            nbr_core = nbr_core | native_own['native_nbr_core']

    dom = dtm_res.get('valid_domain')
    gz_grid_masked = np.where(dom, dtm_res['gz_grid'], np.nan) if dom is not None else dtm_res['gz_grid']
    gz_min = float(np.nanmin(gz_grid_masked)) if np.isfinite(gz_grid_masked).any() else gz_nadir_f

    z_top_stem = float(apex_z) - 0.35 * float(nadir_h)
    stem_zone = (zc >= gz_min + 2.0) & (zc <= z_top_stem)
    P = int(pass_vols['P']) if pass_vols is not None else 1

    if als_aligned is not None:
        dl_pack = build_dl_llr_volumes_v11(
            als_aligned, rays, vol, stem_zone, owner_mask, nbr_core,
            native_own=native_own, pass_vols=pass_vols, apex_z=apex_z, nadir_h=nadir_h,
            slope_deg_est=local_slope_deg, max_lean_deg=max_lean_deg, use_c99=use_c99,
        )
        sem_wood_mult = dl_pack['sem_wood_mult']
        sat_owner_pt = dl_pack['owner_pt']
        llr_dl_target = dl_pack['llr_dl_target']
        llr_als_stem = dl_pack['llr_als_stem']
        llr_als_base = dl_pack['llr_als_base']
        llr_als_stem_p = dl_pack['llr_als_stem_p']
        llr_als_base_p = dl_pack['llr_als_base_p']
    else:
        sem_wood_mult = None if dl_preds is None else dl_preds.get('sem_wood_mult')
        sat_owner_pt = None if dl_preds is None else dl_preds.get('owner_pt')
        llr_dl_target = None if dl_preds is None else dl_preds.get('llr_dl_target')
        llr_als_stem = None if dl_preds is None else dl_preds.get('llr_als_stem')
        llr_als_base = None if dl_preds is None else dl_preds.get('llr_als_base')
        llr_als_stem_p = None if dl_preds is None else dl_preds.get('llr_als_stem_p')
        llr_als_base_p = None if dl_preds is None else dl_preds.get('llr_als_base_p')

    geom_res = _compute_point_stemness_and_bark_shift_v11(
        rays, vol, apex_z, gz_min, nadir_h,
        pass_vols=pass_vols, sat_owner_pt=sat_owner_pt, sem_wood_mult=sem_wood_mult,
        use_bark_shift=True, use_transmittance_comp=True, use_c99=use_c99,
    )
    llr_radial = _compute_crown_radial_axis_v11(
        pts_uvz[pts_non_gnd], owner_mask, vol, apex_z, nadir_h,
    )

    llr_full = build_llr_volume(
        vol, geom_res['geom_wood'], geom_res['raw_wood'], stem_zone,
        owner_mask, nbr_core,
        geom_res['oblique_mult'], llr_radial, -0.60,
        use_bl=True, exclude_p=-1, P=P,
        llr_dl_target=llr_dl_target, llr_als_stem=llr_als_stem,
        pass_vols=pass_vols, geom_wood_p=geom_res['geom_wood_p'], raw_wood_p=geom_res['raw_wood_p'],
    )

    # Full-grid candidate generation over valid bare-earth TIN/DTM domain
    UU, VV = np.meshgrid(u_vec, v_vec, indexing='ij')
    R_uv_grid = np.hypot(UU, VV)
    h_vert = float(apex_z) - gz_grid_masked
    tan_max = math.tan(math.radians(float(max_lean_deg)))
    lean_deg_grid = np.degrees(np.arctan2(R_uv_grid, np.maximum(h_vert, 1.0)))
    min_h_cand = min(25.0, max(6.0, 0.45 * float(nadir_h)))
    cand_mask = (
        np.isfinite(gz_grid_masked)
        & (h_vert >= min_h_cand)
        & (R_uv_grid <= np.maximum(h_vert, 1.0) * tan_max + 0.5)
    )
    cand_iu, cand_iv = np.nonzero(cand_mask)
    if len(cand_iu) == 0:
        cand_iu = np.array([nu // 2], dtype=np.int32)
        cand_iv = np.array([nv // 2], dtype=np.int32)
        cand_gz = np.array([gz_nadir_f], dtype=np.float64)
        cand_sig_dtm = np.array([sig_dtm_nadir_f], dtype=np.float64)
        cand_slp = np.array([local_slope_deg], dtype=np.float64)
    else:
        cand_gz = gz_grid_masked[cand_iu, cand_iv]
        cand_sig_dtm = dtm_res['sigma_dtm_grid'][cand_iu, cand_iv]
        cand_slp = dtm_res['slope_deg_grid'][cand_iu, cand_iv]

    cand_u = u_vec[cand_iu]
    cand_v = v_vec[cand_iv]
    cand_h = float(apex_z) - cand_gz
    cand_lean = np.degrees(np.arctan2(np.hypot(cand_u, cand_v), np.maximum(cand_h, 1.0)))
    log_prior = asymmetric_lean_log_prior_v11(
        cand_u, cand_v, cand_h, slope_deg=local_slope_deg, is_flat=is_flat, sigma_lean_deg=sigma_lean_deg,
    )
    als_base_cand = llr_als_base[cand_iu, cand_iv] if llr_als_base is not None else np.zeros(len(cand_u), dtype=np.float64)
    cand_prior = log_prior + als_base_cand

    z_lo_all = max(float(zc[0]), gz_min + 1.5)
    active_iz = np.flatnonzero((zc >= z_lo_all) & (zc <= float(apex_z) + 0.5))
    if len(active_iz) < 4:
        active_iz = np.arange(max(0, nz - 4), nz)
    zc_act = np.ascontiguousarray(zc[active_iz], dtype=np.float64)
    llr_act = np.ascontiguousarray(llr_full[active_iz], dtype=np.float64)
    is_stem_act = (zc_act < z_top_stem)

    # Exact v10 median active stem-slice reference length normalization
    raw_n = ((zc_act[:, None] >= (cand_gz[None, :] + 1.5)) & is_stem_act[:, None]).sum(axis=0).astype(np.float64)
    med_n = float(np.median(raw_n)) if len(raw_n) else 0.0
    n_floor = min(8.0, max(4.0, 0.5 * med_n)) if med_n > 0 else 8.0
    n_stem_ref = max(med_n, n_floor)

    cand_llr_s1, a1u_s1, a1v_s1 = stage1_screen(
        llr_act, zc_act, cand_u, cand_v, cand_h, cand_gz, cand_prior,
        apex_z, u0, v0, dxy, z_top_stem,
        use_length_norm=True, alpha_ln=alpha_ln, n_stem_ref=n_stem_ref, n_floor=n_floor,
    )

    # Select top-K global candidates + top-16 near-plumb anchors for corridor Viterbi refinement
    n_cand = len(cand_u)
    k_top = min(int(k_hyps), n_cand)
    top_set = set(int(x) for x in np.argpartition(cand_llr_s1, -k_top)[-k_top:])
    near_plumb_mask = cand_lean <= 2.0
    if near_plumb_mask.any():
        np_idx = np.flatnonzero(near_plumb_mask)
        k_np = min(16, len(np_idx))
        for x in np_idx[np.argpartition(cand_llr_s1[np_idx], -k_np)[-k_np:]]:
            top_set.add(int(x))
    top_idx = np.array(sorted(top_set), dtype=np.int32)
    K = len(top_idx)
    cu_k, cv_k, ch_k, cgz_k = cand_u[top_idx], cand_v[top_idx], cand_h[top_idx], cand_gz[top_idx]
    cp_k = cand_prior[top_idx]

    # Build 2m paired top-down Viterbi layers matching v10 identically
    desc_iz = active_iz[::-1]
    l_scores, l_mild, l_mids, l_dz, l_slices = [], [], [], [], []
    for pos in range(0, len(desc_iz), 2):
        grp = desc_iz[pos:pos + 2]
        llr_grp = llr_full[grp]
        l_scores.append(llr_grp.sum(axis=0))
        l_mild.append(np.maximum(np.minimum(llr_grp, 0.0), -1.5).sum(axis=0))
        l_mids.append(float(np.mean(zc[grp])))
        l_dz.append(float(len(grp) * dz))
        l_slices.append(float(len(grp)))

    layer_scores = np.ascontiguousarray(l_scores, dtype=np.float64)
    layer_mild_neg = np.ascontiguousarray(l_mild, dtype=np.float64)
    layer_mids = np.ascontiguousarray(l_mids, dtype=np.float64)
    layer_dz = np.ascontiguousarray(l_dz, dtype=np.float64)
    layer_slices = np.ascontiguousarray(l_slices, dtype=np.float64)

    m_stop_k = np.ascontiguousarray(
        [int(np.flatnonzero(layer_mids >= float(gz) + 1.5)[-1]) if (layer_mids >= float(gz) + 1.5).any() else 0 for gz in cgz_k],
        dtype=np.int32,
    )
    max_m = max(1, int(m_stop_k.max()))
    f_k = np.clip((apex_z - layer_mids[None, :max_m + 1]) / np.maximum(ch_k[:, None], 1.0), 0.0, 1.0)
    sh_k = 4.0 * f_k * (1.0 - f_k)
    iu_ref = np.clip(np.rint((cu_k[:, None] * f_k + a1u_s1[top_idx, None] * sh_k - u0) / dxy).astype(np.int32), 0, nu - 1)
    iv_ref = np.clip(np.rint((cv_k[:, None] * f_k + a1v_s1[top_idx, None] * sh_k - v0) / dxy).astype(np.int32), 0, nv - 1)
    iu_ref[np.arange(K), m_stop_k] = cand_iu[top_idx]
    iv_ref[np.arange(K), m_stop_k] = cand_iv[top_idx]

    v_scores_k, u_paths, v_paths, valid_steps = corridor_viterbi_batch(
        u_vec, v_vec, layer_scores, layer_mild_neg, layer_mids, layer_dz, layer_slices,
        m_stop_k, cand_iu[top_idx], cand_iv[top_idx], cp_k, iu_ref, iv_ref, dxy, z_top_stem,
        use_length_norm=True, alpha_ln=alpha_ln, n_stem_ref=n_stem_ref, n_floor=n_floor,
    )

    f_k_act = np.clip((apex_z - zc_act[:, None]) / np.maximum(ch_k[None, :], 1.0), 0.0, 1.0)
    act_k_act = zc_act[:, None] >= (cgz_k[None, :] + 1.5)
    rtu_k, rtv_k, a1u_k, a1v_k, a2u_k, a2v_k = fit_elastic_projections(
        u_paths, v_paths, layer_mids[:max_m + 1], valid_steps, cu_k, cv_k, ch_k, apex_z,
    )
    u_eval_k = (
        rtu_k[None, :] * (1.0 - f_k_act) + cu_k[None, :] * f_k_act
        + a1u_k[None, :] * np.sin(math.pi * f_k_act) + a2u_k[None, :] * np.sin(2.0 * math.pi * f_k_act)
    )
    v_eval_k = (
        rtv_k[None, :] * (1.0 - f_k_act) + cv_k[None, :] * f_k_act
        + a1v_k[None, :] * np.sin(math.pi * f_k_act) + a2v_k[None, :] * np.sin(2.0 * math.pi * f_k_act)
    )
    eb_k = gravitropic_beam_energy_v11(
        ch_k, rtu_k, rtv_k, cu_k, cv_k, a1u_k, a1v_k, a2u_k, a2v_k,
        slope_deg=local_slope_deg, is_flat=is_flat,
    )
    scores_k = v_scores_k
    best_k = int(np.argmax(scores_k))
    best_idx = int(top_idx[best_k])

    cand_llr = np.minimum(cand_llr_s1, float(np.min(scores_k)) - 0.1)
    cand_llr[top_idx] = scores_k
    plumb_llr = float(np.max(cand_llr[near_plumb_mask])) if near_plumb_mask.any() else float(cand_llr[best_idx])

    # Full-grid BMA posterior + LOPO jackknife uncertainty
    n_act_stem = max(4, int(stem_zone.sum()))
    tau_full = max(2.0, 0.28 * math.sqrt(float(n_act_stem)))
    tau_ci = max(2.2, 0.35 * math.sqrt(float(n_act_stem)))

    def _softmax_w(sc_arr: np.ndarray, temp: float) -> np.ndarray:
        sc = (sc_arr - float(np.max(sc_arr))) / max(float(temp), 1e-6)
        ww = np.exp(np.maximum(sc, -60.0))
        return ww / float(np.sum(ww))

    w_full = _softmax_w(cand_llr, tau_full)
    w_full_ci = _softmax_w(cand_llr, tau_ci)
    w_ci = w_full_ci.copy()
    lopo_n_passes = 0
    lopo_spread_m = 0.0
    mean_h_lopo: list[float] = []

    if (not fast_neighbor_mode) and pass_vols is not None and P >= 2 and geom_res['geom_wood_p'] is not None:
        tau_lopo = max(1.8, tau_ci * float(P - 1) / float(P))
        w_lopo_list = []
        for p in range(P):
            if llr_als_stem_p is not None:
                stem_als_mp = llr_als_stem_p[p]
                base_map_mp = llr_als_base_p[p] if llr_als_base_p is not None else None
                als_base_mp = base_map_mp[cand_iu, cand_iv] if base_map_mp is not None else np.zeros(n_cand, dtype=np.float64)
                cp_tot_mp = log_prior + als_base_mp
            else:
                stem_als_mp = llr_als_stem
                cp_tot_mp = cand_prior
            cp_k_mp = cp_tot_mp[top_idx]

            llr_mp = build_llr_volume(
                vol, geom_res['geom_wood'], geom_res['raw_wood'], stem_zone,
                owner_mask, nbr_core,
                geom_res['oblique_mult'], llr_radial, -0.60,
                use_bl=True, exclude_p=p, P=P,
                llr_dl_target=llr_dl_target, llr_als_stem=stem_als_mp,
                pass_vols=pass_vols, geom_wood_p=geom_res['geom_wood_p'], raw_wood_p=geom_res['raw_wood_p'],
            )
            llr_act_mp = np.ascontiguousarray(llr_mp[active_iz], dtype=np.float64)
            s1_mp, _, _ = stage1_screen(
                llr_act_mp, zc_act, cand_u, cand_v, cand_h, cand_gz, cp_tot_mp,
                apex_z, u0, v0, dxy, z_top_stem,
                use_length_norm=True, alpha_ln=alpha_ln, n_stem_ref=n_stem_ref, n_floor=n_floor,
            )
            sk_mp = eval_split_normalized(
                llr_act_mp, u_eval_k, v_eval_k, u0, v0, dxy,
                act_k_act.astype(np.uint8), is_stem_act.astype(np.uint8),
                use_length_norm=True, alpha_ln=alpha_ln, n_stem_ref=n_stem_ref, n_floor=n_floor,
                bilinear_pos=False, trilinear_z=False,
            ) - eb_k + cp_k_mp
            scores_mp = np.minimum(s1_mp, float(np.min(sk_mp)) - 0.1)
            scores_mp[top_idx] = sk_mp
            wp = _softmax_w(scores_mp, tau_lopo)
            w_lopo_list.append(wp)
            mean_h_lopo.append(float(np.sum(wp * cand_h)))

        w_lopo_mean = np.mean(w_lopo_list, axis=0)
        w_ci = 0.50 * w_full_ci + 0.50 * w_lopo_mean
        w_ci /= float(np.sum(w_ci))
        lopo_n_passes = P
        lopo_spread_m = round(float(max(mean_h_lopo) - min(mean_h_lopo)), 3)

    h_ord = np.argsort(cand_h)
    h_sorted = cand_h[h_ord]
    cdf_pt = np.cumsum(w_full[h_ord])
    cdf_ci = np.cumsum(w_ci[h_ord])
    h_mean_raw = float(np.sum(w_full * cand_h))
    h_q500_raw = float(h_sorted[min(len(h_sorted) - 1, np.searchsorted(cdf_pt, 0.500, side='left'))])
    h_q025_raw = min(float(h_sorted[min(len(h_sorted) - 1, np.searchsorted(cdf_ci, 0.025, side='left'))]), h_mean_raw)
    h_q975_raw = max(float(h_sorted[min(len(h_sorted) - 1, np.searchsorted(cdf_ci, 0.975, side='left'))]), h_mean_raw)
    post_sd_raw = float(math.sqrt(max(0.0, float(np.sum(w_full * (cand_h - h_mean_raw) ** 2)))))

    lopo_jack_sd = 0.0
    if lopo_n_passes >= 2:
        P_eff = float(lopo_n_passes)
        mh_arr = np.asarray(mean_h_lopo, dtype=np.float64)
        lopo_jack_sd = float(math.sqrt(((P_eff - 1.0) / P_eff) * float(np.sum((mh_arr - np.mean(mh_arr)) ** 2))))
    if lopo_jack_sd > 0.0:
        half_lo = math.hypot(max(0.0, h_mean_raw - h_q025_raw), 1.96 * lopo_jack_sd)
        half_hi = math.hypot(max(0.0, h_q975_raw - h_mean_raw), 1.96 * lopo_jack_sd)
        h_q025_raw = max(float(cand_h.min()), h_mean_raw - half_lo)
        h_q975_raw = min(float(cand_h.max()), h_mean_raw + half_hi)

    # 9x9 (0.125 m step) sub-voxel bilinear+trilinear elastic beam refinement
    u_map, v_map, gz_map, h_map = float(cand_u[best_idx]), float(cand_v[best_idx]), float(cand_gz[best_idx]), float(cand_h[best_idx])
    rtu_m, rtv_m = float(rtu_k[best_k]), float(rtv_k[best_k])
    a1u_m, a1v_m = float(a1u_k[best_k]), float(a1v_k[best_k])
    a2u_m, a2v_m = float(a2u_k[best_k]), float(a2v_k[best_k])

    offs = np.array([-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5], dtype=np.float64)
    uu_sub, vv_sub = np.meshgrid(u_map + offs, v_map + offs, indexing='ij')
    us_f, vs_f = uu_sub.ravel(), vv_sub.ravel()
    gz_sub, _, _ = eval_dtm_at_uv(dtm_res, us_f, vs_f, respect_domain=True)
    h_sub = float(apex_z) - gz_sub
    lean_sub = np.degrees(np.arctan2(np.hypot(us_f, vs_f), np.maximum(h_sub, 1.0)))
    ok_sub = np.zeros(len(us_f), dtype=bool) if fast_neighbor_mode else (
        np.isfinite(gz_sub) & (h_sub >= min_h_cand) & (lean_sub <= float(max_lean_deg) + 0.5)
    )
    if ok_sub.any():
        us_o, vs_o, hs_o, gzs_o = us_f[ok_sub], vs_f[ok_sub], h_sub[ok_sub], gz_sub[ok_sub]
        f_sub = np.clip((apex_z - zc_act[:, None]) / np.maximum(hs_o[None, :], 1.0), 0.0, 1.0)
        act_sub = zc_act[:, None] >= (gzs_o[None, :] + 1.5)
        ue_sub = rtu_m * (1.0 - f_sub) + us_o[None, :] * f_sub + a1u_m * np.sin(math.pi * f_sub) + a2u_m * np.sin(2.0 * math.pi * f_sub)
        ve_sub = rtv_m * (1.0 - f_sub) + vs_o[None, :] * f_sub + a1v_m * np.sin(math.pi * f_sub) + a2v_m * np.sin(2.0 * math.pi * f_sub)
        sc_sub = eval_split_normalized(
            llr_act, ue_sub, ve_sub, u0, v0, dxy,
            act_sub.astype(np.uint8), is_stem_act.astype(np.uint8),
            use_length_norm=True, alpha_ln=alpha_ln, n_stem_ref=n_stem_ref, n_floor=n_floor,
            bilinear_pos=True, trilinear_z=True, z_eval=zc_act, zc0=float(zc_act[0]), dz=dz,
        )
        als_sub = np.zeros(len(us_o), dtype=np.float64)
        if llr_als_base is not None:
            ius = np.clip(np.rint((us_o - u0) / dxy).astype(np.int32), 0, nu - 1)
            ivs = np.clip(np.rint((vs_o - v0) / dxy).astype(np.int32), 0, nv - 1)
            als_sub = llr_als_base[ius, ivs]
        sc_sub = (
            sc_sub
            - gravitropic_beam_energy_v11(
                hs_o, np.full_like(hs_o, rtu_m), np.full_like(hs_o, rtv_m), us_o, vs_o,
                np.full_like(hs_o, a1u_m), np.full_like(hs_o, a1v_m),
                np.full_like(hs_o, a2u_m), np.full_like(hs_o, a2v_m),
                slope_deg=local_slope_deg, is_flat=is_flat,
            )
            + asymmetric_lean_log_prior_v11(
                us_o, vs_o, hs_o, slope_deg=local_slope_deg, is_flat=is_flat, sigma_lean_deg=sigma_lean_deg,
            )
            + als_sub
        )
        j_sub = int(np.argmax(sc_sub))
        u_map, v_map, gz_map, h_map = float(us_o[j_sub]), float(vs_o[j_sub]), float(gzs_o[j_sub]), float(hs_o[j_sub])

    r_collar = 0.85 if float(nadir_h) >= 55.0 else 0.35
    gz_hl, _, _ = eval_dtm_at_uv(dtm_res, np.array([u_map + r_collar, u_map - r_collar]), np.array([v_map, v_map]), respect_domain=True)
    h_high_side_raw = float(apex_z - gz_hl[0]) if np.isfinite(gz_hl[0]) else h_map
    h_low_side_raw = float(apex_z - gz_hl[1]) if np.isfinite(gz_hl[1]) else h_map

    # Continuous traced centerline
    n_grid = max(12, int(round(max(h_map, 1.0) / 0.5)) + 1)
    z_grid = np.linspace(gz_map, apex_z, n_grid)
    f_g = np.clip((apex_z - z_grid) / max(h_map, 1.0), 0.0, 1.0)
    du_g = a1u_m * np.sin(math.pi * f_g) + a2u_m * np.sin(2.0 * math.pi * f_g)
    dv_g = a1v_m * np.sin(math.pi * f_g) + a2v_m * np.sin(2.0 * math.pi * f_g)
    u_sm = rtu_m * (1.0 - f_g) + u_map * f_g + du_g
    v_sm = rtv_m * (1.0 - f_g) + v_map * f_g + dv_g
    curve_uvz = np.column_stack((u_sm, v_sm, z_grid))
    arc_len = float(np.sum(np.sqrt(np.diff(u_sm) ** 2 + np.diff(v_sm) ** 2 + np.diff(z_grid) ** 2)))
    max_bow = float(np.max(np.hypot(du_g, dv_g)))

    # Plumb-corridor stem observability & refutation diagnostics
    inner_free = np.asarray(vol['n_free'], dtype=np.float64)
    shell_hit = disk_sum_rvox(vol['n_hit'], 1.0, use_c99=use_c99)
    stem_iz = np.flatnonzero(stem_zone)
    if len(stem_iz) == 0:
        stem_iz = np.array([min(nz - 1, max(0, nz // 2))], dtype=np.int32)
    zc_s = zc[stem_iz]

    pg_vals = np.arange(-1.5, 1.51, dxy)
    pgu, pgv = np.meshgrid(pg_vals, pg_vals, indexing='ij')
    pg_ok = np.hypot(pgu, pgv) <= 1.55
    ui_p = np.clip(np.rint((pgu[pg_ok] - u0) / dxy).astype(np.int32), 0, nu - 1)
    vi_p = np.clip(np.rint((pgv[pg_ok] - v0) / dxy).astype(np.int32), 0, nv - 1)

    plumb_act = zc_s >= gz_nadir_f + 1.5
    n_plumb_sl = max(1, int(plumb_act.sum()))
    iu_0, iv_0 = int(np.clip(round((0.0 - u0) / dxy), 0, nu - 1)), int(np.clip(round((0.0 - v0) / dxy), 0, nv - 1))
    exact_carved_frac = float(((inner_free[stem_iz, iu_0, iv_0] >= 2.0) & (shell_hit[stem_iz, iu_0, iv_0] == 0.0) & plumb_act).sum() / n_plumb_sl)

    if plumb_act.any():
        st_pa = stem_iz[plumb_act]
        fc_all = inner_free[st_pa][:, ui_p, vi_p]
        sc_all = shell_hit[st_pa][:, ui_p, vi_p]
        sl_all = ((fc_all >= 2.0) & (sc_all == 0.0)).sum(axis=0)
        fsum_all = np.rint(fc_all.sum(axis=0)).astype(np.int64)
        best_pg = int(np.lexsort((fsum_all, sl_all))[0])
        min_carved_sl = int(sl_all[best_pg])
        min_free_sum = int(fsum_all[best_pg])
        best_vis_arr = fc_all[:, best_pg] + sc_all[:, best_pg]
    else:
        min_carved_sl, min_free_sum = 0, 0
        best_vis_arr = np.zeros(0, dtype=np.float64)
    plumb_carved_frac = float(min_carved_sl / n_plumb_sl)

    u_st = np.interp(zc_s, z_grid, u_sm)
    v_st = np.interp(zc_s, z_grid, v_sm)
    iu_st = np.clip(np.rint((u_st - u0) / dxy).astype(np.int32), 0, nu - 1)
    iv_st = np.clip(np.rint((v_st - v0) / dxy).astype(np.int32), 0, nv - 1)
    act_st = zc_s >= gz_map + 1.5
    map_free_total = int(round(float(inner_free[stem_iz][act_st, iu_st[act_st], iv_st[act_st]].sum()))) if act_st.any() else 0
    map_hit_total = int(round(float(shell_hit[stem_iz][act_st, iu_st[act_st], iv_st[act_st]].sum()))) if act_st.any() else 0

    obs_plumb = float((best_vis_arr >= 2.0).sum() / n_plumb_sl) if len(best_vis_arr) else 0.0
    obs_map = float(min(1.0, (map_free_total + map_hit_total) / max(1.0, 2.0 * max(len(stem_iz), 1))))
    stem_obs = max(obs_plumb, obs_map)

    # Optional Stage-3 conditional 3D B-spline fusion
    spline_diag: dict[str, Any] = {'spline_used': False}
    if spline_samples is not None and len(spline_samples) > 0:
        sp_info = _score_spline_samples_v11(
            spline_samples, cand_u, cand_v, cand_prior, llr_act, zc_act, u0, v0, dxy, dz,
            n_stem_ref, n_floor, is_stem_act, alpha_ln, dtm_res, apex_z, llr_als_base=llr_als_base,
        )
        w_spl = 0.08 + 0.22 * float(np.clip((local_slope_deg - 18.0) / 18.0, 0.0, 1.0)) * float(np.clip(1.10 - stem_obs, 0.20, 1.0))
        sp_h = float(sp_info['h_mean_m'])
        sd_spl = float(sp_info['h_sd_m'])
        if np.isfinite(sp_h) and abs(sp_h - h_mean_raw) <= max(6.0, 0.22 * nadir_h):
            h_mean_raw = (1.0 - w_spl) * h_mean_raw + w_spl * sp_h
            h_q025_raw = max(float(cand_h.min()), h_mean_raw - math.hypot(max(0.0, h_mean_raw - h_q025_raw), 1.25 * w_spl * sd_spl))
            h_q975_raw = min(float(cand_h.max()), h_mean_raw + math.hypot(max(0.0, h_q975_raw - h_mean_raw), 1.25 * w_spl * sd_spl))
            w_fused = w_spl
        else:
            w_fused = 0.0
        spline_diag = {
            'spline_used': True,
            'spline_n_modes': int(len(sp_info['mode_scores'])),
            'spline_h_mean_m': round(sp_h, 2),
            'spline_h_map_m': round(float(sp_info['h_map_m']), 2),
            'spline_h_sd_m': round(sd_spl, 3),
            'spline_n_eff': round(float(sp_info['n_eff']), 2),
            'spline_w_fused': round(float(w_fused), 3),
        }

    # Add analytical crown-tip bias
    h_mean_corr = h_mean_raw + tip_bias_m
    h_map_corr = h_map + tip_bias_m
    h_q500_corr = h_q500_raw + tip_bias_m
    h_q025_corr = h_q025_raw + tip_bias_m
    h_q975_corr = h_q975_raw + tip_bias_m

    root_dtm_eval = eval_dtm_at_uv(dtm_res, u_map, v_map, respect_domain=False)
    root_sig_dtm = float(root_dtm_eval[1][0])
    root_slope = float(root_dtm_eval[2][0])
    lean_m = math.hypot(u_map, v_map)
    lean_deg = math.degrees(math.atan2(lean_m, max(h_map, 1.0)))

    ord_all = np.argsort(-cand_llr)
    margin = float(cand_llr[ord_all[0]] - cand_llr[ord_all[1]]) if len(ord_all) >= 2 else 10.0
    combined_post_std = math.hypot(max(post_sd_raw, 0.12), 0.7 * lopo_jack_sd)
    n_stem_hits = int(round(float(stem_obs * max(len(stem_iz), 1))))

    sigma_phys_m = compute_sigma_phys_v11({
        'slope_deg': root_slope,
        'sigma_dtm_m': root_sig_dtm,
        'posterior_std_m': combined_post_std,
        'sigma_tip_m': sigma_tip_m,
        'lean_m': lean_m,
        'lean_deg': lean_deg,
        'n_stem_hits': n_stem_hits,
        'best_margin': margin,
        'n_neighbors': len(neighbor_info['neighbors']),
    })

    if conformal_cqr is not None:
        ci_lo, ci_hi, ci_width = apply_normalized_cqr_v11(
            h_q025_corr, h_mean_corr, h_q975_corr, sigma_phys_m, conformal_cqr, slope_deg=local_slope_deg,
        )
    else:
        ci_lo, ci_hi = float(h_q025_corr), float(h_q975_corr)
        ci_width = float(ci_hi - ci_lo)

    log_bf = float(cand_llr[best_idx] - plumb_llr)
    terrain_span_m = float(cand_h.max() - cand_h.min())
    has_carving = (min_free_sum >= 20) and (
        plumb_carved_frac >= 0.14 or (plumb_carved_frac >= 0.07 and exact_carved_frac >= 0.10)
    )
    if terrain_span_m <= 4.5 and ci_width <= 2.5:
        verdict = 'flat_terrain_invariant'
    elif log_bf >= 5.0 and lean_deg >= 3.5 and has_carving:
        verdict = 'plumb_refuted_leaner'
    elif stem_obs >= 0.30 and lean_deg < 3.5 and log_bf < 4.0 and not has_carving:
        verdict = 'plumb_consistent_observed'
    elif ci_width <= 2.5 and lean_deg < 3.5:
        verdict = 'flat_terrain_invariant'
    else:
        verdict = 'steep_occluded_ambiguous'

    R_uv = vol['R_uv']
    axy = vol['apex_xy']
    top_k_hyps = _build_top_k_hypotheses(
        cand_llr, cand_u, cand_v, cand_gz, cand_h, cand_sig_dtm, cand_slp, w_full, best_idx,
        u_map, v_map, gz_map, h_map, rtu_m, rtv_m, a1u_m, a1v_m, a2u_m, a2v_m,
        apex_z, tip_bias_m, sigma_tip_m, combined_post_std, n_stem_hits, margin,
        len(neighbor_info['neighbors']), R_uv, axy, dtm_res, top_save_hyps=top_save_hyps,
    )

    root_xy_best = axy + np.array([u_map, v_map]) @ R_uv.T
    curve_xyz = np.column_stack((axy[None, :] + curve_uvz[:, :2] @ R_uv.T, curve_uvz[:, 2]))

    return {
        'height_m': round(h_mean_corr, 4),
        'height_raw_m': round(h_mean_raw, 4),
        'posterior_height_mean_m': round(h_mean_corr, 2),
        'posterior_height_mean_raw_m': round(h_mean_raw, 2),
        'posterior_height_median_m': round(h_q500_corr, 2),
        'posterior_height_map_m': round(h_map_corr, 2),
        'map_height_raw_m': round(h_map, 4),
        'nadir_height_m': round(nadir_h, 2),
        'nadir_height_corr_m': round(nadir_h + tip_bias_m, 2),
        'h_high_side_m': round(h_high_side_raw + tip_bias_m, 2),
        'h_low_side_m': round(h_low_side_raw + tip_bias_m, 2),
        'tip_bias_m': round(tip_bias_m, 4),
        'tip_bias_est_m': round(tip_bias_raw, 4),
        'sigma_tip_m': round(sigma_tip_m, 4),
        'sigma_dtm_m': round(root_sig_dtm, 4),
        'sig_h_m': round(combined_post_std, 4),
        'sigma_phys_m': round(sigma_phys_m, 4),
        'posterior_height_ci95_m': [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        'posterior_height_ci95_width_m': round(float(ci_width), 2),
        'slope_deg': round(root_slope, 2),
        'crop_slope_deg': round(local_slope_deg, 2),
        'root_uv': [round(u_map, 3), round(v_map, 3)],
        'root_xy': [round(float(root_xy_best[0]), 3), round(float(root_xy_best[1]), 3)],
        'root_gz_m': round(gz_map, 3),
        'lean_m': round(lean_m, 3),
        'lean_deg': round(lean_deg, 2),
        'apex_xy': [round(float(axy[0]), 3), round(float(axy[1]), 3)],
        'apex_z': round(apex_z, 3),
        'traced_stem_arc_length_m': round(arc_len, 2),
        'traced_max_bow_m': round(max_bow, 2),
        'best_score': round(float(cand_llr[best_idx]), 4),
        'best_margin': round(margin, 4),
        'plumb_refutation_log_bf': round(log_bf, 2),
        'stem_observability_score': round(stem_obs, 3),
        'n_stem_hits': int(n_stem_hits),
        'n_passes': int(rays.get('n_passes', 1)),
        'lopo_std_m': round(lopo_jack_sd, 4),
        'lopo_spread_m': lopo_spread_m,
        'ptv3_used': bool(als_aligned is not None),
        'als_pwood_mean': round(float(als_aligned['p_wood'][als_aligned['valid_pt'] & pts_non_gnd].mean()), 4)
        if (als_aligned is not None and (als_aligned['valid_pt'] & pts_non_gnd).any()) else 0.0,
        'als_stem_vote_peak': round(float(llr_als_stem.max()), 3) if llr_als_stem is not None else 0.0,
        'als_base_vote_peak': round(float(llr_als_base.max()), 3) if llr_als_base is not None else 0.0,
        'neighbors': neighbor_info['neighbors'],
        'tomography_verdict': verdict,
        'dtm_diag': dtm_res['diag'],
        'tip_diag': tip_res,
        'spline_diag': spline_diag,
        'top_k_hypotheses': top_k_hyps,
        'traced_curve_xyz': curve_xyz,
        'traced_curve_uvz': curve_uvz,
    }
