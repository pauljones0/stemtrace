"""Phase 8 (`v12`) Joint Multi-Epoch Ground Co-Registration & Conical Beer-Lambert 3D Volume Fusion."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11
from stemtrace.physics.kernels import build_local_rotation, reconstruct_crop_rays
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11


def _norm_corr_2d(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b) & ((a > 1.0) | (b > 1.0))
    if int(m.sum()) < 25:
        return 0.0
    av = a[m] - float(np.mean(a[m]))
    bv = b[m] - float(np.mean(b[m]))
    den = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / den) if den > 1e-9 else 0.0


def coregister_epochs_ground_v12(
    epoch_inputs: list[dict[str, Any]],
    *,
    max_dz_m: float = 3.0,
    max_xy_shift_m: float = 1.25,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Co-register overlapping airborne LiDAR epochs via spike-pruned ground DTM tie points + CHM alignment.

    Shifts both return XYZ coordinates and sensor ray endpoints rigidly so beam trajectories and
    leave-one-pass-out/leave-one-epoch-out buckets remain physically exact.
    """
    ray_list: list[dict[str, Any]] = []
    epoch_tags: list[str] = []

    for i, item in enumerate(epoch_inputs):
        if 'ray_sensor_xyz' in item and 'ret_ray_idx' in item:
            r = item
        else:
            pts = item.get('points', item.get('pts'))
            if pts is None or len(pts) == 0:
                continue
            r = reconstruct_crop_rays(pts, intensity=item.get('intensity'), withheld=item.get('withheld'))
        if r is None or len(r.get('points', ())) == 0:
            continue
        ray_list.append(r)
        epoch_tags.append(str(item.get('epoch', f'epoch_{i}')))

    if not ray_list:
        return None, {'n_epochs': 0, 'epochs': []}

    r0 = ray_list[0]
    sp0 = r0['points']
    cx0 = float(np.median(sp0[:, 0]))
    cy0 = float(np.median(sp0[:, 1]))
    sp0_rel = np.column_stack((sp0[:, 0] - cx0, sp0[:, 1] - cy0, sp0[:, 2]))
    is_last0 = (sp0[:, 4] <= 1) | (sp0[:, 5] == sp0[:, 4])
    dtm0 = invert_bare_earth_v11(
        sp0_rel, sp0[:, 3], half_xy_m=22.0, dxy=0.5, is_last_or_single=is_last0,
    )

    chm0_sm = None
    xg = np.linspace(-18.0, 18.0, 73, dtype=np.float64)
    yg = xg.copy()
    UU, VV = np.meshgrid(xg, yg, indexing='ij')
    gz0_grid, _, _ = eval_dtm_at_uv(dtm0, UU.ravel(), VV.ravel(), respect_domain=False)
    gz0_grid = gz0_grid.reshape(len(xg), len(yg))

    def _make_chm(pts_arr: np.ndarray, dz_shift: float) -> np.ndarray:
        z_max = np.full((len(xg), len(yg)), -np.inf, dtype=np.float64)
        veg = pts_arr[pts_arr[:, 3] != 2]
        if len(veg):
            ix = np.rint((veg[:, 0] - cx0 + 18.0) / 0.5).astype(np.int32)
            iy = np.rint((veg[:, 1] - cy0 + 18.0) / 0.5).astype(np.int32)
            ok = (ix >= 0) & (ix < len(xg)) & (iy >= 0) & (iy < len(yg))
            if ok.any():
                np.maximum.at(z_max, (ix[ok], iy[ok]), veg[ok, 2] + dz_shift)
        chm = np.where(np.isfinite(z_max) & np.isfinite(gz0_grid), np.maximum(0.0, z_max - gz0_grid), 0.0)
        return gaussian_filter(chm, sigma=1.0)

    if np.isfinite(gz0_grid).any():
        chm0_sm = _make_chm(sp0, 0.0)

    align_meta = [{
        'epoch': epoch_tags[0],
        'dx_align_m': 0.0,
        'dy_align_m': 0.0,
        'dz_align_m': 0.0,
        'n_ground_matches': int((sp0[:, 3] == 2).sum()),
        'chm_corr_before': 1.0,
        'chm_corr_after': 1.0,
        'n_passes': int(r0.get('n_passes', 1)),
    }]

    merged_points = [sp0.copy()]
    merged_inten = [np.asarray(r0.get('intensity_pct', np.full(len(sp0), 0.5)), dtype=np.float64)]
    merged_wood = [np.asarray(r0['wood_weight_ret'], dtype=np.float64)]
    merged_pass_ret = [np.asarray(r0['pass_idx_ret'], dtype=np.int32)]
    merged_ret_ray = [np.asarray(r0['ret_ray_idx'], dtype=np.int32)]
    merged_epoch_ret = [np.zeros(len(sp0), dtype=np.int32)]

    merged_sxyz = [np.asarray(r0['ray_sensor_xyz'], dtype=np.float64)]
    merged_bxyz = [np.asarray(r0['ray_bot_xyz'], dtype=np.float64)]
    merged_dxdz = [np.asarray(r0['ray_dx_dz'], dtype=np.float64)]
    merged_dydz = [np.asarray(r0['ray_dy_dz'], dtype=np.float64)]
    merged_topz = [np.asarray(r0.get('ray_top_z', r0['ray_bot_z']), dtype=np.float64)]
    merged_botz = [np.asarray(r0['ray_bot_z'], dtype=np.float64)]
    merged_ray_pass = [np.asarray(r0['ray_pass_idx'], dtype=np.int32)]
    merged_pass_traj = [dict(pt, epoch=epoch_tags[0]) for pt in r0.get('pass_trajectories', [])]

    cum_passes = max(1, int(r0.get('n_passes', 1)))
    cum_rays = int(len(r0['ray_sensor_xyz']))
    total_pulses = int(r0.get('n_total_pulses', len(sp0)))

    for e_idx in range(1, len(ray_list)):
        re = ray_list[e_idx]
        spe = np.asarray(re['points'], dtype=np.float64).copy()
        gnde = spe[spe[:, 3] == 2]
        dz_align = 0.0
        n_gnd_ok = 0

        if len(gnde) >= 6:
            eu = gnde[:, 0] - cx0
            ev = gnde[:, 1] - cy0
            near_e = np.hypot(eu, ev) <= 18.0
            if near_e.any():
                zt0, _, _ = eval_dtm_at_uv(dtm0, eu[near_e], ev[near_e], respect_domain=True)
                ok_z = np.isfinite(zt0)
                n_gnd_ok = int(ok_z.sum())
                if n_gnd_ok >= 8:
                    res_z = gnde[near_e, 2][ok_z] - zt0[ok_z]
                    # 2-step Huber median elevation tie
                    med_0 = float(np.median(res_z))
                    inliers = np.abs(res_z - med_0) <= 1.0
                    dz_cand = -(float(np.median(res_z[inliers])) if inliers.any() else med_0)
                    if np.isfinite(dz_cand) and abs(dz_cand) <= float(max_dz_m):
                        dz_align = dz_cand

        dx_align = 0.0
        dy_align = 0.0
        corr_0 = corr_best = 0.0
        if chm0_sm is not None:
            chme_sm = _make_chm(spe, dz_align)
            pad = max(1, int(round(float(max_xy_shift_m) / 0.5)) + 1)
            nx, ny = chm0_sm.shape
            c0_sub = chm0_sm[pad:nx - pad, pad:ny - pad]
            corr_0 = _norm_corr_2d(c0_sub, chme_sm[pad:nx - pad, pad:ny - pad])
            corr_best = corr_0
            best_ij = (0, 0)
            rad_cells = int(round(float(max_xy_shift_m) / 0.5))
            for dix in range(-rad_cells, rad_cells + 1):
                for diy in range(-rad_cells, rad_cells + 1):
                    if math.hypot(dix * 0.5, diy * 0.5) > float(max_xy_shift_m) + 1e-6:
                        continue
                    ce_sub = chme_sm[pad - dix:nx - pad - dix, pad - diy:ny - pad - diy]
                    cc = _norm_corr_2d(c0_sub, ce_sub)
                    if cc > corr_best:
                        corr_best = cc
                        best_ij = (dix, diy)
            if corr_best >= corr_0 + 0.015:
                dx_align = float(best_ij[0] * 0.5)
                dy_align = float(best_ij[1] * 0.5)
            else:
                corr_best = corr_0

        # Re-refine dz after horizontal tie shift so steep slope shifts don't inject vertical bias
        if (abs(dx_align) > 0.0 or abs(dy_align) > 0.0) and len(gnde) >= 8:
            eu2 = gnde[:, 0] + dx_align - cx0
            ev2 = gnde[:, 1] + dy_align - cy0
            near2 = np.hypot(eu2, ev2) <= 18.0
            if near2.any():
                zt2, _, _ = eval_dtm_at_uv(dtm0, eu2[near2], ev2[near2], respect_domain=True)
                ok2 = np.isfinite(zt2)
                if int(ok2.sum()) >= 8:
                    dz_ref = -float(np.median(gnde[near2, 2][ok2] - zt2[ok2]))
                    if np.isfinite(dz_ref) and abs(dz_ref) <= float(max_dz_m):
                        dz_align = dz_ref

        spe[:, 0] += dx_align
        spe[:, 1] += dy_align
        spe[:, 2] += dz_align
        sxyz = np.asarray(re['ray_sensor_xyz'], dtype=np.float64).copy()
        bxyz = np.asarray(re['ray_bot_xyz'], dtype=np.float64).copy()
        if len(sxyz):
            sxyz[:, 0] += dx_align
            sxyz[:, 1] += dy_align
            sxyz[:, 2] += dz_align
        if len(bxyz):
            bxyz[:, 0] += dx_align
            bxyz[:, 1] += dy_align
            bxyz[:, 2] += dz_align
        topz = np.asarray(re.get('ray_top_z', re['ray_bot_z']), dtype=np.float64) + dz_align
        botz = np.asarray(re['ray_bot_z'], dtype=np.float64) + dz_align

        pass_ret = (np.asarray(re['pass_idx_ret'], dtype=np.int32) + cum_passes) % 30
        ray_pass = (np.asarray(re['ray_pass_idx'], dtype=np.int32) + cum_passes) % 30
        rr = np.asarray(re['ret_ray_idx'], dtype=np.int32)
        ret_ray = np.where(rr >= 0, rr + cum_rays, -1)

        merged_points.append(spe)
        merged_inten.append(np.asarray(re.get('intensity_pct', np.full(len(spe), 0.5)), dtype=np.float64))
        merged_wood.append(np.asarray(re['wood_weight_ret'], dtype=np.float64))
        merged_pass_ret.append(pass_ret)
        merged_ret_ray.append(ret_ray)
        merged_epoch_ret.append(np.full(len(spe), e_idx, dtype=np.int32))

        merged_sxyz.append(sxyz)
        merged_bxyz.append(bxyz)
        merged_dxdz.append(np.asarray(re['ray_dx_dz'], dtype=np.float64))
        merged_dydz.append(np.asarray(re['ray_dy_dz'], dtype=np.float64))
        merged_topz.append(topz)
        merged_botz.append(botz)
        merged_ray_pass.append(ray_pass)

        for pt in re.get('pass_trajectories', []):
            cpt = dict(pt)
            cpt['pass_idx'] = int((pt.get('pass_idx', 0) + cum_passes) % 30)
            cpt['epoch'] = epoch_tags[e_idx]
            merged_pass_traj.append(cpt)

        align_meta.append({
            'epoch': epoch_tags[e_idx],
            'dx_align_m': round(dx_align, 2),
            'dy_align_m': round(dy_align, 2),
            'dz_align_m': round(dz_align, 3),
            'n_ground_matches': n_gnd_ok,
            'chm_corr_before': round(corr_0, 4),
            'chm_corr_after': round(corr_best, 4),
            'n_passes': int(re.get('n_passes', 1)),
        })
        cum_passes += max(1, int(re.get('n_passes', 1)))
        cum_rays += int(len(sxyz))
        total_pulses += int(re.get('n_total_pulses', len(spe)))

    fused = {
        'points': np.concatenate(merged_points, axis=0),
        'intensity_pct': np.concatenate(merged_inten, axis=0),
        'pass_idx_ret': np.concatenate(merged_pass_ret, axis=0),
        'wood_weight_ret': np.concatenate(merged_wood, axis=0),
        'ret_ray_idx': np.concatenate(merged_ret_ray, axis=0),
        'ret_epoch_idx': np.concatenate(merged_epoch_ret, axis=0),
        'ray_sensor_xyz': np.concatenate(merged_sxyz, axis=0),
        'ray_bot_xyz': np.concatenate(merged_bxyz, axis=0),
        'ray_dx_dz': np.concatenate(merged_dxdz, axis=0),
        'ray_dy_dz': np.concatenate(merged_dydz, axis=0),
        'ray_top_z': np.concatenate(merged_topz, axis=0),
        'ray_bot_z': np.concatenate(merged_botz, axis=0),
        'ray_pass_idx': np.concatenate(merged_ray_pass, axis=0),
        'n_total_pulses': int(total_pulses),
        'n_calibrated_rays': int(cum_rays),
        'n_passes': int(min(30, cum_passes)),
        'pass_trajectories': merged_pass_traj,
    }
    return fused, {'n_epochs': len(ray_list), 'epochs': align_meta}


def build_joint_multiepoch_volume_v12(
    epoch_inputs: list[dict[str, Any]],
    apex_xy: np.ndarray | tuple[float, float],
    upslope_unit_en: np.ndarray | None,
    apex_z: float,
    z_min: float | None = None,
    *,
    half_xy_m: float = 22.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    beam_sigma_m: float = 0.18,
    use_c99: bool = True,
    p_ground: np.ndarray | None = None,
) -> dict[str, Any]:
    """Co-register multi-epoch LiDAR crops and march one joint Conical Beer-Lambert + DTM volume."""
    fused_rays, align_info = coregister_epochs_ground_v12(epoch_inputs)
    if fused_rays is None:
        raise ValueError('No valid epochs supplied to build_joint_multiepoch_volume_v12')

    sp = fused_rays['points']
    gnd_m = sp[:, 3] == 2
    z_lo = float(z_min) if z_min is not None else (float(sp[gnd_m, 2].min()) if gnd_m.any() else float(sp[:, 2].min()))

    # Recompute local upslope vector on fused bare-earth when none passed
    if upslope_unit_en is None and int(gnd_m.sum()) >= 8:
        axy_arr = np.asarray(apex_xy, dtype=np.float64)[:2]
        g_rel = np.column_stack((sp[gnd_m, 0] - axy_arr[0], sp[gnd_m, 1] - axy_arr[1], sp[gnd_m, 2]))
        d_g = np.hypot(g_rel[:, 0], g_rel[:, 1])
        sub = g_rel[d_g <= 14.0] if int((d_g <= 14.0).sum()) >= 8 else g_rel
        X = np.column_stack((np.ones(len(sub)), sub[:, 0], sub[:, 1]))
        coef = np.linalg.lstsq(X, sub[:, 2], rcond=None)[0]
        g_vec = np.array([float(coef[1]), float(coef[2])], dtype=np.float64)
        nrm = float(np.linalg.norm(g_vec))
        upslope_unit_en = g_vec / nrm if nrm > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)

    vol, pass_vols = build_conical_beer_lambert_v11(
        fused_rays, apex_xy, upslope_unit_en, apex_z, z_lo,
        half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m,
        use_c99=use_c99, include_pass_bl=True,
    )
    pts_uvz = np.column_stack((vol['pts_uv'], vol['pts_z']))
    is_last = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
    dtm_res = invert_bare_earth_v11(
        pts_uvz, sp[:, 3], half_xy_m=half_xy_m, dxy=dxy,
        is_last_or_single=is_last, p_ground=p_ground,
    )
    return {
        'rays': fused_rays,
        'vol': vol,
        'pass_vols': pass_vols,
        'dtm_res': dtm_res,
        'align_info': align_info,
    }
