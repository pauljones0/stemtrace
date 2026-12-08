"""Standalone TreePrompt-PTv3 v2 deep-learning evidence alignment & LLR fusion."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from stemtrace.physics.kernels import disk_sum_rvox


def _recover_rotation_from_vol(sp_xy: np.ndarray, pts_uv: np.ndarray) -> np.ndarray:
    """Recover local 2D rotation matrix `R_uv` from world XY and local UV point coordinates."""
    if len(sp_xy) < 4:
        return np.eye(2, dtype=np.float64)
    dc = sp_xy - np.mean(sp_xy, axis=0, keepdims=True)
    du = pts_uv - np.mean(pts_uv, axis=0, keepdims=True)
    cov = dc.T @ du
    u, _, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r.astype(np.float64)


def attach_ptv3v2_preds_v11(
    ptv3_preds: dict[str, Any] | None,
    rays: dict[str, Any],
    vol: dict[str, Any],
    apex_z: float,
    nadir_h: float,
    max_dist_m: float = 0.08,
) -> dict[str, Any] | None:
    """Align `TreePrompt-PTv3` / `TreePrompt-PTv3 v2` predictions onto `rays['points']` in `(u, v)`."""
    if ptv3_preds is None or rays is None:
        return None
    sp = rays['points']
    pts_uv = vol['pts_uv']
    n_pts = len(sp)
    if n_pts == 0:
        return None

    p_wood_src = np.asarray(ptv3_preds['p_wood'], dtype=np.float64)
    if len(p_wood_src) == 0:
        return None
    p_ground_src = np.asarray(ptv3_preds.get('p_ground', np.zeros_like(p_wood_src)), dtype=np.float64)
    p_leaf_src = np.asarray(
        ptv3_preds.get('p_leaf', np.clip(1.0 - p_wood_src - p_ground_src, 0.0, 1.0)),
        dtype=np.float64,
    )
    p_wood_std_src = np.asarray(ptv3_preds.get('p_wood_std', np.zeros_like(p_wood_src)), dtype=np.float64)
    has_p_inst = ('p_inst' in ptv3_preds) and (ptv3_preds['p_inst'] is not None)
    p_inst_src = np.asarray(ptv3_preds['p_inst'], dtype=np.float64) if has_p_inst else np.full_like(p_wood_src, 0.5)
    p_inst_std_src = np.asarray(ptv3_preds.get('p_inst_std', np.zeros_like(p_wood_src)), dtype=np.float64)

    stem_off_src = np.asarray(ptv3_preds.get('stem_offset_xy', np.zeros((len(p_wood_src), 2))), dtype=np.float64)
    base_off_src = np.asarray(ptv3_preds.get('base_offset_xy', np.zeros((len(p_wood_src), 2))), dtype=np.float64)
    sig_stem_src = np.asarray(ptv3_preds.get('sigma_stem_m', np.ones_like(p_wood_src) * 0.8), dtype=np.float64)
    sig_base_src = np.asarray(ptv3_preds.get('sigma_base_m', np.ones_like(p_wood_src) * 1.2), dtype=np.float64)

    has_native_inst = (
        ('apex_offset_xyz' in ptv3_preds)
        and ('target_cos_sim' in ptv3_preds)
        and (ptv3_preds['apex_offset_xyz'] is not None)
        and (ptv3_preds['target_cos_sim'] is not None)
    )
    if has_native_inst:
        apx_off_src = np.asarray(ptv3_preds['apex_offset_xyz'], dtype=np.float64)
        sig_apx_src = np.asarray(ptv3_preds.get('sigma_apex_m', np.ones_like(p_wood_src) * 1.5), dtype=np.float64)
        tgt_cos_src = np.asarray(ptv3_preds['target_cos_sim'], dtype=np.float64)
        tgt_cstd_src = np.asarray(ptv3_preds.get('target_cos_std', np.zeros_like(p_wood_src)), dtype=np.float64)

    raw_xyz = ptv3_preds.get('raw_xyz')
    if raw_xyz is None and ('raw_xyz_rel' in ptv3_preds) and ('origin_xyz' in ptv3_preds):
        raw_xyz = (
            np.asarray(ptv3_preds['raw_xyz_rel'], dtype=np.float64)
            + np.asarray(ptv3_preds['origin_xyz'], dtype=np.float64)[None, :]
        )

    direct_ok = (raw_xyz is None) and (len(p_wood_src) == n_pts)
    if raw_xyz is not None and len(raw_xyz) == n_pts:
        raw_xyz = np.asarray(raw_xyz, dtype=np.float64)
        if float(np.max(np.abs(raw_xyz[:, :3] - sp[:, :3]))) <= 0.05:
            direct_ok = True

    if direct_ok:
        p_wood = p_wood_src.copy()
        p_wood_std = p_wood_std_src.copy()
        p_ground = p_ground_src.copy()
        p_leaf = p_leaf_src.copy()
        p_inst = p_inst_src.copy()
        p_inst_std = p_inst_std_src.copy()
        stem_off_xy = stem_off_src.copy()
        base_off_xy = base_off_src.copy()
        sigma_stem = sig_stem_src.copy()
        sigma_base = sig_base_src.copy()
        valid_pt = np.isfinite(p_wood) & np.isfinite(stem_off_xy[:, 0]) & np.isfinite(stem_off_xy[:, 1])
        if has_native_inst:
            apx_off_xyz = apx_off_src.copy()
            sigma_apex = sig_apx_src.copy()
            tgt_cos = tgt_cos_src.copy()
            tgt_cstd = tgt_cstd_src.copy()
            valid_pt &= np.isfinite(apx_off_xyz).all(axis=1) & np.isfinite(tgt_cos)
    else:
        if raw_xyz is None or len(raw_xyz) != len(p_wood_src):
            return None
        raw_xyz = np.asarray(raw_xyz, dtype=np.float64)
        tree = cKDTree(raw_xyz[:, :3])
        dists, nn_idx = tree.query(sp[:, :3], k=1)
        ok = np.isfinite(dists) & (dists <= float(max_dist_m))
        p_wood = np.zeros(n_pts, dtype=np.float64)
        p_wood_std = np.zeros(n_pts, dtype=np.float64)
        p_ground = np.zeros(n_pts, dtype=np.float64)
        p_leaf = np.zeros(n_pts, dtype=np.float64)
        p_inst = np.full(n_pts, 0.5, dtype=np.float64)
        p_inst_std = np.zeros(n_pts, dtype=np.float64)
        stem_off_xy = np.zeros((n_pts, 2), dtype=np.float64)
        base_off_xy = np.zeros((n_pts, 2), dtype=np.float64)
        sigma_stem = np.full(n_pts, 1e3, dtype=np.float64)
        sigma_base = np.full(n_pts, 1e3, dtype=np.float64)
        apx_off_xyz = np.zeros((n_pts, 3), dtype=np.float64)
        sigma_apex = np.full(n_pts, 1e3, dtype=np.float64)
        tgt_cos = np.zeros(n_pts, dtype=np.float64)
        tgt_cstd = np.zeros(n_pts, dtype=np.float64)
        if ok.any():
            idx_ok = nn_idx[ok]
            p_wood[ok] = p_wood_src[idx_ok]
            p_wood_std[ok] = p_wood_std_src[idx_ok]
            p_ground[ok] = p_ground_src[idx_ok]
            p_leaf[ok] = p_leaf_src[idx_ok]
            p_inst[ok] = p_inst_src[idx_ok]
            p_inst_std[ok] = p_inst_std_src[idx_ok]
            stem_off_xy[ok] = stem_off_src[idx_ok]
            base_off_xy[ok] = base_off_src[idx_ok]
            sigma_stem[ok] = sig_stem_src[idx_ok]
            sigma_base[ok] = sig_base_src[idx_ok]
            if has_native_inst:
                apx_off_xyz[ok] = apx_off_src[idx_ok]
                sigma_apex[ok] = sig_apx_src[idx_ok]
                tgt_cos[ok] = tgt_cos_src[idx_ok]
                tgt_cstd[ok] = tgt_cstd_src[idx_ok]
        valid_pt = ok & np.isfinite(p_wood) & np.isfinite(stem_off_xy[:, 0]) & np.isfinite(stem_off_xy[:, 1])
        if has_native_inst:
            valid_pt &= np.isfinite(apx_off_xyz).all(axis=1) & np.isfinite(tgt_cos)

    R_uv = vol.get('R_uv')
    if R_uv is None:
        R_uv = _recover_rotation_from_vol(sp[:, :2], pts_uv)
    stem_off_uv = stem_off_xy @ R_uv
    base_off_uv = base_off_xy @ R_uv

    p_inst_clip = np.clip(np.where(np.isfinite(p_inst), p_inst, 0.5), 0.0, 1.0)
    out: dict[str, Any] = {
        'p_wood': np.clip(p_wood, 0.0, 1.0),
        'p_wood_std': np.maximum(np.where(np.isfinite(p_wood_std), p_wood_std, 0.0), 0.0),
        'p_ground': np.clip(p_ground, 0.0, 1.0),
        'p_leaf': np.clip(p_leaf, 0.0, 1.0),
        'p_inst': p_inst_clip,
        'p_inst_std': np.maximum(np.where(np.isfinite(p_inst_std), p_inst_std, 0.0), 0.0),
        'has_prompt_inst': bool(has_p_inst),
        'stem_vote_uv': pts_uv + stem_off_uv,
        'base_vote_uv': pts_uv + base_off_uv,
        'sigma_stem_m': np.maximum(sigma_stem, 0.12),
        'sigma_base_m': np.maximum(sigma_base, 0.20),
        'valid_pt': valid_pt,
        'has_native_inst': bool(has_native_inst or has_p_inst),
    }

    if has_native_inst:
        apx_off_uv = apx_off_xyz[:, :2] @ R_uv
        apex_vote_uvz = np.column_stack((pts_uv + apx_off_uv, sp[:, 2] + apx_off_xyz[:, 2]))
        sigma_apx_c = np.maximum(sigma_apex, 0.25)
        d_apex = np.sqrt(
            apex_vote_uvz[:, 0] ** 2
            + apex_vote_uvz[:, 1] ** 2
            + (apex_vote_uvz[:, 2] - float(apex_z)) ** 2
        )
        s_emb = 1.0 / (1.0 + np.exp(-np.clip((tgt_cos - 0.35) / 0.20, -20.0, 20.0)))
        r_apx_scale = max(2.8, 0.055 * float(nadir_h))
        s_apx = np.exp(-0.5 * (d_apex ** 2) / (r_apx_scale ** 2 + 0.5 * (sigma_apx_c ** 2)))
        p_t9 = np.where(valid_pt, 0.55 * s_emb + 0.45 * s_apx, 0.50)
        p_target = np.where(valid_pt, 0.90 * p_inst_clip + 0.10 * p_t9, 0.50) if has_p_inst else p_t9
        out.update({
            'apex_vote_uvz': apex_vote_uvz,
            'sigma_apex_m': sigma_apx_c,
            'target_cos_sim': np.where(valid_pt, 2.0 * p_inst_clip - 1.0, 0.0) if has_p_inst else np.clip(tgt_cos, -1.0, 1.0),
            'target_cos_std': np.maximum(tgt_cstd, 0.0),
            'd_apex_m': d_apex,
            'p_target': p_target,
        })
    elif has_p_inst:
        out.update({
            'target_cos_sim': np.where(valid_pt, 2.0 * p_inst_clip - 1.0, 0.0),
            'd_apex_m': np.hypot(pts_uv[:, 0], pts_uv[:, 1]),
            'p_target': np.where(valid_pt, p_inst_clip, 0.50),
        })
    return out


def compute_prompt_native_ownership_v11(
    als_aligned: dict[str, Any] | None,
    rays: dict[str, Any],
    vol: dict[str, Any],
    nadir_h: float,
    *,
    slope_deg_est: float = 0.0,
) -> dict[str, Any] | None:
    """Compute 3D `(nz, nu, nv)` target-tree ownership mask from promptable `p_inst` / `p_target`."""
    if als_aligned is None or rays is None or float(slope_deg_est) >= 30.0:
        return None
    if not als_aligned.get('has_native_inst', False) and 'p_inst' not in als_aligned:
        return None

    sp = rays['points']
    pts_uv = vol['pts_uv']
    nz, nu, nv = len(vol['z_centers']), len(vol['u_centers']), len(vol['v_centers'])
    dxy, dz = float(vol['dxy']), float(vol['dz'])
    half_xy_m = float(vol['half_xy_m'])
    z0 = float(vol['z_edges'][0])
    veg = sp[:, 3] != 2
    valid = np.asarray(als_aligned.get('valid_pt', np.ones(len(sp), dtype=bool)), dtype=bool) & veg

    if als_aligned.get('has_prompt_inst', False) and 'p_inst' in als_aligned:
        p_t = np.clip(np.asarray(als_aligned['p_inst'], dtype=np.float64), 0.0, 1.0)
    else:
        p_t = np.clip(np.asarray(als_aligned['p_target'], dtype=np.float64), 0.0, 1.0)

    r_uv = np.hypot(pts_uv[:, 0], pts_uv[:, 1])
    comp_thr = 0.24 - 0.10 * float(np.clip((float(slope_deg_est) - 22.0) / 16.0, 0.0, 1.0))
    r_guard = 1.8 if float(slope_deg_est) < 22.0 else (2.4 if float(slope_deg_est) < 30.0 else 3.2)
    comp_pt = valid & (p_t < comp_thr) & (r_uv >= r_guard)
    if 'd_apex_m' in als_aligned and als_aligned['d_apex_m'] is not None:
        d_apex = np.asarray(als_aligned['d_apex_m'], dtype=np.float64)
        comp_pt &= d_apex > max(3.2, 0.055 * float(nadir_h))

    tot_hits = np.zeros((nz, nu, nv), dtype=np.int32)
    comp_hits = np.zeros((nz, nu, nv), dtype=np.int32)
    valid_idx = np.flatnonzero(valid)
    if len(valid_idx):
        iz = np.floor((sp[valid_idx, 2] - z0) / dz).astype(np.int32)
        iu = np.rint((pts_uv[valid_idx, 0] + half_xy_m) / dxy).astype(np.int32)
        iv = np.rint((pts_uv[valid_idx, 1] + half_xy_m) / dxy).astype(np.int32)
        in_g = (iz >= 0) & (iz < nz) & (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
        if in_g.any():
            iz_o, iu_o, iv_o = iz[in_g], iu[in_g], iv[in_g]
            np.add.at(tot_hits, (iz_o, iu_o, iv_o), 1)
            cm = comp_pt[valid_idx[in_g]]
            if cm.any():
                np.add.at(comp_hits, (iz_o[cm], iu_o[cm], iv_o[cm]), 1)

    nbr_core = (comp_hits >= 3) & (comp_hits >= 0.65 * np.maximum(tot_hits, 1))
    owner_mask = np.where(nbr_core, 0.0, 1.0).astype(np.float32)
    floor_own = 0.05 + 0.20 * float(np.clip((float(slope_deg_est) - 20.0) / 20.0, 0.0, 1.0))
    owner_pt = np.where(valid & (r_uv >= r_guard), np.clip(floor_own + (1.0 - floor_own) * p_t, floor_own, 1.0), 1.0)

    z_apex = float(vol['apex_z'])
    hi_m = valid & (sp[:, 2] >= z_apex - 0.65 * max(float(nadir_h), 15.0))
    mean_top = float(np.mean(p_t[hi_m])) if hi_m.any() else 1.0
    if not (mean_top < 0.96 and nbr_core.any()):
        return None
    return {
        'native_owner_mask': owner_mask,
        'native_nbr_core': nbr_core,
        'native_owner_pt': owner_pt,
        'prompt_used': bool(als_aligned.get('has_prompt_inst', False)),
    }


def _finalize_stem_votes(
    vote_vol: np.ndarray,
    med_sig_s: float,
    stem_zone: np.ndarray,
    owner_mask: np.ndarray,
    nbr_core: np.ndarray,
    nbr_col_2d: np.ndarray,
    scale_mult: float,
) -> np.ndarray:
    if vote_vol is None or float(vote_vol.sum()) <= 1e-9 or not np.any(stem_zone):
        return np.zeros_like(owner_mask, dtype=np.float64)
    sz_idx = np.flatnonzero(stem_zone)
    z_a = int(sz_idx[0])
    z_b = int(sz_idx[-1]) + 1
    pad_a = max(0, z_a - 2)
    pad_b = min(vote_vol.shape[0], z_b + 2)
    vote_sub = gaussian_filter(vote_vol[pad_a:pad_b], sigma=(0.4, 1.1, 1.1), mode='constant')
    vote_act = vote_sub[(z_a - pad_a):(z_b - pad_a)]
    slice_max = np.max(vote_act, axis=(1, 2), keepdims=True)
    slice_sum = np.sum(vote_act, axis=(1, 2), keepdims=True)
    rel = vote_act / np.maximum(0.70 * slice_max, 0.30)
    conf = np.clip(slice_sum / 0.90, 0.0, 1.0)
    conf_sig_s = float(np.clip((0.75 / max(float(med_sig_s), 0.40)) ** 2, 0.30, 1.0))
    llr_act = np.clip(0.55 * conf_sig_s * rel * conf, 0.0, 0.55) * float(scale_mult)
    llr = np.zeros_like(owner_mask, dtype=np.float64)
    llr[z_a:z_b] = llr_act
    llr[~stem_zone, :, :] = 0.0
    llr *= owner_mask
    llr[nbr_core] = 0.0
    llr[:, nbr_col_2d] = 0.0
    return llr


def _finalize_base_votes(
    base_map: np.ndarray | None,
    med_sig_b: float,
    nbr_col_2d: np.ndarray,
    scale_mult: float,
) -> np.ndarray | None:
    if base_map is None or float(base_map.sum()) <= 0.25:
        return None
    base_smooth = gaussian_filter(base_map, sigma=1.35, mode='constant')
    tot_w = float(base_smooth.sum())
    pk = float(base_smooth.max())
    if tot_w <= 0.25 or pk <= 1e-6:
        return None
    conf_sig_b = float(np.clip((1.10 / max(float(med_sig_b), 0.55)) ** 2, 0.20, 1.0))
    llr_base = np.clip(2.25 * conf_sig_b * (base_smooth / pk) * min(1.0, tot_w / 1.8), 0.0, 2.25) * float(scale_mult)
    llr_base[nbr_col_2d] = 0.0
    return llr_base


def build_dl_llr_volumes_v11(
    als_aligned: dict[str, Any] | None,
    rays: dict[str, Any],
    vol: dict[str, Any],
    stem_zone: np.ndarray,
    owner_mask: np.ndarray,
    nbr_core: np.ndarray,
    *,
    native_own: dict[str, Any] | None = None,
    pass_vols: dict[str, Any] | None = None,
    apex_z: float,
    nadir_h: float,
    slope_deg_est: float = 0.0,
    max_lean_deg: float = 14.0,
    use_c99: bool = True,
) -> dict[str, Any]:
    """Construct uncertainty-gated PTv3v2 semantic multipliers, 3D stem/base LLR votes, and ground-clean weights."""
    u_vec, v_vec, zc = vol['u_centers'], vol['v_centers'], vol['z_centers']
    nz, nu, nv = len(zc), len(u_vec), len(v_vec)
    dxy, dz = float(vol['dxy']), float(vol['dz'])
    half_xy_m = float(vol['half_xy_m'])
    z0 = float(vol['z_edges'][0])

    empty_out = {
        'sem_wood_mult': None,
        'owner_pt': None,
        'llr_dl_target': None,
        'llr_als_stem': np.zeros((nz, nu, nv), dtype=np.float64),
        'llr_als_base': None,
        'llr_als_stem_p': None,
        'llr_als_base_p': None,
        'clean_gnd_mask': None,
    }
    if als_aligned is None:
        return empty_out

    sp = rays['points']
    pts_uv = vol['pts_uv']
    n_pts = len(sp)
    veg_m = sp[:, 3] != 2
    valid_pt = np.asarray(als_aligned['valid_pt'], dtype=bool)

    # Preserve raw laser ground returns; DTM inversion handles progressive spike pruning + Huber IRLS safely on steep ravines
    clean_gnd_mask = None

    # Non-destructive wood semantic multiplier gated by steep slope & TTA uncertainty
    w_prob = np.clip(np.asarray(als_aligned['p_wood'], dtype=np.float64), 0.0, 1.0)
    sem_wood_mult = 1.0 + 0.42 * np.clip((w_prob - 0.18) / 0.82, 0.0, 1.0)
    if float(slope_deg_est) > 22.0:
        g_steep = 1.0 - float(np.clip((float(slope_deg_est) - 22.0) / 8.0, 0.0, 1.0))
        veg_val = valid_pt & veg_m
        med_std = float(np.median(als_aligned['p_inst_std'][veg_val])) if veg_val.any() else 0.0
        g_steep *= float(np.clip(1.0 - 1.5 * med_std, 0.40, 1.0))
        sem_wood_mult = 1.0 + g_steep * (sem_wood_mult - 1.0)

    if native_own is not None and native_own.get('prompt_used') and len(sem_wood_mult) == n_pts:
        iz_pt = np.floor((sp[:, 2] - z0) / dz).astype(np.int32)
        iu_pt = np.rint((pts_uv[:, 0] + half_xy_m) / dxy).astype(np.int32)
        iv_pt = np.rint((pts_uv[:, 1] + half_xy_m) / dxy).astype(np.int32)
        in_vol = (iz_pt >= 0) & (iz_pt < nz) & (iu_pt >= 0) & (iu_pt < nu) & (iv_pt >= 0) & (iv_pt < nv)
        if in_vol.any():
            nbr_pt_m = np.zeros(n_pts, dtype=bool)
            nbr_pt_m[in_vol] = native_own['native_nbr_core'][iz_pt[in_vol], iu_pt[in_vol], iv_pt[in_vol]]
            sem_wood_mult = np.where(nbr_pt_m, 1.0, sem_wood_mult)

    # Keep `llr_dl_target=None` so un-normalized per-slice bonuses do not double-count `sem_wood_mult` + stem/base votes
    llr_dl_target = None
    p_tgt_src = np.asarray(als_aligned.get('p_target', als_aligned['p_inst']), dtype=np.float64)

    # Stem & base vector votes (crown-anchored, height-invariant & slope-gated)
    n_stem_sl = max(1, int(stem_zone.sum()))
    h_norm = min(1.0, math.sqrt(20.0 / float(n_stem_sl)))
    h_norm_base = min(1.0, (40.0 / max(float(nadir_h), 1.0)) ** 1.5)
    slope_fac = float(np.clip((float(slope_deg_est) - 22.0) / 8.0, 0.0, 1.0))
    g_slope_extrap = 1.0 - slope_fac

    valid = valid_pt & veg_m & (als_aligned['p_ground'] < 0.85)
    nbr_2d = np.any(nbr_core, axis=0)
    if nbr_2d.any():
        nbr_dil = disk_sum_rvox(nbr_2d[None, :, :].astype(np.float64), 1.0, use_c99=use_c99)
        UU_g, VV_g = np.meshgrid(u_vec, v_vec, indexing='ij')
        nbr_col_2d = (nbr_dil[0] > 0.0) & (np.hypot(UU_g, VV_g) >= 2.5)
    else:
        nbr_col_2d = np.zeros((nu, nv), dtype=bool)

    iz_all = np.clip(np.floor((sp[:, 2] - z0) / dz).astype(np.int32), 0, nz - 1)
    iu_p_all = np.clip(np.rint((pts_uv[:, 0] + half_xy_m) / dxy).astype(np.int32), 0, nu - 1)
    iv_p_all = np.clip(np.rint((pts_uv[:, 1] + half_xy_m) / dxy).astype(np.int32), 0, nv - 1)
    valid &= owner_mask[iz_all, iu_p_all, iv_p_all] >= 0.45

    owner_pt = native_own['native_owner_pt'] if native_own is not None else np.ones(n_pts, dtype=np.float64)
    llr_als_stem = np.zeros((nz, nu, nv), dtype=np.float64)
    has_pass = pass_vols is not None and int(pass_vols.get('P', 0)) >= 2
    P = int(pass_vols['P']) if has_pass else 0
    ret_bucket = pass_vols['ret_bucket'] if has_pass else None
    llr_als_stem_p = np.zeros((P, nz, nu, nv), dtype=np.float64) if has_pass else None
    llr_als_base = None
    llr_als_base_p = [None] * P if has_pass else None

    if not valid.any():
        return {
            'sem_wood_mult': sem_wood_mult,
            'owner_pt': owner_pt,
            'llr_dl_target': llr_dl_target,
            'llr_als_stem': llr_als_stem,
            'llr_als_base': None,
            'llr_als_stem_p': llr_als_stem_p,
            'llr_als_base_p': llr_als_base_p,
            'clean_gnd_mask': clean_gnd_mask,
        }

    r_pt = np.hypot(pts_uv[:, 0], pts_uv[:, 1])
    dz_down = np.maximum(0.0, float(apex_z) - sp[:, 2])
    sv = als_aligned['stem_vote_uv']
    bv = als_aligned['base_vote_uv']
    r_sv = np.hypot(sv[:, 0], sv[:, 1])
    r_bv = np.hypot(bv[:, 0], bv[:, 1])
    tan_env = math.tan(math.radians(float(max_lean_deg) + 2.0))

    d_apx = np.asarray(als_aligned.get('d_apex_m', np.hypot(pts_uv[:, 0], pts_uv[:, 1])), dtype=np.float64)
    t_cos = np.asarray(als_aligned.get('target_cos_sim', np.zeros(n_pts)), dtype=np.float64)
    d_apx_far = max(4.5, 0.08 * float(nadir_h))
    w_target_native = np.where((d_apx > d_apx_far) & (t_cos < 0.20), 0.0, 0.20 + 0.80 * p_tgt_src)

    r_crown_gate = min(5.5, max(3.5, 0.08 * float(nadir_h)))
    z_mid = float(apex_z) - 0.50 * float(nadir_h)
    r_base_cap = max(float(nadir_h), 25.0) * math.tan(math.radians(min(float(max_lean_deg), 12.0)))
    crown_core = valid & (sp[:, 2] >= z_mid) & (r_pt <= r_crown_gate) & (~nbr_col_2d[iu_p_all, iv_p_all]) & (p_tgt_src >= 0.35)
    cc_ok = crown_core & np.isfinite(bv[:, 0]) & np.isfinite(bv[:, 1]) & (r_bv <= r_base_cap + 1.5)
    if int(cc_ok.sum()) >= 8:
        u_anc = float(np.median(bv[cc_ok, 0]))
        v_anc = float(np.median(bv[cc_ok, 1]))
    else:
        u_anc, v_anc = 0.0, 0.0
    anc_r = math.hypot(u_anc, v_anc)
    if anc_r > r_base_cap and anc_r > 1e-6:
        u_anc *= r_base_cap / anc_r
        v_anc *= r_base_cap / anc_r

    f_pt = np.clip(dz_down / max(float(nadir_h), 1.0), 0.0, 1.0)
    d_pt_axis = np.hypot(pts_uv[:, 0] - u_anc * f_pt, pts_uv[:, 1] - v_anc * f_pt)
    d_sv_axis = np.hypot(sv[:, 0] - u_anc * f_pt, sv[:, 1] - v_anc * f_pt)
    d_bv_anc = np.hypot(bv[:, 0] - u_anc, bv[:, 1] - v_anc)

    in_target_gate = np.where(
        sp[:, 2] >= z_mid,
        (r_pt <= r_crown_gate) & (d_sv_axis <= 3.4) & (p_tgt_src >= 0.22),
        (d_pt_axis <= 4.5) & (d_sv_axis <= 3.2) & (w_prob >= 0.18) & (w_target_native >= 0.25),
    )
    valid &= in_target_gate & (~nbr_col_2d[iu_p_all, iv_p_all]) & (w_target_native > 0.05)
    r_core = min(4.5, max(2.8, 0.07 * float(nadir_h)))
    w_geom = np.exp(-0.5 * (d_pt_axis / r_core) ** 2)
    w_target = w_target_native * (0.4 + 0.6 * w_geom)
    d_bv_ok = (d_bv_anc <= 3.6) & (w_target_native >= 0.25)

    if valid.any():
        sv_ok = valid & (r_sv <= dz_down * tan_env + 2.2)
        if sv_ok.any():
            idx = np.flatnonzero(sv_ok)
            iz = np.floor((sp[idx, 2] - z0) / dz).astype(np.int32)
            iu = np.rint((sv[idx, 0] + half_xy_m) / dxy).astype(np.int32)
            iv = np.rint((sv[idx, 1] + half_xy_m) / dxy).astype(np.int32)
            in_b = (iz >= 0) & (iz < nz) & (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv) & stem_zone[np.clip(iz, 0, nz - 1)]
            if in_b.any():
                ok_i = idx[in_b]
                iz_i, iu_i, iv_i = iz[in_b], iu[in_b], iv[in_b]
                sig_s_vals = als_aligned['sigma_stem_m'][ok_i]
                w_v = w_target[ok_i] * (0.25 + 0.75 * w_prob[ok_i]) / (sig_s_vals ** 2 + 0.30)
                vote_vol = np.zeros((nz, nu, nv), dtype=np.float64)
                np.add.at(vote_vol, (iz_i, iu_i, iv_i), w_v)
                llr_als_stem = _finalize_stem_votes(
                    vote_vol, float(np.median(sig_s_vals)), stem_zone, owner_mask, nbr_core, nbr_col_2d, h_norm * g_slope_extrap,
                )
                if has_pass:
                    buck_s = ret_bucket[ok_i]
                    vote_vol_p = np.zeros((P, nz, nu, nv), dtype=np.float64)
                    np.add.at(vote_vol_p, (buck_s, iz_i, iu_i, iv_i), w_v)
                    for p_i in range(P):
                        mp_mask = buck_s != p_i
                        if mp_mask.any():
                            llr_als_stem_p[p_i] = _finalize_stem_votes(
                                np.maximum(0.0, vote_vol - vote_vol_p[p_i]),
                                float(np.median(sig_s_vals[mp_mask])),
                                stem_zone, owner_mask, nbr_core, nbr_col_2d, h_norm * g_slope_extrap,
                            )

        r_base_env = max(float(nadir_h), 25.0) * tan_env + 2.2
        bv_ok = valid & d_bv_ok & np.isfinite(bv[:, 0]) & np.isfinite(bv[:, 1]) & (r_bv <= r_base_env)
        if bv_ok.any():
            idx = np.flatnonzero(bv_ok)
            iu = np.rint((bv[idx, 0] + half_xy_m) / dxy).astype(np.int32)
            iv = np.rint((bv[idx, 1] + half_xy_m) / dxy).astype(np.int32)
            in_b = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
            if in_b.any():
                ok_i = idx[in_b]
                iu_i, iv_i = iu[in_b], iv[in_b]
                sig_b_vals = als_aligned['sigma_base_m'][ok_i]
                w_b = w_target[ok_i] * (0.30 + 0.70 * w_prob[ok_i]) / (sig_b_vals ** 2 + 0.40)
                base_map = np.zeros((nu, nv), dtype=np.float64)
                np.add.at(base_map, (iu_i, iv_i), w_b)
                llr_als_base = _finalize_base_votes(base_map, float(np.median(sig_b_vals)), nbr_col_2d, h_norm_base * g_slope_extrap)
                if has_pass:
                    buck_b = ret_bucket[ok_i]
                    base_map_p = np.zeros((P, nu, nv), dtype=np.float64)
                    np.add.at(base_map_p, (buck_b, iu_i, iv_i), w_b)
                    for p_i in range(P):
                        mp_mask = buck_b != p_i
                        if mp_mask.any():
                            llr_als_base_p[p_i] = _finalize_base_votes(
                                np.maximum(0.0, base_map - base_map_p[p_i]),
                                float(np.median(sig_b_vals[mp_mask])),
                                nbr_col_2d, h_norm_base * g_slope_extrap,
                            )

    return {
        'sem_wood_mult': sem_wood_mult,
        'owner_pt': owner_pt,
        'llr_dl_target': llr_dl_target,
        'llr_als_stem': llr_als_stem,
        'llr_als_base': llr_als_base,
        'llr_als_stem_p': llr_als_stem_p,
        'llr_als_base_p': llr_als_base_p,
        'clean_gnd_mask': clean_gnd_mask,
    }
