"""Phase 9 (`v13`) 9-Class Non-Tree Exclusion, Panoptic Instance Masking & Steep-Cliff LLR Fusion."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from stemtrace.physics.dl_fusion import (
    _finalize_base_votes,
    _finalize_stem_votes,
    _recover_rotation_from_vol,
)
from stemtrace.physics.kernels import disk_sum_rvox


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -40.0, 40.0))
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def adapt_omni_preds_for_fusion_v13(
    raw_pred: dict[str, np.ndarray],
    *,
    raw_xyz: np.ndarray,
    pts_metric: np.ndarray,
    apex_metric: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert raw `SylvaOmniFull` / `SylvaOmniLite` outputs into v13 alignment & tomography dict."""
    pts_m = np.asarray(pts_metric, dtype=np.float64)[:, :3]
    r_xyz = np.asarray(raw_xyz, dtype=np.float64)[:, :3]
    n = len(pts_m)

    if 'sem9_probs' in raw_pred:
        sem9_p = np.asarray(raw_pred['sem9_probs'], dtype=np.float64)
    elif 'sem9_logits' in raw_pred:
        sem9_p = _softmax_np(np.asarray(raw_pred['sem9_logits'], dtype=np.float64), axis=-1)
    elif 'sem_probs' in raw_pred:
        s3 = np.asarray(raw_pred['sem_probs'], dtype=np.float64)
        sem9_p = np.zeros((n, 9), dtype=np.float64)
        sem9_p[:, :3] = s3[:, :3]
    elif 'sem_logits' in raw_pred:
        s3 = _softmax_np(np.asarray(raw_pred['sem_logits'], dtype=np.float64), axis=-1)
        sem9_p = np.zeros((n, 9), dtype=np.float64)
        sem9_p[:, :3] = s3[:, :3]
    else:
        sem9_p = np.zeros((n, 9), dtype=np.float64)
        sem9_p[:, 2] = 1.0

    p_ground = sem9_p[:, 0]
    p_wood = sem9_p[:, 1]
    p_leaf = sem9_p[:, 2]
    p_lowveg = sem9_p[:, 3]
    p_nontree = sem9_p[:, 4:9].sum(axis=-1)
    pred_cls9 = np.argmax(sem9_p, axis=-1).astype(np.int32)
    is_nontree = (pred_cls9 >= 4) | (p_nontree > 0.45)

    if 'inst_prob' in raw_pred:
        p_inst = np.asarray(raw_pred['inst_prob'], dtype=np.float64)
    elif 'inst_logit' in raw_pred:
        p_inst = _sigmoid_np(np.asarray(raw_pred['inst_logit'], dtype=np.float64))
    else:
        p_inst = np.full(n, 0.5, dtype=np.float64)

    # Full panoptic mask matching target tree (if PanopticTreeDecoderV13 masks are supplied)
    p_panoptic = p_inst.copy()
    has_panoptic = False
    if 'panoptic_pt_mask' in raw_pred and raw_pred['panoptic_pt_mask'] is not None:
        p_pan = np.asarray(raw_pred['panoptic_pt_mask'], dtype=np.float64)
        if len(p_pan) == n:
            has_panoptic = True
            p_panoptic = np.clip(0.65 * p_pan + 0.35 * p_inst, 0.0, 1.0)
    p_panoptic = np.where(is_nontree, 0.0, p_panoptic)
    p_inst = np.where(is_nontree, 0.0, p_inst)

    stem_off_xy = np.asarray(raw_pred['stem_xy'], dtype=np.float64)[:, :2] - pts_m[:, :2]
    base_off_xy = np.asarray(raw_pred['base_xy'], dtype=np.float64)[:, :2] - pts_m[:, :2]
    apx_src = raw_pred.get('apex_xyz', raw_pred.get('apex_out'))
    apex_off_xyz = (
        np.asarray(apx_src, dtype=np.float64)[:, :3] - pts_m
        if apx_src is not None
        else np.zeros((n, 3), dtype=np.float64)
    )

    emb16 = np.asarray(raw_pred['emb16'], dtype=np.float64) if 'emb16' in raw_pred else None
    target_cos_sim = np.zeros(n, dtype=np.float64)
    if emb16 is not None and len(emb16) == n and n > 0:
        nrm = np.maximum(np.linalg.norm(emb16, axis=1, keepdims=True), 1e-6)
        emb_u = emb16 / nrm
        ap_ref = np.asarray(apex_metric, dtype=np.float64)[:3] if apex_metric is not None else np.array([float(pts_m[:, 0].mean()), float(pts_m[:, 1].mean()), float(pts_m[:, 2].max())])
        d_ap = np.linalg.norm(pts_m - ap_ref[None, :], axis=1)
        top_cand = (d_ap <= 2.5) & (~is_nontree) & (pred_cls9 != 0)
        if int(top_cand.sum()) < 4:
            top_cand = (d_ap <= 4.5) & (~is_nontree)
        if int(top_cand.sum()) >= 2:
            q_emb = emb_u[top_cand].mean(axis=0)
            q_emb /= max(float(np.linalg.norm(q_emb)), 1e-6)
            target_cos_sim = emb_u @ q_emb

    seed_prob = (
        np.asarray(raw_pred['seed_prob'], dtype=np.float64)
        if 'seed_prob' in raw_pred
        else (_sigmoid_np(np.asarray(raw_pred['seed_logit'], dtype=np.float64)) if 'seed_logit' in raw_pred else np.zeros(n, dtype=np.float64))
    )

    return {
        'raw_xyz': r_xyz,
        'p_ground': np.clip(p_ground, 0.0, 1.0),
        'p_wood': np.clip(p_wood, 0.0, 1.0),
        'p_leaf': np.clip(p_leaf, 0.0, 1.0),
        'p_lowveg': np.clip(p_lowveg, 0.0, 1.0),
        'p_nontree': np.clip(p_nontree, 0.0, 1.0),
        'pred_cls9': pred_cls9,
        'is_nontree': is_nontree,
        'sem9_probs': sem9_p,
        'p_inst': np.clip(p_inst, 0.0, 1.0),
        'p_panoptic': np.clip(p_panoptic, 0.0, 1.0),
        'has_panoptic': has_panoptic,
        'seed_prob': np.clip(seed_prob, 0.0, 1.0),
        'p_ground_std': np.asarray(raw_pred.get('p_ground_std', np.zeros(n)), dtype=np.float64),
        'p_wood_std': np.asarray(raw_pred.get('p_wood_std', np.zeros(n)), dtype=np.float64),
        'p_inst_std': np.asarray(raw_pred.get('p_inst_std', np.zeros(n)), dtype=np.float64),
        'stem_offset_xy': stem_off_xy,
        'base_offset_xy': base_off_xy,
        'apex_offset_xyz': apex_off_xyz,
        'sigma_stem_m': np.asarray(raw_pred.get('sigma_stem', np.ones(n) * 0.6), dtype=np.float64),
        'sigma_base_m': np.asarray(raw_pred.get('sigma_base', np.ones(n) * 1.0), dtype=np.float64),
        'sigma_apex_m': np.asarray(raw_pred.get('sigma_apex', np.ones(n) * 1.0), dtype=np.float64),
        'target_cos_sim': target_cos_sim,
    }


def attach_omni_preds_v13(
    omni_preds: dict[str, Any] | None,
    rays: dict[str, Any],
    vol: dict[str, Any],
    apex_z: float,
    nadir_h: float,
    max_dist_m: float = 0.12,
) -> dict[str, Any] | None:
    """Align 9-class + panoptic `SylvaOmni` predictions onto `rays['points']` in fall-line `(u, v)`."""
    if omni_preds is None or rays is None:
        return None
    sp = rays['points']
    pts_uv = vol['pts_uv']
    n_pts = len(sp)
    if n_pts == 0:
        return None

    p_wood_src = np.asarray(omni_preds.get('p_wood', []), dtype=np.float64)
    n_src = len(p_wood_src)
    if n_src == 0:
        return None

    raw_xyz = omni_preds.get('raw_xyz')
    if raw_xyz is None and 'raw_xyz_rel' in omni_preds and 'origin_xyz' in omni_preds:
        raw_xyz = np.asarray(omni_preds['raw_xyz_rel'], dtype=np.float64) + np.asarray(omni_preds['origin_xyz'], dtype=np.float64)[None, :]

    direct_ok = (raw_xyz is None) and (n_src == n_pts)
    if raw_xyz is not None and len(raw_xyz) == n_pts:
        raw_xyz = np.asarray(raw_xyz, dtype=np.float64)
        if float(np.max(np.abs(raw_xyz[:, :3] - sp[:, :3]))) <= 0.05:
            direct_ok = True

    def _get_arr(key: str, default_val: float, cols: int | None = None) -> np.ndarray:
        v = omni_preds.get(key)
        if v is None or len(v) != n_src:
            return np.full((n_src, cols) if cols else n_src, default_val, dtype=np.float64)
        return np.asarray(v, dtype=np.float64)

    p_ground_s = _get_arr('p_ground', 0.0)
    p_leaf_s = _get_arr('p_leaf', 0.0)
    p_lowveg_s = _get_arr('p_lowveg', 0.0)
    p_nontree_s = _get_arr('p_nontree', 0.0)
    is_nt_s = _get_arr('is_nontree', 0.0).astype(bool)
    p_inst_s = _get_arr('p_inst', 0.5)
    p_pan_s = _get_arr('p_panoptic', 0.5) if 'p_panoptic' in omni_preds else p_inst_s
    p_wood_std_s = _get_arr('p_wood_std', 0.0)
    p_inst_std_s = _get_arr('p_inst_std', 0.0)
    p_gnd_std_s = _get_arr('p_ground_std', 0.0)
    stem_off_s = _get_arr('stem_offset_xy', 0.0, 2)
    base_off_s = _get_arr('base_offset_xy', 0.0, 2)
    apx_off_s = _get_arr('apex_offset_xyz', 0.0, 3)
    sig_stem_s = _get_arr('sigma_stem_m', 0.6)
    sig_base_s = _get_arr('sigma_base_m', 1.0)
    sig_apx_s = _get_arr('sigma_apex_m', 1.0)
    tgt_cos_s = _get_arr('target_cos_sim', 0.0)

    if direct_ok:
        idx_map = np.arange(n_pts, dtype=np.int64)
        ok = np.ones(n_pts, dtype=bool)
    else:
        if raw_xyz is None or len(raw_xyz) != n_src:
            return None
        dists, nn_idx = cKDTree(np.asarray(raw_xyz, dtype=np.float64)[:, :3]).query(sp[:, :3], k=1)
        ok = np.isfinite(dists) & (dists <= float(max_dist_m))
        idx_map = np.where(ok, nn_idx, 0)

    def _gather(arr: np.ndarray, fill_bad: float = 0.0) -> np.ndarray:
        out = arr[idx_map].copy()
        if not ok.all():
            out[~ok] = fill_bad
        return out

    p_wood = _gather(p_wood_src, 0.0)
    p_ground = _gather(p_ground_s, 0.0)
    p_leaf = _gather(p_leaf_s, 0.0)
    p_lowveg = _gather(p_lowveg_s, 0.0)
    p_nontree = _gather(p_nontree_s, 0.0)
    is_nontree = _gather(is_nt_s.astype(np.int8), 0).astype(bool)
    p_inst = _gather(p_inst_s, 0.5)
    p_panoptic = _gather(p_pan_s, 0.5)
    stem_off_xy = _gather(stem_off_s, 0.0)
    base_off_xy = _gather(base_off_s, 0.0)
    apx_off_xyz = _gather(apx_off_s, 0.0)
    sig_stem = _gather(sig_stem_s, 1e3)
    sig_base = _gather(sig_base_s, 1e3)
    sig_apx = _gather(sig_apx_s, 1e3)
    tgt_cos = _gather(tgt_cos_s, 0.0)

    valid_pt = ok & np.isfinite(p_wood) & np.isfinite(stem_off_xy).all(axis=1)
    R_uv = vol.get('R_uv')
    if R_uv is None:
        R_uv = _recover_rotation_from_vol(sp[:, :2], pts_uv)
    stem_off_uv = stem_off_xy @ R_uv
    base_off_uv = base_off_xy @ R_uv
    apx_off_uv = apx_off_xyz[:, :2] @ R_uv
    apex_vote_uvz = np.column_stack((pts_uv + apx_off_uv, sp[:, 2] + apx_off_xyz[:, 2]))

    d_apex = np.sqrt(
        apex_vote_uvz[:, 0] ** 2 + apex_vote_uvz[:, 1] ** 2 + (apex_vote_uvz[:, 2] - float(apex_z)) ** 2
    )
    sigma_apx_c = np.maximum(sig_apx, 0.20)
    r_apx_scale = max(3.2, 0.06 * float(nadir_h))
    s_apx = np.exp(-0.5 * (d_apex ** 2) / (r_apx_scale ** 2 + 0.5 * (sigma_apx_c ** 2)))
    p_pan_c = np.clip(np.where(is_nontree, 0.0, p_panoptic), 0.0, 1.0)
    p_inst_c = np.clip(np.where(is_nontree, 0.0, p_inst), 0.0, 1.0)
    p_target = np.where(valid_pt, 0.78 * p_pan_c + 0.22 * s_apx, 0.50)

    return {
        'p_wood': np.clip(np.where(is_nontree, 0.0, p_wood), 0.0, 1.0),
        'p_wood_std': np.maximum(_gather(p_wood_std_s, 0.0), 0.0),
        'p_ground': np.clip(np.where(is_nontree, 0.0, p_ground), 0.0, 1.0),
        'p_ground_std': np.maximum(_gather(p_gnd_std_s, 0.3), 0.0),
        'p_leaf': np.clip(np.where(is_nontree, 0.0, p_leaf), 0.0, 1.0),
        'p_lowveg': np.clip(p_lowveg, 0.0, 1.0),
        'p_nontree': np.clip(p_nontree, 0.0, 1.0),
        'is_nontree': is_nontree,
        'p_inst': p_inst_c,
        'p_panoptic': p_pan_c,
        'p_inst_std': np.maximum(_gather(p_inst_std_s, 0.0), 0.0),
        'has_prompt_inst': True,
        'has_panoptic': bool(omni_preds.get('has_panoptic', False)),
        'has_native_inst': True,
        'stem_vote_uv': pts_uv + stem_off_uv,
        'base_vote_uv': pts_uv + base_off_uv,
        'apex_vote_uvz': apex_vote_uvz,
        'sigma_stem_m': np.maximum(sig_stem, 0.12),
        'sigma_base_m': np.maximum(sig_base, 0.20),
        'sigma_apex_m': sigma_apx_c,
        'target_cos_sim': np.clip(tgt_cos, -1.0, 1.0),
        'd_apex_m': d_apex,
        'p_target': p_target,
        'valid_pt': valid_pt,
    }


def build_clean_pground_for_dtm_v13(
    als_aligned: dict[str, Any] | None,
    rays: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return `(clean_p_ground, valid_ground_mask)` excluding buildings, bridges, towers & low veg from DTM."""
    if als_aligned is None or rays is None or 'p_ground' not in als_aligned:
        return None, None
    sp = rays['points']
    pg = np.clip(np.asarray(als_aligned['p_ground'], dtype=np.float64), 0.0, 1.0)
    is_nt = np.asarray(als_aligned.get('is_nontree', np.zeros(len(sp), dtype=bool)), dtype=bool)
    p_nt = np.asarray(als_aligned.get('p_nontree', np.zeros(len(sp), dtype=np.float64)), dtype=np.float64)
    p_lv = np.asarray(als_aligned.get('p_lowveg', np.zeros(len(sp), dtype=np.float64)), dtype=np.float64)
    pg_std = np.maximum(np.asarray(als_aligned.get('p_ground_std', np.zeros(len(sp), dtype=np.float64)), dtype=np.float64), 0.0)
    valid_pt = np.asarray(als_aligned.get('valid_pt', np.ones(len(sp), dtype=bool)), dtype=bool)

    conf_pg = np.clip(1.0 - 2.0 * pg_std, 0.25, 1.0)
    raw_gnd = sp[:, 3] == 2
    prior = np.where(raw_gnd, 0.72, 0.16)
    blended = np.where(valid_pt, conf_pg * pg + (1.0 - conf_pg) * prior, prior)
    # Zero roofs/bridges/towers/vehicles and downweight dense shrub low-veg in bare-earth DTM fit
    blended = np.where(is_nt | (p_nt > 0.45), 0.0, blended * np.where(p_lv > 0.55, 0.25, 1.0))
    valid_gnd_mask = ~(is_nt | (p_nt > 0.50))
    return np.clip(blended, 0.0, 1.0), valid_gnd_mask


def compute_panoptic_ownership_v13(
    als_aligned: dict[str, Any] | None,
    rays: dict[str, Any],
    vol: dict[str, Any],
    nadir_h: float,
    *,
    slope_deg_est: float = 0.0,
) -> dict[str, Any] | None:
    """Compute panoptic-coupled 3D target-tree ownership mask & non-tree structure suppression."""
    if als_aligned is None or rays is None:
        return None
    sp = rays['points']
    pts_uv = vol['pts_uv']
    nz, nu, nv = len(vol['z_centers']), len(vol['u_centers']), len(vol['v_centers'])
    dxy, dz = float(vol['dxy']), float(vol['dz'])
    half_xy_m = float(vol['half_xy_m'])
    z0 = float(vol['z_edges'][0])
    veg = sp[:, 3] != 2
    valid = np.asarray(als_aligned.get('valid_pt', np.ones(len(sp), dtype=bool)), dtype=bool) & veg
    if not valid.any():
        return None

    p_t = np.clip(np.asarray(als_aligned.get('p_panoptic', als_aligned['p_target']), dtype=np.float64), 0.0, 1.0)
    is_nt = np.asarray(als_aligned.get('is_nontree', np.zeros(len(sp), dtype=bool)), dtype=bool)
    inst_std = np.maximum(np.asarray(als_aligned.get('p_inst_std', np.zeros_like(p_t)), dtype=np.float64), 0.0)
    med_inst_std = float(np.median(inst_std[valid]))
    g_ep_inst = float(np.clip(1.0 - 2.0 * med_inst_std, 0.15, 1.0))

    r_uv = np.hypot(pts_uv[:, 0], pts_uv[:, 1])
    comp_thr = 0.24 - 0.05 * float(np.clip((float(slope_deg_est) - 22.0) / 28.0, 0.0, 1.0))
    r_guard = 1.6 if float(slope_deg_est) < 22.0 else (2.2 if float(slope_deg_est) < 35.0 else 2.6)
    comp_pt = valid & ((is_nt) | ((p_t < comp_thr) & (inst_std <= 0.25) & (r_uv >= r_guard)))
    if 'd_apex_m' in als_aligned and als_aligned['d_apex_m'] is not None:
        d_apex = np.asarray(als_aligned['d_apex_m'], dtype=np.float64)
        comp_pt &= (is_nt) | (d_apex > max(3.0, 0.05 * float(nadir_h)))

    tot_hits = np.zeros((nz, nu, nv), dtype=np.int32)
    comp_hits = np.zeros((nz, nu, nv), dtype=np.int32)
    valid_idx = np.flatnonzero(valid)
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

    nbr_core = (comp_hits >= 3) & (comp_hits >= 0.62 * np.maximum(tot_hits, 1))
    mask_lo = 1.0 - 0.96 * g_ep_inst
    owner_mask = np.where(nbr_core, mask_lo, 1.0).astype(np.float32)

    pt_conf = np.clip(1.0 - 2.0 * inst_std, 0.0, 1.0)
    floor_own = 0.04 + 0.22 * (1.0 - pt_conf)
    owner_pt = np.where(
        is_nt,
        0.0,
        np.where(valid & (r_uv >= r_guard), np.clip(floor_own + (1.0 - floor_own) * p_t, floor_own, 1.0), 1.0),
    )

    z_apex = float(vol['apex_z'])
    hi_m = valid & (sp[:, 2] >= z_apex - 0.65 * max(float(nadir_h), 15.0))
    mean_top = float(np.mean(p_t[hi_m])) if hi_m.any() else 1.0
    if not (mean_top < 0.98 and (nbr_core.any() or is_nt.any())):
        return None
    return {
        'native_owner_mask': owner_mask,
        'native_nbr_core': nbr_core,
        'native_owner_pt': owner_pt,
        'prompt_used': True,
        'epistemic_inst_gate': round(g_ep_inst, 4),
    }


def build_dl_llr_volumes_v13(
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
    max_lean_deg: float = 16.0,
    use_c99: bool = True,
) -> dict[str, Any]:
    """Panoptic-coupled non-tree-excluding v13 LLR volumes (NO (40/H)^1.5 penalty; 16 deg cliff reach)."""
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
        'clean_p_ground': None,
        'valid_ground_mask': None,
        'epistemic_wood_gate': 0.0,
        'epistemic_vote_gate': 0.0,
    }
    if als_aligned is None:
        return empty_out

    sp = rays['points']
    pts_uv = vol['pts_uv']
    n_pts = len(sp)
    veg_m = sp[:, 3] != 2
    valid_pt = np.asarray(als_aligned['valid_pt'], dtype=bool)
    is_nontree = np.asarray(als_aligned.get('is_nontree', np.zeros(n_pts, dtype=bool)), dtype=bool)
    p_lowveg = np.asarray(als_aligned.get('p_lowveg', np.zeros(n_pts)), dtype=np.float64)
    clean_p_ground, valid_gnd_mask = build_clean_pground_for_dtm_v13(als_aligned, rays)

    w_prob = np.clip(np.asarray(als_aligned['p_wood'], dtype=np.float64), 0.0, 1.0)
    w_std = np.maximum(np.asarray(als_aligned.get('p_wood_std', np.zeros(n_pts)), dtype=np.float64), 0.0)
    inst_std = np.maximum(np.asarray(als_aligned.get('p_inst_std', np.zeros(n_pts)), dtype=np.float64), 0.0)
    g_ep_pt = np.clip(1.0 - 2.0 * np.maximum(w_std, 0.75 * inst_std), 0.10, 1.0)

    raw_mult = 1.0 + 0.55 * np.clip((w_prob - 0.16) / 0.84, 0.0, 1.0)
    sem_wood_mult = 1.0 + g_ep_pt * (raw_mult - 1.0)
    # Zero non-tree structure points and suppress low-veg brush so they NEVER emit stem evidence!
    sem_wood_mult = np.where(is_nontree, 0.0, sem_wood_mult * np.where(p_lowveg > 0.60, 0.15, 1.0))

    veg_val = valid_pt & veg_m & (~is_nontree)
    ep_wood_gate = float(np.median(g_ep_pt[veg_val])) if veg_val.any() else 0.0

    p_tgt_src = np.asarray(als_aligned.get('p_panoptic', als_aligned['p_target']), dtype=np.float64)
    n_stem_sl = max(1, int(stem_zone.sum()))
    h_norm = min(1.0, math.sqrt(20.0 / float(n_stem_sl)))
    # Fixed Phase 8 giant-tree bug: DO NOT apply (40/H)^1.5 penalty on 70-95m giants!
    h_norm_base = 1.0

    valid = valid_pt & veg_m & (~is_nontree) & (als_aligned['p_ground'] < 0.80) & (p_lowveg < 0.70)
    nbr_2d = np.any(nbr_core, axis=0)
    if nbr_2d.any():
        nbr_dil = disk_sum_rvox(nbr_2d[None, :, :].astype(np.float64), 1.0, use_c99=use_c99)
        UU_g, VV_g = np.meshgrid(u_vec, v_vec, indexing='ij')
        nbr_col_2d = (nbr_dil[0] > 0.0) & (np.hypot(UU_g, VV_g) >= 2.4)
    else:
        nbr_col_2d = np.zeros((nu, nv), dtype=bool)

    iz_all = np.clip(np.floor((sp[:, 2] - z0) / dz).astype(np.int32), 0, nz - 1)
    iu_p_all = np.clip(np.rint((pts_uv[:, 0] + half_xy_m) / dxy).astype(np.int32), 0, nu - 1)
    iv_p_all = np.clip(np.rint((pts_uv[:, 1] + half_xy_m) / dxy).astype(np.int32), 0, nv - 1)
    valid &= owner_mask[iz_all, iu_p_all, iv_p_all] >= 0.40

    owner_pt = native_own['native_owner_pt'] if native_own is not None else np.where(is_nontree, 0.0, 1.0)
    llr_als_stem = np.zeros((nz, nu, nv), dtype=np.float64)
    has_pass = pass_vols is not None and int(pass_vols.get('P', 0)) >= 2
    P = int(pass_vols['P']) if has_pass else 0
    ret_bucket = pass_vols['ret_bucket'] if has_pass else None
    llr_als_stem_p = np.zeros((P, nz, nu, nv), dtype=np.float64) if has_pass else None
    llr_als_base = None
    llr_als_base_p = [None] * P if has_pass else None
    ep_vote_gate = 0.0

    if not valid.any():
        return {
            'sem_wood_mult': sem_wood_mult, 'owner_pt': owner_pt, 'llr_dl_target': None,
            'llr_als_stem': llr_als_stem, 'llr_als_base': None,
            'llr_als_stem_p': llr_als_stem_p, 'llr_als_base_p': llr_als_base_p,
            'clean_p_ground': clean_p_ground, 'valid_ground_mask': valid_gnd_mask,
            'epistemic_wood_gate': round(ep_wood_gate, 4), 'epistemic_vote_gate': 0.0,
        }

    is_steep = float(slope_deg_est) >= 20.0
    eff_lean_deg = min(18.0, max(float(max_lean_deg), 16.0 if is_steep else 14.0))
    r_pt = np.hypot(pts_uv[:, 0], pts_uv[:, 1])
    dz_down = np.maximum(0.0, float(apex_z) - sp[:, 2])
    sv = als_aligned['stem_vote_uv']
    bv = als_aligned['base_vote_uv']
    r_sv = np.hypot(sv[:, 0], sv[:, 1])
    r_bv = np.hypot(bv[:, 0], bv[:, 1])
    tan_env = math.tan(math.radians(eff_lean_deg + 2.0))

    d_apx = np.asarray(als_aligned.get('d_apex_m', r_pt), dtype=np.float64)
    t_cos = np.asarray(als_aligned.get('target_cos_sim', np.zeros(n_pts)), dtype=np.float64)
    d_apx_far = max(5.0, 0.09 * float(nadir_h))
    w_target_native = np.where((d_apx > d_apx_far) & (t_cos < 0.18) & (p_tgt_src < 0.45), 0.0, 0.22 + 0.78 * p_tgt_src)

    r_crown_gate = min(7.0, max(3.8, 0.095 * float(nadir_h)))
    z_mid = float(apex_z) - 0.50 * float(nadir_h)
    r_base_cap = min(max(float(nadir_h), 25.0) * math.tan(math.radians(eff_lean_deg)), float(half_xy_m) - 1.0)
    crown_core = valid & (sp[:, 2] >= z_mid) & (r_pt <= r_crown_gate) & (~nbr_col_2d[iu_p_all, iv_p_all]) & (p_tgt_src >= 0.30)
    cc_ok = crown_core & np.isfinite(bv).all(axis=1) & (r_bv <= r_base_cap + 2.0)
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

    ax_gate = 6.2 if is_steep else 4.5
    sv_gate = 4.2 if is_steep else 3.2
    bv_gate = 5.5 if is_steep else 3.8
    in_target_gate = np.where(
        sp[:, 2] >= z_mid,
        (r_pt <= r_crown_gate) & (d_sv_axis <= sv_gate + 0.5) & (p_tgt_src >= 0.20),
        (d_pt_axis <= ax_gate) & (d_sv_axis <= sv_gate) & ((w_prob >= 0.16) | (p_tgt_src >= 0.55)) & (w_target_native >= 0.22),
    )
    valid &= in_target_gate & (~nbr_col_2d[iu_p_all, iv_p_all]) & (w_target_native > 0.05)
    r_core = min(5.5, max(3.0, 0.08 * float(nadir_h)))
    w_geom = np.exp(-0.5 * (d_pt_axis / r_core) ** 2)
    w_target = w_target_native * (0.4 + 0.6 * w_geom)
    d_bv_ok = (d_bv_anc <= bv_gate) & (w_target_native >= 0.22)

    if valid.any():
        sv_ok = valid & (r_sv <= dz_down * tan_env + 2.5) & (g_ep_pt >= 0.08)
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
                med_sig_s = float(np.median(sig_s_vals))
                med_ep_s = float(np.median(g_ep_pt[ok_i]))
                g_ep_stem = float(np.clip(1.0 - 0.30 * max(0.0, med_sig_s - 0.90), 0.20, 1.0)) * med_ep_s
                ep_vote_gate = max(ep_vote_gate, g_ep_stem)
                w_v = g_ep_pt[ok_i] * w_target[ok_i] * (0.25 + 0.75 * w_prob[ok_i]) / (sig_s_vals ** 2 + 0.25)
                vote_vol = np.zeros((nz, nu, nv), dtype=np.float64)
                np.add.at(vote_vol, (iz_i, iu_i, iv_i), w_v)
                llr_als_stem = _finalize_stem_votes(
                    vote_vol, med_sig_s, stem_zone, owner_mask, nbr_core, nbr_col_2d, h_norm * g_ep_stem,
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
                                stem_zone, owner_mask, nbr_core, nbr_col_2d, h_norm * g_ep_stem,
                            )

        r_base_env = min(float(half_xy_m) - 0.5, max(float(nadir_h), 25.0) * tan_env + 2.5)
        bv_ok = valid & d_bv_ok & np.isfinite(bv).all(axis=1) & (r_bv <= r_base_env) & (g_ep_pt >= 0.08)
        if bv_ok.any():
            idx = np.flatnonzero(bv_ok)
            iu = np.rint((bv[idx, 0] + half_xy_m) / dxy).astype(np.int32)
            iv = np.rint((bv[idx, 1] + half_xy_m) / dxy).astype(np.int32)
            in_b = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
            if in_b.any():
                ok_i = idx[in_b]
                iu_i, iv_i = iu[in_b], iv[in_b]
                sig_b_vals = als_aligned['sigma_base_m'][ok_i]
                med_sig_b = float(np.median(sig_b_vals))
                med_ep_b = float(np.median(g_ep_pt[ok_i]))
                g_ep_base = float(np.clip(1.0 - 0.30 * max(0.0, med_sig_b - 1.15), 0.20, 1.0)) * med_ep_b
                ep_vote_gate = max(ep_vote_gate, g_ep_base)
                w_b = g_ep_pt[ok_i] * w_target[ok_i] * (0.30 + 0.70 * w_prob[ok_i]) / (sig_b_vals ** 2 + 0.50)
                base_map = np.zeros((nu, nv), dtype=np.float64)
                np.add.at(base_map, (iu_i, iv_i), w_b)
                llr_als_base = _finalize_base_votes(base_map, med_sig_b, nbr_col_2d, h_norm_base * g_ep_base)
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
                                nbr_col_2d, h_norm_base * g_ep_base,
                            )

    return {
        'sem_wood_mult': sem_wood_mult,
        'owner_pt': owner_pt,
        'llr_dl_target': None,
        'llr_als_stem': llr_als_stem,
        'llr_als_base': llr_als_base,
        'llr_als_stem_p': llr_als_stem_p,
        'llr_als_base_p': llr_als_base_p,
        'clean_p_ground': clean_p_ground,
        'valid_ground_mask': valid_gnd_mask,
        'epistemic_wood_gate': round(ep_wood_gate, 4),
        'epistemic_vote_gate': round(ep_vote_gate, 4),
    }
