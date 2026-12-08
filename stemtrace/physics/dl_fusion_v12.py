"""Phase 8 (`v12`) Cliff-Unmuted Epistemic-Uncertainty Deep-Learning Fusion & Neural Ground Weighting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from stemtrace.physics.dl_fusion import (
    _finalize_base_votes,
    _finalize_stem_votes,
    attach_ptv3v2_preds_v11,
)
from stemtrace.physics.kernels import disk_sum_rvox


def attach_sylva_preds_v12(
    preds: dict[str, Any] | None,
    rays: dict[str, Any],
    vol: dict[str, Any],
    apex_z: float,
    nadir_h: float,
    max_dist_m: float = 0.08,
) -> dict[str, Any] | None:
    """Align `SylvaPTv3` / `TreePrompt-PTv3 v2` predictions onto `rays['points']` including `p_ground_std`."""
    aligned = attach_ptv3v2_preds_v11(preds, rays, vol, apex_z, nadir_h, max_dist_m=max_dist_m)
    if aligned is None or preds is None:
        return aligned

    sp = rays['points']
    n_pts = len(sp)
    pg_std_src = preds.get('p_ground_std')
    if pg_std_src is not None and len(pg_std_src) == len(preds.get('p_wood', [])):
        raw_xyz = preds.get('raw_xyz')
        if raw_xyz is None and 'raw_xyz_rel' in preds and 'origin_xyz' in preds:
            raw_xyz = np.asarray(preds['raw_xyz_rel'], dtype=np.float64) + np.asarray(preds['origin_xyz'], dtype=np.float64)[None, :]
        if raw_xyz is None or (len(raw_xyz) == n_pts and float(np.max(np.abs(np.asarray(raw_xyz)[:, :3] - sp[:, :3]))) <= 0.05):
            aligned['p_ground_std'] = np.maximum(np.asarray(pg_std_src, dtype=np.float64), 0.0)
        else:
            from scipy.spatial import cKDTree
            tree = cKDTree(np.asarray(raw_xyz, dtype=np.float64)[:, :3])
            dists, nn_idx = tree.query(sp[:, :3], k=1)
            ok = np.isfinite(dists) & (dists <= float(max_dist_m))
            pg_std = np.full(n_pts, 0.35, dtype=np.float64)
            if ok.any():
                pg_std[ok] = np.maximum(np.asarray(pg_std_src, dtype=np.float64)[nn_idx[ok]], 0.0)
            aligned['p_ground_std'] = pg_std
    else:
        aligned['p_ground_std'] = np.zeros(n_pts, dtype=np.float64)
    return aligned


def build_clean_pground_for_dtm_v12(
    als_aligned: dict[str, Any] | None,
    rays: dict[str, Any],
) -> np.ndarray | None:
    """Return epistemic-uncertainty-filtered neural `p_ground` array aligned to `rays['points']`."""
    if als_aligned is None or rays is None or 'p_ground' not in als_aligned:
        return None
    sp = rays['points']
    pg = np.clip(np.asarray(als_aligned['p_ground'], dtype=np.float64), 0.0, 1.0)
    pg_std = np.maximum(np.asarray(als_aligned.get('p_ground_std', np.zeros_like(pg)), dtype=np.float64), 0.0)
    valid_pt = np.asarray(als_aligned.get('valid_pt', np.ones(len(sp), dtype=bool)), dtype=bool)
    conf_pg = np.clip(1.0 - 2.0 * pg_std, 0.20, 1.0)
    # Blend toward neutral-prior for raw LAS class==2 when neural prediction is highly uncertain or unmatched
    raw_gnd = sp[:, 3] == 2
    prior = np.where(raw_gnd, 0.72, 0.18)
    blended = np.where(valid_pt, conf_pg * pg + (1.0 - conf_pg) * prior, prior)
    return np.clip(blended, 0.0, 1.0)


def compute_epistemic_ownership_v12(
    als_aligned: dict[str, Any] | None,
    rays: dict[str, Any],
    vol: dict[str, Any],
    nadir_h: float,
    *,
    slope_deg_est: float = 0.0,
) -> dict[str, Any] | None:
    """Epistemic-uncertainty-gated 3D `(nz, nu, nv)` tree ownership mask (NEVER hard-muted at >=30 deg!)."""
    if als_aligned is None or rays is None:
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
    if not valid.any():
        return None

    if als_aligned.get('has_prompt_inst', False) and 'p_inst' in als_aligned:
        p_t = np.clip(np.asarray(als_aligned['p_inst'], dtype=np.float64), 0.0, 1.0)
    else:
        p_t = np.clip(np.asarray(als_aligned['p_target'], dtype=np.float64), 0.0, 1.0)

    inst_std = np.maximum(np.asarray(als_aligned.get('p_inst_std', np.zeros_like(p_t)), dtype=np.float64), 0.0)
    med_inst_std = float(np.median(inst_std[valid])) if valid.any() else 0.0
    # Epistemic confidence: abstains smoothly when ensemble disagreement is high (std >= 0.38)
    g_ep_inst = float(np.clip(1.0 - 2.2 * med_inst_std, 0.0, 1.0))
    if g_ep_inst < 0.08:
        return None

    r_uv = np.hypot(pts_uv[:, 0], pts_uv[:, 1])
    comp_thr = 0.24 - 0.06 * float(np.clip((float(slope_deg_est) - 22.0) / 28.0, 0.0, 1.0))
    r_guard = 1.8 if float(slope_deg_est) < 22.0 else (2.4 if float(slope_deg_est) < 35.0 else 2.8)
    comp_pt = valid & (p_t < comp_thr) & (inst_std <= 0.24) & (r_uv >= r_guard)
    if 'd_apex_m' in als_aligned and als_aligned['d_apex_m'] is not None:
        d_apex = np.asarray(als_aligned['d_apex_m'], dtype=np.float64)
        comp_pt &= d_apex > max(3.2, 0.055 * float(nadir_h))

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

    nbr_core = (comp_hits >= 3) & (comp_hits >= 0.65 * np.maximum(tot_hits, 1))
    # Continuous floor governed by epistemic confidence (no cliff hard-disable!)
    mask_lo = 1.0 - 0.95 * g_ep_inst
    owner_mask = np.where(nbr_core, mask_lo, 1.0).astype(np.float32)

    pt_conf = np.clip(1.0 - 2.2 * inst_std, 0.0, 1.0)
    floor_own = 0.05 + 0.25 * (1.0 - pt_conf)
    owner_pt = np.where(valid & (r_uv >= r_guard), np.clip(floor_own + (1.0 - floor_own) * p_t, floor_own, 1.0), 1.0)

    z_apex = float(vol['apex_z'])
    hi_m = valid & (sp[:, 2] >= z_apex - 0.65 * max(float(nadir_h), 15.0))
    mean_top = float(np.mean(p_t[hi_m])) if hi_m.any() else 1.0
    if not (mean_top < 0.97 and nbr_core.any()):
        return None
    return {
        'native_owner_mask': owner_mask,
        'native_nbr_core': nbr_core & (g_ep_inst >= 0.35),
        'native_owner_pt': owner_pt,
        'prompt_used': bool(als_aligned.get('has_prompt_inst', False)),
        'epistemic_inst_gate': round(g_ep_inst, 4),
    }


def build_dl_llr_volumes_v12(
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
    """Construct epistemic-uncertainty-gated semantic multipliers and 3D stem/base LLR votes across all slopes."""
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
    clean_p_ground = build_clean_pground_for_dtm_v12(als_aligned, rays)

    # Pointwise epistemic uncertainty gate replacing Phase 4/7 slope>=30° kill-switch
    w_prob = np.clip(np.asarray(als_aligned['p_wood'], dtype=np.float64), 0.0, 1.0)
    w_std = np.maximum(np.asarray(als_aligned.get('p_wood_std', np.zeros_like(w_prob)), dtype=np.float64), 0.0)
    inst_std = np.maximum(np.asarray(als_aligned.get('p_inst_std', np.zeros_like(w_prob)), dtype=np.float64), 0.0)
    g_ep_pt = np.clip(1.0 - 2.2 * np.maximum(w_std, 0.8 * inst_std), 0.0, 1.0)

    raw_mult = 1.0 + 0.45 * np.clip((w_prob - 0.18) / 0.82, 0.0, 1.0)
    sem_wood_mult = 1.0 + g_ep_pt * (raw_mult - 1.0)
    veg_val = valid_pt & veg_m
    ep_wood_gate = float(np.median(g_ep_pt[veg_val])) if veg_val.any() else 0.0

    if native_own is not None and native_own.get('prompt_used') and len(sem_wood_mult) == n_pts:
        iz_pt = np.floor((sp[:, 2] - z0) / dz).astype(np.int32)
        iu_pt = np.rint((pts_uv[:, 0] + half_xy_m) / dxy).astype(np.int32)
        iv_pt = np.rint((pts_uv[:, 1] + half_xy_m) / dxy).astype(np.int32)
        in_vol = (iz_pt >= 0) & (iz_pt < nz) & (iu_pt >= 0) & (iu_pt < nu) & (iv_pt >= 0) & (iv_pt < nv)
        if in_vol.any():
            nbr_pt_m = np.zeros(n_pts, dtype=bool)
            nbr_pt_m[in_vol] = native_own['native_nbr_core'][iz_pt[in_vol], iu_pt[in_vol], iv_pt[in_vol]]
            sem_wood_mult = np.where(nbr_pt_m, 1.0, sem_wood_mult)

    llr_dl_target = None
    p_tgt_src = np.asarray(als_aligned.get('p_target', als_aligned['p_inst']), dtype=np.float64)

    n_stem_sl = max(1, int(stem_zone.sum()))
    h_norm = min(1.0, math.sqrt(20.0 / float(n_stem_sl)))
    h_norm_base = min(1.0, (40.0 / max(float(nadir_h), 1.0)) ** 1.5)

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
    ep_vote_gate = 0.0

    if not valid.any():
        return {
            'sem_wood_mult': sem_wood_mult,
            'owner_pt': owner_pt,
            'llr_dl_target': llr_dl_target,
            'llr_als_stem': llr_als_stem,
            'llr_als_base': None,
            'llr_als_stem_p': llr_als_stem_p,
            'llr_als_base_p': llr_als_base_p,
            'clean_p_ground': clean_p_ground,
            'epistemic_wood_gate': round(ep_wood_gate, 4),
            'epistemic_vote_gate': 0.0,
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
        sv_ok = valid & (r_sv <= dz_down * tan_env + 2.2) & (g_ep_pt >= 0.08)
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
                g_ep_stem = float(np.clip(1.0 - 0.35 * max(0.0, med_sig_s - 0.90), 0.15, 1.0)) * med_ep_s
                ep_vote_gate = max(ep_vote_gate, g_ep_stem)
                w_v = g_ep_pt[ok_i] * w_target[ok_i] * (0.25 + 0.75 * w_prob[ok_i]) / (sig_s_vals ** 2 + 0.30)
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

        r_base_env = max(float(nadir_h), 25.0) * tan_env + 2.2
        bv_ok = valid & d_bv_ok & np.isfinite(bv[:, 0]) & np.isfinite(bv[:, 1]) & (r_bv <= r_base_env) & (g_ep_pt >= 0.08)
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
                g_ep_base = float(np.clip(1.0 - 0.30 * max(0.0, med_sig_b - 1.30), 0.15, 1.0)) * med_ep_b
                ep_vote_gate = max(ep_vote_gate, g_ep_base)
                w_b = g_ep_pt[ok_i] * w_target[ok_i] * (0.30 + 0.70 * w_prob[ok_i]) / (sig_b_vals ** 2 + 0.40)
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
        'llr_dl_target': llr_dl_target,
        'llr_als_stem': llr_als_stem,
        'llr_als_base': llr_als_base,
        'llr_als_stem_p': llr_als_stem_p,
        'llr_als_base_p': llr_als_base_p,
        'clean_p_ground': clean_p_ground,
        'epistemic_wood_gate': round(ep_wood_gate, 4),
        'epistemic_vote_gate': round(ep_vote_gate, 4),
    }


def adapt_sylva_preds_for_fusion_v12(
    raw_pred: dict[str, Any],
    *,
    raw_xyz: np.ndarray | None = None,
    pts_metric: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Convert `SylvaPTv3` / `SylvaPTv3OnnxRunner` outputs into `attach_sylva_preds_v12` schema."""
    out: dict[str, np.ndarray] = {}

    if 'sem_probs' in raw_pred:
        sp_arr = np.asarray(raw_pred['sem_probs'], dtype=np.float64)
        if sp_arr.ndim == 2 and sp_arr.shape[1] >= 3:
            out['p_ground'] = sp_arr[:, 0]
            out['p_wood'] = sp_arr[:, 1]
            out['p_leaf'] = sp_arr[:, 2]
    else:
        for k in ('p_ground', 'p_wood', 'p_leaf'):
            if k in raw_pred:
                out[k] = np.asarray(raw_pred[k], dtype=np.float64)

    if 'sem_epistemic_std' in raw_pred:
        es = np.asarray(raw_pred['sem_epistemic_std'], dtype=np.float64)
        if es.ndim == 2 and es.shape[1] >= 2:
            out['p_ground_std'] = es[:, 0]
            out['p_wood_std'] = es[:, 1]
    else:
        for k in ('p_ground_std', 'p_wood_std'):
            if k in raw_pred:
                out[k] = np.asarray(raw_pred[k], dtype=np.float64)

    if 'inst_prob' in raw_pred:
        p_i = np.asarray(raw_pred['inst_prob'], dtype=np.float64)
        out['p_inst'] = p_i
        out['p_target'] = p_i
    elif 'p_inst' in raw_pred:
        p_i = np.asarray(raw_pred['p_inst'], dtype=np.float64)
        out['p_inst'] = p_i
        out['p_target'] = np.asarray(raw_pred.get('p_target', p_i), dtype=np.float64)

    if 'inst_epistemic_std' in raw_pred:
        out['p_inst_std'] = np.asarray(raw_pred['inst_epistemic_std'], dtype=np.float64)
    elif 'p_inst_std' in raw_pred:
        out['p_inst_std'] = np.asarray(raw_pred['p_inst_std'], dtype=np.float64)

    xyz_w = raw_xyz
    if xyz_w is None:
        if 'raw_xyz' in raw_pred:
            xyz_w = np.asarray(raw_pred['raw_xyz'], dtype=np.float64)
        elif 'raw_xyz_rel' in raw_pred and 'origin_xyz' in raw_pred:
            xyz_w = (
                np.asarray(raw_pred['raw_xyz_rel'], dtype=np.float64)
                + np.asarray(raw_pred['origin_xyz'], dtype=np.float64)[None, :]
            )
    if xyz_w is not None:
        out['raw_xyz'] = np.asarray(xyz_w, dtype=np.float64)[:, :3]

    pts_ref = pts_metric
    if pts_ref is None:
        if 'raw_xyz_rel' in raw_pred:
            pts_ref = np.asarray(raw_pred['raw_xyz_rel'], dtype=np.float64)
        elif xyz_w is not None:
            pts_ref = np.asarray(xyz_w, dtype=np.float64)

    if 'stem_offset_xy' in raw_pred:
        out['stem_offset_xy'] = np.asarray(raw_pred['stem_offset_xy'], dtype=np.float64)
    elif 'stem_xy' in raw_pred and pts_ref is not None:
        out['stem_offset_xy'] = np.asarray(raw_pred['stem_xy'], dtype=np.float64) - np.asarray(pts_ref, dtype=np.float64)[:, :2]

    if 'base_offset_xy' in raw_pred:
        out['base_offset_xy'] = np.asarray(raw_pred['base_offset_xy'], dtype=np.float64)
    elif 'base_xy' in raw_pred and pts_ref is not None:
        out['base_offset_xy'] = np.asarray(raw_pred['base_xy'], dtype=np.float64) - np.asarray(pts_ref, dtype=np.float64)[:, :2]

    if 'apex_offset_xyz' in raw_pred:
        out['apex_offset_xyz'] = np.asarray(raw_pred['apex_offset_xyz'], dtype=np.float64)
    elif 'apex_xyz' in raw_pred and pts_ref is not None:
        out['apex_offset_xyz'] = np.asarray(raw_pred['apex_xyz'], dtype=np.float64) - np.asarray(pts_ref, dtype=np.float64)[:, :3]

    for src_k, dst_k in (
        ('sigma_stem_m', 'sigma_stem_m'),
        ('sigma_stem', 'sigma_stem_m'),
        ('sigma_base_m', 'sigma_base_m'),
        ('sigma_base', 'sigma_base_m'),
        ('sigma_apex_m', 'sigma_apex_m'),
        ('sigma_apex', 'sigma_apex_m'),
        ('sub_idx', 'sub_idx'),
    ):
        if src_k in raw_pred and dst_k not in out:
            out[dst_k] = np.asarray(raw_pred[src_k], dtype=np.float64)

    return out
