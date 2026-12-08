"""Phase 9 (`v13`) Panoptic-Coupled Steep-Cliff Ray Tomography, Multi-Epoch Pair Tracer & Structure-Rejecting Ranker."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from stemtrace.physics.conformal_cqr_v13 import (
    apply_normalized_cqr_v13,
    compute_sigma_phys_v13,
    mondrian_stratum_v13,
)
from stemtrace.physics.dl_fusion_v13 import (
    attach_omni_preds_v13,
    build_clean_pground_for_dtm_v13,
    build_dl_llr_volumes_v13,
    compute_panoptic_ownership_v13,
)
from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11
from stemtrace.physics.multi_epoch_fusion_v12 import build_joint_multiepoch_volume_v12
from stemtrace.physics.stem_tracer_v11 import (
    _detect_neighbors_from_dtm,
    build_conical_beer_lambert_v11,
    trace_stem_v11,
)
from stemtrace.physics.synthetic_structures_v13 import OMNI_CLASSES_V13
from stemtrace.physics.tile_graph import trace_crop_with_neighbors_v11


def _compute_lower_bole_vis_frac(
    sp: np.ndarray,
    als_aligned: dict[str, Any] | None,
    root_xy: tuple[float, float] | list[float],
    root_gz: float,
    h_map: float,
    stem_obs: float,
) -> float:
    """Estimate normalized lower-bole LiDAR visibility in [0, 1] for Mondrian CQR stratification."""
    rx, ry = float(root_xy[0]), float(root_xy[1])
    z_lo = float(root_gz) + 1.0
    z_hi = float(root_gz) + max(4.0, 0.35 * max(float(h_map), 5.0))
    d2 = (sp[:, 0] - rx) ** 2 + (sp[:, 1] - ry) ** 2
    low_m = (sp[:, 3] != 2) & (d2 <= 6.25) & (sp[:, 2] >= z_lo) & (sp[:, 2] <= z_hi)
    if als_aligned is not None and 'is_nontree' in als_aligned:
        low_m &= ~np.asarray(als_aligned['is_nontree'], dtype=bool)
    n_low = int(low_m.sum())
    if als_aligned is not None and n_low > 0 and 'p_wood' in als_aligned:
        eff_hits = float(np.sum(np.asarray(als_aligned['p_wood'], dtype=np.float64)[low_m] >= 0.25)) + 0.35 * n_low
    else:
        eff_hits = float(n_low)
    vis_pts = min(1.0, eff_hits / 65.0)
    return float(np.clip(0.55 * float(stem_obs) + 0.45 * vis_pts, 0.0, 1.0))


def trace_stem_v13(
    vol: dict[str, Any],
    rays: dict[str, Any],
    *,
    pass_vols: dict[str, Any] | None = None,
    dtm_res: dict[str, Any] | None = None,
    neighbor_info: dict[str, Any] | None = None,
    external_neighbors: list[dict[str, float]] | None = None,
    omni_preds: dict[str, Any] | None = None,
    dl_preds: dict[str, np.ndarray] | None = None,
    spline_samples: np.ndarray | None = None,
    conformal_cqr: dict[str, Any] | None = None,
    apply_tip_bias: bool = True,
    fast_neighbor_mode: bool = False,
    use_c99: bool = True,
    k_hyps: int = 48,
    top_save_hyps: int = 8,
    max_lean_deg: float = 16.0,
    sigma_lean_deg: float = 6.0,
    use_neural_dtm: bool = True,
) -> dict[str, Any]:
    """Trace stem using 9-class non-tree exclusion, panoptic tree masking, 16-deg cliff search & sharp Mondrian CQR."""
    apex_z = float(vol['apex_z'])
    pts_uv = vol['pts_uv']
    pts_z = vol['pts_z']
    pts_non_gnd = vol['pts_non_gnd'].astype(bool)
    sp = rays['points']
    pts_uvz = np.column_stack((pts_uv, pts_z))
    zc = vol['z_centers']
    dxy = float(vol['dxy'])

    gz_approx = float(np.percentile(pts_z[~pts_non_gnd], 5.0)) if (~pts_non_gnd).any() else float(np.percentile(pts_z, 5.0))
    nadir_approx = max(6.0, apex_z - gz_approx)
    als_aligned = attach_omni_preds_v13(omni_preds, rays, vol, apex_z, nadir_approx)

    clean_pg, valid_gnd_mask = (
        build_clean_pground_for_dtm_v13(als_aligned, rays)
        if (als_aligned is not None and use_neural_dtm)
        else (None, None)
    )

    if dtm_res is None:
        is_last_or_single = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
        dtm_res = invert_bare_earth_v11(
            pts_uvz,
            sp[:, 3],
            half_xy_m=float(vol['half_xy_m']),
            dxy=dxy,
            is_last_or_single=is_last_or_single,
            valid_ground_mask=valid_gnd_mask,
            p_ground=clean_pg,
        )

    gz_nadir, _, _ = eval_dtm_at_uv(dtm_res, 0.0, 0.0, respect_domain=False)
    gz_nadir_f = float(gz_nadir[0]) if np.isfinite(gz_nadir[0]) else gz_approx
    nadir_h = max(6.0, apex_z - gz_nadir_f)
    local_slope_deg = float(dtm_res['local_slope_deg'])
    eff_lean_deg = min(18.0, max(float(max_lean_deg), 16.0 if local_slope_deg >= 20.0 else 14.0))

    # Exclude predicted non-tree structure points when finding competing neighboring trees
    nb_info = neighbor_info
    if nb_info is None:
        veg_ok = pts_non_gnd.copy()
        if als_aligned is not None and 'is_nontree' in als_aligned:
            veg_ok &= ~np.asarray(als_aligned['is_nontree'], dtype=bool)
        nb_info = _detect_neighbors_from_dtm(
            pts_uvz[veg_ok],
            dtm_res,
            apex_z,
            nadir_h,
            vol,
            external_neighbors=external_neighbors,
        )

    owner_mask = np.array(nb_info['owner_mask'], dtype=np.float64, copy=True)
    nbr_core = np.array(nb_info['neighbor_core'], dtype=bool, copy=True)
    native_own = compute_panoptic_ownership_v13(
        als_aligned, rays, vol, nadir_h, slope_deg_est=local_slope_deg,
    )
    if native_own is not None:
        owner_mask = np.minimum(owner_mask, native_own['native_owner_mask'])
        nbr_core = nbr_core | native_own['native_nbr_core']

    nb_info_eff = dict(nb_info)
    nb_info_eff['owner_mask'] = owner_mask
    nb_info_eff['neighbor_core'] = nbr_core

    dom = dtm_res.get('valid_domain')
    gz_grid_masked = np.where(dom, dtm_res['gz_grid'], np.nan) if dom is not None else dtm_res['gz_grid']
    gz_min = float(np.nanmin(gz_grid_masked)) if np.isfinite(gz_grid_masked).any() else gz_nadir_f
    z_top_stem = float(apex_z) - 0.35 * float(nadir_h)
    stem_zone = (zc >= gz_min + 2.0) & (zc <= z_top_stem)

    if als_aligned is not None:
        dl_pack = build_dl_llr_volumes_v13(
            als_aligned, rays, vol, stem_zone, owner_mask, nbr_core,
            native_own=native_own, pass_vols=pass_vols, apex_z=apex_z, nadir_h=nadir_h,
            slope_deg_est=local_slope_deg, max_lean_deg=eff_lean_deg, use_c99=use_c99,
        )
    else:
        dl_pack = dl_preds

    res = trace_stem_v11(
        vol, rays, pass_vols=pass_vols, dtm_res=dtm_res,
        neighbor_info=nb_info_eff, external_neighbors=external_neighbors,
        ptv3_preds=None, dl_preds=dl_pack, spline_samples=spline_samples,
        conformal_cqr=None,  # Apply sharp v13 Mondrian CQR below!
        apply_tip_bias=apply_tip_bias,
        fast_neighbor_mode=fast_neighbor_mode, use_c99=use_c99,
        k_hyps=k_hyps, top_save_hyps=top_save_hyps,
        max_lean_deg=eff_lean_deg, sigma_lean_deg=sigma_lean_deg,
    )

    h_mid = float(res['height_m'])
    h_high = float(res.get('h_high_side_m', h_mid))
    h_low = float(res.get('h_low_side_m', h_mid))
    h_top = max(h_mid, h_high, h_low)
    stem_len_3d = float(res.get('traced_stem_arc_length_m', h_mid))

    # Sharp v13 sigma_phys & Mondrian CQR without 5.5m artificial floor
    low_vis = _compute_lower_bole_vis_frac(
        sp, als_aligned, res['root_xy'], float(res['root_gz_m']), float(res['map_height_raw_m']), float(res['stem_observability_score']),
    )
    if als_aligned is not None and als_aligned['valid_pt'].any():
        ok_pt = als_aligned['valid_pt'] & pts_non_gnd
        sig_b_net = float(np.median(als_aligned['sigma_base_m'][ok_pt])) if ok_pt.any() else 0.8
        sig_a_net = float(np.median(als_aligned['sigma_apex_m'][ok_pt])) if ok_pt.any() else 0.6
    else:
        sig_b_net, sig_a_net = 0.8, 0.6

    sp_v13 = compute_sigma_phys_v13(
        slope_deg=float(res['slope_deg']),
        sigma_dtm_m=float(res['sigma_dtm_m']),
        posterior_std_m=float(res['sig_h_m']),
        sigma_tip_m=float(res['sigma_tip_m']),
        sigma_base_net_m=sig_b_net,
        sigma_apex_net_m=sig_a_net,
        n_stem_hits=float(res['n_stem_hits']),
        lower_bole_vis_frac=low_vis,
        lean_m=float(res['lean_m']),
        lean_deg=float(res['lean_deg']),
        best_margin=float(res['best_margin']),
        n_neighbors=len(res.get('neighbors', [])),
    )

    cqr_slope = float(res.get('crop_slope_deg', res['slope_deg']))
    ci_raw = res['posterior_height_ci95_m']
    ci_lo, ci_hi, ci_w = apply_normalized_cqr_v13(
        h_mid,
        sp_v13,
        conformal_cqr,
        slope_deg=cqr_slope,
        lower_bole_vis_frac=low_vis,
        q_lo_raw=float(ci_raw[0]),
        q_hi_raw=float(ci_raw[1]),
    )

    # Update top_k hypotheses to carry calibrated v13 sigma/CI too
    for hyp in res.get('top_k_hypotheses', []):
        hyp['sigma_phys_m'] = round(sp_v13, 4)

    res.update({
        'h_mid_m': round(h_mid, 3),
        'h_high_m': round(h_high, 3),
        'h_low_m': round(h_low, 3),
        'h_top_m': round(h_top, 3),
        'stem_length_3d_m': round(stem_len_3d, 3),
        'lower_bole_vis_frac': round(low_vis, 4),
        'mondrian_stratum': mondrian_stratum_v13(cqr_slope, low_vis),
        'sigma_phys_m': round(sp_v13, 4),
        'posterior_height_ci95_m': [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        'posterior_height_ci95_width_m': round(float(ci_w), 2),
        'ptv3_used': bool(als_aligned is not None),
        'panoptic_used': bool(als_aligned is not None and als_aligned.get('has_panoptic', False)),
        'n_nontree_excluded_pts': int(als_aligned['is_nontree'].sum()) if als_aligned is not None else 0,
        'epistemic_diag': {
            'epistemic_inst_gate': float(native_own['epistemic_inst_gate']) if native_own is not None else 0.0,
            'epistemic_wood_gate': float(dl_pack['epistemic_wood_gate']) if isinstance(dl_pack, dict) and 'epistemic_wood_gate' in dl_pack else 0.0,
            'epistemic_vote_gate': float(dl_pack['epistemic_vote_gate']) if isinstance(dl_pack, dict) and 'epistemic_vote_gate' in dl_pack else 0.0,
            'neural_dtm_used': bool(clean_pg is not None),
        },
        '_dtm_res': dtm_res,
    })
    return res


def trace_crop_with_neighbors_v13(
    rays: dict[str, Any],
    apex_xy: np.ndarray | tuple[float, float],
    apex_z: float,
    upslope_unit_en: np.ndarray | None = None,
    *,
    half_xy_m: float = 24.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    beam_sigma_m: float = 0.18,
    use_c99: bool = True,
    max_competing_trees: int = 2,
    max_neighbor_dist_m: float = 10.5,
    omni_preds: dict[str, Any] | None = None,
    spline_samples: np.ndarray | None = None,
    conformal_cqr: dict[str, Any] | None = None,
    apply_tip_bias: bool = True,
    dtm_res: dict[str, Any] | None = None,
    base_trace: dict[str, Any] | None = None,
    use_neural_dtm: bool = True,
) -> dict[str, Any]:
    """Run v13 panoptic-coupled cliff-capable tree trace + neighbor mutual-exclusion refinement."""
    if base_trace is None:
        sp = rays['points']
        z_min = float(np.percentile(sp[:, 2], 1.0))
        vol_t, pv_t = build_conical_beer_lambert_v11(
            rays, apex_xy, upslope_unit_en, apex_z, z_min,
            half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
        )
        base_trace = trace_stem_v13(
            vol_t, rays, pass_vols=pv_t, dtm_res=dtm_res, omni_preds=omni_preds,
            spline_samples=spline_samples, conformal_cqr=conformal_cqr,
            apply_tip_bias=apply_tip_bias, use_c99=use_c99, use_neural_dtm=use_neural_dtm,
        )
        dtm_eff = base_trace.pop('_dtm_res', dtm_res)
    else:
        base_trace.pop('_dtm_res', None)
        dtm_eff = dtm_res

    out = trace_crop_with_neighbors_v11(
        rays, apex_xy, apex_z, upslope_unit_en,
        half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m,
        use_c99=use_c99, max_competing_trees=max_competing_trees,
        max_neighbor_dist_m=max_neighbor_dist_m,
        conformal_cqr=None, apply_tip_bias=apply_tip_bias,
        dtm_res=dtm_eff, base_trace=base_trace,
    )
    # Re-apply sharp v13 CQR after any neighbor-graph adjustment
    hm = float(out['height_m'])
    sp_v13 = float(out.get('sigma_phys_m', 0.6))
    low_vis = float(out.get('lower_bole_vis_frac', base_trace.get('lower_bole_vis_frac', 0.5)))
    slp_eff = float(out.get('crop_slope_deg', out.get('slope_deg', 0.0)))
    lo, hi, w = apply_normalized_cqr_v13(
        hm, sp_v13, conformal_cqr, slope_deg=slp_eff, lower_bole_vis_frac=low_vis,
    )
    out['posterior_height_ci95_m'] = [round(float(lo), 2), round(float(hi), 2)]
    out['posterior_height_ci95_width_m'] = round(float(w), 2)
    out['h_mid_m'] = round(hm, 3)
    return out


trace_tree_v13 = trace_crop_with_neighbors_v13


def trace_multiepoch_pair_v13(
    epoch_inputs: list[dict[str, Any]],
    apex_xy: np.ndarray | tuple[float, float],
    upslope_unit_en: np.ndarray | None,
    apex_z: float,
    *,
    half_xy_m: float = 24.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    beam_sigma_m: float = 0.18,
    use_c99: bool = True,
    omni_preds_primary: dict[str, Any] | None = None,
    spline_samples: np.ndarray | None = None,
    conformal_cqr: dict[str, Any] | None = None,
    apply_tip_bias: bool = True,
) -> dict[str, Any]:
    """Joint multi-epoch 3D ray tomography co-registering epochs with v13 panoptic & non-tree exclusion."""
    j_pack = build_joint_multiepoch_volume_v12(
        epoch_inputs, apex_xy, upslope_unit_en, apex_z,
        half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
    )
    vol, rays, pass_vols = j_pack['vol'], j_pack['rays'], j_pack['pass_vols']
    sp = rays['points']
    als_aligned = attach_omni_preds_v13(omni_preds_primary, rays, vol, apex_z, max(6.0, apex_z - float(sp[:, 2].min())))
    clean_pg, valid_gnd = build_clean_pground_for_dtm_v13(als_aligned, rays) if als_aligned is not None else (None, None)
    if clean_pg is not None:
        pts_uvz = np.column_stack((vol['pts_uv'], vol['pts_z']))
        is_last = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
        dtm_clean = invert_bare_earth_v11(
            pts_uvz, sp[:, 3], half_xy_m=half_xy_m, dxy=dxy,
            is_last_or_single=is_last, valid_ground_mask=valid_gnd, p_ground=clean_pg,
        )
    else:
        dtm_clean = j_pack['dtm_res']

    r0 = trace_stem_v13(
        vol, rays, pass_vols=pass_vols, dtm_res=dtm_clean, omni_preds=omni_preds_primary,
        spline_samples=spline_samples, conformal_cqr=conformal_cqr, apply_tip_bias=apply_tip_bias, use_c99=use_c99,
    )
    r0.pop('_dtm_res', None)
    res = trace_crop_with_neighbors_v13(
        rays, apex_xy, apex_z, upslope_unit_en,
        half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
        omni_preds=omni_preds_primary, spline_samples=spline_samples, conformal_cqr=conformal_cqr,
        apply_tip_bias=apply_tip_bias, dtm_res=dtm_clean, base_trace=r0,
    )
    res['n_epochs'] = int(j_pack['align_info'].get('n_epochs', len(epoch_inputs)))
    res['align_info'] = j_pack['align_info']
    return res


def extract_rejected_structures_v13(
    pts_xyz: np.ndarray,
    sem9_probs: np.ndarray,
    dtm_gz: np.ndarray | None = None,
    *,
    min_pts: int = 20,
    cluster_radius_m: float = 3.5,
) -> list[dict[str, Any]]:
    """Cluster non-tree anthropogenic detections (`Building/Tower/Powerline/Pole/Vehicle`) for QA export."""
    from scipy.spatial import cKDTree

    pts = np.asarray(pts_xyz, dtype=np.float64)[:, :3]
    probs = np.asarray(sem9_probs, dtype=np.float64)
    if len(pts) == 0 or len(probs) != len(pts):
        return []
    pr_cls = np.argmax(probs, axis=-1)
    p_nt = probs[:, 4:9].sum(axis=-1)
    nt_mask = (pr_cls >= 4) | (p_nt > 0.50)
    if int(nt_mask.sum()) < min_pts:
        return []

    nt_idx = np.flatnonzero(nt_mask)
    nt_pts = pts[nt_idx]
    nt_cls = np.where(pr_cls[nt_idx] >= 4, pr_cls[nt_idx], 4 + np.argmax(probs[nt_idx, 4:9], axis=-1))
    nt_conf = p_nt[nt_idx]

    # Connected components via cKDTree XY+Z clustering
    scaled = np.column_stack((nt_pts[:, 0], nt_pts[:, 1], 0.4 * nt_pts[:, 2]))
    tree = cKDTree(scaled)
    visited = np.zeros(len(nt_idx), dtype=bool)
    clusters: list[dict[str, Any]] = []
    cid_out = 0
    for i in range(len(nt_idx)):
        if visited[i]:
            continue
        stack = [i]
        comp = []
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in tree.query_ball_point(scaled[cur], r=cluster_radius_m):
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if len(comp) < min_pts:
            continue
        comp_arr = np.asarray(comp, dtype=np.int64)
        c_pts = nt_pts[comp_arr]
        c_cls = nt_cls[comp_arr]
        u_c, cnt_c = np.unique(c_cls, return_counts=True)
        dom_cls = int(u_c[np.argmax(cnt_c)])
        z_base = float(np.median(dtm_gz[nt_idx[comp_arr]])) if dtm_gz is not None else float(c_pts[:, 2].min())
        top_pt = c_pts[int(np.argmax(c_pts[:, 2]))]
        h_est = max(0.0, float(top_pt[2]) - z_base)
        cid_out += 1
        clusters.append({
            'structure_id': f'struct_{cid_out:03d}',
            'class_id': dom_cls,
            'class_name': OMNI_CLASSES_V13[dom_cls] if dom_cls < len(OMNI_CLASSES_V13) else f'Class_{dom_cls}',
            'n_points': int(len(comp_arr)),
            'confidence': round(float(np.mean(nt_conf[comp_arr])), 4),
            'centroid_xyz': [round(float(c_pts[:, 0].mean()), 3), round(float(c_pts[:, 1].mean()), 3), round(float(c_pts[:, 2].mean()), 3)],
            'top_xyz': [round(float(top_pt[0]), 3), round(float(top_pt[1]), 3), round(float(top_pt[2]), 3)],
            'base_z_m': round(z_base, 3),
            'height_m': round(h_est, 2),
        })
    clusters.sort(key=lambda d: (-float(d['height_m']), -int(d['n_points'])))
    return clusters
