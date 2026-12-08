"""Phase 10 (`v14`) Unclipped Steep-Cliff Ray Tomography, Multi-Epoch Pair Tracer & Dual-Scale Structure Verifier."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

OMNI_CLASSES_V14: tuple[str, ...] = (
    'Ground',
    'TreeWood',
    'TreeLeaf',
    'LowVeg',
    'Building',
    'Tower',
    'Powerline',
    'Pole',
    'Car',
    'TruckBridge',
)
from stemtrace.physics.conformal_cqr_v14 import (
    apply_normalized_cqr_v14,
    compute_sigma_phys_v14,
    mondrian_stratum_v14,
)
from stemtrace.physics.dl_fusion_v14 import (
    attach_omni_preds_v14,
    build_clean_pground_for_dtm_v14,
    build_dl_llr_volumes_v14,
    compute_panoptic_ownership_v14,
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


def _compute_lower_bole_vis_frac_v14(
    sp: np.ndarray,
    als_aligned: dict[str, Any] | None,
    root_xy: tuple[float, float] | list[float],
    root_gz: float,
    h_map: float,
    stem_obs: float,
) -> float:
    """Estimate normalized lower-bole LiDAR visibility in `[0, 1]` for 6-stratum Mondrian CQR."""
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


def _unclipped_lean_limit_v14(local_slope_deg: float, requested_max_lean_deg: float) -> float:
    if float(local_slope_deg) >= 28.0:
        return min(26.0, max(float(requested_max_lean_deg), 24.0))
    if float(local_slope_deg) >= 20.0:
        return min(26.0, max(float(requested_max_lean_deg), 20.0))
    return min(22.0, max(float(requested_max_lean_deg), 15.0))


def trace_stem_v14(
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
    k_hyps: int = 56,
    top_save_hyps: int = 8,
    max_lean_deg: float = 24.0,
    sigma_lean_deg: float = 6.8,
    use_neural_dtm: bool = True,
) -> dict[str, Any]:
    """Trace stem using 10-class non-tree exclusion, unclipped 24-deg steep-cliff DP, and unsaturated CQR."""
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
    als_aligned = attach_omni_preds_v14(omni_preds, rays, vol, apex_z, nadir_approx)

    clean_pg, valid_gnd_mask = (
        build_clean_pground_for_dtm_v14(als_aligned, rays)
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
    eff_lean_deg = _unclipped_lean_limit_v14(local_slope_deg, max_lean_deg)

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
    native_own = compute_panoptic_ownership_v14(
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
        dl_pack = build_dl_llr_volumes_v14(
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
        conformal_cqr=None,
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

    low_vis = _compute_lower_bole_vis_frac_v14(
        sp, als_aligned, res['root_xy'], float(res['root_gz_m']), float(res['map_height_raw_m']), float(res['stem_observability_score']),
    )
    cqr_slope = float(res.get('crop_slope_deg', res['slope_deg']))
    tta_base_ep = float(dl_pack.get('tta_base_epistemic_m', 0.0)) if isinstance(dl_pack, dict) else 0.0
    flow_std_z = 0.0
    if spline_samples is not None and len(spline_samples) >= 4:
        spl = np.asarray(spline_samples, dtype=np.float64)
        if spl.ndim == 3 and spl.shape[1] >= 1 and spl.shape[2] >= 3:
            flow_std_z = float(np.std(-spl[:, 0, 2]))

    sp_v14 = compute_sigma_phys_v14(
        h_m=h_mid,
        sigma_dtm_m=float(res['sigma_dtm_m']),
        posterior_std_m=float(res['sig_h_m']),
        slope_deg=cqr_slope,
        lower_bole_vis_frac=low_vis,
        lean_deg=float(res.get('lean_deg', 0.0)),
        tta_base_epistemic_m=tta_base_ep,
        flow_post_std_z_m=flow_std_z,
    )

    ci_raw = res['posterior_height_ci95_m']
    ci_lo, ci_hi, ci_w = apply_normalized_cqr_v14(
        h_mid,
        sp_v14,
        conformal_cqr,
        slope_deg=cqr_slope,
        lower_bole_vis_frac=low_vis,
        q_lo_raw=float(ci_raw[0]),
        q_hi_raw=float(ci_raw[1]),
    )

    for hyp in res.get('top_k_hypotheses', []):
        hyp['sigma_phys_m'] = round(sp_v14, 4)

    res.update({
        'h_mid_m': round(h_mid, 3),
        'h_high_m': round(h_high, 3),
        'h_low_m': round(h_low, 3),
        'h_top_m': round(h_top, 3),
        'stem_length_3d_m': round(stem_len_3d, 3),
        'lower_bole_vis_frac': round(low_vis, 4),
        'mondrian_stratum': mondrian_stratum_v14(cqr_slope, low_vis),
        'sigma_phys_m': round(sp_v14, 4),
        'tta_base_epistemic_m': round(tta_base_ep, 4),
        'eff_lean_limit_deg': round(eff_lean_deg, 1),
        'posterior_height_ci95_m': [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        'posterior_height_ci95_width_m': round(float(ci_w), 2),
        'ptv3_used': bool(als_aligned is not None),
        'panoptic_used': bool(als_aligned is not None and als_aligned.get('has_panoptic', False)),
        'n_nontree_excluded_pts': int(als_aligned['is_nontree'].sum()) if als_aligned is not None else 0,
        'epistemic_diag': {
            'epistemic_inst_gate': float(native_own['epistemic_inst_gate']) if native_own is not None else 0.0,
            'epistemic_wood_gate': float(dl_pack['epistemic_wood_gate']) if isinstance(dl_pack, dict) and 'epistemic_wood_gate' in dl_pack else 0.0,
            'epistemic_vote_gate': float(dl_pack['epistemic_vote_gate']) if isinstance(dl_pack, dict) and 'epistemic_vote_gate' in dl_pack else 0.0,
            'tta_base_epistemic_m': round(tta_base_ep, 4),
            'neural_dtm_used': bool(clean_pg is not None),
        },
        '_dtm_res': dtm_res,
    })
    return res


def trace_crop_with_neighbors_v14(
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
    max_neighbor_dist_m: float = 11.5,
    omni_preds: dict[str, Any] | None = None,
    spline_samples: np.ndarray | None = None,
    conformal_cqr: dict[str, Any] | None = None,
    apply_tip_bias: bool = True,
    dtm_res: dict[str, Any] | None = None,
    base_trace: dict[str, Any] | None = None,
    use_neural_dtm: bool = True,
    max_lean_deg: float = 24.0,
) -> dict[str, Any]:
    """Run v14 unclipped panoptic-coupled cliff tree trace + neighbor mutual-exclusion refinement."""
    if base_trace is None:
        sp = rays['points']
        z_min = float(np.percentile(sp[:, 2], 1.0))
        vol_t, pv_t = build_conical_beer_lambert_v11(
            rays, apex_xy, upslope_unit_en, apex_z, z_min,
            half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
        )
        base_trace = trace_stem_v14(
            vol_t, rays, pass_vols=pv_t, dtm_res=dtm_res, omni_preds=omni_preds,
            spline_samples=spline_samples, conformal_cqr=conformal_cqr,
            apply_tip_bias=apply_tip_bias, use_c99=use_c99, use_neural_dtm=use_neural_dtm,
            max_lean_deg=max_lean_deg,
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
    hm = float(out['height_m'])
    sp_v14 = float(out.get('sigma_phys_m', 0.6))
    low_vis = float(out.get('lower_bole_vis_frac', base_trace.get('lower_bole_vis_frac', 0.5)))
    slp_eff = float(out.get('crop_slope_deg', out.get('slope_deg', 0.0)))
    lo, hi, w = apply_normalized_cqr_v14(
        hm, sp_v14, conformal_cqr, slope_deg=slp_eff, lower_bole_vis_frac=low_vis,
    )
    out['posterior_height_ci95_m'] = [round(float(lo), 2), round(float(hi), 2)]
    out['posterior_height_ci95_width_m'] = round(float(w), 2)
    out['h_mid_m'] = round(hm, 3)
    out['mondrian_stratum'] = mondrian_stratum_v14(slp_eff, low_vis)
    return out


trace_tree_v14 = trace_crop_with_neighbors_v14


def trace_multiepoch_pair_v14(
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
    """Joint multi-epoch 3D ray tomography co-registering epochs with v14 panoptic & non-tree exclusion."""
    j_pack = build_joint_multiepoch_volume_v12(
        epoch_inputs, apex_xy, upslope_unit_en, apex_z,
        half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
    )
    vol, rays, pass_vols = j_pack['vol'], j_pack['rays'], j_pack['pass_vols']
    sp = rays['points']
    als_aligned = attach_omni_preds_v14(omni_preds_primary, rays, vol, apex_z, max(6.0, apex_z - float(sp[:, 2].min())))
    clean_pg, valid_gnd = build_clean_pground_for_dtm_v14(als_aligned, rays) if als_aligned is not None else (None, None)
    if clean_pg is not None:
        pts_uvz = np.column_stack((vol['pts_uv'], vol['pts_z']))
        is_last = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
        dtm_clean = invert_bare_earth_v11(
            pts_uvz, sp[:, 3], half_xy_m=half_xy_m, dxy=dxy,
            is_last_or_single=is_last, valid_ground_mask=valid_gnd, p_ground=clean_pg,
        )
    else:
        dtm_clean = j_pack['dtm_res']

    r0 = trace_stem_v14(
        vol, rays, pass_vols=pass_vols, dtm_res=dtm_clean, omni_preds=omni_preds_primary,
        spline_samples=spline_samples, conformal_cqr=conformal_cqr, apply_tip_bias=apply_tip_bias, use_c99=use_c99,
    )
    r0.pop('_dtm_res', None)
    res = trace_crop_with_neighbors_v14(
        rays, apex_xy, apex_z, upslope_unit_en,
        half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
        omni_preds=omni_preds_primary, spline_samples=spline_samples, conformal_cqr=conformal_cqr,
        apply_tip_bias=apply_tip_bias, dtm_res=dtm_clean, base_trace=r0,
    )
    res['n_epochs'] = int(j_pack['align_info'].get('n_epochs', len(epoch_inputs)))
    res['align_info'] = j_pack['align_info']
    return res


def extract_rejected_structures_v14(
    pts_xyz: np.ndarray,
    sem_probs: np.ndarray,
    dtm_gz: np.ndarray | None = None,
    *,
    min_pts: int = 20,
    cluster_radius_m: float = 3.5,
) -> list[dict[str, Any]]:
    """Cluster 10-class or 9-class non-tree structures (`Building/Tower/Powerline/Pole/Car/TruckBridge`)."""
    pts = np.asarray(pts_xyz, dtype=np.float64)[:, :3]
    probs = np.asarray(sem_probs, dtype=np.float64)
    if len(pts) == 0 or len(probs) != len(pts) or probs.shape[1] < 5:
        return []
    n_cls = probs.shape[1]
    class_names = OMNI_CLASSES_V14 if n_cls == 10 else OMNI_CLASSES_V13
    pr_cls = np.argmax(probs, axis=-1)
    p_nt = probs[:, 4:n_cls].sum(axis=-1)
    nt_mask = (pr_cls >= 4) | (p_nt > 0.48)
    if int(nt_mask.sum()) < min_pts:
        return []

    nt_idx = np.flatnonzero(nt_mask)
    nt_pts = pts[nt_idx]
    nt_cls = np.where(pr_cls[nt_idx] >= 4, pr_cls[nt_idx], 4 + np.argmax(probs[nt_idx, 4:n_cls], axis=-1))
    nt_conf = p_nt[nt_idx]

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
            'class_name': class_names[dom_cls] if dom_cls < len(class_names) else f'Class_{dom_cls}',
            'n_points': int(len(comp_arr)),
            'confidence': round(float(np.mean(nt_conf[comp_arr])), 4),
            'centroid_xyz': [round(float(c_pts[:, 0].mean()), 3), round(float(c_pts[:, 1].mean()), 3), round(float(c_pts[:, 2].mean()), 3)],
            'top_xyz': [round(float(top_pt[0]), 3), round(float(top_pt[1]), 3), round(float(top_pt[2]), 3)],
            'base_z_m': round(z_base, 3),
            'height_m': round(h_est, 2),
        })
    clusters.sort(key=lambda d: (-float(d['height_m']), -int(d['n_points'])))
    return clusters


def _mark_struct_components_v14(
    xyz: np.ndarray,
    mask_pts: np.ndarray,
    vox_m: float,
    pr_struct: np.ndarray,
    p_nontree: np.ndarray,
    frac_thr: float,
    pn_thr: float,
) -> np.ndarray:
    """Propagate structure identity across 26-connected 3D voxel components."""
    out_m = np.zeros(len(xyz), dtype=bool)
    ag_idx = np.flatnonzero(mask_pts)
    if len(ag_idx) == 0:
        return out_m
    vox = np.floor(xyz[ag_idx] / float(vox_m)).astype(np.int64)
    vox_map: dict[tuple[int, int, int], list[int]] = {}
    for gi, (vx, vy, vz) in zip(ag_idx.tolist(), vox.tolist()):
        vox_map.setdefault((vx, vy, vz), []).append(gi)
    visited: set[tuple[int, int, int]] = set()
    nbr_offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx or dy or dz)]
    for key in vox_map:
        if key in visited:
            continue
        stack = [key]
        visited.add(key)
        comp_pts: list[int] = []
        while stack:
            cur = stack.pop()
            comp_pts.extend(vox_map[cur])
            cx_v, cy_v, cz_v = cur
            for dx, dy, dz in nbr_offs:
                nk = (cx_v + dx, cy_v + dy, cz_v + dz)
                if nk in vox_map and nk not in visited:
                    visited.add(nk)
                    stack.append(nk)
        comp_arr = np.asarray(comp_pts, dtype=np.int32)
        frac_str = float(pr_struct[comp_arr].sum()) / float(max(len(comp_arr), 1))
        mean_pn = float(p_nontree[comp_arr].mean())
        if (frac_str >= float(frac_thr)) or (mean_pn >= float(pn_thr)):
            out_m[comp_arr] = True
    return out_m


def _verify_single_point_v14(
    pts: np.ndarray,
    hag: np.ndarray,
    pr_cls: np.ndarray,
    p_nontree: np.ndarray,
    pr_struct: np.ndarray,
    is_tw_wire: np.ndarray,
    is_struct_comp: np.ndarray,
    is_omni_tree: np.ndarray,
    cx: float,
    cy: float,
    cz: float,
) -> tuple[bool, str]:
    r2_xy = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
    cyl_all = (r2_xy <= 9.0) & (np.abs(pts[:, 2] - cz) <= 6.0)
    if cyl_all.any():
        if float(pr_struct[cyl_all].mean()) >= 0.15 or float(is_struct_comp[cyl_all].mean()) >= 0.15:
            return False, 'structure_cylinder_veto'
    col_m = (r2_xy <= 12.25) & (hag >= 0.5) & (pts[:, 2] <= cz + 0.5)
    if col_m.any() and float(pr_struct[col_m].mean()) >= 0.12:
        return False, 'structure_column_veto'

    tr_idx = np.flatnonzero(is_omni_tree)
    loc_tr = tr_idx[((pts[tr_idx, 0] - cx) ** 2 + (pts[tr_idx, 1] - cy) ** 2 <= 10.24) & (pts[tr_idx, 2] <= cz + 0.5)]
    if len(loc_tr) < 12:
        return False, 'insufficient_tree_support'

    z_span_loc = float(pts[loc_tr, 2].max() - pts[loc_tr, 2].min())
    top_hag = float(np.max(hag[loc_tr]))
    if top_hag > 8.0:
        near_tw = (r2_xy <= 25.0) & (np.abs(pts[:, 2] - cz) <= 5.0) & is_tw_wire
        if int(near_tw.sum()) >= 15 and (len(loc_tr) < 80 or z_span_loc < 0.28 * top_hag):
            return False, 'elevated_tower_wire_crossarm'
    if z_span_loc < max(1.8, 0.16 * max(top_hag, 5.0)):
        return False, 'flat_or_nonvertical_crown'
    if float(p_nontree[loc_tr].mean()) >= 0.12:
        return False, 'nontree_crown_contamination'
    return True, 'verified_tree'


def verify_tallest_tree_v14(
    pts_xyz: np.ndarray,
    sem_probs: np.ndarray,
    dtm_gz: np.ndarray | None = None,
    candidate_apices: list[dict[str, Any]] | None = None,
    *,
    min_height_m: float = 5.0,
) -> dict[str, Any]:
    """Dual-scale 3D connected-component structure veto verifying real trees and rejecting fake towers/buildings."""
    pts = np.asarray(pts_xyz, dtype=np.float64)[:, :3]
    probs = np.asarray(sem_probs, dtype=np.float64)
    n = len(pts)
    if n == 0 or probs.shape[0] != n or probs.shape[1] < 5:
        return {
            'verified_apices': [],
            'rejected_apices': [],
            'is_struct_comp': np.zeros(n, dtype=bool),
            'is_verified_tree_pt': np.zeros(n, dtype=bool),
            'tallest_point_idx': None,
        }

    n_cls = probs.shape[1]
    pr_cls = np.argmax(probs, axis=-1)
    p_tree = probs[:, 1] + probs[:, 2]
    p_nontree = probs[:, 4:n_cls].sum(axis=-1)
    pr_struct = np.isin(pr_cls, (4, 5, 6, 7, 8, 9))
    is_tw_wire = np.isin(pr_cls, (5, 6))

    if dtm_gz is not None and len(dtm_gz) == n and np.isfinite(dtm_gz).any():
        gz = np.asarray(dtm_gz, dtype=np.float64)
    else:
        g_base = float(np.percentile(pts[pr_cls == 0, 2], 5.0)) if (pr_cls == 0).any() else float(np.percentile(pts[:, 2], 5.0))
        gz = np.full(n, g_base, dtype=np.float64)
    hag = pts[:, 2] - gz

    non_g_pr = ~np.isin(pr_cls, (0, 3))
    is_struct_comp = (
        _mark_struct_components_v14(pts, (hag > 1.8) & non_g_pr, 0.75, pr_struct, p_nontree, 0.35, 0.35)
        | _mark_struct_components_v14(pts, (hag > 4.5) & non_g_pr, 1.25, pr_struct, p_nontree, 0.22, 0.25)
    )
    is_omni_tree = np.isin(pr_cls, (1, 2)) & (~is_struct_comp) & (p_tree > 0.60) & (p_nontree < 0.22)

    verified_apices: list[dict[str, Any]] = []
    rejected_apices: list[dict[str, Any]] = []
    if candidate_apices:
        for ap in candidate_apices:
            cx, cy, cz = float(ap['x_m']), float(ap['y_m']), float(ap['z_apex_m'])
            ok_ap, reason = _verify_single_point_v14(
                pts, hag, pr_cls, p_nontree, pr_struct, is_tw_wire, is_struct_comp, is_omni_tree, cx, cy, cz,
            )
            if ok_ap:
                verified_apices.append(ap)
            else:
                rejected_apices.append({**ap, 'reject_reason': reason})

    tallest_pt_idx = None
    if is_omni_tree.any():
        tr_idx = np.flatnonzero(is_omni_tree)
        order_h = tr_idx[np.argsort(-hag[tr_idx])]
        rejected_centers: list[tuple[float, float, float]] = []
        for cand_i in order_h:
            if float(hag[cand_i]) < float(min_height_m):
                break
            cx, cy, cz = float(pts[cand_i, 0]), float(pts[cand_i, 1]), float(pts[cand_i, 2])
            if any(((cx - rx) ** 2 + (cy - ry) ** 2 <= 2.25) and (abs(cz - rz) <= 3.0) for rx, ry, rz in rejected_centers):
                continue
            ok_pt, _ = _verify_single_point_v14(
                pts, hag, pr_cls, p_nontree, pr_struct, is_tw_wire, is_struct_comp, is_omni_tree, cx, cy, cz,
            )
            if ok_pt:
                tallest_pt_idx = int(cand_i)
                break
            rejected_centers.append((cx, cy, cz))

    return {
        'verified_apices': verified_apices,
        'rejected_apices': rejected_apices,
        'is_struct_comp': is_struct_comp,
        'is_verified_tree_pt': is_omni_tree,
        'tallest_point_idx': tallest_pt_idx,
    }
