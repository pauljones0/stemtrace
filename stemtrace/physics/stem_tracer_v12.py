"""Phase 8 (`v12`) Cliff-Unmuted Epistemic-Gated 3D Stem Tracer with Neural Bare-Earth DTM Weighting."""

from __future__ import annotations

from typing import Any

import numpy as np

from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11
from stemtrace.physics.kernels import build_local_rotation
from stemtrace.physics.stem_tracer_v11 import (
    _detect_neighbors_from_dtm,
    build_conical_beer_lambert_v11,
    trace_stem_v11,
)
from stemtrace.physics.dl_fusion_v12 import (
    attach_sylva_preds_v12,
    build_clean_pground_for_dtm_v12,
    build_dl_llr_volumes_v12,
    compute_epistemic_ownership_v12,
)
from stemtrace.physics.tile_graph import trace_crop_with_neighbors_v11


def trace_stem_v12(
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
    use_neural_dtm: bool = True,
) -> dict[str, Any]:
    """Trace stem using cliff-unmuted epistemic neural gating and neural-weighted DTM inversion."""
    if ptv3_preds is None:
        res = trace_stem_v11(
            vol, rays, pass_vols=pass_vols, dtm_res=dtm_res,
            neighbor_info=neighbor_info, external_neighbors=external_neighbors,
            ptv3_preds=None, dl_preds=dl_preds, spline_samples=spline_samples,
            conformal_cqr=conformal_cqr, apply_tip_bias=apply_tip_bias,
            fast_neighbor_mode=fast_neighbor_mode, use_c99=use_c99,
            k_hyps=k_hyps, top_save_hyps=top_save_hyps,
            max_lean_deg=max_lean_deg, sigma_lean_deg=sigma_lean_deg,
        )
        res['epistemic_diag'] = {
            'epistemic_inst_gate': 0.0,
            'epistemic_wood_gate': 0.0,
            'epistemic_vote_gate': 0.0,
            'neural_dtm_used': False,
        }
        return res

    apex_z = float(vol['apex_z'])
    pts_uv = vol['pts_uv']
    pts_z = vol['pts_z']
    pts_non_gnd = vol['pts_non_gnd'].astype(bool)
    sp = rays['points']
    pts_uvz = np.column_stack((pts_uv, pts_z))
    u_vec, v_vec, zc = vol['u_centers'], vol['v_centers'], vol['z_centers']
    dxy = float(vol['dxy'])

    gz_approx = float(np.percentile(pts_z[~pts_non_gnd], 5.0)) if (~pts_non_gnd).any() else float(np.percentile(pts_z, 5.0))
    nadir_approx = max(6.0, apex_z - gz_approx)
    als_aligned = attach_sylva_preds_v12(ptv3_preds, rays, vol, apex_z, nadir_approx)
    clean_p_ground = build_clean_pground_for_dtm_v12(als_aligned, rays) if use_neural_dtm else None

    if dtm_res is None:
        is_last_or_single = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
        dtm_res = invert_bare_earth_v11(
            pts_uvz, sp[:, 3], half_xy_m=float(vol['half_xy_m']), dxy=dxy,
            is_last_or_single=is_last_or_single,
            p_ground=clean_p_ground,
        )

    gz_nadir, _, _ = eval_dtm_at_uv(dtm_res, 0.0, 0.0, respect_domain=False)
    gz_nadir_f = float(gz_nadir[0]) if np.isfinite(gz_nadir[0]) else gz_approx
    nadir_h = max(6.0, apex_z - gz_nadir_f)
    local_slope_deg = float(dtm_res['local_slope_deg'])

    nb_info = neighbor_info
    if nb_info is None:
        nb_info = _detect_neighbors_from_dtm(
            pts_uvz[pts_non_gnd], dtm_res, apex_z, nadir_h, vol,
            external_neighbors=external_neighbors,
        )

    owner_mask = np.array(nb_info['owner_mask'], dtype=np.float64, copy=True)
    nbr_core = np.array(nb_info['neighbor_core'], dtype=bool, copy=True)
    native_own = compute_epistemic_ownership_v12(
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

    dl_pack = build_dl_llr_volumes_v12(
        als_aligned, rays, vol, stem_zone, owner_mask, nbr_core,
        native_own=native_own, pass_vols=pass_vols, apex_z=apex_z, nadir_h=nadir_h,
        slope_deg_est=local_slope_deg, max_lean_deg=max_lean_deg, use_c99=use_c99,
    )

    res = trace_stem_v11(
        vol, rays, pass_vols=pass_vols, dtm_res=dtm_res,
        neighbor_info=nb_info_eff, external_neighbors=external_neighbors,
        ptv3_preds=None, dl_preds=dl_pack, spline_samples=spline_samples,
        conformal_cqr=conformal_cqr, apply_tip_bias=apply_tip_bias,
        fast_neighbor_mode=fast_neighbor_mode, use_c99=use_c99,
        k_hyps=k_hyps, top_save_hyps=top_save_hyps,
        max_lean_deg=max_lean_deg, sigma_lean_deg=sigma_lean_deg,
    )

    res['ptv3_used'] = bool(als_aligned is not None)
    if als_aligned is not None and (als_aligned['valid_pt'] & pts_non_gnd).any():
        res['als_pwood_mean'] = round(float(als_aligned['p_wood'][als_aligned['valid_pt'] & pts_non_gnd].mean()), 4)
    res['epistemic_diag'] = {
        'epistemic_inst_gate': float(native_own['epistemic_inst_gate']) if native_own is not None else 0.0,
        'epistemic_wood_gate': float(dl_pack['epistemic_wood_gate']),
        'epistemic_vote_gate': float(dl_pack['epistemic_vote_gate']),
        'neural_dtm_used': bool(clean_p_ground is not None),
    }
    res['_dtm_res'] = dtm_res
    return res


def trace_crop_with_neighbors_v12(
    rays: dict[str, Any],
    apex_xy: np.ndarray | tuple[float, float],
    apex_z: float,
    upslope_unit_en: np.ndarray | None = None,
    *,
    half_xy_m: float = 22.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    beam_sigma_m: float = 0.18,
    use_c99: bool = True,
    max_competing_trees: int = 2,
    max_neighbor_dist_m: float = 10.5,
    ptv3_preds: dict[str, Any] | None = None,
    spline_samples: np.ndarray | None = None,
    conformal_cqr: dict[str, Any] | None = None,
    apply_tip_bias: bool = True,
    dtm_res: dict[str, Any] | None = None,
    base_trace: dict[str, Any] | None = None,
    use_neural_dtm: bool = True,
) -> dict[str, Any]:
    """Run v12 cliff-unmuted single-tree trace (with neural DTM when enabled) + mutual-exclusion graph."""
    if base_trace is None:
        sp = rays['points']
        z_min = float(np.percentile(sp[:, 2], 1.0))
        vol_t, pv_t = build_conical_beer_lambert_v11(
            rays, apex_xy, upslope_unit_en, apex_z, z_min,
            half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
        )
        base_trace = trace_stem_v12(
            vol_t, rays, pass_vols=pv_t, dtm_res=dtm_res, ptv3_preds=ptv3_preds,
            spline_samples=spline_samples, conformal_cqr=conformal_cqr,
            apply_tip_bias=apply_tip_bias, use_c99=use_c99, use_neural_dtm=use_neural_dtm,
        )
        dtm_eff = base_trace.pop('_dtm_res', dtm_res)
    else:
        base_trace.pop('_dtm_res', None)
        dtm_eff = dtm_res

    return trace_crop_with_neighbors_v11(
        rays, apex_xy, apex_z, upslope_unit_en,
        half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m,
        use_c99=use_c99, max_competing_trees=max_competing_trees,
        max_neighbor_dist_m=max_neighbor_dist_m,
        conformal_cqr=conformal_cqr, apply_tip_bias=apply_tip_bias,
        dtm_res=dtm_eff, base_trace=base_trace,
    )
