"""End-to-end CPU/GPU geospatial stem tomography pipeline, CQR field calibration, and self-benchmark."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from stemtrace import __version__
from stemtrace.io.las_reader import (
    detect_candidate_apices,
    load_candidates,
    plan_overlapping_tiles,
    read_point_cloud,
    read_point_cloud_header_bounds,
    read_point_cloud_tile_bbox,
)
from stemtrace.models.onnx_runtime import (
    SylvaOmniLiteOnnxRunner,
    SylvaOmniLiteV14OnnxRunner,
    SylvaOmniLiteV15OnnxRunner,
    SylvaPTv3OnnxRunner,
    default_cqr_json_path,
    default_cqr_v13_json_path,
    default_cqr_v14_json_path,
    default_lite_onnx_path,
    default_lite_v13_onnx_path,
    default_lite_v14_onnx_path,
    default_lite_v15_int8_onnx_path,
    default_lite_v15_onnx_path,
)
from stemtrace.physics.conformal_cqr_v13 import apply_normalized_cqr_v13, fuse_multiepoch_fisher_v13
from stemtrace.physics.conformal_cqr_v14 import apply_normalized_cqr_v14, fuse_multiepoch_fisher_v14
from stemtrace.physics.crown_metrics_v15 import extract_crown_metrics_v15
from stemtrace.physics.dbh_biomass_v15 import (
    estimate_dbh_and_biomass_v15,
    fit_bole_dbh_ransac_v15,
)
from stemtrace.physics.dl_fusion_v12 import adapt_sylva_preds_for_fusion_v12
from stemtrace.physics.dl_fusion_v13 import adapt_omni_preds_for_fusion_v13
from stemtrace.physics.dl_fusion_v14 import adapt_omni_preds_for_fusion_v14
from stemtrace.physics.multi_epoch_fusion_v12 import build_joint_multiepoch_volume_v12
from stemtrace.physics.noise_veto_v15 import filter_floating_aerial_noise_v15
from stemtrace.physics.stem_tracer_v12 import trace_stem_v12
from stemtrace.physics.stem_tracer_v13 import (
    extract_rejected_structures_v13,
    trace_multiepoch_pair_v13,
    trace_stem_v13,
)
from stemtrace.physics.stem_tracer_v14 import (
    extract_rejected_structures_v14,
    trace_multiepoch_pair_v14,
    trace_stem_v14,
)
from stemtrace.physics.stem_tracer_v15 import verify_tallest_tree_v15
from stemtrace.io.writers import (
    write_csv,
    write_geojson,
    write_geopackage,
    write_geotiffs,
    write_parquet,
    write_qa_html,
    write_rejected_structures_geojson,
    write_stems_3d_geojson,
    write_stems_3d_ply,
)
from stemtrace.models.inference import (
    cluster_panoptic_lite_v13,
    cluster_panoptic_lite_v14,
    load_cqr_calibration,
    load_precomputed_ptv3_preds,
    predict_omni_tile,
    predict_omni_tile_v14,
    run_neural_inference_if_requested,
    torch_available,
)
from stemtrace.physics.conformal_cqr import (
    apply_normalized_cqr_v11,
    fit_normalized_cqr_v11,
    fuse_multiepoch_fisher_v11,
)
from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11
from stemtrace.physics.kernels import build_local_rotation, reconstruct_crop_rays
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11, trace_stem_v11
from stemtrace.physics.tile_graph import (
    _estimate_upslope_en,
    solve_tile_mutual_exclusion_v11,
)


ALL_OUTPUT_FORMATS = ('parquet', 'geojson', 'gpkg', 'csv', 'ply', 'geotiff', 'html')


def _fallback_rays_from_points(
    pts: np.ndarray,
    intensity: np.ndarray | None = None,
    withheld: np.ndarray | None = None,
) -> dict[str, Any]:
    """Construct trajectory-free fallback ray structure when valid GPS/multi-return passes are absent."""
    pts = np.asarray(pts, dtype=np.float64)
    n_in = len(pts)
    inten = np.zeros(n_in, dtype=np.float64) if intensity is None else np.asarray(intensity, dtype=np.float64)
    wh = np.zeros(n_in, dtype=bool) if withheld is None else np.asarray(withheld, dtype=bool)
    ok = ~np.isin(pts[:, 3], (7, 18)) & ~wh & np.isfinite(pts[:, :3]).all(axis=1)
    sp = pts[ok]
    inten = inten[ok]
    is_last = (sp[:, 4] >= 2) & (sp[:, 5] == sp[:, 4])
    is_single = (sp[:, 4] <= 1) & (sp[:, 5] <= 1)
    order_w = np.where(is_last, 1.0, np.where(is_single, 0.75, 0.35)).astype(np.float64)
    return {
        'points': sp,
        'intensity_pct': np.clip(inten / max(float(np.max(inten)) if len(inten) else 1.0, 1.0), 0.0, 1.0),
        'pass_idx_ret': np.zeros(len(sp), dtype=np.int32),
        'wood_weight_ret': order_w,
        'ret_ray_idx': np.full(len(sp), -1, dtype=np.int32),
        'ray_sensor_xyz': np.zeros((0, 3), dtype=np.float64),
        'ray_bot_xyz': np.zeros((0, 3), dtype=np.float64),
        'ray_dx_dz': np.zeros(0, dtype=np.float64),
        'ray_dy_dz': np.zeros(0, dtype=np.float64),
        'ray_top_z': np.zeros(0, dtype=np.float64),
        'ray_bot_z': np.zeros(0, dtype=np.float64),
        'ray_pass_idx': np.zeros(0, dtype=np.int32),
        'n_total_pulses': int(len(sp)),
        'n_calibrated_rays': 0,
        'n_passes': 1,
        'pass_trajectories': [],
    }


def _reconstruct_tile_rays(
    pts: np.ndarray,
    intensity: np.ndarray,
    withheld: np.ndarray,
) -> dict[str, Any]:
    """Reconstruct 6-DOF pulse rays with graceful fallback if trajectory estimation is unavailable."""
    rays = reconstruct_crop_rays(pts, intensity, withheld)
    if rays is None or len(rays.get('points', ())) == 0:
        return _fallback_rays_from_points(pts, intensity, withheld)
    return rays


def _slice_rays_bbox(rays: dict[str, Any], cx: float, cy: float, radius_m: float) -> dict[str, Any]:
    """Slice tile ray dictionary cleanly to square `[cx - radius, cx + radius] x [cy - radius, cy + radius]`."""
    sp = rays['points']
    pt_m = (np.abs(sp[:, 0] - cx) <= radius_m) & (np.abs(sp[:, 1] - cy) <= radius_m)
    s_cal = rays['ray_sensor_xyz']
    n_rays = len(s_cal)
    bot_xyz = rays.get('ray_bot_xyz')
    if bot_xyz is not None and n_rays > 0:
        ray_m = (np.abs(bot_xyz[:, 0] - cx) <= radius_m + 6.0) & (np.abs(bot_xyz[:, 1] - cy) <= radius_m + 6.0)
    else:
        ray_m = np.ones(n_rays, dtype=bool)
    rr_sub = rays['ret_ray_idx'][pt_m]
    if n_rays > 0:
        remap = np.full(n_rays, -1, dtype=np.int32)
        remap[ray_m] = np.arange(int(ray_m.sum()), dtype=np.int32)
        rr_new = np.where((rr_sub >= 0) & (rr_sub < n_rays), remap[np.clip(rr_sub, 0, n_rays - 1)], -1)
    else:
        rr_new = np.full(int(pt_m.sum()), -1, dtype=np.int32)
    return {
        'points': sp[pt_m],
        'intensity_pct': rays['intensity_pct'][pt_m] if 'intensity_pct' in rays else np.zeros(int(pt_m.sum())),
        'pass_idx_ret': rays['pass_idx_ret'][pt_m],
        'wood_weight_ret': rays['wood_weight_ret'][pt_m],
        'ret_ray_idx': rr_new.astype(np.int32),
        'ray_sensor_xyz': s_cal[ray_m],
        'ray_bot_xyz': bot_xyz[ray_m] if bot_xyz is not None else np.zeros((0, 3)),
        'ray_dx_dz': rays['ray_dx_dz'][ray_m],
        'ray_dy_dz': rays['ray_dy_dz'][ray_m],
        'ray_top_z': rays['ray_top_z'][ray_m] if 'ray_top_z' in rays else np.zeros(int(ray_m.sum())),
        'ray_bot_z': rays['ray_bot_z'][ray_m],
        'ray_pass_idx': rays['ray_pass_idx'][ray_m],
        'n_total_pulses': int(len(sp[pt_m])),
        'n_calibrated_rays': int(ray_m.sum()),
        'n_passes': int(rays.get('n_passes', 1)),
    }


def _match_user_apices_in_tile(
    user_apices: list[dict[str, Any]],
    sp_xyz: np.ndarray,
    sp_cls: np.ndarray,
    core_bounds: tuple[float, float, float, float],
) -> list[dict[str, Any]]:
    """Select user apices inside `core_bounds`, refining `z_apex_m` from nearby non-ground returns."""
    x0, y0, x1, y1 = core_bounds
    veg = sp_xyz[(sp_cls != 2) & np.isfinite(sp_xyz).all(axis=1)]
    out: list[dict[str, Any]] = []
    for ap in user_apices:
        ax, ay = float(ap['x_m']), float(ap['y_m'])
        if not (x0 <= ax < x1 and y0 <= ay < y1):
            continue
        az = ap.get('z_apex_m')
        if az is None or not math.isfinite(float(az)):
            d2 = (veg[:, 0] - ax) ** 2 + (veg[:, 1] - ay) ** 2
            near = d2 <= 2.25
            if not near.any():
                near = d2 <= 9.0
            if not near.any():
                continue
            az = float(np.max(veg[near, 2]))
        else:
            az = float(az)
        out.append({
            'tree_id': str(ap['tree_id']),
            'x_m': ax,
            'y_m': ay,
            'z_apex_m': az,
        })
    return out


def _build_crown_hull_xy(sp: np.ndarray, ax: float, ay: float, gz_root: float, h_m: float) -> np.ndarray | None:
    """Collect upper canopy returns near the tree apex for geometric crown polygon footprints."""
    r_crown = min(10.0, max(2.2, 0.14 * max(h_m, 8.0)))
    z_cut = gz_root + max(3.0, 0.45 * h_m)
    m = (sp[:, 3] != 2) & ((sp[:, 0] - ax) ** 2 + (sp[:, 1] - ay) ** 2 <= r_crown * r_crown) & (sp[:, 2] >= z_cut)
    pts_c = sp[m, :2]
    if len(pts_c) < 4:
        return None
    if len(pts_c) > 256:
        idx = np.linspace(0, len(pts_c) - 1, 256, dtype=np.int32)
        pts_c = pts_c[idx]
    return pts_c


def _build_onnx_crop_features(sp_c: np.ndarray, inten_pct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct `(phys_7ch, attr_flags)` cleanly from reconstructed crop ray returns & normalized intensity."""
    n = len(sp_c)
    nr_raw = sp_c[:, 4].astype(np.float32)
    rn_raw = sp_c[:, 5].astype(np.float32)
    has_r = 1.0 if float(np.max(nr_raw)) > 1.01 else 0.0
    if has_r > 0.5:
        nr_f = np.maximum(nr_raw, 1.0)
        rn_f = np.clip(rn_raw, 1.0, nr_f)
    else:
        rn_f = np.ones(n, dtype=np.float32)
        nr_f = np.ones(n, dtype=np.float32)

    inten = np.asarray(inten_pct, dtype=np.float32)
    has_i = 1.0 if float(np.ptp(inten)) > 1e-4 else 0.0
    ip = np.clip(inten, 0.0, 1.0).astype(np.float32) if has_i > 0.5 else np.full(n, 0.5, dtype=np.float32)
    phys = np.column_stack((
        np.clip(rn_f / nr_f, 0.0, 1.0),
        np.clip(nr_f / 6.0, 0.0, 1.0),
        (rn_f >= nr_f).astype(np.float32),
        ip,
        np.full(n, 0.5, dtype=np.float32),
        np.zeros(n, dtype=np.float32),
        (rn_f <= 1.01).astype(np.float32),
    )).astype(np.float32)
    return phys, np.array([has_r, has_i], dtype=np.float32)


def _weighted_median_np(vals: np.ndarray, weights: np.ndarray) -> float | None:
    """Compute weighted median over strictly positive finite values."""
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(w) & (v > 0.0) & (w > 0.0)
    if not ok.any():
        return None
    v_ok, w_ok = v[ok], w[ok]
    order = np.argsort(v_ok, kind='stable')
    v_s, w_s = v_ok[order], w_ok[order]
    cw = np.cumsum(w_s)
    if cw[-1] <= 0.0:
        return None
    idx = min(int(np.searchsorted(cw, 0.5 * cw[-1], side='left')), len(v_s) - 1)
    return float(v_s[idx])


def _aggregate_v3_neural_traits(
    tree_preds: dict[str, Any] | None,
    apex_xy: tuple[float, float],
    crown_r_m: float,
) -> dict[str, Any]:
    """Pool per-point v3 neural species, DBH, and crown predictions over the isolated target tree."""
    defaults: dict[str, Any] = {
        'species_class': 'unknown',
        'species_cls_id': -1,
        'species_prob_conifer': 0.5,
        'species_prob_broadleaf': 0.5,
        'neural_dbh_cm': None,
        'neural_dbh_sigma_cm': None,
        'neural_crown_eq_diam_m': None,
    }
    if tree_preds is None or not tree_preds.get('has_v3_traits') or 'raw_xyz' not in tree_preds:
        return defaults

    pts = np.asarray(tree_preds['raw_xyz'], dtype=np.float64)[:, :3]
    n = len(pts)
    if n == 0:
        return defaults

    is_nt = (
        np.asarray(tree_preds['is_nontree'], dtype=bool)
        if 'is_nontree' in tree_preds
        else np.zeros(n, dtype=bool)
    )
    if 'pred_cls10' in tree_preds:
        pred_cls = np.asarray(tree_preds['pred_cls10'], dtype=np.int32)
    elif 'pred_cls9' in tree_preds:
        pred_cls = np.asarray(tree_preds['pred_cls9'], dtype=np.int32)
    else:
        pred_cls = np.where(np.asarray(tree_preds.get('p_ground', np.zeros(n)), dtype=np.float64) >= 0.5, 0, 2).astype(np.int32)
    p_pan = np.asarray(tree_preds.get('p_panoptic', tree_preds.get('p_inst', np.ones(n))), dtype=np.float64)
    p_tree = np.clip(
        np.asarray(tree_preds['p_wood'], dtype=np.float64) + np.asarray(tree_preds['p_leaf'], dtype=np.float64),
        0.0,
        1.0,
    )
    r_xy = np.hypot(pts[:, 0] - float(apex_xy[0]), pts[:, 1] - float(apex_xy[1]))
    m = (~is_nt) & (pred_cls != 0) & (p_pan >= 0.35) & (r_xy <= max(4.5, float(crown_r_m) + 2.0))
    if int(m.sum()) < 8:
        m = (~is_nt) & (pred_cls != 0) & (r_xy <= 6.0)
    if int(m.sum()) < 4:
        return defaults

    w = np.maximum(p_pan[m] * p_tree[m], 1e-3)
    out = dict(defaults)
    if 'species_probs' in tree_preds and tree_preds['species_probs'] is not None:
        sp = np.asarray(tree_preds['species_probs'], dtype=np.float64)
        if len(sp) == n and sp.shape[1] >= 2:
            w_sum = float(w.sum())
            mean_sp = (sp[m, :2] * w[:, None]).sum(axis=0) / max(w_sum, 1e-9)
            p_con = max(0.0, float(mean_sp[0]))
            p_bro = max(0.0, float(mean_sp[1]))
            tot = p_con + p_bro
            if tot > 0.0:
                p_con /= tot
                p_bro /= tot
            else:
                p_con, p_bro = 0.5, 0.5
            out['species_prob_conifer'] = round(p_con, 4)
            out['species_prob_broadleaf'] = round(p_bro, 4)
            if max(p_con, p_bro) >= 0.55:
                out['species_cls_id'] = 0 if p_con >= p_bro else 1
                out['species_class'] = 'conifer' if out['species_cls_id'] == 0 else 'broadleaf'

    if 'dbh_cm_pt' in tree_preds and tree_preds['dbh_cm_pt'] is not None:
        arr = np.asarray(tree_preds['dbh_cm_pt'], dtype=np.float64)
        if len(arr) == n:
            out['neural_dbh_cm'] = _weighted_median_np(arr[m], w)
    if 'dbh_sigma_cm_pt' in tree_preds and tree_preds['dbh_sigma_cm_pt'] is not None:
        arr = np.asarray(tree_preds['dbh_sigma_cm_pt'], dtype=np.float64)
        if len(arr) == n:
            out['neural_dbh_sigma_cm'] = _weighted_median_np(arr[m], w)
    if 'crown_eq_diam_m_pt' in tree_preds and tree_preds['crown_eq_diam_m_pt'] is not None:
        arr = np.asarray(tree_preds['crown_eq_diam_m_pt'], dtype=np.float64)
        if len(arr) == n:
            out['neural_crown_eq_diam_m'] = _weighted_median_np(arr[m], w)
    return out


def _enrich_tree_v3_traits(
    res_i: dict[str, Any],
    sp_c: np.ndarray,
    tree_preds: dict[str, Any] | None,
    apex_xy: tuple[float, float],
    apex_z: float,
) -> None:
    """Attach v3.0.0 crown morphology, species classification, RANSAC DBH, and AGB/carbon onto a traced tree record."""
    gz_m = float(res_i['root_gz_m'])
    tree_h_m = float(res_i['height_m'])
    root_xy = tuple(res_i['root_xy'])

    if tree_preds is not None and 'raw_xyz' in tree_preds:
        pts_pred = np.asarray(tree_preds['raw_xyz'], dtype=np.float64)[:, :3]
        n_pred = len(pts_pred)
        p_target = tree_preds.get('p_panoptic', tree_preds.get('p_inst'))
        sem_probs = tree_preds.get('sem10_probs', tree_preds.get('sem9_probs'))
        if sem_probs is None and all(k in tree_preds for k in ('p_ground', 'p_wood', 'p_leaf')):
            sem_probs = np.column_stack((
                np.asarray(tree_preds['p_ground'], dtype=np.float64),
                np.asarray(tree_preds['p_wood'], dtype=np.float64),
                np.asarray(tree_preds['p_leaf'], dtype=np.float64),
            ))
        crown_m = extract_crown_metrics_v15(
            pts_pred,
            apex_xy,
            apex_z,
            gz_m,
            p_target=p_target,
            sem_probs=sem_probs,
        )
        p_pan_w = np.asarray(p_target, dtype=np.float64) if p_target is not None else np.ones(n_pred, dtype=np.float64)
        p_nt_w = (
            np.asarray(tree_preds['is_nontree'], dtype=bool)
            if 'is_nontree' in tree_preds
            else np.zeros(n_pred, dtype=bool)
        )
        p_wood_w = (
            np.asarray(tree_preds['p_wood'], dtype=np.float64)
            if 'p_wood' in tree_preds
            else np.ones(n_pred, dtype=np.float64)
        )
        is_wood = (p_wood_w >= 0.40) & (p_pan_w >= 0.25) & (~p_nt_w)
        ransac_fit = fit_bole_dbh_ransac_v15(
            pts_pred, gz_m, tree_h_m, is_wood_mask=is_wood, stem_xy=root_xy,
        )
    else:
        non_g = sp_c[:, 3] != 2
        crown_m = extract_crown_metrics_v15(
            sp_c[:, :3], apex_xy, apex_z, gz_m, is_tree_mask=non_g,
        )
        ransac_fit = fit_bole_dbh_ransac_v15(
            sp_c[:, :3], gz_m, tree_h_m, is_wood_mask=non_g, stem_xy=root_xy,
        )

    neural = _aggregate_v3_neural_traits(
        tree_preds, apex_xy, 0.5 * float(crown_m['crown_eq_diam_m']),
    )
    eff_crown_d = (
        crown_m['crown_eq_diam_m']
        if crown_m['crown_eq_diam_m'] > 0.5
        else neural['neural_crown_eq_diam_m']
    )
    bio_ctx = {
        'species_cls': neural['species_cls_id'],
        'crown_eq_diam_m': eff_crown_d,
        'ransac_fit': ransac_fit,
        'neural_dbh_cm': neural['neural_dbh_cm'],
        'neural_dbh_sigma_cm': neural['neural_dbh_sigma_cm'],
    }
    bio = estimate_dbh_and_biomass_v15(tree_h_m, **bio_ctx)

    res_i['species_class'] = neural['species_class']
    res_i['species_prob_conifer'] = neural['species_prob_conifer']
    res_i['species_prob_broadleaf'] = neural['species_prob_broadleaf']
    res_i['dbh_cm'] = bio['dbh_cm']
    res_i['dbh_ci95_cm'] = bio['dbh_ci95_cm']
    res_i['dbh_sigma_cm'] = bio['dbh_sigma_cm']
    res_i['dbh_source'] = bio['dbh_source']
    res_i['dbh_ransac_valid'] = bool(ransac_fit.get('valid', False))
    res_i['crown_eq_diam_m'] = crown_m['crown_eq_diam_m']
    res_i['crown_max_span_m'] = crown_m['crown_max_span_m']
    res_i['crown_area_m2'] = crown_m['crown_area_m2']
    res_i['crown_volume_m3'] = crown_m['crown_volume_m3']
    res_i['crown_base_height_m'] = crown_m['crown_base_height_m']
    if neural['neural_crown_eq_diam_m'] is not None:
        res_i['crown_eq_diam_neural_m'] = round(float(neural['neural_crown_eq_diam_m']), 2)
    res_i['agb_kg'] = bio['agb_kg']
    res_i['agb_ci95_kg'] = bio['agb_ci95_kg']
    res_i['carbon_kg'] = bio['carbon_kg']
    res_i['carbon_ci95_kg'] = bio['carbon_ci95_kg']
    res_i['_v3_bio_ctx'] = bio_ctx
    if len(crown_m['crown_polygon_xy']) >= 3 and crown_m['crown_area_m2'] > 0.25:
        res_i['crown_hull_xy'] = np.asarray(crown_m['crown_polygon_xy'], dtype=np.float64)


def _predict_crop_onnx(
    onnx_runner: SylvaPTv3OnnxRunner | SylvaOmniLiteOnnxRunner | SylvaOmniLiteV14OnnxRunner | SylvaOmniLiteV15OnnxRunner,
    rays_crop: dict[str, Any],
    apex_xyz: tuple[float, float, float],
    *,
    tta_folds: int = 1,
    max_pts: int = 40000,
) -> dict[str, Any]:
    """Run live `SylvaOmni-v2` / `SylvaOmni-Lite` / `SylvaPTv3-Lite` ONNX inference & adapt predictions."""
    sp_c = rays_crop['points']
    inten_c = rays_crop.get('intensity_pct', np.full(len(sp_c), 0.5, dtype=np.float64))
    if len(sp_c) > max_pts:
        sel = np.sort(np.random.default_rng(100 + len(sp_c)).choice(len(sp_c), size=max_pts, replace=False))
        sp_sub, int_sub = sp_c[sel], inten_c[sel]
    else:
        sp_sub, int_sub = sp_c, inten_c

    org = sp_sub[:, :3].min(axis=0)
    pts_rel = (sp_sub[:, :3] - org[None, :]).astype(np.float32)
    apx_rel = (np.asarray(apex_xyz, dtype=np.float64) - org).astype(np.float32)
    phys, flgs = _build_onnx_crop_features(sp_sub, int_sub)
    raw_pred = onnx_runner.predict_crop(
        pts_rel, phys, flgs, apx_rel, has_prompt=1.0, tta_folds=tta_folds,
    )
    if isinstance(onnx_runner, SylvaOmniLiteV14OnnxRunner):
        return adapt_omni_preds_for_fusion_v14(
            raw_pred, raw_xyz=sp_sub[:, :3], pts_metric=pts_rel, apex_metric=apx_rel,
        )
    if isinstance(onnx_runner, SylvaOmniLiteOnnxRunner):
        return adapt_omni_preds_for_fusion_v13(
            raw_pred, raw_xyz=sp_sub[:, :3], pts_metric=pts_rel, apex_metric=apx_rel,
        )
    return adapt_sylva_preds_for_fusion_v12(
        raw_pred, raw_xyz=sp_sub[:, :3], pts_metric=pts_rel,
    )


def _trace_single_point_cloud(
    input_path: str | Path,
    *,
    candidates_path: str | Path | None = None,
    crs: str | int | None = None,
    cqr_cal: dict[str, Any] | None = None,
    precomputed_ptv3: dict[str, Any] | None = None,
    onnx_runner: SylvaPTv3OnnxRunner | SylvaOmniLiteOnnxRunner | None = None,
    tta_folds: int = 1,
    detect: str = 'chm',
    extra_epochs: list[str | Path] | None = None,
    joint_volume: bool = False,
    streaming_threshold: int = 2_000_000,
    tile_size_m: float = 60.0,
    buffer_m: float = 16.0,
    crop_half_xy_m: float = 20.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    min_height_m: float = 10.0,
    min_apex_sep_m: float = 2.6,
    max_trees_per_tile: int = 64,
    apply_tip_bias: bool = True,
    enable_noise_veto: bool = True,
    enable_spire_guard: bool = True,
    progress: bool = False,
) -> dict[str, Any]:
    """Trace all trees and build DTM/CHM/sigma mosaics for one point cloud or tile directory."""
    hdr_meta = read_point_cloud_header_bounds(input_path, crs=crs)
    use_streaming = int(hdr_meta['n_points']) > int(streaming_threshold)
    if use_streaming:
        pc = dict(hdr_meta)
        pts = intensity = withheld = None
    else:
        pc = read_point_cloud(input_path, crs=crs)
        pts = pc['points']
        intensity = pc['intensity']
        withheld = pc['withheld']
    bounds_xy = pc['bounds_xy']
    xmin, ymin, xmax, ymax = bounds_xy

    target_crs = pc['epsg'] if pc['epsg'] is not None else pc['crs_wkt']
    user_apices = load_candidates(candidates_path, target_crs=target_crs) if candidates_path else None

    extra_epoch_sources: list[dict[str, Any]] = []
    if joint_volume and extra_epochs:
        for ep_p in extra_epochs:
            ep_hdr = read_point_cloud_header_bounds(ep_p, crs=target_crs)
            if int(ep_hdr['n_points']) <= int(streaming_threshold):
                extra_epoch_sources.append({'streaming': False, 'pc': read_point_cloud(ep_p, crs=target_crs)})
            else:
                extra_epoch_sources.append({'streaming': True, 'path': ep_p, 'crs': target_crs})

    span_x = max(float(dxy), xmax - xmin)
    span_y = max(float(dxy), ymax - ymin)
    dxy_raster = float(dxy)
    while max(span_x, span_y) / dxy_raster > 4096.0:
        dxy_raster *= 2.0
    nx_r = max(2, int(math.ceil(span_x / dxy_raster)))
    ny_r = max(2, int(math.ceil(span_y / dxy_raster)))
    dtm_mosaic = np.full((ny_r, nx_r), np.nan, dtype=np.float32)
    sig_mosaic = np.full((ny_r, nx_r), np.nan, dtype=np.float32)
    chm_mosaic = np.full((ny_r, nx_r), np.nan, dtype=np.float32)

    tiles = plan_overlapping_tiles(bounds_xy, tile_size_m=tile_size_m, buffer_m=buffer_m)
    all_trees: list[dict[str, Any]] = []
    all_rejected_structures: list[dict[str, Any]] = []
    global_tree_idx = 0
    total_graph_conflicts = 0
    total_noise_veto_pts = 0
    noise_veto_reasons: set[str] = set()
    is_omni_v14 = isinstance(onnx_runner, SylvaOmniLiteV14OnnxRunner)
    is_omni = is_omni_v14 or isinstance(onnx_runner, SylvaOmniLiteOnnxRunner)

    for ti, tile in enumerate(tiles):
        bx0, by0, bx1, by1 = tile['buf_bounds']
        cx0, cy0, cx1, cy1 = tile['core_bounds']
        if use_streaming:
            t_pc = read_point_cloud_tile_bbox(input_path, tile['buf_bounds'], crs=crs)
            if int(t_pc['n_points']) < 30:
                continue
            pts_t, int_t, wh_t = t_pc['points'], t_pc['intensity'], t_pc['withheld']
        else:
            assert pts is not None and intensity is not None and withheld is not None
            m_buf = (
                (pts[:, 0] >= bx0) & (pts[:, 0] <= bx1)
                & (pts[:, 1] >= by0) & (pts[:, 1] <= by1)
            )
            if int(m_buf.sum()) < 30:
                continue
            pts_t, int_t, wh_t = pts[m_buf], intensity[m_buf], withheld[m_buf]

        if enable_noise_veto and len(pts_t) >= 30:
            nv_tile = filter_floating_aerial_noise_v15(
                pts_t[:, :3],
                asprs_cls=pts_t[:, 3],
                flightline_id=pts_t[:, 6],
                gps_time=pts_t[:, 7],
            )
            n_flag = int(nv_tile['stats']['n_flagged'])
            if n_flag > 0 and int(nv_tile['clean_mask'].sum()) >= 30:
                cm = nv_tile['clean_mask']
                pts_t, int_t, wh_t = pts_t[cm], int_t[cm], wh_t[cm]
                total_noise_veto_pts += n_flag
                noise_veto_reasons.update(nv_tile['reasons'])

        rays_tile = _reconstruct_tile_rays(pts_t, int_t, wh_t)
        sp = rays_tile['points']
        if len(sp) < 20:
            continue

        extra_tile_rays: list[dict[str, Any]] = []
        if extra_epoch_sources:
            for src_e in extra_epoch_sources:
                if src_e['streaming']:
                    ep_t = read_point_cloud_tile_bbox(src_e['path'], tile['buf_bounds'], crs=src_e['crs'])
                    ep_pts, ep_int, ep_wh = ep_t['points'], ep_t['intensity'], ep_t['withheld']
                else:
                    ep_pc = src_e['pc']
                    ep_full = ep_pc['points']
                    m_eb = (
                        (ep_full[:, 0] >= bx0) & (ep_full[:, 0] <= bx1)
                        & (ep_full[:, 1] >= by0) & (ep_full[:, 1] <= by1)
                    )
                    ep_pts = ep_full[m_eb]
                    ep_int = ep_pc['intensity'][m_eb]
                    ep_wh = ep_pc['withheld'][m_eb]
                if len(ep_pts) >= 20:
                    r_et = _reconstruct_tile_rays(ep_pts, ep_int, ep_wh)
                    if len(r_et['points']) >= 20:
                        extra_tile_rays.append(r_et)

        tx = 0.5 * (bx0 + bx1)
        ty = 0.5 * (by0 + by1)
        tile_half = float(min(60.0, max(12.0, 0.5 * max(bx1 - bx0, by1 - by0))))
        r_eye = np.eye(2, dtype=np.float64)
        pts_tile_uv = np.column_stack((sp[:, 0] - tx, sp[:, 1] - ty, sp[:, 2]))
        is_last = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])

        is_nontree_tile = np.zeros(len(sp), dtype=bool)
        tile_omni: dict[str, np.ndarray] | None = None
        if is_omni and len(sp) >= 64:
            tile_phys, tile_flgs = _build_onnx_crop_features(
                sp, rays_tile.get('intensity_pct', np.full(len(sp), 0.5, dtype=np.float64)),
            )
            if is_omni_v14:
                tile_omni = predict_omni_tile_v14(
                    sp[:, :3], tile_phys, tile_flgs, has_prompt=0.0, runner=onnx_runner, tta_folds=1, max_pts=45000,
                )
                sem_t = tile_omni['sem10_probs']
                pr_t = np.argmax(sem_t, axis=-1)
                is_nontree_tile = (pr_t >= 4) | (sem_t[:, 4:].sum(axis=-1) > 0.45)
                p_gnd_clean = np.where(
                    is_nontree_tile,
                    0.0,
                    sem_t[:, 0] * np.where(sem_t[:, 3] > 0.55, 0.25, 1.0),
                )
            else:
                tile_omni = predict_omni_tile(
                    sp[:, :3], tile_phys, tile_flgs, has_prompt=0.0, runner=onnx_runner, tta_folds=1, max_pts=45000,
                )
                sem_t = tile_omni['sem9_probs']
                pr_t = np.argmax(sem_t, axis=-1)
                is_nontree_tile = (pr_t >= 4) | (sem_t[:, 4:9].sum(axis=-1) > 0.45)
                p_gnd_clean = np.where(
                    is_nontree_tile,
                    0.0,
                    sem_t[:, 0] * np.where(sem_t[:, 3] > 0.55, 0.25, 1.0),
                )
            dtm_tile = invert_bare_earth_v11(
                pts_tile_uv,
                sp[:, 3],
                half_xy_m=tile_half,
                dxy=float(dxy),
                is_last_or_single=is_last,
                valid_ground_mask=~is_nontree_tile,
                p_ground=p_gnd_clean,
            )
            in_core = (sp[:, 0] >= cx0) & (sp[:, 0] < cx1) & (sp[:, 1] >= cy0) & (sp[:, 1] < cy1)
            if in_core.any():
                gz_core, _, _ = eval_dtm_at_uv(
                    dtm_tile, sp[in_core, 0] - tx, sp[in_core, 1] - ty, respect_domain=False,
                )
                rej_fn = extract_rejected_structures_v14 if is_omni_v14 else extract_rejected_structures_v13
                rej_tile = rej_fn(
                    sp[in_core, :3], sem_t[in_core], dtm_gz=gz_core, min_pts=20, cluster_radius_m=3.5,
                )
                for rs in rej_tile:
                    rs['tile_id'] = tile['tile_id']
                    all_rejected_structures.append(rs)
        else:
            dtm_tile = invert_bare_earth_v11(
                pts_tile_uv,
                sp[:, 3],
                half_xy_m=tile_half,
                dxy=float(dxy),
                is_last_or_single=is_last,
            )

        col_lo = max(0, int(math.floor((cx0 - xmin) / dxy_raster)))
        col_hi = min(nx_r, int(math.ceil((cx1 - xmin) / dxy_raster)))
        row_lo = max(0, int(math.floor((ymax - cy1) / dxy_raster)))
        row_hi = min(ny_r, int(math.ceil((ymax - cy0) / dxy_raster)))
        if col_hi > col_lo and row_hi > row_lo:
            cols = np.arange(col_lo, col_hi, dtype=np.float64)
            rows = np.arange(row_lo, row_hi, dtype=np.float64)
            gx_c = xmin + (cols + 0.5) * dxy_raster
            gy_r = ymax - (rows + 0.5) * dxy_raster
            gxx, gyy = np.meshgrid(gx_c, gy_r)
            gz_sub, sig_sub, _ = eval_dtm_at_uv(
                dtm_tile,
                (gxx - tx).ravel(),
                (gyy - ty).ravel(),
                respect_domain=False,
            )
            gz_sub_g = gz_sub.reshape(gxx.shape).astype(np.float32)
            sig_sub_g = sig_sub.reshape(gxx.shape).astype(np.float32)

            veg_m = (sp[:, 3] != 2) & (~is_nontree_tile) & (sp[:, 0] >= cx0) & (sp[:, 0] < cx1) & (sp[:, 1] >= cy0) & (sp[:, 1] < cy1)
            ztop_sub = np.full(gxx.shape, np.nan, dtype=np.float32)
            if veg_m.any():
                vx, vy, vz = sp[veg_m, 0], sp[veg_m, 1], sp[veg_m, 2]
                vc = np.floor((vx - xmin) / dxy_raster).astype(np.int32) - col_lo
                vr = np.floor((ymax - vy) / dxy_raster).astype(np.int32) - row_lo
                ok_v = (vc >= 0) & (vc < (col_hi - col_lo)) & (vr >= 0) & (vr < (row_hi - row_lo))
                if ok_v.any():
                    z_acc = np.full(gxx.shape, -np.inf, dtype=np.float32)
                    np.maximum.at(z_acc, (vr[ok_v], vc[ok_v]), vz[ok_v].astype(np.float32))
                    ztop_sub = np.where(np.isfinite(z_acc), z_acc, np.nan)
            chm_sub = np.where(np.isfinite(ztop_sub) & np.isfinite(gz_sub_g), np.maximum(0.0, ztop_sub - gz_sub_g), np.nan)

            dtm_mosaic[row_lo:row_hi, col_lo:col_hi] = gz_sub_g
            sig_mosaic[row_lo:row_hi, col_lo:col_hi] = sig_sub_g
            chm_mosaic[row_lo:row_hi, col_lo:col_hi] = chm_sub

        if user_apices is not None:
            apices = _match_user_apices_in_tile(user_apices, sp[:, :3], sp[:, 3], tile['core_bounds'])
        else:
            veg_ok = ~is_nontree_tile
            sp_veg = sp[veg_ok] if int(veg_ok.sum()) >= 16 else sp
            apices = detect_candidate_apices(
                sp_veg[:, :3],
                sp_veg[:, 3],
                np.array([tx, ty], dtype=np.float64),
                r_eye,
                dtm_tile,
                core_bounds=tile['core_bounds'],
                max_trees=max_trees_per_tile,
                min_apex_sep_m=min_apex_sep_m,
                min_height_m=min_height_m,
            )
            if is_omni and tile_omni is not None:
                if is_omni_v14:
                    sem_t = tile_omni['sem10_probs']
                    if str(detect).lower() in ('panoptic', 'auto', 'blind-3d'):
                        pan_res = cluster_panoptic_lite_v14(
                            sp[:, :3], sem_t, tile_omni['seed_prob'],
                            tile_omni['center_off_xyz'], tile_omni['emb16'],
                        )
                        for cl in pan_res['clusters']:
                            ax_c, ay_c, az_c = cl['apex_xyz']
                            if not (cx0 <= ax_c < cx1 and cy0 <= ay_c < cy1):
                                continue
                            gz_c, _, _ = eval_dtm_at_uv(dtm_tile, ax_c - tx, ay_c - ty, respect_domain=False)
                            if (az_c - float(gz_c[0])) < float(min_height_m):
                                continue
                            if any(math.hypot(ax_c - float(a['x_m']), ay_c - float(a['y_m'])) < float(min_apex_sep_m) for a in apices):
                                continue
                            apices.append({'x_m': ax_c, 'y_m': ay_c, 'z_apex_m': az_c})
                    gz_tile_all, _, _ = eval_dtm_at_uv(
                        dtm_tile, sp[:, 0] - tx, sp[:, 1] - ty, respect_domain=False,
                    )
                    ver = verify_tallest_tree_v15(
                        sp[:, :3],
                        sem_t,
                        dtm_gz=gz_tile_all,
                        candidate_apices=apices,
                        min_height_m=min_height_m,
                        num_returns=sp[:, 4],
                        enable_noise_veto=False,
                        enable_spire_guard=enable_spire_guard,
                    )
                    apices = ver['verified_apices'][:int(max_trees_per_tile)]
                else:
                    sem9_t = tile_omni['sem9_probs']
                    if str(detect).lower() in ('panoptic', 'auto', 'blind-3d'):
                        pan_res = cluster_panoptic_lite_v13(
                            sp[:, :3], sem9_t, tile_omni['seed_prob'],
                            tile_omni['center_off_xyz'], tile_omni['emb16'],
                        )
                        for cl in pan_res['clusters']:
                            ax_c, ay_c, az_c = cl['apex_xyz']
                            if not (cx0 <= ax_c < cx1 and cy0 <= ay_c < cy1):
                                continue
                            gz_c, _, _ = eval_dtm_at_uv(dtm_tile, ax_c - tx, ay_c - ty, respect_domain=False)
                            if (az_c - float(gz_c[0])) < float(min_height_m):
                                continue
                            if any(math.hypot(ax_c - float(a['x_m']), ay_c - float(a['y_m'])) < float(min_apex_sep_m) for a in apices):
                                continue
                            apices.append({'x_m': ax_c, 'y_m': ay_c, 'z_apex_m': az_c})
                    # Hard vegetation check around every apex so structures can never slip into tallest trees
                    filtered_apices = []
                    for ap_c in apices:
                        dx2 = (sp[:, 0] - float(ap_c['x_m'])) ** 2 + (sp[:, 1] - float(ap_c['y_m'])) ** 2
                        near_ap = (dx2 <= 6.25) & (sp[:, 2] >= float(ap_c['z_apex_m']) - 6.0)
                        if int(near_ap.sum()) >= 6:
                            nt_frac = float(is_nontree_tile[near_ap].mean())
                            veg_prob = float((sem9_t[near_ap, 1] + sem9_t[near_ap, 2]).mean())
                            if nt_frac >= 0.45 and veg_prob < 0.35:
                                continue
                        filtered_apices.append(ap_c)
                    apices = filtered_apices[:int(max_trees_per_tile)]

        if not apices:
            continue

        z_min = float(np.percentile(sp[:, 2], 1.0))
        tile_results: list[dict[str, Any]] = []
        tile_hyps: list[list[dict[str, Any]]] = []
        crop_r = float(crop_half_xy_m)

        for ap in apices:
            ax, ay, az = float(ap['x_m']), float(ap['y_m']), float(ap['z_apex_m'])
            rays_crop = _slice_rays_bbox(rays_tile, ax, ay, crop_r + 2.0)
            if len(rays_crop['points']) < 15:
                continue
            sp_c = rays_crop['points']
            up_en = _estimate_upslope_en(sp_c[:, :3], sp_c[:, 3], np.array([ax, ay], dtype=np.float64))
            _, r_uv = build_local_rotation((ax, ay), up_en)
            ext_nbs = []
            for other in apices:
                if other is ap:
                    continue
                dxy_en = np.array([float(other['x_m']) - ax, float(other['y_m']) - ay], dtype=np.float64)
                if float(np.linalg.norm(dxy_en)) <= crop_r - 1.0:
                    ouv = dxy_en @ r_uv
                    ext_nbs.append({'u_m': float(ouv[0]), 'v_m': float(ouv[1]), 'z_apex_m': float(other['z_apex_m'])})

            tree_preds = precomputed_ptv3
            if tree_preds is None and onnx_runner is not None and onnx_runner.available and len(sp_c) >= 64:
                tree_preds = _predict_crop_onnx(onnx_runner, rays_crop, (ax, ay, az), tta_folds=tta_folds)

            n_ep_tree = 1
            if extra_tile_rays:
                ep_crops = [rays_crop]
                for er_tile in extra_tile_rays:
                    rc_e = _slice_rays_bbox(er_tile, ax, ay, crop_r + 2.0)
                    if len(rc_e['points']) >= 15:
                        ep_crops.append(rc_e)
                if len(ep_crops) >= 2:
                    if is_omni:
                        ep_in = [
                            {'points': rc['points'], 'intensity': rc.get('intensity_pct', np.full(len(rc['points']), 0.5)), 'epoch': f'ep{k_e}'}
                            for k_e, rc in enumerate(ep_crops)
                        ]
                        me_fn = trace_multiepoch_pair_v14 if is_omni_v14 else trace_multiepoch_pair_v13
                        res_i = me_fn(
                            ep_in, (ax, ay), up_en, az,
                            half_xy_m=crop_r, dxy=float(dxy), dz=float(dz), use_c99=True,
                            omni_preds_primary=tree_preds, conformal_cqr=cqr_cal, apply_tip_bias=apply_tip_bias,
                        )
                    else:
                        j_pack = build_joint_multiepoch_volume_v12(
                            ep_crops, (ax, ay), up_en, az,
                            half_xy_m=crop_r, dxy=float(dxy), dz=float(dz), use_c99=True,
                        )
                        res_i = trace_stem_v12(
                            j_pack['vol'],
                            j_pack['rays'],
                            pass_vols=j_pack['pass_vols'],
                            dtm_res=j_pack['dtm_res'],
                            ptv3_preds=tree_preds,
                            conformal_cqr=cqr_cal,
                            external_neighbors=ext_nbs,
                            apply_tip_bias=apply_tip_bias,
                            use_c99=True,
                            k_hyps=16,
                            top_save_hyps=6,
                        )
                    n_ep_tree = len(ep_crops)
                else:
                    vol_i, pv_i = build_conical_beer_lambert_v11(
                        rays_crop, (ax, ay), up_en, az, z_min,
                        half_xy_m=crop_r, dxy=float(dxy), dz=float(dz), use_c99=True,
                    )
                    tr_fn = trace_stem_v14 if is_omni_v14 else (trace_stem_v13 if is_omni else trace_stem_v12)
                    tr_kw = {'omni_preds': tree_preds} if is_omni else {'ptv3_preds': tree_preds}
                    res_i = tr_fn(
                        vol_i, rays_crop, pass_vols=pv_i, conformal_cqr=cqr_cal,
                        external_neighbors=ext_nbs, apply_tip_bias=apply_tip_bias, use_c99=True,
                        k_hyps=16, top_save_hyps=6, **tr_kw,
                    )
            else:
                vol_i, pv_i = build_conical_beer_lambert_v11(
                    rays_crop,
                    (ax, ay),
                    up_en,
                    az,
                    z_min,
                    half_xy_m=crop_r,
                    dxy=float(dxy),
                    dz=float(dz),
                    use_c99=True,
                )
                if is_omni_v14:
                    res_i = trace_stem_v14(
                        vol_i,
                        rays_crop,
                        pass_vols=pv_i,
                        omni_preds=tree_preds,
                        conformal_cqr=cqr_cal,
                        external_neighbors=ext_nbs,
                        apply_tip_bias=apply_tip_bias,
                        use_c99=True,
                        k_hyps=16,
                        top_save_hyps=6,
                    )
                elif is_omni:
                    res_i = trace_stem_v13(
                        vol_i,
                        rays_crop,
                        pass_vols=pv_i,
                        omni_preds=tree_preds,
                        conformal_cqr=cqr_cal,
                        external_neighbors=ext_nbs,
                        apply_tip_bias=apply_tip_bias,
                        use_c99=True,
                        k_hyps=16,
                        top_save_hyps=6,
                    )
                else:
                    res_i = trace_stem_v12(
                        vol_i,
                        rays_crop,
                        pass_vols=pv_i,
                        ptv3_preds=tree_preds,
                        conformal_cqr=cqr_cal,
                        external_neighbors=ext_nbs,
                        apply_tip_bias=apply_tip_bias,
                        use_c99=True,
                        k_hyps=16,
                        top_save_hyps=6,
                    )
            res_i.pop('_dtm_res', None)
            global_tree_idx += 1
            res_i['tree_id'] = str(ap.get('tree_id') or f'tree_{global_tree_idx:04d}')
            res_i['tile_id'] = tile['tile_id']
            res_i['n_epochs'] = int(n_ep_tree)
            res_i['crown_hull_xy'] = _build_crown_hull_xy(sp_c, ax, ay, float(res_i['root_gz_m']), float(res_i['height_m']))
            res_i['spire_guard_rescued'] = bool(ap.get('spire_guard_rescued', False))
            _enrich_tree_v3_traits(res_i, sp_c, tree_preds, (ax, ay), az)
            tile_results.append(res_i)
            tile_hyps.append(res_i['top_k_hypotheses'])

        if tile_results:
            sol = solve_tile_mutual_exclusion_v11(tile_hyps)
            total_graph_conflicts += int(sol['n_conflicts_resolved'])
            for i, (res_i, k_sel) in enumerate(zip(tile_results, sol['selected_indices'])):
                rec = dict(res_i)
                changed = bool(k_sel != sol['greedy_indices'][i])
                if changed and res_i['top_k_hypotheses']:
                    ch = res_i['top_k_hypotheses'][k_sel]
                    h_new = float(ch['h_corr_m'])
                    rec['height_m'] = round(h_new, 4)
                    rec['height_raw_m'] = round(float(ch['h_raw_m']), 4)
                    rec['posterior_height_mean_m'] = round(h_new, 2)
                    rec['posterior_height_mean_raw_m'] = round(float(ch['h_raw_m']), 2)
                    rec['posterior_height_map_m'] = round(h_new, 2)
                    rec['posterior_height_median_m'] = round(h_new, 2)
                    rec['root_xy'] = [round(float(ch['x_root']), 3), round(float(ch['y_root']), 3)]
                    rec['root_uv'] = [round(float(ch['u_root']), 3), round(float(ch['v_root']), 3)]
                    rec['root_gz_m'] = round(float(ch['gz_m']), 3)
                    rec['sigma_dtm_m'] = round(float(ch['sig_dtm_m']), 4)
                    rec['slope_deg'] = round(float(ch['slope_deg']), 2)
                    rec['sigma_phys_m'] = round(float(ch['sigma_phys_m']), 4)
                    rec['lean_m'] = round(math.hypot(float(ch['u_root']), float(ch['v_root'])), 3)
                    rec['lean_deg'] = round(math.degrees(math.atan2(rec['lean_m'], max(float(ch['h_raw_m']), 5.0))), 2)
                    rec['traced_curve_xyz'] = ch['curve_xyz']
                    rec['traced_curve_uvz'] = ch['curve_uvz']
                    if cqr_cal is not None:
                        if is_omni_v14:
                            ci_lo, ci_hi, ciw = apply_normalized_cqr_v14(
                                h_new,
                                float(ch['sigma_phys_m']),
                                cqr_cal,
                                slope_deg=float(ch['slope_deg']),
                                lower_bole_vis_frac=float(rec.get('lower_bole_vis_frac', 0.5)),
                            )
                        elif is_omni:
                            ci_lo, ci_hi, ciw = apply_normalized_cqr_v13(
                                h_new,
                                float(ch['sigma_phys_m']),
                                cqr_cal,
                                slope_deg=float(ch['slope_deg']),
                                lower_bole_vis_frac=float(rec.get('lower_bole_vis_frac', 0.5)),
                            )
                        else:
                            ci_lo, ci_hi, ciw = apply_normalized_cqr_v11(
                                h_new - float(ch['sigma_phys_m']),
                                h_new,
                                h_new + float(ch['sigma_phys_m']),
                                float(ch['sigma_phys_m']),
                                cqr_cal,
                                slope_deg=float(ch['slope_deg']),
                            )
                        rec['posterior_height_ci95_m'] = [round(float(ci_lo), 2), round(float(ci_hi), 2)]
                        rec['posterior_height_ci95_width_m'] = round(float(ciw), 2)
                    if '_v3_bio_ctx' in rec:
                        rec.update(estimate_dbh_and_biomass_v15(h_new, **rec['_v3_bio_ctx']))
                rec.pop('_v3_bio_ctx', None)
                rec['changed_by_graph'] = changed
                all_trees.append(rec)

        if progress:
            print(f"[stemtrace] tile {ti + 1}/{len(tiles)} ({tile['tile_id']}): {len(tile_results)} trees", flush=True)

    all_rejected_structures.sort(key=lambda d: (-float(d.get('height_m', 0.0)), -int(d.get('n_points', 0))))
    return {
        'pc': pc,
        'trees': all_trees,
        'rejected_structures': all_rejected_structures,
        'n_tiles': len(tiles),
        'total_graph_conflicts': total_graph_conflicts,
        'noise_veto_flagged_pts': int(total_noise_veto_pts),
        'noise_veto_reasons': sorted(noise_veto_reasons),
        'streaming_used': bool(use_streaming),
        'dtm_mosaic': dtm_mosaic,
        'sig_mosaic': sig_mosaic,
        'chm_mosaic': chm_mosaic,
        'dxy_raster': dxy_raster,
    }


def _fuse_epoch_tree_lists(
    base_trees: list[dict[str, Any]],
    extra_epoch_runs: list[list[dict[str, Any]]],
    *,
    cqr_cal: dict[str, Any] | None = None,
    match_radius_m: float = 3.0,
    use_v13_fisher: bool = False,
    use_v14_fisher: bool = False,
) -> list[dict[str, Any]]:
    """Fuse additional epoch detections into primary trees via inverse-variance Fisher fusion."""
    if not extra_epoch_runs:
        return base_trees

    fused_list: list[dict[str, Any]] = []
    for rec in base_trees:
        ax, ay = rec.get('apex_xy', [0.0, 0.0])
        tid = rec.get('tree_id')
        ep_preds = [{
            'height_m': float(rec['height_m']),
            'sigma_phys_m': float(rec.get('sigma_phys_m', 0.8)),
            'ci_lo': float(rec['posterior_height_ci95_m'][0]),
            'ci_hi': float(rec['posterior_height_ci95_m'][1]),
        }]
        for ep_trees in extra_epoch_runs:
            best_m = None
            best_d = match_radius_m
            for cand in ep_trees:
                if tid and cand.get('tree_id') == tid:
                    best_m = cand
                    break
                cx, cy = cand.get('apex_xy', [0.0, 0.0])
                dist = math.hypot(float(cx) - float(ax), float(cy) - float(ay))
                if dist <= best_d:
                    best_d = dist
                    best_m = cand
            if best_m is not None:
                ep_preds.append({
                    'height_m': float(best_m['height_m']),
                    'sigma_phys_m': float(best_m.get('sigma_phys_m', 0.8)),
                    'ci_lo': float(best_m['posterior_height_ci95_m'][0]),
                    'ci_hi': float(best_m['posterior_height_ci95_m'][1]),
                })

        out = dict(rec)
        if len(ep_preds) >= 2:
            if use_v14_fisher:
                fres = fuse_multiepoch_fisher_v14(
                    ep_preds,
                    cqr_cal=cqr_cal,
                    slope_deg=float(rec.get('slope_deg', 0.0)),
                    lower_bole_vis_frac=float(rec.get('lower_bole_vis_frac', 0.5)),
                )
            elif use_v13_fisher:
                fres = fuse_multiepoch_fisher_v13(
                    ep_preds,
                    cqr_cal=cqr_cal,
                    slope_deg=float(rec.get('slope_deg', 0.0)),
                    lower_bole_vis_frac=float(rec.get('lower_bole_vis_frac', 0.5)),
                )
            else:
                fres = fuse_multiepoch_fisher_v11(
                    ep_preds,
                    cqr_cal=cqr_cal,
                    slope_deg=float(rec.get('slope_deg', 0.0)),
                )
            out['height_m'] = round(float(fres['height_m']), 4)
            out['posterior_height_mean_m'] = round(float(fres['height_m']), 2)
            out['posterior_height_ci95_m'] = [round(float(fres['ci_lo']), 2), round(float(fres['ci_hi']), 2)]
            out['posterior_height_ci95_width_m'] = round(float(fres['ciw_m']), 2)
            out['sigma_phys_m'] = round(float(fres['sigma_fused_m']), 4)
            out['n_epochs'] = int(fres['n_epochs'])
        else:
            out['n_epochs'] = 1
        fused_list.append(out)
    return fused_list


def _resolve_device(device: str) -> str:
    d = str(device).strip().lower()
    if d == 'auto':
        if torch_available():
            import torch
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return 'cpu'
    if d in ('cpu', 'cuda'):
        return d
    raise ValueError(f'Unsupported device: {device} (expected cpu, cuda, or auto)')


def _resolve_onnx_and_mode(
    *,
    model: str,
    mode: str | None,
    backend: str,
    onnx_path: str | Path | None,
    weights: str | Path | None,
    ptv3_ckpt: str | Path | None,
    eff_device: str,
) -> tuple[SylvaPTv3OnnxRunner | SylvaOmniLiteOnnxRunner | SylvaOmniLiteV14OnnxRunner | SylvaOmniLiteV15OnnxRunner | None, str]:
    """Resolve CPU/CUDA execution mode and instantiate `SylvaOmniLiteV15OnnxRunner`, `SylvaOmniLiteV14OnnxRunner`, `SylvaOmniLiteOnnxRunner`, or `SylvaPTv3OnnxRunner`."""
    eff_mode = (mode or model or 'auto').strip().lower()
    if (weights is not None and str(weights).strip().lower() == 'none') or eff_mode == 'physics':
        return None, 'physics'

    legacy_ckpt = weights or ptv3_ckpt
    if legacy_ckpt is not None and not str(legacy_ckpt).lower().endswith('.onnx'):
        run_neural_inference_if_requested(legacy_ckpt, device=eff_device)
        return None, 'pytorch-legacy'

    cand_onnx: Path | None = None
    explicit = onnx_path is not None or (legacy_ckpt is not None and str(legacy_ckpt).lower().endswith('.onnx'))
    if onnx_path is not None:
        cand_onnx = Path(onnx_path)
    elif legacy_ckpt is not None and str(legacy_ckpt).lower().endswith('.onnx'):
        cand_onnx = Path(legacy_ckpt)
    elif eff_mode == 'sylva-omni-v3' and backend in ('auto', 'onnx', 'cpu'):
        cand_onnx = default_lite_v15_onnx_path()
    elif eff_mode == 'sylva-omni-v2' and backend in ('auto', 'onnx', 'cpu'):
        cand_onnx = default_lite_v14_onnx_path()
    elif eff_mode in ('omni', 'sylva-omni-lite') and backend in ('auto', 'onnx', 'cpu'):
        v13_p = default_lite_v13_onnx_path()
        v14_p = default_lite_v14_onnx_path()
        cand_onnx = v13_p if v13_p.exists() else v14_p
    elif eff_mode in ('auto', 'neural') and backend in ('auto', 'onnx', 'cpu'):
        v15_p = default_lite_v15_onnx_path()
        v14_p = default_lite_v14_onnx_path()
        v13_p = default_lite_v13_onnx_path()
        v12_p = default_lite_onnx_path()
        cand_onnx = (
            v15_p if v15_p.exists() else (
                v14_p if v14_p.exists() else (v13_p if v13_p.exists() else v12_p)
            )
        )
    elif eff_mode == 'sylva-lite' and backend in ('auto', 'onnx', 'cpu'):
        v12_p = default_lite_onnx_path()
        v13_p = default_lite_v13_onnx_path()
        v14_p = default_lite_v14_onnx_path()
        cand_onnx = v12_p if v12_p.exists() else (v13_p if v13_p.exists() else v14_p)

    if cand_onnx is not None:
        try:
            import onnxruntime as ort  # noqa: F401
            has_ort = True
        except ImportError:
            has_ort = False
        explicit_modes = ('neural', 'sylva-lite', 'sylva-omni-lite', 'sylva-omni-v2', 'sylva-omni-v3', 'omni')
        if not cand_onnx.exists() or not has_ort:
            if eff_mode in explicit_modes or explicit:
                if not cand_onnx.exists():
                    raise FileNotFoundError(f'Requested neural ONNX model missing: {cand_onnx}')
                raise RuntimeError('onnxruntime is required for neural/sylva-lite/sylva-omni-lite/sylva-omni-v2/sylva-omni-v3 inference mode')
            return None, 'physics'
        prov = ['CPUExecutionProvider'] if eff_device == 'cpu' or backend == 'cpu' else None
        probe_sess = ort.InferenceSession(str(cand_onnx), providers=prov or ['CPUExecutionProvider'])
        in_names = [inp.name for inp in probe_sess.get_inputs()]
        out_names = [o.name for o in probe_sess.get_outputs()]
        if all(k in out_names for k in ('species_logits', 'dbh_pred', 'crown_pred')):
            runner_v15 = SylvaOmniLiteV15OnnxRunner(cand_onnx, providers=prov, fallback_to_v14=False)
            return runner_v15, 'sylva-omni-v3-onnx'
        if 'sem10_logits' in out_names or 'geo_ms0' in in_names:
            runner_v14 = SylvaOmniLiteV14OnnxRunner(cand_onnx, providers=prov)
            return runner_v14, 'sylva-omni-v2-onnx'
        if len(out_names) >= 11:
            runner = SylvaOmniLiteOnnxRunner(cand_onnx, providers=prov)
            return runner, 'sylva-omni-lite-onnx'
        runner_v12 = SylvaPTv3OnnxRunner(cand_onnx, providers=prov)
        if runner_v12.available:
            return runner_v12, 'sylva-lite-onnx'
        if eff_mode in explicit_modes or explicit:
            raise RuntimeError(f'Failed to initialize ONNX Runtime session from {cand_onnx}')

    return None, 'physics'


def run_pipeline(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    apices_path: str | Path | None = None,
    candidates_path: str | Path | None = None,
    epochs: list[str | Path] | None = None,
    crs: str | int | None = None,
    cqr_path: str | Path | None = None,
    model: str = 'auto',
    mode: str | None = None,
    backend: str = 'auto',
    onnx_path: str | Path | None = None,
    tta_folds: int = 1,
    detect: str = 'chm',
    joint_volume: bool = False,
    ptv3_ckpt: str | Path | None = None,
    weights: str | Path | None = None,
    ptv3_preds_path: str | Path | None = None,
    device: str = 'cpu',
    formats: str | list[str] | tuple[str, ...] | None = None,
    tile_size_m: float = 60.0,
    buffer_m: float = 16.0,
    crop_half_xy_m: float = 20.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    min_height_m: float = 10.0,
    min_apex_sep_m: float = 2.6,
    max_trees_per_tile: int = 64,
    apply_tip_bias: bool = True,
    streaming_threshold: int = 2_000_000,
    workers: int = 1,
    enable_noise_veto: bool = True,
    enable_spire_guard: bool = True,
    progress: bool = False,
) -> dict[str, Any]:
    """Run full buffered-tile bare-earth DTM + SylvaPTv3 ONNX/physics stem tomography + optional multi-epoch fusion."""
    t0 = time.perf_counter()
    del workers
    eff_device = _resolve_device(device)
    eff_cand = candidates_path or apices_path

    onnx_runner, mode_used = _resolve_onnx_and_mode(
        model=model,
        mode=mode,
        backend=backend,
        onnx_path=onnx_path,
        weights=weights,
        ptv3_ckpt=ptv3_ckpt,
        eff_device=eff_device,
    )
    if cqr_path is None:
        v14_cqr = default_cqr_v14_json_path()
        v13_cqr = default_cqr_v13_json_path()
        v12_cqr = default_cqr_json_path()
        if mode_used in ('sylva-omni-v3-onnx', 'sylva-omni-v2-onnx') and v14_cqr.exists():
            shipped_cqr = v14_cqr
        elif mode_used in ('sylva-omni-v3-onnx', 'sylva-omni-v2-onnx', 'sylva-omni-lite-onnx') and v13_cqr.exists():
            shipped_cqr = v13_cqr
        else:
            shipped_cqr = v12_cqr
        cqr_cal = load_cqr_calibration(shipped_cqr) if shipped_cqr.exists() else None
    elif str(cqr_path).strip().lower() == 'none':
        cqr_cal = None
    else:
        cqr_cal = load_cqr_calibration(cqr_path)

    precomputed_ptv3 = load_precomputed_ptv3_preds(ptv3_preds_path) if ptv3_preds_path else None

    if formats is None:
        fmt_set = set(ALL_OUTPUT_FORMATS)
    elif isinstance(formats, str):
        fmt_set = {f.strip().lower() for f in formats.split(',') if f.strip()}
    else:
        fmt_set = {str(f).strip().lower() for f in formats if str(f).strip()}

    use_joint = bool(joint_volume and epochs)
    primary = _trace_single_point_cloud(
        input_path,
        candidates_path=eff_cand,
        crs=crs,
        cqr_cal=cqr_cal,
        precomputed_ptv3=precomputed_ptv3,
        onnx_runner=onnx_runner,
        tta_folds=tta_folds,
        detect=detect,
        extra_epochs=epochs if use_joint else None,
        joint_volume=use_joint,
        streaming_threshold=streaming_threshold,
        tile_size_m=tile_size_m,
        buffer_m=buffer_m,
        crop_half_xy_m=crop_half_xy_m,
        dxy=dxy,
        dz=dz,
        min_height_m=min_height_m,
        min_apex_sep_m=min_apex_sep_m,
        max_trees_per_tile=max_trees_per_tile,
        apply_tip_bias=apply_tip_bias,
        enable_noise_veto=enable_noise_veto,
        enable_spire_guard=enable_spire_guard,
        progress=progress,
    )

    pc = primary['pc']
    extra_runs: list[list[dict[str, Any]]] = []
    if epochs and not use_joint:
        for ep_path in epochs:
            ep_res = _trace_single_point_cloud(
                ep_path,
                candidates_path=eff_cand,
                crs=crs or pc['epsg'] or pc['crs_wkt'],
                cqr_cal=cqr_cal,
                precomputed_ptv3=precomputed_ptv3,
                onnx_runner=onnx_runner,
                tta_folds=tta_folds,
                detect=detect,
                streaming_threshold=streaming_threshold,
                tile_size_m=tile_size_m,
                buffer_m=buffer_m,
                crop_half_xy_m=crop_half_xy_m,
                dxy=dxy,
                dz=dz,
                min_height_m=min_height_m,
                min_apex_sep_m=min_apex_sep_m,
                max_trees_per_tile=max_trees_per_tile,
                apply_tip_bias=apply_tip_bias,
                enable_noise_veto=enable_noise_veto,
                enable_spire_guard=enable_spire_guard,
                progress=progress,
            )
            extra_runs.append(ep_res['trees'])

    all_trees = (
        primary['trees']
        if use_joint
        else _fuse_epoch_tree_lists(
            primary['trees'], extra_runs, cqr_cal=cqr_cal,
            use_v13_fisher=(mode_used == 'sylva-omni-lite-onnx'),
            use_v14_fisher=(mode_used in ('sylva-omni-v2-onnx', 'sylva-omni-v3-onnx')),
        )
    )
    all_trees.sort(key=lambda r: (-float(r['height_m']), str(r.get('tree_id', ''))))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    outputs_written: dict[str, Any] = {}
    xmin, ymin, xmax, ymax = pc['bounds_xy']

    if 'parquet' in fmt_set:
        pq_path = write_parquet(out_path / 'trees.parquet', all_trees, crs_wkt=pc['crs_wkt'], epsg=pc['epsg'])
        outputs_written['parquet'] = str(pq_path)
    if 'gpkg' in fmt_set:
        gpkg_path = write_geopackage(out_path / 'trees.gpkg', all_trees, crs_wkt=pc['crs_wkt'], epsg=pc['epsg'])
        outputs_written['gpkg'] = str(gpkg_path)
    if 'geojson' in fmt_set:
        gj_path = write_geojson(out_path / 'trees.geojson', all_trees, crs_wkt=pc['crs_wkt'], epsg=pc['epsg'])
        gj_legacy = write_geojson(out_path / 'trees_wgs84.geojson', all_trees, crs_wkt=pc['crs_wkt'], epsg=pc['epsg'])
        stems_gj = write_stems_3d_geojson(out_path / 'stems_3d.geojson', all_trees, crs_wkt=pc['crs_wkt'], epsg=pc['epsg'])
        outputs_written['trees_geojson'] = str(gj_path)
        outputs_written['geojson'] = str(gj_legacy)
        outputs_written['stems_3d_geojson'] = str(stems_gj)
        rej_structs = primary.get('rejected_structures', [])
        if mode_used in ('sylva-omni-v3-onnx', 'sylva-omni-v2-onnx', 'sylva-omni-lite-onnx') or rej_structs:
            rej_gj = write_rejected_structures_geojson(
                out_path / 'rejected_structures.geojson', rej_structs, crs_wkt=pc['crs_wkt'], epsg=pc['epsg'],
            )
            outputs_written['rejected_structures_geojson'] = str(rej_gj)
    if 'ply' in fmt_set:
        ply_path = write_stems_3d_ply(out_path / 'stems_3d.ply', all_trees)
        outputs_written['stems_3d_ply'] = str(ply_path)
    if 'csv' in fmt_set:
        csv_path = write_csv(out_path / 'trees.csv', all_trees, crs_wkt=pc['crs_wkt'], epsg=pc['epsg'])
        outputs_written['csv'] = str(csv_path)
    if 'geotiff' in fmt_set:
        tifs = write_geotiffs(
            out_path,
            chm_grid=primary['chm_mosaic'],
            dtm_grid=primary['dtm_mosaic'],
            dtm_sigma_grid=primary['sig_mosaic'],
            xmin=xmin,
            ymax=ymax,
            dxy=primary['dxy_raster'],
            crs_wkt=pc['crs_wkt'],
            epsg=pc['epsg'],
        )
        outputs_written['chm_tif'] = str(tifs['chm.tif'])
        outputs_written['dtm_tif'] = str(tifs['dtm.tif'])
        outputs_written['dtm_sigma_tif'] = str(tifs['dtm_sigma.tif'])

    rej_structs = primary.get('rejected_structures', [])
    elapsed_s = time.perf_counter() - t0
    if 'html' in fmt_set:
        qa_path = write_qa_html(
            out_path / 'qa_report.html',
            all_trees,
            source_name=Path(input_path).name,
            runtime_s=elapsed_s,
            n_tiles=primary['n_tiles'],
            chm_grid=primary['chm_mosaic'],
            bounds_xy=pc['bounds_xy'],
            cqr_used=(cqr_cal is not None),
            rejected_structures=rej_structs,
        )
        qc_path = write_qa_html(
            out_path / 'qc_report.html',
            all_trees,
            source_name=Path(input_path).name,
            runtime_s=elapsed_s,
            n_tiles=primary['n_tiles'],
            chm_grid=primary['chm_mosaic'],
            bounds_xy=pc['bounds_xy'],
            cqr_used=(cqr_cal is not None),
            rejected_structures=rej_structs,
        )
        outputs_written['qa_html'] = str(qa_path)
        outputs_written['qc_html'] = str(qc_path)

    tallest_rec = None
    if all_trees:
        t0_top = all_trees[0]
        tallest_rec = {
            'tree_id': str(t0_top.get('tree_id', '')),
            'height_m': float(t0_top['height_m']),
            'h_mid_m': float(t0_top.get('h_mid_m', t0_top['height_m'])),
            'h_high_m': float(t0_top.get('h_high_m', t0_top.get('h_high_side_m', t0_top['height_m']))),
            'h_low_m': float(t0_top.get('h_low_m', t0_top.get('h_low_side_m', t0_top['height_m']))),
            'stem_length_3d_m': float(t0_top.get('stem_length_3d_m', t0_top.get('traced_stem_arc_length_m', t0_top['height_m']))),
            'ci95_m': list(t0_top.get('posterior_height_ci95_m', [0.0, 0.0])),
            'ci95_width_m': float(t0_top.get('posterior_height_ci95_width_m', 0.0)),
            'sigma_phys_m': float(t0_top.get('sigma_phys_m', 0.0)),
            'mondrian_stratum': str(t0_top.get('mondrian_stratum', '')),
            'slope_deg': float(t0_top.get('slope_deg', 0.0)),
            'lean_deg': float(t0_top.get('lean_deg', 0.0)),
            'apex_xyz': [float(t0_top['apex_xy'][0]), float(t0_top['apex_xy'][1]), float(t0_top['apex_z'])],
            'root_xyz': [float(t0_top['root_xy'][0]), float(t0_top['root_xy'][1]), float(t0_top['root_gz_m'])],
            'verdict': str(t0_top.get('verdict', t0_top.get('tomography_verdict', 'unknown'))),
            'panoptic_used': bool(t0_top.get('panoptic_used', False)),
            'species_class': str(t0_top.get('species_class', 'unknown')),
            'species_prob_conifer': float(t0_top.get('species_prob_conifer', 0.5)),
            'species_prob_broadleaf': float(t0_top.get('species_prob_broadleaf', 0.5)),
            'dbh_cm': float(t0_top.get('dbh_cm', 0.0)),
            'dbh_ci95_cm': list(t0_top.get('dbh_ci95_cm', [0.0, 0.0])),
            'dbh_source': str(t0_top.get('dbh_source', 'allometry')),
            'crown_eq_diam_m': float(t0_top.get('crown_eq_diam_m', 0.0)),
            'crown_area_m2': float(t0_top.get('crown_area_m2', 0.0)),
            'crown_volume_m3': float(t0_top.get('crown_volume_m3', 0.0)),
            'crown_base_height_m': float(t0_top.get('crown_base_height_m', 0.0)),
            'agb_kg': float(t0_top.get('agb_kg', 0.0)),
            'agb_ci95_kg': list(t0_top.get('agb_ci95_kg', [0.0, 0.0])),
            'carbon_kg': float(t0_top.get('carbon_kg', 0.0)),
            'carbon_ci95_kg': list(t0_top.get('carbon_ci95_kg', [0.0, 0.0])),
            'spire_guard_rescued': bool(t0_top.get('spire_guard_rescued', False)),
        }

    summary = {
        'version': __version__,
        'input_path': str(input_path),
        'format': pc['format'],
        'device': eff_device,
        'mode_used': mode_used,
        'joint_volume_used': bool(use_joint),
        'streaming_used': bool(primary.get('streaming_used', False)),
        'n_points': pc['n_points'],
        'epsg': pc['epsg'],
        'n_epochs': 1 + (len(epochs) if epochs else 0),
        'n_tiles': primary['n_tiles'],
        'n_trees': len(all_trees),
        'n_rejected_structures': len(rej_structs),
        'rejected_structures': rej_structs,
        'tallest_verified_tree': tallest_rec,
        'graph_conflicts_resolved': primary['total_graph_conflicts'],
        'noise_veto_flagged_pts': int(primary.get('noise_veto_flagged_pts', 0)),
        'noise_veto_reasons': list(primary.get('noise_veto_reasons', [])),
        'cqr_used': bool(cqr_cal is not None),
        'runtime_s': round(elapsed_s, 3),
        'outputs': outputs_written,
    }
    (out_path / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def _load_prediction_rows(path: Path) -> list[dict[str, Any]]:
    """Load tree predictions from `.parquet`, `.csv`, or `.geojson`."""
    low = path.name.lower()
    if low.endswith('.parquet'):
        import pyarrow.parquet as pq

        tbl = pq.read_table(str(path))
        return tbl.to_pylist()
    if low.endswith('.csv'):
        with path.open('r', encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    if low.endswith(('.geojson', '.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        rows = []
        seen = set()
        for feat in data.get('features', []):
            props = feat.get('properties') or {}
            tid = str(props.get('tree_id') or '')
            if tid and tid not in seen:
                seen.add(tid)
                rows.append(props)
        return rows
    raise ValueError(f'Unsupported predictions format: {path.name} (expected .parquet, .csv, or .geojson)')


def calibrate_from_predictions(
    predictions_path: str | Path,
    field_csv: str | Path,
    out_json: str | Path,
    *,
    alpha: float = 0.05,
    min_regime_n: int = 20,
) -> dict[str, Any]:
    """Zero-retraining local bias + Normalized CQR calibration from `trees.parquet`/CSV + field survey CSV."""
    p_pred = Path(predictions_path)
    p_fld = Path(field_csv)
    if not p_pred.exists():
        raise FileNotFoundError(f'Predictions file not found: {p_pred}')
    if not p_fld.exists():
        raise FileNotFoundError(f'Field survey CSV not found: {p_fld}')

    pred_rows = _load_prediction_rows(p_pred)
    pred_by_id = {str(r.get('tree_id', '')).strip(): r for r in pred_rows if str(r.get('tree_id', '')).strip()}

    y_true, q_lo, q_mid, q_hi, sig_p, slopes = [], [], [], [], [], []
    with p_fld.open('r', encoding='utf-8', newline='') as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames:
            raise ValueError(f'Field CSV {p_fld} has no header')
        fns = {c.strip().lower(): c for c in rdr.fieldnames}
        cid = fns.get('tree_id') or fns.get('id') or fns.get('record_id')
        cy = (
            fns.get('field_height_m') or fns.get('y_true') or fns.get('h_true_m')
            or fns.get('ref_height_m') or fns.get('height_true_m') or fns.get('height_m')
        )
        if cid is None or cy is None:
            raise ValueError(f'Field CSV {p_fld} must contain tree_id and reference height columns; got {list(rdr.fieldnames)}')
        for frow in rdr:
            tid = str(frow[cid]).strip()
            pr = pred_by_id.get(tid)
            if pr is None:
                continue
            yt_v = float(frow[cy])
            m_v = float(pr['height_m'])
            s_v = max(0.05, float(pr.get('sigma_phys_m') or 0.5))
            lo_v = float(pr.get('ci95_lo_m') if pr.get('ci95_lo_m') not in (None, '') else (m_v - 1.96 * s_v))
            hi_v = float(pr.get('ci95_hi_m') if pr.get('ci95_hi_m') not in (None, '') else (m_v + 1.96 * s_v))
            slp_v = float(pr.get('slope_deg') or 0.0)
            y_true.append(yt_v)
            q_lo.append(lo_v)
            q_mid.append(m_v)
            q_hi.append(hi_v)
            sig_p.append(s_v)
            slopes.append(slp_v)

    if len(y_true) < 5:
        raise ValueError(f'Need >=5 matched trees between predictions and field CSV; matched {len(y_true)}')

    yt_arr = np.asarray(y_true, dtype=np.float64)
    qm_arr = np.asarray(q_mid, dtype=np.float64)
    ql_arr = np.asarray(q_lo, dtype=np.float64)
    qh_arr = np.asarray(q_hi, dtype=np.float64)
    sp_arr = np.asarray(sig_p, dtype=np.float64)
    sl_arr = np.asarray(slopes, dtype=np.float64)

    residuals = yt_arr - qm_arr
    bias_med = float(np.median(residuals))
    bias_mean = float(np.mean(residuals))
    cal = fit_normalized_cqr_v11(
        yt_arr,
        ql_arr + bias_med,
        qm_arr + bias_med,
        qh_arr + bias_med,
        sp_arr,
        sl_arr,
        alpha=float(alpha),
        min_regime_n=int(min_regime_n),
    )
    cov_hits, widths = [], []
    for yt_v, ql_v, qm_v, qh_v, sp_v, sl_v in zip(yt_arr, ql_arr + bias_med, qm_arr + bias_med, qh_arr + bias_med, sp_arr, sl_arr):
        lo, hi, w = apply_normalized_cqr_v11(float(ql_v), float(qm_v), float(qh_v), float(sp_v), cal, slope_deg=float(sl_v))
        cov_hits.append(bool(lo <= yt_v <= hi))
        widths.append(float(w))
    cal['n_matched'] = int(len(yt_arr))
    cal['bias_correction_m'] = round(bias_med, 4)
    cal['bias_mean_m'] = round(bias_mean, 4)
    cal['emp_coverage'] = round(float(np.mean(cov_hits)), 4)
    cal['med_width_m'] = round(float(np.median(widths)), 3)

    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cal, indent=2), encoding='utf-8')
    return cal


def calibrate_cqr_from_csv(
    cal_csv: str | Path,
    out_json: str | Path,
    *,
    alpha: float = 0.05,
    min_regime_n: int = 20,
) -> dict[str, Any]:
    """Fit slope-stratified Normalized CQR quantiles from a held-out calibration CSV."""
    p = Path(cal_csv)
    if not p.exists():
        raise FileNotFoundError(f'Calibration CSV not found: {p}')

    y_true, q_lo, q_mid, q_hi, sig_p, slopes = [], [], [], [], [], []
    with p.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f'Calibration CSV {p} has no header')
        fns = {c.strip().lower(): c for c in reader.fieldnames}
        cy = fns.get('y_true') or fns.get('h_true_m') or fns.get('ref_height_m') or fns.get('height_true_m')
        cmid = fns.get('q_mid') or fns.get('height_m') or fns.get('pred_height_m')
        clo = fns.get('q_lo') or fns.get('ci95_lo_m')
        chi = fns.get('q_hi') or fns.get('ci95_hi_m')
        csig = fns.get('sigma_phys_m') or fns.get('sigma_phys') or fns.get('sig_h_m')
        cslp = fns.get('slope_deg')
        if cy is None or cmid is None or csig is None:
            raise ValueError(
                f'Calibration CSV {p} must contain reference height, predicted height, and sigma_phys_m columns; got {list(reader.fieldnames)}'
            )
        for row in reader:
            y_v = float(row[cy])
            m_v = float(row[cmid])
            s_v = max(0.05, float(row[csig]))
            lo_v = float(row[clo]) if (clo and row.get(clo, '').strip()) else (m_v - 1.96 * s_v)
            hi_v = float(row[chi]) if (chi and row.get(chi, '').strip()) else (m_v + 1.96 * s_v)
            slp_v = float(row[cslp]) if (cslp and row.get(cslp, '').strip()) else 0.0
            y_true.append(y_v)
            q_lo.append(lo_v)
            q_mid.append(m_v)
            q_hi.append(hi_v)
            sig_p.append(s_v)
            slopes.append(slp_v)

    cal = fit_normalized_cqr_v11(
        np.asarray(y_true, dtype=np.float64),
        np.asarray(q_lo, dtype=np.float64),
        np.asarray(q_mid, dtype=np.float64),
        np.asarray(q_hi, dtype=np.float64),
        np.asarray(sig_p, dtype=np.float64),
        np.asarray(slopes, dtype=np.float64),
        alpha=float(alpha),
        min_regime_n=int(min_regime_n),
    )
    cov_hits = []
    widths = []
    for yt_v, ql_v, qm_v, qh_v, sp_v, sl_v in zip(y_true, q_lo, q_mid, q_hi, sig_p, slopes):
        lo, hi, w = apply_normalized_cqr_v11(ql_v, qm_v, qh_v, sp_v, cal, slope_deg=sl_v)
        cov_hits.append(bool(lo <= yt_v <= hi))
        widths.append(float(w))
    cal['emp_coverage'] = round(float(np.mean(cov_hits)), 4) if cov_hits else 0.0
    cal['med_width_m'] = round(float(np.median(widths)), 3) if widths else 0.0
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cal, indent=2), encoding='utf-8')
    return cal


def _synth_plot_points(seed: int, slope_deg: float, lean_m: float, h_true_m: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate a synthetic two-pass LiDAR crop with paired multi-returns for CPU physics benchmarking."""
    rng = np.random.default_rng(seed)
    rad = math.radians(slope_deg)
    gx, gy = np.meshgrid(np.linspace(-18.0, 18.0, 44), np.linspace(-18.0, 18.0, 44))
    gx = gx.ravel()
    gy = gy.ravel()
    gz = 100.0 + gx * math.tan(rad) + rng.normal(0.0, 0.04, size=len(gx))

    root_u = lean_m
    root_z = 100.0 + root_u * math.tan(rad)
    apex_z = root_z + h_true_m

    rows: list[list[float]] = []
    intens: list[float] = []
    for i in range(len(gx)):
        ps = 101.0 if (i % 2 == 0) else 102.0
        t = (1000.0 if ps == 101.0 else 2000.0) + 0.002 * i
        sx_ac = -180.0 + 90.0 * (0.002 * i) if ps == 101.0 else 80.0
        sy_ac = -60.0 if ps == 101.0 else (-180.0 + 90.0 * (0.002 * i))
        sz_ac = 1200.0
        rows.append([gx[i], gy[i], gz[i], 2.0, 2.0, 2.0, ps, t])
        intens.append(45.0)
        lam = rng.uniform(0.015, 0.032)
        p1x = gx[i] + lam * (sx_ac - gx[i])
        p1y = gy[i] + lam * (sy_ac - gy[i])
        p1z = gz[i] + lam * (sz_ac - gz[i])
        rows.append([p1x, p1y, p1z, 1.0, 2.0, 1.0, ps, t])
        intens.append(60.0)

    t_vals = np.linspace(0.04, 0.96, 220)
    for k, tv in enumerate(t_vals):
        sx = root_u * (1.0 - tv) + rng.normal(0.0, 0.05)
        sy = rng.normal(0.0, 0.05)
        sz = root_z + tv * h_true_m
        ps = 101.0 if (k % 2 == 0) else 102.0
        t = (1005.0 if ps == 101.0 else 2005.0) + 0.002 * k
        rows.append([sx, sy, sz, 1.0, 2.0, 2.0, ps, t])
        intens.append(120.0)
        rows.append([sx + rng.normal(0.0, 0.15), sy + rng.normal(0.0, 0.15), sz + 9.0, 1.0, 2.0, 1.0, ps, t])
        intens.append(75.0)

    for k in range(360):
        tv = rng.uniform(0.55, 0.998)
        r_max = max(0.25, 3.2 * (1.0 - tv) + 0.25)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rr = rng.uniform(0.0, r_max)
        cx = root_u * (1.0 - tv) + rr * math.cos(ang)
        cy = rr * math.sin(ang)
        cz = root_z + tv * h_true_m
        rows.append([cx, cy, cz, 1.0, 2.0, 1.0, 101.0 + (k % 2), 1010.0 + 0.002 * k])
        intens.append(70.0)
    rows.append([0.0, 0.0, apex_z, 1.0, 2.0, 1.0, 101.0, 1012.0])
    intens.append(80.0)

    return np.asarray(rows, dtype=np.float64), np.asarray(intens, dtype=np.float64), apex_z


def run_benchmark_suite(seed: int = 42) -> dict[str, Any]:
    """Run fast CPU self-benchmark across flat plumb, steep leaning, and DTM checks."""
    t0 = time.perf_counter()
    cases = [
        {'name': 'flat_plumb', 'slope_deg': 0.0, 'lean_m': 0.0, 'h_true_m': 38.0},
        {'name': 'steep_leaner_35deg', 'slope_deg': 35.0, 'lean_m': 4.8, 'h_true_m': 42.0},
        {'name': 'moderate_leaner_22deg', 'slope_deg': 22.0, 'lean_m': 2.5, 'h_true_m': 34.0},
    ]
    results = []
    for idx, c in enumerate(cases):
        pts, inten, apex_z = _synth_plot_points(seed + idx, c['slope_deg'], c['lean_m'], c['h_true_m'])
        rays = _reconstruct_tile_rays(pts, inten, np.zeros(len(pts), dtype=bool))
        up_en = np.array([1.0, 0.0], dtype=np.float64) if c['slope_deg'] > 0 else None
        is_last = (pts[:, 4] <= 1) | (pts[:, 5] == pts[:, 4])
        dtm_res = invert_bare_earth_v11(pts[:, :3], pts[:, 3], half_xy_m=20.0, dxy=0.5, is_last_or_single=is_last)
        vol, pv = build_conical_beer_lambert_v11(
            rays, (0.0, 0.0), up_en, apex_z, float(np.min(pts[:, 2])), half_xy_m=20.0, dxy=0.5, dz=1.0, use_c99=True,
        )
        t_case0 = time.perf_counter()
        res = trace_stem_v11(vol, rays, pass_vols=pv, dtm_res=dtm_res, use_c99=True)
        ms = (time.perf_counter() - t_case0) * 1000.0
        err = abs(float(res['height_m']) - float(c['h_true_m']))
        results.append({
            'case': c['name'],
            'h_true_m': c['h_true_m'],
            'h_pred_m': round(float(res['height_m']), 2),
            'abs_err_m': round(err, 2),
            'lean_pred_m': round(float(res['lean_m']), 2),
            'ci95_width_m': float(res['posterior_height_ci95_width_m']),
            'trace_ms': round(ms, 1),
        })

    errs = np.array([r['abs_err_m'] for r in results], dtype=np.float64)
    return {
        'elapsed_s': round(time.perf_counter() - t0, 3),
        'n_cases': len(results),
        'mae_m': round(float(np.mean(errs)), 3),
        'max_err_m': round(float(np.max(errs)), 3),
        'mean_trace_ms': round(float(np.mean([r['trace_ms'] for r in results])), 1),
        'cases': results,
    }


def run_tallest_tree(
    input_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    json_out: str | Path | None = None,
    epochs: list[str | Path] | None = None,
    crs: str | int | None = None,
    cqr_path: str | Path | None = None,
    model: str = 'auto',
    mode: str | None = None,
    backend: str = 'auto',
    onnx_path: str | Path | None = None,
    tta_folds: int = 1,
    detect: str = 'panoptic',
    joint_volume: bool = False,
    crop_half_xy_m: float = 22.0,
    min_height_m: float = 5.0,
    device: str = 'cpu',
    streaming_threshold: int = 2_000_000,
    enable_noise_veto: bool = True,
    enable_spire_guard: bool = True,
    progress: bool = False,
) -> dict[str, Any]:
    """Identify the single tallest verified real tree while explicitly rejecting anthropogenic fake-tree structures."""
    if out_dir is not None:
        summary = run_pipeline(
            input_path,
            out_dir,
            epochs=epochs,
            crs=crs,
            cqr_path=cqr_path,
            model=model,
            mode=mode,
            backend=backend,
            onnx_path=onnx_path,
            tta_folds=tta_folds,
            detect=detect,
            joint_volume=joint_volume,
            crop_half_xy_m=crop_half_xy_m,
            min_height_m=min_height_m,
            device=device,
            streaming_threshold=streaming_threshold,
            formats='geojson,csv',
            enable_noise_veto=enable_noise_veto,
            enable_spire_guard=enable_spire_guard,
            progress=progress,
        )
    else:
        with tempfile.TemporaryDirectory(prefix='stemtrace_tallest_') as tmpd:
            summary = run_pipeline(
                input_path,
                tmpd,
                epochs=epochs,
                crs=crs,
                cqr_path=cqr_path,
                model=model,
                mode=mode,
                backend=backend,
                onnx_path=onnx_path,
                tta_folds=tta_folds,
                detect=detect,
                joint_volume=joint_volume,
                crop_half_xy_m=crop_half_xy_m,
                min_height_m=min_height_m,
                device=device,
                streaming_threshold=streaming_threshold,
                formats='',
                enable_noise_veto=enable_noise_veto,
                enable_spire_guard=enable_spire_guard,
                progress=progress,
            )

    tallest = summary.get('tallest_verified_tree')
    rejected = summary.get('rejected_structures', [])
    max_rej_h = max((float(s.get('height_m', 0.0)) for s in rejected), default=0.0)
    tallest_h = float(tallest['height_m']) if tallest is not None else 0.0
    result = {
        'version': __version__,
        'input_path': str(input_path),
        'mode_used': summary['mode_used'],
        'status': 'verified_tree_found' if tallest is not None else 'no_real_tree_found',
        'tallest_tree': tallest,
        'n_verified_trees': summary['n_trees'],
        'n_rejected_structures': len(rejected),
        'rejected_structures': rejected,
        'max_rejected_structure_height_m': round(max_rej_h, 2),
        'false_tree_prevented': bool(len(rejected) > 0 and (tallest is None or max_rej_h >= tallest_h * 0.90)),
        'noise_veto_flagged_pts': int(summary.get('noise_veto_flagged_pts', 0)),
        'noise_veto_reasons': list(summary.get('noise_veto_reasons', [])),
        'runtime_s': summary['runtime_s'],
    }
    if json_out is not None:
        jp = Path(json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def run_scan_v13(
    input_path: str | Path,
    out_dir: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run full panoptic `SylvaOmni` + cliff ray tomography scan exporting verified trees & rejected structures."""
    kwargs.setdefault('detect', 'panoptic')
    kwargs.setdefault('model', 'auto')
    return run_pipeline(input_path, out_dir, **kwargs)


def run_scan_v14(
    input_path: str | Path,
    out_dir: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run full `SylvaOmni-v2` panoptic + unclipped cliff ray tomography + structure-verified scan."""
    kwargs.setdefault('detect', 'panoptic')
    kwargs.setdefault('model', 'auto')
    return run_pipeline(input_path, out_dir, **kwargs)


def run_scan_v15(
    input_path: str | Path,
    out_dir: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run full `SylvaOmni-v3` panoptic, noise-veto, emergent-spire, crown, DBH & AGB/carbon scan."""
    kwargs.setdefault('detect', 'panoptic')
    kwargs.setdefault('model', 'auto')
    kwargs.setdefault('enable_noise_veto', True)
    kwargs.setdefault('enable_spire_guard', True)
    return run_pipeline(input_path, out_dir, **kwargs)
