#!/usr/bin/env python3
"""Phase 10 (`v14`) Clean-Room Zero-Tuning Track A/B/C Ablation Benchmark ($0 GPU).

Evaluates:
  - `v14a_phys_dtm`: Structure-excluded 10-class neural DTM + pure physics control
  - `v14b_omni_lite`: Distilled `SylvaOmniLiteV14` ONNX (`v0=0.05m`, 10-class) + `v14` Ray Tomography + 6-stratum CQR
  - `v14c_omni_cliff`: `SylvaOmniFullV14 + CliffAdapterV14` + `v14` Unclipped Steep-Cliff Ray Tomography + CQR
  - `v14d_flow`: `v14c` + bounded residual `SplineFlowMatcherV14` trajectory prior
  - `v14e_full`: Flagship `v14d` + Unsaturated 6-Stratum Mondrian Normalized CQR + Fisher Fusion

Across Track A (`Weiser n=45 + 21 TLS`), Track B (`BC BigTree OOS n=72 / 53 Strict / 51 Clean`),
and Track C (`Coastal BC n=24 + 8 multi-epoch pairs`), appending frozen Phase 7-9 rows from
`outputs/phase9_v13/ablation_v13.csv` without modifying any frozen Phase 1-9 files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROVINCE_DIR = Path(__file__).resolve().parent
if str(PROVINCE_DIR) not in sys.path:
    sys.path.insert(0, str(PROVINCE_DIR))

import benchmark_phase3_v7 as b7  # noqa: E402
from audit_v3_full_attr import _load_full_attr_npz  # noqa: E402
from validate_golden_benchmarks import _blind_match_registry_apex, _compute_slope_and_baseline  # noqa: E402

from stemtrace.physics.conformal_cqr import apply_normalized_cqr_v11, fuse_multiepoch_fisher_v11  # noqa: E402
from stemtrace.physics.conformal_cqr_v14 import (  # noqa: E402
    apply_normalized_cqr_v14,
    compute_sigma_phys_v14,
    fuse_multiepoch_fisher_v14,
    load_cqr_v14,
    mondrian_stratum_v14,
)
from stemtrace.physics.dl_fusion_v14 import (  # noqa: E402
    adapt_omni_preds_for_fusion_v14,
    attach_omni_preds_v14,
    build_clean_pground_for_dtm_v14,
)
from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11  # noqa: E402
from stemtrace.physics.kernels import build_local_rotation, reconstruct_crop_rays  # noqa: E402
from stemtrace.physics.multi_epoch_fusion_v12 import build_joint_multiepoch_volume_v12  # noqa: E402
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11, trace_stem_v11  # noqa: E402
from stemtrace.physics.stem_tracer_v14 import (  # noqa: E402
    trace_crop_with_neighbors_v14,
    trace_multiepoch_pair_v14,
    trace_stem_v14,
)
from stemtrace.physics.tile_graph import trace_crop_with_neighbors_v11  # noqa: E402


V3_JSON = b7.V3_TERRAIN_JSON
VETTED_JSON = b7.VETTED_JSON
OLD_STEM_JSON = b7.OLD_STEM_JSON
V3_CROPS_DIR = b7.V3_CROPS_DIR
V5_BC_CROPS = b7.V5_BC_CROPS
TLS_SKEL_NPZ = b7.TLS_SKEL_NPZ

V6_DIR = ROOT / 'outputs' / 'phase6_v10'
V10_FULL_JSON = V6_DIR / 'phase6_v10_full.json'
V7_DIR = ROOT / 'outputs' / 'phase7_v11'
V9_DIR = ROOT / 'outputs' / 'phase9_v13'
V13_ABLATION_CSV = V9_DIR / 'ablation_v13.csv'
WEISER_CROP_DIR = V7_DIR / 'weiser_als_crops_tmp'

OUT_DIR = ROOT / 'outputs' / 'phase10_v14'
PREDS_BASE_ZIP = OUT_DIR / 'preds_v14_base.zip'
PREDS_LITE_ZIP = OUT_DIR / 'preds_v14_lite.zip'
FLOW_SAMPLES_NPZ = OUT_DIR / 'preds_v14_flow_samples.npz'
FLOW_JSON = OUT_DIR / 'preds_v14_flow.json'
CQR_V14_JSON = OUT_DIR / 'normalized_cqr_v14.json'
SUMMARY_JSON = OUT_DIR / 'benchmark_phase10_v14.json'
OVERLAYS_NPZ = OUT_DIR / 'overlays_v14.npz'

SHOWCASE_TRACK_A = (
    'PinSyl_BR06_09', 'PinSyl_BR06_08', 'QuePet_BR06_02',
    'QuePet_BR06_08', 'PseMen_BR04_05', 'AcePse_BR08_01',
)
SHOWCASE_TRACK_B = ('918', '908', '767', '658', '1722')
SHOWCASE_TRACK_C = (
    'Carmanah Giant', 'BC-N05', 'BC-N12',
    'BC-N14', 'BC-N16', 'Mercer Spear',
)
VARIANTS_V14 = ('v14a_phys_dtm', 'v14b_omni_lite', 'v14c_omni_cliff', 'v14d_flow', 'v14e_full')

_WORKER_STATE: dict[str, Any] = {}


class _OmniZipPredLoaderV14:
    """Load `SylvaOmni-v2` `.zip` predictions & adapt offsets via `adapt_omni_preds_for_fusion_v14`."""

    def __init__(self, zip_path: Path):
        self.zip_path = Path(zip_path)
        self._zf = zipfile.ZipFile(self.zip_path, 'r')

    def load(self, key: str, apex_world: np.ndarray | tuple[float, float, float] | None = None) -> dict[str, Any]:
        with np.load(io.BytesIO(self._zf.read(f'{key}.npz')), allow_pickle=False) as d:
            raw_pred = {k: np.asarray(d[k]) for k in d.files}
        pts_rel = np.asarray(raw_pred['raw_xyz_rel'], dtype=np.float64)
        org = np.asarray(raw_pred['origin_xyz'], dtype=np.float64)
        raw_xyz = pts_rel + org[None, :]
        apex_metric = (np.asarray(apex_world, dtype=np.float64)[:3] - org) if apex_world is not None else None
        return adapt_omni_preds_for_fusion_v14(raw_pred, raw_xyz=raw_xyz, pts_metric=pts_rel, apex_metric=apex_metric)

    def close(self) -> None:
        self._zf.close()


class _SplineFlowV14Loader:
    """Load `SplineFlowMatcherV14` samples and rotate ENU -> `(u, v, z)`."""

    def __init__(self, npz_path: Path, meta_json_path: Path):
        with np.load(npz_path, allow_pickle=False) as d:
            keys = [str(k) for k in d['keys']]
            samps = np.asarray(d['samples_rel_m'], dtype=np.float64)
        self._by_key = {k: samps[i] for i, k in enumerate(keys)}
        self.meta = json.loads(meta_json_path.read_text(encoding='utf-8')) if meta_json_path.exists() else {}

    def load_uvz(self, key: str, up_en: np.ndarray, apex_z: float) -> np.ndarray | None:
        rel = self._by_key.get(key)
        if rel is None:
            return None
        up = np.asarray(up_en, dtype=np.float64)
        up /= max(float(np.linalg.norm(up)), 1e-12)
        cr = np.array([-up[1], up[0]], dtype=np.float64)
        R_uv = np.column_stack((up, cr))
        uvz = np.empty_like(rel)
        uvz[:, :, :2] = rel[:, :, :2] @ R_uv
        uvz[:, :, 2] = float(apex_z) + rel[:, :, 2]
        return uvz


def _worker_init() -> None:
    _WORKER_STATE['base_loader'] = _OmniZipPredLoaderV14(PREDS_BASE_ZIP)
    _WORKER_STATE['lite_loader'] = _OmniZipPredLoaderV14(PREDS_LITE_ZIP)
    _WORKER_STATE['flow_loader'] = _SplineFlowV14Loader(FLOW_SAMPLES_NPZ, FLOW_JSON)
    _WORKER_STATE['cqr_v14'] = load_cqr_v14(CQR_V14_JSON)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def _read_csv_map(path: Path, key_col: str) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    return {row[key_col]: row for row in _read_csv_rows(path)}


def _write_csv_dicts(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fieldnames})


def _apply_full_flow_cqr_v14(
    res_d: dict[str, Any],
    flow_entry: dict[str, Any],
    p_base: dict[str, Any],
    cqr_v14: dict[str, Any],
) -> dict[str, Any]:
    out = copy.deepcopy(res_d)
    hm = float(out['height_m'])
    slp = float(out.get('crop_slope_deg', out.get('slope_deg', 0.0)))
    vis = float(out.get('lower_bole_vis_frac', 0.5))
    fl_std = float(flow_entry.get('flow_post_std_z_m', 0.35))
    post_std = float(out.get('sig_h_m', 0.25))
    tta_ep = float(out.get('tta_base_epistemic_m', p_base.get('tta_base_epistemic_m', 0.0)))
    sp_v14 = compute_sigma_phys_v14(
        h_m=hm,
        sigma_dtm_m=float(out.get('sigma_dtm_m', 0.25)),
        posterior_std_m=post_std,
        slope_deg=slp,
        lower_bole_vis_frac=vis,
        lean_deg=float(out.get('lean_deg', 0.0)),
        tta_base_epistemic_m=tta_ep,
        flow_post_std_z_m=fl_std,
    )
    lo, hi, w = apply_normalized_cqr_v14(
        hm, sp_v14, cqr_v14, slope_deg=slp, lower_bole_vis_frac=vis,
        q_lo_raw=None,
        q_hi_raw=None,
    )
    out['sigma_phys_m'] = round(float(sp_v14), 4)
    out['mondrian_stratum'] = mondrian_stratum_v14(slp, vis)
    out['posterior_height_ci95_m'] = [round(float(lo), 2), round(float(hi), 2)]
    out['posterior_height_ci95_width_m'] = round(float(w), 2)
    return out


def _build_clean_neural_dtm_v14(
    vol: dict[str, Any],
    rays: dict[str, Any],
    az: float,
    p_base: dict[str, Any],
) -> dict[str, Any]:
    sp = rays['points']
    pts_uvz = np.column_stack((vol['pts_uv'], vol['pts_z']))
    is_last = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
    gnd_m = sp[:, 3] == 2
    gz_approx = float(np.percentile(sp[gnd_m, 2], 5.0)) if gnd_m.any() else float(np.percentile(sp[:, 2], 5.0))
    als_aligned = attach_omni_preds_v14(p_base, rays, vol, az, max(6.0, az - gz_approx))
    clean_pg, valid_gnd = build_clean_pground_for_dtm_v14(als_aligned, rays)
    return invert_bare_earth_v11(
        pts_uvz, sp[:, 3], half_xy_m=float(vol['half_xy_m']), dxy=float(vol['dxy']),
        is_last_or_single=is_last, valid_ground_mask=valid_gnd, p_ground=clean_pg,
    )


def _extract_v14_overlay(
    prefix: str,
    vol: dict[str, Any],
    dtm_res: dict[str, Any],
    rays: dict[str, Any],
    p_base: dict[str, Any],
    spl_uvz: np.ndarray | None,
    per_var: dict[str, dict[str, Any]],
    *,
    true_root_uvz: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    ov: dict[str, np.ndarray] = {}
    u_vec = np.asarray(vol['u_centers'], dtype=np.float32)
    v_vec = np.asarray(vol['v_centers'], dtype=np.float32)
    z_vec = np.asarray(vol['z_centers'], dtype=np.float32)
    res_e = per_var['v14e_full']
    v_map = float(res_e['root_uv'][1])
    v_slab = (np.abs(v_vec) <= 1.25) | (np.abs(v_vec - v_map) <= 0.75)

    u_dtm = np.linspace(float(u_vec[0]), float(u_vec[-1]), 120)
    z_dtm, _, _ = eval_dtm_at_uv(dtm_res, u_dtm, np.zeros_like(u_dtm), respect_domain=False)

    ov[f'{prefix}u_centers'] = u_vec
    ov[f'{prefix}z_centers'] = z_vec
    ov[f'{prefix}free_uv'] = vol['n_free'][:, :, v_slab].sum(axis=2).astype(np.float32)
    ov[f'{prefix}wood_uv'] = vol['hit_wood'][:, :, v_slab].sum(axis=2).astype(np.float32)
    ov[f'{prefix}u_dtm'] = u_dtm.astype(np.float32)
    ov[f'{prefix}z_dtm'] = z_dtm.astype(np.float32)

    sp = rays['points']
    puv = vol['pts_uv']
    slab_m = (sp[:, 3] != 2) & (np.abs(puv[:, 1]) <= 3.0)
    idx = np.flatnonzero(slab_m)
    if len(idx) > 2000:
        idx = idx[np.sort(np.random.default_rng(14).choice(len(idx), size=2000, replace=False))]
    if len(idx) > 0:
        als_ov = attach_omni_preds_v14(p_base, rays, vol, float(vol['apex_z']), 25.0)
        ov[f'{prefix}sylva_uvz'] = np.column_stack((puv[idx, 0], puv[idx, 1], sp[idx, 2])).astype(np.float32)
        ov[f'{prefix}sylva_p_wood'] = np.asarray(als_ov['p_wood'], dtype=np.float32)[idx]
        ov[f'{prefix}sylva_p_ground'] = np.asarray(als_ov['p_ground'], dtype=np.float32)[idx]
        ov[f'{prefix}sylva_p_nontree'] = np.asarray(als_ov['p_nontree'], dtype=np.float32)[idx]
        ov[f'{prefix}sylva_p_panoptic'] = np.asarray(als_ov.get('p_panoptic', als_ov['p_inst']), dtype=np.float32)[idx]

    if spl_uvz is not None:
        ov[f'{prefix}flow_uvz'] = np.asarray(spl_uvz, dtype=np.float32)
    if true_root_uvz is not None:
        ov[f'{prefix}true_root_uvz'] = np.asarray(true_root_uvz, dtype=np.float32)
    for v_name in VARIANTS_V14:
        ov[f'{prefix}{v_name}_curve_uvz'] = np.asarray(per_var[v_name]['traced_curve_uvz'], dtype=np.float32)
    return ov


def _trace_crop_variants_v14(
    rays: dict[str, Any],
    vol: dict[str, Any],
    pv: dict[str, Any] | None,
    axy: tuple[float, float],
    az: float,
    up_en: np.ndarray,
    key: str,
    *,
    cqr_v14_in: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any], np.ndarray | None]:
    p_base = _WORKER_STATE['base_loader'].load(key, apex_world=(axy[0], axy[1], az))
    p_lite = _WORKER_STATE['lite_loader'].load(key, apex_world=(axy[0], axy[1], az))
    flw = _WORKER_STATE['flow_loader']
    spl_uvz = flw.load_uvz(key, up_en, az)
    f_entry = flw.meta.get(key, {})
    cqr_v14 = cqr_v14_in if cqr_v14_in is not None else _WORKER_STATE['cqr_v14']

    dtm_base = _build_clean_neural_dtm_v14(vol, rays, az, p_base)
    r_a0 = trace_stem_v11(vol, rays, pass_vols=pv, dtm_res=dtm_base)
    res_a = trace_crop_with_neighbors_v11(rays, axy, az, up_en, dtm_res=dtm_base, base_trace=r_a0)
    res_a['epistemic_diag'] = {
        'epistemic_inst_gate': 0.0, 'epistemic_wood_gate': 0.0, 'epistemic_vote_gate': 0.0, 'neural_dtm_used': True,
    }
    res_a['n_nontree_excluded_pts'] = 0

    r_b0 = trace_stem_v14(vol, rays, pass_vols=pv, dtm_res=None, omni_preds=p_lite, conformal_cqr=None, use_neural_dtm=True)
    dtm_b = r_b0.pop('_dtm_res', None)
    res_b = trace_crop_with_neighbors_v14(
        rays, axy, az, up_en, omni_preds=p_lite, dtm_res=dtm_b, base_trace=r_b0, conformal_cqr=None, use_neural_dtm=True,
    )
    res_b.pop('_dtm_res', None)

    r_c0 = trace_stem_v14(vol, rays, pass_vols=pv, dtm_res=dtm_base, omni_preds=p_base, conformal_cqr=None, use_neural_dtm=True)
    r_c0.pop('_dtm_res', None)
    res_c = trace_crop_with_neighbors_v14(
        rays, axy, az, up_en, omni_preds=p_base, dtm_res=dtm_base, base_trace=r_c0, conformal_cqr=None, use_neural_dtm=True,
    )
    res_c.pop('_dtm_res', None)

    r_d0 = trace_stem_v14(
        vol, rays, pass_vols=pv, dtm_res=dtm_base, omni_preds=p_base, spline_samples=spl_uvz, conformal_cqr=None, use_neural_dtm=True,
    )
    r_d0.pop('_dtm_res', None)
    res_d = trace_crop_with_neighbors_v14(
        rays, axy, az, up_en, omni_preds=p_base, spline_samples=spl_uvz, dtm_res=dtm_base, base_trace=r_d0, conformal_cqr=None, use_neural_dtm=True,
    )
    res_d.pop('_dtm_res', None)

    res_e = _apply_full_flow_cqr_v14(res_d, f_entry, p_base, cqr_v14)
    return {
        'v14a_phys_dtm': res_a,
        'v14b_omni_lite': res_b,
        'v14c_omni_cliff': res_c,
        'v14d_flow': res_d,
        'v14e_full': res_e,
    }, dtm_base, p_base, spl_uvz


def _eval_track_a_one(prev_rec: dict[str, Any]) -> dict[str, Any]:
    tid = str(prev_rec['tree_id'])
    with np.load(TLS_SKEL_NPZ, allow_pickle=False) as sd:
        skels = {k: sd[k] for k in sd.files}
    with np.load(WEISER_CROP_DIR / f'{tid}.npz', allow_pickle=False) as d:
        pts = np.asarray(d['points'], dtype=np.float64)
        inten = np.asarray(d['intensity'], dtype=np.float64)
        ax, ay, az = [float(x) for x in d['apex_xyz']]
        bx, by, bz = [float(x) for x in d['true_base_xyz']]
        up_en = np.asarray(d['up_en'], dtype=np.float64)
        slope_deg = float(d['slope_deg'].item())

    up_en /= max(float(np.linalg.norm(up_en)), 1e-12)
    cr_en = np.array([-up_en[1], up_en[0]], dtype=np.float64)
    R_uv = np.column_stack((up_en, cr_en))
    true_h = float(az - bz)
    dx_en, dy_en = float(bx - ax), float(by - ay)
    true_uv = np.array([dx_en, dy_en]) @ R_uv
    true_lean_deg = float(prev_rec['true_lean_deg'])

    rays = reconstruct_crop_rays(pts, inten)
    z_min = float(np.percentile(pts[:, 2], 1.0))
    vol, pv = build_conical_beer_lambert_v11(rays, (ax, ay), up_en, az, z_min, half_xy_m=20.0, use_c99=True)
    per_var, dtm_base, p_base, spl_uvz = _trace_crop_variants_v14(
        rays, vol, pv, (ax, ay), az, up_en, f'trackA_{tid}',
    )

    out_per_var: dict[str, Any] = {}
    for v_name, res in per_var.items():
        hm = float(res['height_m'])
        map_h = float(res['posterior_height_map_m'])
        um, vm = float(res['root_uv'][0]), float(res['root_uv'][1])
        en = R_uv @ np.array([um, vm])
        base_err = float(math.hypot(en[0] - dx_en, en[1] - dy_en))
        vt = np.array([-dx_en, -dy_en, true_h])
        ve = np.array([-en[0], -en[1], map_h])
        axis_err = float(math.degrees(math.acos(np.clip(float(np.dot(vt / np.linalg.norm(vt), ve / np.linalg.norm(ve))), -1.0, 1.0))))
        ci = [float(res['posterior_height_ci95_m'][0]), float(res['posterior_height_ci95_m'][1])]

        sk_m = None
        if tid in skels:
            sk = skels[tid]
            ok_sk = sk[:, 2] <= az - 0.5
            if ok_sk.sum() >= 4:
                sk_u = sk[ok_sk]
                z_sk, u_tls, v_tls = sk_u[:, 2], sk_u[:, 0], sk_u[:, 1]
                curve = np.asarray(res['traced_curve_uvz'], dtype=np.float64)
                u_p, v_p = np.interp(z_sk, curve[:, 2], curve[:, 0]), np.interp(z_sk, curve[:, 2], curve[:, 1])
                c_rmse = math.sqrt(float(np.mean((u_p - u_tls) ** 2 + (v_p - v_tls) ** 2)))
                sk_m = {'centerline_rmse_m': round(c_rmse, 3), 'n_pts': int(ok_sk.sum())}

        ep_d = res.get('epistemic_diag', {})
        out_per_var[v_name] = {
            'tree_id': tid,
            'true_h_m': round(true_h, 2),
            'true_lean_deg': round(true_lean_deg, 2),
            'slope_deg': round(slope_deg, 2),
            'mean_m': round(hm, 2),
            'map_m': round(map_h, 2),
            'err_m': round(hm - true_h, 3),
            'map_err_m': round(map_h - true_h, 3),
            'tip_bias_m': round(float(res.get('tip_bias_m', 0.0)), 4),
            'sigma_dtm_m': round(float(res.get('sigma_dtm_m', 0.2)), 4),
            'sigma_phys_m': round(float(res.get('sigma_phys_m', 0.5)), 4),
            'base_err_m': round(base_err, 2),
            'axis_err_deg': round(axis_err, 2),
            'arc_len_m': round(float(res.get('traced_stem_arc_length_m', hm)), 2),
            'max_bow_m': round(float(res.get('traced_max_bow_m', 0.0)), 2),
            'verdict': str(res.get('tomography_verdict', '')),
            'ci95_m': [round(ci[0], 2), round(ci[1], 2)],
            'ci95_width_m': round(float(ci[1] - ci[0]), 2),
            'ci95_exact': bool(ci[0] <= true_h <= ci[1]),
            'changed_by_graph': bool(res.get('changed_by_graph', False)),
            'epistemic_inst_gate': round(float(ep_d.get('epistemic_inst_gate', 0.0)), 4),
            'epistemic_wood_gate': round(float(ep_d.get('epistemic_wood_gate', 0.0)), 4),
            'epistemic_vote_gate': round(float(ep_d.get('epistemic_vote_gate', 0.0)), 4),
            'skeleton_3d': sk_m,
        }

    ov: dict[str, np.ndarray] = {}
    if tid in SHOWCASE_TRACK_A:
        ov = _extract_v14_overlay(
            f'ta_{tid}_', vol, dtm_base, rays, p_base, spl_uvz, per_var,
            true_root_uvz=np.array([float(true_uv[0]), float(true_uv[1]), bz], dtype=np.float32),
        )
    return {'per_var': out_per_var, 'ov': ov}


def _eval_track_b_one(prev_rec: dict[str, Any]) -> dict[str, Any]:
    rid = str(prev_rec['registry_id'])
    fh = float(prev_rec['field_height_m'])
    strict_match = bool(prev_rec['strict_match'])
    crop_p = V5_BC_CROPS / f'{rid}.npz'
    with np.load(crop_p, allow_pickle=False) as raw_d:
        cx, cy = float(raw_d['center'][0]), float(raw_d['center'][1])
    data = _load_full_attr_npz(crop_p)
    pts, inten = data['points'], data['intensity']

    pts_rel = pts.copy()
    pts_rel[:, 0] -= cx
    pts_rel[:, 1] -= cy
    match = _blind_match_registry_apex(pts_rel)
    assert match is not None, f'Unexpected None apex match for {rid}'
    ax = cx + float(match['rel_apex_xyz'][0])
    ay = cy + float(match['rel_apex_xyz'][1])
    az = float(match['rel_apex_xyz'][2])

    gnd_m = pts[:, 3] == 2
    ground_en_rel = np.column_stack((pts[gnd_m, 0] - ax, pts[gnd_m, 1] - ay, pts[gnd_m, 2]))
    slope_meta = _compute_slope_and_baseline(ground_en_rel, az)
    up_en = np.asarray(slope_meta['up_en'], dtype=np.float64)
    up_en /= max(float(np.linalg.norm(up_en)), 1e-12)
    z_min = float(np.percentile(pts[:, 2], 1.0))

    rays = reconstruct_crop_rays(pts, inten)
    vol, pv = build_conical_beer_lambert_v11(rays, (ax, ay), up_en, az, z_min, half_xy_m=24.0, use_c99=True)
    per_var, dtm_base, p_base, spl_uvz = _trace_crop_variants_v14(
        rays, vol, pv, (ax, ay), az, up_en, f'trackB_{rid}',
    )

    out_per_var: dict[str, Any] = {}
    for v_name, res in per_var.items():
        hm = float(res['height_m'])
        map_h = float(res['posterior_height_map_m'])
        ci = [float(res['posterior_height_ci95_m'][0]), float(res['posterior_height_ci95_m'][1])]
        ep_d = res.get('epistemic_diag', {})
        slp_e = float(res.get('crop_slope_deg', prev_rec['slope_deg']))
        out_per_var[v_name] = {
            'registry_id': rid,
            'strict_match': strict_match,
            'slope_deg': round(slp_e, 2),
            'field_height_m': round(fh, 2),
            'mean_m': round(hm, 2),
            'map_m': round(map_h, 2),
            'err_m': round(hm - fh, 3),
            'map_err_m': round(map_h - fh, 3),
            'tip_bias_m': round(float(res.get('tip_bias_m', 0.0)), 4),
            'sigma_dtm_m': round(float(res.get('sigma_dtm_m', 0.2)), 4),
            'sigma_phys_m': round(float(res.get('sigma_phys_m', 1.0)), 4),
            'arc_len_m': round(float(res.get('traced_stem_arc_length_m', hm)), 2),
            'max_bow_m': round(float(res.get('traced_max_bow_m', 0.0)), 2),
            'lean_deg': round(float(res.get('lean_deg', 0.0)), 2),
            'verdict': str(res.get('tomography_verdict', '')),
            'n_pruned_spikes': int(res.get('n_dtm_pruned_spikes', 0)),
            'n_recovered_ground': int(res.get('n_dtm_recovered_ground', 0)),
            'ci95_m': [round(ci[0], 2), round(ci[1], 2)],
            'ci95_width_m': round(float(ci[1] - ci[0]), 2),
            'ci95_exact': bool(ci[0] <= fh <= ci[1]),
            'ci95_1p5m': bool((ci[0] - 1.5) <= fh <= (ci[1] + 1.5)),
            'changed_by_graph': bool(res.get('changed_by_graph', False)),
            'epistemic_inst_gate': round(float(ep_d.get('epistemic_inst_gate', 0.0)), 4),
            'epistemic_wood_gate': round(float(ep_d.get('epistemic_wood_gate', 0.0)), 4),
            'epistemic_vote_gate': round(float(ep_d.get('epistemic_vote_gate', 0.0)), 4),
            'neural_dtm_used': bool(ep_d.get('neural_dtm_used', False)),
            'n_nontree_excluded_pts': int(res.get('n_nontree_excluded_pts', 0)),
        }

    ov: dict[str, np.ndarray] = {}
    if rid in SHOWCASE_TRACK_B:
        ov = _extract_v14_overlay(f'tb_{rid}_', vol, dtm_base, rays, p_base, spl_uvz, per_var)
    return {'per_var': out_per_var, 'ov': ov}


def _summarize_track_b_block(label: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {'label': label, 'n': 0}
    mean_vals = [float(r['mean_m']) for r in recs]
    map_vals = [float(r['map_m']) for r in recs]
    trues = [float(r['field_height_m']) for r in recs]
    m_stats = b7._err_stats([float(r['err_m']) for r in recs])
    m_stats['r2'] = b7._r2_score(mean_vals, trues)
    map_stats = b7._err_stats([float(r['map_err_m']) for r in recs])
    map_stats['r2'] = b7._r2_score(map_vals, trues)
    return {
        'label': label,
        'n': int(len(recs)),
        'mean': m_stats,
        'map': map_stats,
        'ci95_exact': round(float(np.mean([r['ci95_exact'] for r in recs])), 3),
        'ci95_1p5m': round(float(np.mean([r['ci95_1p5m'] for r in recs])), 3),
        'ci95_width_med_m': round(float(np.median([r['ci95_width_m'] for r in recs])), 2),
        'sigma_phys_med_m': round(float(np.median([r['sigma_phys_m'] for r in recs])), 3),
        'sigma_dtm_med_m': round(float(np.median([r['sigma_dtm_m'] for r in recs])), 3),
        'spikes_pruned_tot': int(sum(int(r['n_pruned_spikes']) for r in recs)),
        'ground_recov_tot': int(sum(int(r['n_recovered_ground']) for r in recs)),
        'graph_changed_count': int(sum(1 for r in recs if r['changed_by_graph'])),
        'wood_gate_med': round(float(np.median([r['epistemic_wood_gate'] for r in recs])), 3),
        'inst_gate_med': round(float(np.median([r['epistemic_inst_gate'] for r in recs])), 3),
    }


def _summarize_track_b_variant(recs: list[dict[str, Any]]) -> dict[str, Any]:
    strict = [r for r in recs if r['strict_match']]
    clean51 = [r for r in strict if r['registry_id'] not in ('918', '1722')]
    return {
        'overall_all': _summarize_track_b_block('All OOS Trees', recs),
        'overall_strict': _summarize_track_b_block('Strict GPS-Apex Match', strict),
        'clean_strict_n51': _summarize_track_b_block('Strict Excl 918/1722', clean51),
        'slope_bins_strict': [
            _summarize_track_b_block('<15°', [r for r in strict if float(r['slope_deg']) < 15.0]),
            _summarize_track_b_block('15–30°', [r for r in strict if 15.0 <= float(r['slope_deg']) < 30.0]),
            _summarize_track_b_block('>=30°', [r for r in strict if float(r['slope_deg']) >= 30.0]),
        ],
        'trees': recs,
    }


def _eval_track_c_one(job: dict[str, Any]) -> dict[str, Any]:
    cid = str(job['candidate_id'])
    code = str(job['case_code'])
    up_en = np.asarray(job['up_en'], dtype=np.float64)
    up_en /= max(float(np.linalg.norm(up_en)), 1e-12)
    ax, ay, az = [float(x) for x in job['apex_xyz']]
    nadir_tin = float(job['nadir_tin_m'])

    d_base = _load_full_attr_npz(V3_CROPS_DIR / f'{cid}.npz')
    pts_b, inten_b = d_base['points'], d_base['intensity']
    rays_b = reconstruct_crop_rays(pts_b, inten_b)
    z_min_b = float(np.percentile(pts_b[:, 2], 1.0))
    vol_b, pv_b = build_conical_beer_lambert_v11(rays_b, (ax, ay), up_en, az, z_min_b, half_xy_m=24.0, use_c99=True)
    per_var, dtm_base, p_base, spl_uvz = _trace_crop_variants_v14(
        rays_b, vol_b, pv_b, (ax, ay), az, up_en, f'trackC_{cid}',
    )

    R_uv = np.column_stack((up_en, np.array([-up_en[1], up_en[0]], dtype=np.float64)))
    prim_per_var: dict[str, Any] = {}
    for v_name, res in per_var.items():
        um, vm = float(res['root_uv'][0]), float(res['root_uv'][1])
        en = R_uv @ np.array([um, vm])
        ci = [float(res['posterior_height_ci95_m'][0]), float(res['posterior_height_ci95_m'][1])]
        prim_per_var[v_name] = {
            'candidate_id': cid,
            'case_code': code,
            'nadir_tin_m': round(nadir_tin, 2),
            'slope_deg': round(float(res.get('crop_slope_deg', res['slope_deg'])), 2),
            'mean_m': round(float(res['height_m']), 2),
            'map_m': round(float(res['posterior_height_map_m']), 2),
            'ci95_m': [round(ci[0], 2), round(ci[1], 2)],
            'ci95_width_m': round(float(ci[1] - ci[0]), 2),
            'sigma_phys_m': round(float(res.get('sigma_phys_m', 1.0)), 4),
            'sigma_dtm_m': round(float(res.get('sigma_dtm_m', 0.2)), 4),
            'tip_bias_m': round(float(res.get('tip_bias_m', 0.0)), 4),
            'lean_deg': round(float(res.get('lean_deg', 0.0)), 2),
            'root_offset_e_m': round(float(en[0]), 3),
            'root_offset_n_m': round(float(en[1]), 3),
            'plumb_refutation_log_bf': round(float(res.get('plumb_refutation_log_bf', 0.0)), 2),
            'n_neighbors': len(res.get('neighbors', [])),
            'verdict': str(res.get('tomography_verdict', '')),
        }

    ov: dict[str, np.ndarray] = {}
    if code in SHOWCASE_TRACK_C:
        ov = _extract_v14_overlay(f'tc_{code}_', vol_b, dtm_base, rays_b, p_base, spl_uvz, per_var)

    pair_results = []
    cqr_v14 = _WORKER_STATE['cqr_v14']
    flw = _WORKER_STATE['flow_loader']
    for ep in job.get('epochs', []):
        yr = str(ep['year'])
        ep_npz = V3_CROPS_DIR / f'{cid}_epoch_{yr}.npz'
        if not ep_npz.exists():
            continue
        d_ref = _load_full_attr_npz(ep_npz)
        pts_r, inten_r = d_ref['points'], d_ref['intensity']
        ax_r, ay_r, az_r = [float(x) for x in ep['ref_apex_xyz']]
        rays_r = reconstruct_crop_rays(pts_r, inten_r)
        z_min_r = float(np.percentile(pts_r[:, 2], 1.0))
        vol_r, pv_r = build_conical_beer_lambert_v11(rays_r, (ax_r, ay_r), up_en, az_r, z_min_r, half_xy_m=24.0, use_c99=True)
        ep_key = f'trackC_{cid}_epoch_{yr}'
        per_var_r, _, _, _ = _trace_crop_variants_v14(rays_r, vol_r, pv_r, (ax_r, ay_r), az_r, up_en, ep_key)

        ep_inputs = [
            {'points': pts_b, 'intensity': inten_b, 'epoch': 'base'},
            {'points': pts_r, 'intensity': inten_r, 'epoch': yr},
        ]
        # Joint physical alignment + unclipped v14 tomography
        jp_a = build_joint_multiepoch_volume_v12(ep_inputs, (ax, ay), up_en, az, half_xy_m=24.0, use_c99=True)
        r_ja = trace_stem_v11(jp_a['vol'], jp_a['rays'], pass_vols=jp_a['pass_vols'], dtm_res=jp_a['dtm_res'], conformal_cqr=None)

        p_base_l = _WORKER_STATE['lite_loader'].load(f'trackC_{cid}', apex_world=(ax, ay, az))
        r_jb = trace_multiepoch_pair_v14(
            ep_inputs, (ax, ay), up_en, az, half_xy_m=24.0, use_c99=True,
            omni_preds_primary=p_base_l, conformal_cqr=None,
        )
        r_jc = trace_multiepoch_pair_v14(
            ep_inputs, (ax, ay), up_en, az, half_xy_m=24.0, use_c99=True,
            omni_preds_primary=p_base, conformal_cqr=None,
        )
        spl_f = flw.load_uvz(f'trackC_{cid}_fused', up_en, az)
        spl_use = spl_uvz if spl_f is None else spl_f
        r_jd = trace_multiepoch_pair_v14(
            ep_inputs, (ax, ay), up_en, az, half_xy_m=24.0, use_c99=True,
            omni_preds_primary=p_base, spline_samples=spl_use, conformal_cqr=None,
        )
        r_je = _apply_full_flow_cqr_v14(r_jd, flw.meta.get(f'trackC_{cid}_fused', flw.meta.get(f'trackC_{cid}', {})), p_base, cqr_v14)
        joint_by_v = {
            'v14a_phys_dtm': r_ja, 'v14b_omni_lite': r_jb, 'v14c_omni_cliff': r_jc, 'v14d_flow': r_jd, 'v14e_full': r_je,
        }

        ref_v: dict[str, Any] = {}
        fus_v: dict[str, Any] = {}
        al_info = r_jc.get('align_info', jp_a.get('align_info', {}))
        ep_al = (al_info.get('epochs') or [{}])[-1]
        for v_name in VARIANTS_V14:
            rb = per_var[v_name]
            rr = per_var_r[v_name]
            hm_b, hm_r = float(rb['height_m']), float(rr['height_m'])
            ci_b = [float(rb['posterior_height_ci95_m'][0]), float(rb['posterior_height_ci95_m'][1])]
            ci_r = [float(rr['posterior_height_ci95_m'][0]), float(rr['posterior_height_ci95_m'][1])]
            ref_v[v_name] = {
                'case_code': code,
                'epoch': yr,
                'base_mean_m': round(hm_b, 2),
                'ref_mean_m': round(hm_r, 2),
                'delta_m': round(hm_r - hm_b, 2),
                'ci95_overlap': bool((ci_b[0] <= ci_r[1]) and (ci_r[0] <= ci_b[1])),
                'base_verdict': str(rb.get('tomography_verdict', '')),
                'ref_verdict': str(rr.get('tomography_verdict', '')),
            }

            rj = joint_by_v[v_name]
            ci_j = [float(rj['posterior_height_ci95_m'][0]), float(rj['posterior_height_ci95_m'][1])]
            ep_pair = [
                {'height_m': hm_b, 'sigma_phys_m': float(rb.get('sigma_phys_m', 1.0)), 'ci_lo': ci_b[0], 'ci_hi': ci_b[1]},
                {'height_m': hm_r, 'sigma_phys_m': float(rr.get('sigma_phys_m', 1.0)), 'ci_lo': ci_r[0], 'ci_hi': ci_r[1]},
            ]
            if v_name == 'v14a_phys_dtm':
                ff = fuse_multiepoch_fisher_v11(ep_pair, cqr_cal=cqr_v14, slope_deg=float(rb.get('slope_deg', 0.0)))
            else:
                ff = fuse_multiepoch_fisher_v14(
                    ep_pair, cqr_cal=cqr_v14, slope_deg=float(rb.get('crop_slope_deg', rb.get('slope_deg', 0.0))),
                    lower_bole_vis_frac=float(rb.get('lower_bole_vis_frac', 0.5)),
                )
            fus_v[v_name] = {
                'case_code': code,
                'epoch': yr,
                'base_ci95_width_m': round(float(ci_b[1] - ci_b[0]), 2),
                'fused_mean_m': round(float(rj['height_m']), 2),
                'fused_ci95_m': [round(ci_j[0], 2), round(ci_j[1], 2)],
                'fused_ci95_width_m': round(float(ci_j[1] - ci_j[0]), 2),
                'fisher_fused_mean_m': round(float(ff['height_m']), 2),
                'fisher_ci95_m': [round(float(ff['ci_lo']), 2), round(float(ff['ci_hi']), 2)],
                'fisher_fused_ci95_width_m': round(float(ff['ciw_m']), 2),
                'verdict': str(rj.get('tomography_verdict', '')),
                'dx_align_m': round(float(ep_al.get('dx_align_m', 0.0)), 3),
                'dy_align_m': round(float(ep_al.get('dy_align_m', 0.0)), 3),
                'dz_align_m': round(float(ep_al.get('dz_align_m', 0.0)), 3),
                'n_ground_matches': int(ep_al.get('n_ground_matches', 0)),
                'chm_corr_before': round(float(ep_al.get('chm_corr_before', 0.0)), 3),
                'chm_corr_after': round(float(ep_al.get('chm_corr_after', 0.0)), 3),
            }
        pair_results.append({'ref_v': ref_v, 'fus_v': fus_v})
    return {'prim_per_var': prim_per_var, 'pair_results': pair_results, 'ov': ov}


def _ablation_row_v14(variant: str, desc: str, ta: dict[str, Any], tb: dict[str, Any], tc: dict[str, Any]) -> dict[str, Any]:
    s_ta = ta[variant]['summary']
    b_all = tb[variant]
    s_tb = b_all['overall_strict']
    c_tb = b_all['clean_strict_n51']
    bins = {b['label']: b['mean']['rmse_m'] for b in b_all['slope_bins_strict']}
    s_tc = tc[variant]['summary']
    return {
        'variant': variant,
        'description': desc,
        'ta_rmse_m': s_ta['mean']['rmse_m'],
        'ta_mae_m': s_ta['mean']['mae_m'],
        'ta_lean4_rmse_m': s_ta['lean4']['rmse_m'],
        'ta_base_med_m': s_ta['base_median_m'],
        'ta_jumps_gt_3p5m': s_ta['jumps_gt_3p5m'],
        'ta_skel_med_m': s_ta['skel_med_rmse_m'],
        'ta_skel_mean_m': s_ta['skel_mean_rmse_m'],
        'ta_ci95_exact': s_ta['ci95_exact'],
        'ta_ci95_width_med_m': s_ta['ci95_width_med_m'],
        'tb_strict_rmse_m': s_tb['mean']['rmse_m'],
        'tb_strict_mae_m': s_tb['mean']['mae_m'],
        'tb_strict_bias_m': s_tb['mean']['bias_m'],
        'tb_strict_r2': s_tb['mean']['r2'],
        'tb_clean_n51_rmse_m': c_tb['mean']['rmse_m'],
        'tb_slope_lt15_rmse_m': bins.get('<15°', ''),
        'tb_slope_15_30_rmse_m': bins.get('15–30°', ''),
        'tb_slope_ge30_rmse_m': bins.get('>=30°', ''),
        'tb_strict_ci95_exact': s_tb['ci95_exact'],
        'tb_strict_ci95_1p5m': s_tb['ci95_1p5m'],
        'tb_strict_ci95_width_med_m': s_tb['ci95_width_med_m'],
        'tc_rep_mad_m': s_tc['mad_m'],
        'tc_rep_mean_abs_m': s_tc['mean_abs_m'],
        'tc_ci95_overlap': s_tc['ci95_overlap_count'],
        'tc_fused_ci95_width_med_m': s_tc['fisher_fused_ci95_width_med_m'],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase 10 (v14) zero-tuning Track A/B/C benchmark.')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cqr_v14 = load_cqr_v14(CQR_V14_JSON)
    v10_full = json.loads(V10_FULL_JSON.read_text(encoding='utf-8'))
    overlay_payload: dict[str, np.ndarray] = {}

    ctx = multiprocessing.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_worker_init) as ex:
        # Track A
        print(f'\n=== TRACK A: WEISER ALS+TLS ({VARIANTS_V14}) ===', flush=True)
        ta_jobs = v10_full['variants']['v10a_phys']['track_a']['trees']
        ta_recs = {v: [] for v in VARIANTS_V14}
        ta_skels = {v: [] for v in VARIANTS_V14}
        for res_i in ex.map(_eval_track_a_one, ta_jobs, chunksize=2):
            overlay_payload.update(res_i['ov'])
            for v in VARIANTS_V14:
                rec = res_i['per_var'][v]
                ta_recs[v].append(rec)
                if rec['skeleton_3d'] is not None:
                    ta_skels[v].append(rec['skeleton_3d'])
        ta = {}
        for v in VARIANTS_V14:
            recs, sks = ta_recs[v], ta_skels[v]
            lean4 = [r for r in recs if r['true_lean_deg'] >= 4.0]
            s = {
                'n_trees': len(recs),
                'n_tls_skeletons': len(sks),
                'mean': b7._err_stats([r['err_m'] for r in recs]),
                'map': b7._err_stats([r['map_err_m'] for r in recs]),
                'lean4': b7._err_stats([r['err_m'] for r in lean4]),
                'jumps_gt_3p5m': int(sum(1 for r in recs if r['base_err_m'] > 3.5)),
                'base_median_m': round(float(np.median([r['base_err_m'] for r in recs])), 2),
                'ci95_exact': round(float(np.mean([r['ci95_exact'] for r in recs])), 3),
                'ci95_width_med_m': round(float(np.median([r['ci95_width_m'] for r in recs])), 2),
                'skel_med_rmse_m': round(float(np.median([x['centerline_rmse_m'] for x in sks])), 3),
                'skel_mean_rmse_m': round(float(np.mean([x['centerline_rmse_m'] for x in sks])), 3),
                'tip_bias_med_m': round(float(np.median([r['tip_bias_m'] for r in recs])), 4),
                'graph_changed_count': int(sum(1 for r in recs if r['changed_by_graph'])),
            }
            print(f"  {v:16s}: RMSE={s['mean']['rmse_m']:.3f} Lean4={s['lean4']['rmse_m']:.3f} SkelMed={s['skel_med_rmse_m']:.3f} CI95={s['ci95_exact']:.3f} (w={s['ci95_width_med_m']:.2f}m)", flush=True)
            ta[v] = {'summary': s, 'trees': recs}

        # Track B
        print(f'\n=== TRACK B: BC BIGTREE OOS ({VARIANTS_V14}) ===', flush=True)
        tb_jobs = v10_full['variants']['v10a_phys']['track_b']['trees']
        tb_recs = {v: [] for v in VARIANTS_V14}
        for res_i in ex.map(_eval_track_b_one, tb_jobs, chunksize=3):
            overlay_payload.update(res_i['ov'])
            for v in VARIANTS_V14:
                tb_recs[v].append(res_i['per_var'][v])
        tb = {}
        for v in VARIANTS_V14:
            blk = _summarize_track_b_variant(tb_recs[v])
            s_str = blk['overall_strict']
            c_str = blk['clean_strict_n51']
            b30 = blk['slope_bins_strict'][-1]
            print(
                f"  {v:16s}: Strict={s_str['mean']['rmse_m']:.3f} bias={s_str['mean']['bias_m']:.3f} Clean={c_str['mean']['rmse_m']:.3f} | "
                f">=30={b30['mean']['rmse_m']:.3f} CI95={s_str['ci95_exact']:.3f} (w={s_str['ci95_width_med_m']:.2f}m)",
                flush=True,
            )
            tb[v] = blk

        # Track C
        print(f'\n=== TRACK C: COASTAL BC CAMPAIGN ({VARIANTS_V14}) ===', flush=True)
        vc = json.loads(VETTED_JSON.read_text(encoding='utf-8'))['candidates']
        old_by_cid = {r['candidate_id']: r for r in json.loads(OLD_STEM_JSON.read_text(encoding='utf-8'))['primary']}
        v3_tr = json.loads(V3_JSON.read_text(encoding='utf-8'))
        v3_prim = {c['candidate_id']: c for c in v3_tr['candidates']}
        v3_ref = {(c['candidate_id'], str(c['epoch'])): c for c in v3_tr.get('reflights', [])}
        v10_cb_map = _read_csv_map(V6_DIR / 'coastal_bc_field_targets_v10.csv', 'Candidate_ID')
        cid_to_code = {k: v['Case_Code'] for k, v in v10_cb_map.items() if v.get('Case_Code')}
        tc_jobs = []
        for c in vc:
            cid = c['candidate_id']
            v3_t = v3_prim[cid]['terrain_review']
            ep_list = [
                {'year': str(ep['year']), 'ref_apex_xyz': v3_ref[(cid, str(ep['year']))]['terrain_review']['apex_xyz']}
                for ep in c.get('multi_epoch', []) if (cid, str(ep['year'])) in v3_ref
            ]
            tc_jobs.append({
                'candidate_id': cid,
                'case_code': cid_to_code.get(cid, c.get('case_code', cid)),
                'up_en': old_by_cid[cid]['upslope_unit_east_north'],
                'apex_xyz': v3_t['apex_xyz'],
                'nadir_tin_m': float(v3_t.get('nadir_height_m', 0.0)),
                'epochs': ep_list,
            })

        prim_by_v = {v: [] for v in VARIANTS_V14}
        ref_by_v = {v: [] for v in VARIANTS_V14}
        fus_by_v = {v: [] for v in VARIANTS_V14}
        for res_i in ex.map(_eval_track_c_one, tc_jobs, chunksize=1):
            overlay_payload.update(res_i['ov'])
            for v in VARIANTS_V14:
                prim_by_v[v].append(res_i['prim_per_var'][v])
            for pair in res_i['pair_results']:
                for v in VARIANTS_V14:
                    ref_by_v[v].append(pair['ref_v'][v])
                    fus_by_v[v].append(pair['fus_v'][v])
        tc = {}
        for v in VARIANTS_V14:
            refs, fusd = ref_by_v[v], fus_by_v[v]
            ad = np.abs(np.array([r['delta_m'] for r in refs], dtype=np.float64))
            rep = {
                'mad_m': round(float(np.median(ad)), 2),
                'mean_abs_m': round(float(np.mean(ad)), 2),
                'max_abs_m': round(float(np.max(ad)), 2),
                'ci95_overlap_count': int(sum(1 for r in refs if r['ci95_overlap'])),
                'n_pairs': len(refs),
                'verdict_consistent_count': int(sum(1 for r in refs if r['base_verdict'] == r['ref_verdict'])),
                'base_ci95_width_med_m': round(float(np.median([r['base_ci95_width_m'] for r in fusd])), 2),
                'joint_fused_ci95_width_med_m': round(float(np.median([r['fused_ci95_width_m'] for r in fusd])), 2),
                'fisher_fused_ci95_width_med_m': round(float(np.median([r['fisher_fused_ci95_width_m'] for r in fusd])), 2),
            }
            print(f'  {v:16s}: {json.dumps(rep)}', flush=True)
            tc[v] = {'summary': rep, 'primaries': prim_by_v[v], 'reflights': refs, 'fused': fusd}

    np.savez_compressed(OVERLAYS_NPZ, **overlay_payload)

    descs = [
        ('v14a_phys_dtm', 'Phase 10 10-Class Structure-Excluded Neural DTM + Pure Physics'),
        ('v14b_omni_lite', 'Phase 10 Distilled SylvaOmniLiteV14 ONNX (<=35MB, v0=0.05m) + v14 Tracer + 6-Stratum CQR'),
        ('v14c_omni_cliff', 'Phase 10 SylvaOmniFullV14 + CliffAdapterV14 + Unclipped v14 Steep-Cliff Tomography'),
        ('v14d_flow', 'Phase 10 v14c + Bounded Residual SplineFlowMatcherV14 Trajectory Prior'),
        ('v14e_full', 'Phase 10 Flagship: v14d + Unsaturated 6-Stratum Mondrian Normalized CQR + Fisher Fusion'),
    ]
    prev_rows = _read_csv_rows(V13_ABLATION_CSV) if V13_ABLATION_CSV.exists() else []
    v14_rows = [_ablation_row_v14(v, d, ta, tb, tc) for v, d in descs]
    _write_csv_dicts(OUT_DIR / 'ablation_v14.csv', list(v14_rows[0].keys()), prev_rows + v14_rows)

    ta_meta = _read_csv_map(V6_DIR / 'track_a_v10.csv', 'Tree_ID')
    _write_csv_dicts(
        OUT_DIR / 'track_a_v14.csv',
        ['Tree_ID', 'Plot', 'Species', 'Slope_deg', 'True_H_m', 'True_Lean_deg', 'v14e_Full_m', 'v14e_Err_m', 'v14e_BaseErr_m', 'v14e_AxisErr_deg', 'v14e_3DRMSE_m', 'v14e_CI95_Lo_m', 'v14e_CI95_Hi_m', 'v14e_CI95_Width_m', 'v14e_CI95_Exact', 'v14e_Verdict'],
        [
            {
                'Tree_ID': r['tree_id'], 'Plot': ta_meta.get(r['tree_id'], {}).get('Plot', ''), 'Species': ta_meta.get(r['tree_id'], {}).get('Species', ''),
                'Slope_deg': round(float(r['slope_deg']), 2), 'True_H_m': r['true_h_m'], 'True_Lean_deg': r['true_lean_deg'],
                'v14e_Full_m': r['mean_m'], 'v14e_Err_m': r['err_m'], 'v14e_BaseErr_m': r['base_err_m'], 'v14e_AxisErr_deg': r['axis_err_deg'],
                'v14e_3DRMSE_m': (r['skeleton_3d']['centerline_rmse_m'] if r['skeleton_3d'] else ''),
                'v14e_CI95_Lo_m': r['ci95_m'][0], 'v14e_CI95_Hi_m': r['ci95_m'][1], 'v14e_CI95_Width_m': r['ci95_width_m'], 'v14e_CI95_Exact': r['ci95_exact'], 'v14e_Verdict': r['verdict'],
            }
            for r in ta['v14e_full']['trees']
        ],
    )

    tb_meta = _read_csv_map(V6_DIR / 'track_b_v10.csv', 'Reg_ID')
    _write_csv_dicts(
        OUT_DIR / 'track_b_v14.csv',
        ['Reg_ID', 'Nickname', 'Species', 'Strict', 'Slope_deg', 'Field_H_m', 'v14e_Full_m', 'v14e_Err_m', 'v14e_SigmaPhys_m', 'v14e_CI95_Lo_m', 'v14e_CI95_Hi_m', 'v14e_CI95_Width_m', 'v14e_CI95_Exact', 'v14e_CI95_1p5m', 'v14e_Verdict'],
        [
            {
                'Reg_ID': r['registry_id'], 'Nickname': tb_meta.get(r['registry_id'], {}).get('Nickname', ''), 'Species': tb_meta.get(r['registry_id'], {}).get('Species', ''),
                'Strict': int(bool(r['strict_match'])), 'Slope_deg': round(float(r['slope_deg']), 2), 'Field_H_m': r['field_height_m'],
                'v14e_Full_m': r['mean_m'], 'v14e_Err_m': r['err_m'], 'v14e_SigmaPhys_m': r['sigma_phys_m'],
                'v14e_CI95_Lo_m': r['ci95_m'][0], 'v14e_CI95_Hi_m': r['ci95_m'][1], 'v14e_CI95_Width_m': r['ci95_width_m'], 'v14e_CI95_Exact': r['ci95_exact'], 'v14e_CI95_1p5m': r['ci95_1p5m'], 'v14e_Verdict': r['verdict'],
            }
            for r in sorted(tb['v14e_full']['trees'], key=lambda x: -float(x['field_height_m']))
        ],
    )

    me_rows = []
    ref_map = {(r['case_code'], r['epoch']): r for r in tc['v14e_full']['reflights']}
    for rf in tc['v14e_full']['fused']:
        rr = ref_map[(rf['case_code'], rf['epoch'])]
        me_rows.append({
            'Case_Code': rf['case_code'], 'Epoch': rf['epoch'],
            'v14e_Base_m': rr['base_mean_m'], 'v14e_Ref_m': rr['ref_mean_m'], 'v14e_Delta_m': rr['delta_m'],
            'v14e_CI_Overlap': rr['ci95_overlap'], 'v14e_Joint_m': rf['fused_mean_m'], 'v14e_Joint_CIW_m': rf['fused_ci95_width_m'],
            'v14e_Fisher_m': rf['fisher_fused_mean_m'], 'v14e_Fisher_CIW_m': rf['fisher_fused_ci95_width_m'],
        })
    _write_csv_dicts(OUT_DIR / 'multi_epoch_v14.csv', list(me_rows[0].keys()), me_rows)
    _write_csv_dicts(
        OUT_DIR / 'track_c_v14.csv',
        ['Candidate_ID', 'Case_Code', 'Slope_deg', 'Nadir_TIN_m', 'v14e_Mean_m', 'CI95_Lo_m', 'CI95_Hi_m', 'CI95_Width_m', 'Verdict'],
        [
            {
                'Candidate_ID': r['candidate_id'], 'Case_Code': r['case_code'], 'Slope_deg': round(float(r['slope_deg']), 2),
                'Nadir_TIN_m': round(float(r['nadir_tin_m']), 2), 'v14e_Mean_m': r['mean_m'],
                'CI95_Lo_m': r['ci95_m'][0], 'CI95_Hi_m': r['ci95_m'][1], 'CI95_Width_m': r['ci95_width_m'], 'Verdict': r['verdict'],
            }
            for r in sorted(tc['v14e_full']['primaries'], key=lambda x: -float(x['mean_m']))
        ],
    )

    elapsed = round(time.perf_counter() - t0, 2)
    summary_payload = {
        'stage': 'phase10_v14_benchmark',
        'elapsed_total_s': elapsed,
        'cqr_v14': cqr_v14,
        'ablation_table': prev_rows + v14_rows,
        'variants': {v: {'track_a': ta[v], 'track_b': tb[v], 'track_c': tc[v]} for v in VARIANTS_V14},
    }
    SUMMARY_JSON.write_text(json.dumps(summary_payload, indent=2), encoding='utf-8')
    print(f'[Phase 10 Benchmark Complete in {elapsed:.1f}s -> {SUMMARY_JSON}]', flush=True)


if __name__ == '__main__':
    main()
