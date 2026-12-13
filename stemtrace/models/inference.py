"""CPU-safe model calibration loaders and lazy PyTorch neural inference wrappers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def torch_available() -> bool:
    """Return True only when PyTorch can be imported cleanly in the active environment."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def load_cqr_calibration(path: str | Path | None) -> dict[str, Any] | None:
    """Load Normalized Conformalized Quantile Regression calibration JSON (`q_global`, `regime_q`)."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'CQR calibration JSON not found: {p}')
    data = json.loads(p.read_text(encoding='utf-8'))
    if 'q_global' not in data:
        if 'q95_norm' in data:
            data['q_global'] = float(data['q95_norm'])
            data.setdefault('alpha', 0.05)
            data.setdefault('score_mode', 'cqr')
        else:
            raise ValueError(f'Invalid CQR calibration file {p}: missing q_global / q95_norm')
    return data


def load_precomputed_ptv3_preds(path: str | Path) -> dict[str, np.ndarray]:
    """Load cached `.npz` TreePrompt-PTv3v2 predictions (`p_wood`, `stem_axis_probs`, `stem_offset_xy`)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Precomputed PTv3v2 predictions not found: {p}')
    with np.load(p, allow_pickle=False) as z:
        out: dict[str, np.ndarray] = {}
        for k in z.files:
            out[k] = np.asarray(z[k])
    return out


def load_precomputed_spline_samples(path: str | Path) -> dict[str, Any]:
    """Load cached `SplineFlowMatcherV11` samples `.npz` keyed by `keys` or `record_id`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Precomputed SplineFlow samples not found: {p}')
    with np.load(p, allow_pickle=False) as z:
        if 'keys' in z.files and 'samples_rel_m' in z.files:
            ids = [str(x) for x in z['keys']]
            samples = np.asarray(z['samples_rel_m'], dtype=np.float64)
            bm_means = np.asarray(z['flow_h_mean_m'], dtype=np.float64) if 'flow_h_mean_m' in z.files else None
            bm_stds = np.asarray(z['flow_h_sd_m'], dtype=np.float64) if 'flow_h_sd_m' in z.files else None
            by_id = {
                rid: {
                    'samples_rel_m': samples[i],
                    'h_mean': float(bm_means[i]) if bm_means is not None else float('nan'),
                    'h_std': float(bm_stds[i]) if bm_stds is not None else float('nan'),
                }
                for i, rid in enumerate(ids)
            }
            return {'by_id': by_id, 'n_records': len(ids)}

        ids = [str(x) for x in z['record_id']]
        samples = np.asarray(z['h_samples'], dtype=np.float64)
        bm_means = np.asarray(z['h_mean'], dtype=np.float64) if 'h_mean' in z.files else np.mean(samples, axis=1)
        bm_stds = np.asarray(z['h_std'], dtype=np.float64) if 'h_std' in z.files else np.std(samples, axis=1)
        by_id = {
            rid: {
                'h_samples': samples[i],
                'h_mean': float(bm_means[i]),
                'h_std': float(bm_stds[i]),
            }
            for i, rid in enumerate(ids)
        }
        return {'by_id': by_id, 'n_records': len(ids)}


def run_neural_inference_if_requested(
    checkpoint_path: str | Path | None,
    *,
    device: str = 'cpu',
) -> Any:
    """Lazy-import PyTorch checkpoint loader (explicitly errors only if `--ptv3-ckpt` is passed without torch)."""
    if checkpoint_path is None:
        return None
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            'PyTorch is not installed in the active CPU environment; run physics-only mode or precompute predictions.'
        ) from exc
    p = Path(checkpoint_path)
    if not p.exists():
        raise FileNotFoundError(f'Neural checkpoint not found: {p}')
    return torch.load(str(p), map_location=device, weights_only=False)


def cluster_panoptic_lite_v13(
    pts_xyz: np.ndarray,
    sem9_probs: np.ndarray,
    seed_prob: np.ndarray,
    center_off_xyz: np.ndarray,
    emb16: np.ndarray,
    *,
    min_tree_pts: int = 24,
    seed_thresh: float = 0.25,
    min_sep_xy_m: float = 2.0,
    max_assign_dist_m: float = 5.5,
    min_emb_cos: float = 0.30,
) -> dict[str, Any]:
    """Zero-PyTorch panoptic tree instance clustering on `TreeWood|TreeLeaf` points from `SylvaOmniLite`."""
    pts = np.asarray(pts_xyz, dtype=np.float64)[:, :3]
    probs = np.asarray(sem9_probs, dtype=np.float64)
    seeds = np.asarray(seed_prob, dtype=np.float64)
    cen_off = np.asarray(center_off_xyz, dtype=np.float64)[:, :3]
    emb = np.asarray(emb16, dtype=np.float64)
    n = len(pts)
    if n == 0 or probs.shape[0] != n:
        return {'instance_ids': np.full(n, -1, dtype=np.int32), 'clusters': []}

    # Exclude predicted ground, low-veg, and all 5 anthropogenic structure classes (4..8)
    cls_pred = np.argmax(probs, axis=-1)
    p_tree_sem = probs[:, 1] + probs[:, 2]
    p_nontree = probs[:, 4:9].sum(axis=-1)
    is_tree_pt = (np.isin(cls_pred, (1, 2)) | (p_tree_sem > 0.45)) & (p_nontree < 0.40) & (cls_pred != 0)
    tree_idx = np.flatnonzero(is_tree_pt)
    if len(tree_idx) < min_tree_pts:
        return {'instance_ids': np.full(n, -1, dtype=np.int32), 'clusters': []}

    shifted_xy = pts[tree_idx, :2] + np.clip(cen_off[tree_idx, :2], -8.0, 8.0)
    emb_u = emb[tree_idx] / np.maximum(np.linalg.norm(emb[tree_idx], axis=1, keepdims=True), 1e-6)
    sal = seeds[tree_idx] * np.clip(p_tree_sem[tree_idx], 0.1, 1.0)

    # Sort high-salience seeds + fallback peak heights in canopy so tall crowns never miss a seed
    cand_local = np.flatnonzero(sal >= float(seed_thresh))
    if len(cand_local) == 0:
        cand_local = np.argsort(sal)[-min(16, len(sal)):]
    cand_order = cand_local[np.argsort(-sal[cand_local])]

    center_xys: list[np.ndarray] = []
    center_embs: list[np.ndarray] = []
    for loc in cand_order:
        xy_c = shifted_xy[loc]
        if any(float(np.hypot(xy_c[0] - cx[0], xy_c[1] - cx[1])) < float(min_sep_xy_m) for cx in center_xys):
            continue
        near = np.hypot(shifted_xy[:, 0] - xy_c[0], shifted_xy[:, 1] - xy_c[1]) <= float(min_sep_xy_m)
        w_n = np.maximum(sal[near], 0.05)
        e_proto = (emb_u[near] * w_n[:, None]).sum(axis=0)
        e_proto /= max(float(np.linalg.norm(e_proto)), 1e-6)
        center_xys.append(xy_c)
        center_embs.append(e_proto)
        if len(center_xys) >= 128:
            break

    if not center_xys:
        return {'instance_ids': np.full(n, -1, dtype=np.int32), 'clusters': []}

    c_xy = np.stack(center_xys, axis=0)
    c_emb = np.stack(center_embs, axis=0)
    d2_mat = (shifted_xy[:, 0:1] - c_xy[:, 0][None, :]) ** 2 + (shifted_xy[:, 1:2] - c_xy[:, 1][None, :]) ** 2
    cos_mat = emb_u @ c_emb.T
    # Joint spatial + embedding affinity matching SegmentAnyTree / Panoptic 16-D space
    dist_mat = np.sqrt(d2_mat) - 2.0 * np.maximum(cos_mat, 0.0)
    best_c = np.argmin(dist_mat, axis=1)
    best_d = np.sqrt(d2_mat[np.arange(len(tree_idx)), best_c])
    best_cos = cos_mat[np.arange(len(tree_idx)), best_c]
    assigned = np.where((best_d <= float(max_assign_dist_m)) & (best_cos >= float(min_emb_cos) - 0.5), best_c, -1)

    inst_ids = np.full(n, -1, dtype=np.int32)
    clusters: list[dict[str, Any]] = []
    out_id = 0
    for cid_raw in range(len(center_xys)):
        mloc = assigned == cid_raw
        if int(mloc.sum()) < min_tree_pts:
            continue
        g_idx = tree_idx[mloc]
        c_pts = pts[g_idx]
        z_max = float(np.percentile(c_pts[:, 2], 99.5))
        top_m = c_pts[:, 2] >= (z_max - 1.2)
        ap_xy = c_pts[top_m, :2].mean(axis=0) if top_m.any() else c_pts[int(np.argmax(c_pts[:, 2])), :2]
        inst_ids[g_idx] = out_id
        clusters.append({
            'cluster_id': out_id,
            'apex_xyz': [float(ap_xy[0]), float(ap_xy[1]), z_max],
            'centroid_xyz': [float(c_pts[:, 0].mean()), float(c_pts[:, 1].mean()), float(c_pts[:, 2].mean())],
            'n_points': int(len(g_idx)),
            'mean_wood_prob': round(float(probs[g_idx, 1].mean()), 4),
            'max_z': round(z_max, 3),
        })
        out_id += 1

    clusters.sort(key=lambda c: -float(c['max_z']))
    return {'instance_ids': inst_ids, 'clusters': clusters}


def predict_omni_tile(
    pts_xyz: np.ndarray,
    phys: np.ndarray,
    flags: np.ndarray,
    *,
    apex_xyz: np.ndarray | None = None,
    has_prompt: float = 0.0,
    runner: Any = None,
    tta_folds: int = 1,
    max_pts: int = 45000,
) -> dict[str, np.ndarray]:
    """Run dense CPU `SylvaOmniLite` ONNX inference on any tile, interpolating back via cKDTree if subsampled."""
    from scipy.spatial import cKDTree
    from stemtrace.models.onnx_runtime import SylvaOmniLiteOnnxRunner

    pts = np.asarray(pts_xyz, dtype=np.float32)[:, :3]
    ph = np.asarray(phys, dtype=np.float32)
    fl = np.asarray(flags, dtype=np.float32)
    n = len(pts)
    r_eff = runner if runner is not None else SylvaOmniLiteOnnxRunner()

    if n > int(max_pts):
        sub_idx = np.sort(np.random.default_rng(13 + n).choice(n, size=int(max_pts), replace=False))
        pts_in, ph_in = pts[sub_idx], ph[sub_idx]
    else:
        sub_idx = None
        pts_in, ph_in = pts, ph

    org = pts_in.min(axis=0)
    pts_rel = (pts_in - org[None, :]).astype(np.float32)
    ap_rel = (
        (np.asarray(apex_xyz, dtype=np.float32)[:3] - org).astype(np.float32)
        if apex_xyz is not None
        else (pts_in.mean(axis=0) - org).astype(np.float32)
    )
    out = r_eff.predict_crop(pts_rel, ph_in, fl, ap_rel, has_prompt=has_prompt, v0=0.08, tta_folds=tta_folds)
    # Restore to input coordinate frame (`pts` world/crop frame)
    out_w = dict(out)
    out_w['stem_xy'] = out['stem_xy'] + org[None, :2]
    out_w['base_xy'] = out['base_xy'] + org[None, :2]
    out_w['apex_xyz'] = out['apex_xyz'] + org[None, :]
    out_w['raw_xyz'] = pts_in.copy()

    if sub_idx is not None:
        _, nn = cKDTree(pts_in).query(pts, k=1)
        dense: dict[str, np.ndarray] = {'raw_xyz': pts.copy()}
        for k, v in out_w.items():
            if k == 'raw_xyz':
                continue
            dense[k] = v[nn] if (isinstance(v, np.ndarray) and len(v) == len(pts_in)) else v
        return dense
    return out_w


def cluster_panoptic_lite_v14(
    pts_xyz: np.ndarray,
    sem_probs: np.ndarray,
    seed_prob: np.ndarray,
    center_off_xyz: np.ndarray,
    emb16: np.ndarray,
    *,
    min_tree_pts: int = 24,
    seed_thresh: float = 0.22,
    min_sep_xy_m: float = 1.8,
    max_assign_dist_m: float = 5.5,
    min_emb_cos: float = 0.30,
    max_clusters: int = 256,
) -> dict[str, Any]:
    """Zero-PyTorch 10-class (or 9-class) panoptic tree clustering for `SylvaOmniLiteV14`."""
    pts = np.asarray(pts_xyz, dtype=np.float64)[:, :3]
    probs = np.asarray(sem_probs, dtype=np.float64)
    seeds = np.asarray(seed_prob, dtype=np.float64)
    cen_off = np.asarray(center_off_xyz, dtype=np.float64)[:, :3]
    emb = np.asarray(emb16, dtype=np.float64)
    n = len(pts)
    if n == 0 or probs.shape[0] != n:
        return {'instance_ids': np.full(n, -1, dtype=np.int32), 'clusters': []}

    # Exclude ground (0), low-veg (3), and all non-tree anthropogenic/rock classes (4..9 or 4..8)
    cls_pred = np.argmax(probs, axis=-1)
    p_tree_sem = probs[:, 1] + probs[:, 2]
    p_nontree = probs[:, 4:].sum(axis=-1)
    is_tree_pt = (np.isin(cls_pred, (1, 2)) | (p_tree_sem > 0.45)) & (p_nontree < 0.40) & (cls_pred != 0)
    tree_idx = np.flatnonzero(is_tree_pt)
    if len(tree_idx) < min_tree_pts:
        return {'instance_ids': np.full(n, -1, dtype=np.int32), 'clusters': []}

    shifted_xy = pts[tree_idx, :2] + np.clip(cen_off[tree_idx, :2], -8.0, 8.0)
    emb_u = emb[tree_idx] / np.maximum(np.linalg.norm(emb[tree_idx], axis=1, keepdims=True), 1e-6)
    sal = seeds[tree_idx] * np.clip(p_tree_sem[tree_idx], 0.1, 1.0)

    cand_local = np.flatnonzero(sal >= float(seed_thresh))
    if len(cand_local) == 0:
        cand_local = np.argsort(sal)[-min(16, len(sal)):]
    cand_order = cand_local[np.argsort(-sal[cand_local])]

    center_xys: list[np.ndarray] = []
    center_embs: list[np.ndarray] = []
    for loc in cand_order:
        xy_c = shifted_xy[loc]
        if any(float(np.hypot(xy_c[0] - cx[0], xy_c[1] - cx[1])) < float(min_sep_xy_m) for cx in center_xys):
            continue
        near = np.hypot(shifted_xy[:, 0] - xy_c[0], shifted_xy[:, 1] - xy_c[1]) <= float(min_sep_xy_m)
        w_n = np.maximum(sal[near], 0.05)
        e_proto = (emb_u[near] * w_n[:, None]).sum(axis=0)
        e_proto /= max(float(np.linalg.norm(e_proto)), 1e-6)
        center_xys.append(xy_c)
        center_embs.append(e_proto)
        if len(center_xys) >= int(max_clusters):
            break

    if not center_xys:
        return {'instance_ids': np.full(n, -1, dtype=np.int32), 'clusters': []}

    c_xy = np.stack(center_xys, axis=0)
    c_emb = np.stack(center_embs, axis=0)
    d2_mat = (shifted_xy[:, 0:1] - c_xy[:, 0][None, :]) ** 2 + (shifted_xy[:, 1:2] - c_xy[:, 1][None, :]) ** 2
    cos_mat = emb_u @ c_emb.T
    dist_mat = np.sqrt(d2_mat) - 2.0 * np.maximum(cos_mat, 0.0)
    best_c = np.argmin(dist_mat, axis=1)
    best_d = np.sqrt(d2_mat[np.arange(len(tree_idx)), best_c])
    best_cos = cos_mat[np.arange(len(tree_idx)), best_c]
    assigned = np.where((best_d <= float(max_assign_dist_m)) & (best_cos >= float(min_emb_cos) - 0.5), best_c, -1)

    inst_ids = np.full(n, -1, dtype=np.int32)
    clusters: list[dict[str, Any]] = []
    out_id = 0
    struct_end = 9 if probs.shape[1] >= 10 else probs.shape[1]
    for cid_raw in range(len(center_xys)):
        mloc = assigned == cid_raw
        if int(mloc.sum()) < min_tree_pts:
            continue
        g_idx = tree_idx[mloc]
        c_pts = pts[g_idx]
        z_max = float(np.percentile(c_pts[:, 2], 99.5))
        top_m = c_pts[:, 2] >= (z_max - 1.2)
        ap_xy = c_pts[top_m, :2].mean(axis=0) if top_m.any() else c_pts[int(np.argmax(c_pts[:, 2])), :2]
        inst_ids[g_idx] = out_id
        clusters.append({
            'cluster_id': out_id,
            'apex_xyz': [float(ap_xy[0]), float(ap_xy[1]), z_max],
            'centroid_xyz': [float(c_pts[:, 0].mean()), float(c_pts[:, 1].mean()), float(c_pts[:, 2].mean())],
            'n_points': int(len(g_idx)),
            'mean_wood_prob': round(float(probs[g_idx, 1].mean()), 4),
            'mean_leaf_prob': round(float(probs[g_idx, 2].mean()), 4),
            'mean_structure_prob': round(float(probs[g_idx, 4:struct_end].sum(axis=-1).mean()), 4),
            'max_z': round(z_max, 3),
        })
        out_id += 1

    clusters.sort(key=lambda c: -float(c['max_z']))
    return {'instance_ids': inst_ids, 'clusters': clusters}


def predict_omni_tile_v14(
    pts_xyz: np.ndarray,
    phys: np.ndarray,
    flags: np.ndarray,
    *,
    apex_xyz: np.ndarray | None = None,
    has_prompt: float = 0.0,
    runner: Any = None,
    tta_folds: int = 1,
    max_pts: int = 45000,
    use_c99: bool = True,
) -> dict[str, np.ndarray]:
    """Run dense CPU `SylvaOmniLiteV14` ONNX inference (`v0=0.05m`, 10-class) on any tile."""
    from scipy.spatial import cKDTree
    from stemtrace.models.onnx_runtime import SylvaOmniLiteV14OnnxRunner

    pts = np.asarray(pts_xyz, dtype=np.float32)[:, :3]
    ph = np.asarray(phys, dtype=np.float32)
    fl = np.asarray(flags, dtype=np.float32)
    n = len(pts)
    r_eff = runner if runner is not None else SylvaOmniLiteV14OnnxRunner()

    if n > int(max_pts):
        sub_idx = np.sort(np.random.default_rng(17 + n).choice(n, size=int(max_pts), replace=False))
        pts_in, ph_in = pts[sub_idx], ph[sub_idx]
    else:
        sub_idx = None
        pts_in, ph_in = pts, ph

    org = pts_in.min(axis=0)
    pts_rel = (pts_in - org[None, :]).astype(np.float32)
    ap_rel = (
        (np.asarray(apex_xyz, dtype=np.float32)[:3] - org).astype(np.float32)
        if apex_xyz is not None
        else (pts_in.mean(axis=0) - org).astype(np.float32)
    )
    out = r_eff.predict_crop(
        pts_rel,
        ph_in,
        fl,
        ap_rel,
        has_prompt=has_prompt,
        v0=0.05,
        tta_folds=tta_folds,
        use_c99=use_c99,
    )
    out_w = dict(out)
    out_w['stem_xy'] = out['stem_xy'] + org[None, :2]
    out_w['base_xy'] = out['base_xy'] + org[None, :2]
    out_w['apex_xyz'] = out['apex_xyz'] + org[None, :]
    out_w['raw_xyz'] = pts_in.copy()

    if sub_idx is not None:
        _, nn = cKDTree(pts_in).query(pts, k=1)
        dense: dict[str, np.ndarray] = {'raw_xyz': pts.copy()}
        for k, v in out_w.items():
            if k == 'raw_xyz':
                continue
            dense[k] = v[nn] if (isinstance(v, np.ndarray) and len(v) == len(pts_in)) else v
        return dense
    return out_w
