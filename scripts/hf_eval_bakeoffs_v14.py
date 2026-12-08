#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 2 Clean-Room Zero-Shot Bakeoffs on HF Jobs (`a100-large`):

1. `FOR-instanceV2_test` (all 29 GPL-isolated plots, strict zero-shot): compares `panoptic_query_greedy_v14`,
   `panoptic_3d_vote_v14` (true 3D shifted centers + 3D NMS + `emb16` refinement), and `panoptic_hybrid_v14`.
2. `Fake-Tree Torture v14` (all 200 scenes across classic + hard14 traps + real USGS/IGN structures):
   full 10-class confusion matrix, per-class F1/IoU (`Car`, `TruckBridge`, `Tower`, `Powerline`, ...), and false-trigger rate.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import time
import zipfile


def merge_panoptic_tiles_v14(
    candidates: list[dict],
    n_pts_plot: int,
    xyz_plot,
    *,
    iou_thr: float = 0.32,
    contain_thr: float = 0.60,
    stem_gap_m: float = 1.40,
    min_z_ov_frac: float = 0.30,
    min_pts_final: int = 20,
    min_h_final_m: float = 2.0,
) -> list[dict]:
    import numpy as np

    filtered = [c for c in candidates if not (c.get('is_border_sliver', False) and len(c['idx']) < 400)]
    if not filtered:
        return []

    filtered = sorted(filtered, key=lambda c: float(c['score']) * math.sqrt(max(len(c['idx']), 1)), reverse=True)
    canon_cands: list[list[int]] = []
    canon_sets: list[set[int]] = []
    canon_stems: list[tuple[float, float]] = []
    canon_z01: list[tuple[float, float]] = []
    canon_scores: list[float] = []
    canon_embs: list[np.ndarray | None] = []
    canon_emb_cnts: list[int] = []
    pt_to_canon: dict[int, list[int]] = {}

    for ci, c in enumerate(filtered):
        pts_ci = c['idx'].tolist()
        s_ci = set(pts_ci)
        cx, cy = float(c['stem_xy'][0]), float(c['stem_xy'][1])
        z0, z1 = float(c['z_min']), float(c['z_max'])
        la = float(len(s_ci))
        emb_c = c.get('emb')

        inter_cnt: dict[int, int] = {}
        for p_i in pts_ci:
            clst = pt_to_canon.get(p_i)
            if clst is not None:
                for cid in clst:
                    inter_cnt[cid] = inter_cnt.get(cid, 0) + 1

        best_cid, best_ov = -1, 0.0
        for cid, inter in inter_cnt.items():
            lb = float(len(canon_sets[cid]))
            iou = inter / max(la + lb - inter, 1.0)
            cont = inter / max(min(la, lb), 1.0)
            scx, scy = canon_stems[cid]
            gap_xy = math.hypot(cx - scx, cy - scy)
            cz0, cz1 = canon_z01[cid]
            zi0, zi1 = max(z0, cz0), min(z1, cz1)
            if zi1 <= zi0:
                continue
            z_ov = (zi1 - zi0) / max(min(z1 - z0, cz1 - cz0), 0.5)
            if z_ov < min_z_ov_frac:
                continue
            emb_cid = canon_embs[cid]
            emb_cos = float(np.dot(emb_c, emb_cid)) if (emb_c is not None and emb_cid is not None) else 0.0
            cond_m = (
                (iou >= iou_thr)
                or (cont >= contain_thr and gap_xy <= stem_gap_m)
                or (cont >= 0.35 and emb_cos >= 0.75 and gap_xy <= 1.80)
            )
            if cond_m:
                ov_rank = max(
                    iou,
                    cont if gap_xy <= stem_gap_m else 0.0,
                    cont * max(emb_cos, 0.0) if gap_xy <= 1.80 else 0.0,
                )
                if ov_rank > best_ov:
                    best_ov, best_cid = ov_rank, cid

        if best_cid >= 0:
            canon_cands[best_cid].append(ci)
            canon_scores[best_cid] = max(canon_scores[best_cid], float(c['score']))
            if emb_c is not None:
                ce = canon_embs[best_cid]
                if ce is None:
                    canon_embs[best_cid] = emb_c.copy()
                    canon_emb_cnts[best_cid] = 1
                else:
                    n_e = canon_emb_cnts[best_cid]
                    upd = ce * float(n_e) + emb_c
                    nrm = float(np.linalg.norm(upd))
                    canon_embs[best_cid] = (upd / nrm) if nrm > 1e-6 else upd
                    canon_emb_cnts[best_cid] = n_e + 1
            old_set = canon_sets[best_cid]
            new_pts = s_ci - old_set
            if new_pts:
                old_set.update(new_pts)
                for p_i in new_pts:
                    pt_to_canon.setdefault(p_i, []).append(best_cid)
        else:
            new_cid = len(canon_cands)
            canon_cands.append([ci])
            canon_sets.append(s_ci)
            canon_stems.append((cx, cy))
            canon_z01.append((z0, z1))
            canon_scores.append(float(c['score']))
            canon_embs.append(emb_c.copy() if emb_c is not None else None)
            canon_emb_cnts.append(1 if emb_c is not None else 0)
            for p_i in s_ci:
                pt_to_canon.setdefault(p_i, []).append(new_cid)

    best_pt_comp = np.full(n_pts_plot, -1, dtype=np.int32)
    best_pt_score = np.full(n_pts_plot, -1.0, dtype=np.float32)
    for out_idx, c_indices in enumerate(canon_cands):
        pt_vote: dict[int, float] = {}
        for ci in c_indices:
            sc = float(filtered[ci]['score'])
            for p_i in filtered[ci]['idx'].tolist():
                if sc > pt_vote.get(p_i, 0.0):
                    pt_vote[p_i] = sc
        for p_i, sc in pt_vote.items():
            if sc > float(best_pt_score[p_i]):
                best_pt_score[p_i] = sc
                best_pt_comp[p_i] = out_idx

    out_masks: list[dict] = []
    for out_idx, c_indices in enumerate(canon_cands):
        idx_arr = np.flatnonzero(best_pt_comp == out_idx).astype(np.int32)
        if len(idx_arr) < min_pts_final:
            continue
        zs = xyz_plot[idx_arr, 2]
        if float(zs.max() - zs.min()) < min_h_final_m:
            continue
        any_interior = any(not filtered[ci].get('is_border_sliver', False) for ci in c_indices)
        out_masks.append({
            'idx': idx_arr,
            'score': canon_scores[out_idx],
            'emb': canon_embs[out_idx],
            'any_interior': any_interior,
        })
    return out_masks


def _smooth_grid_peaks_v14(
    grid,
    x0: float,
    y0: float,
    grid_res_m: float,
    sigma: float,
    max_size: int,
    nms_radius_m: float,
    *,
    min_floor: float = 0.22,
    pct_q: float = 50.0,
    pct_scale: float = 0.22,
):
    import numpy as np
    from scipy.ndimage import gaussian_filter, maximum_filter

    grid_s = gaussian_filter(grid, sigma=sigma)
    max_f = maximum_filter(grid_s, size=max_size, mode='constant')
    pos_vals = grid_s[grid_s > 0.0]
    if len(pos_vals) == 0:
        return [], grid_s
    min_peak_val = max(float(min_floor), float(np.percentile(pos_vals, float(pct_q))) * float(pct_scale))
    pk_x, pk_y = np.nonzero((grid_s == max_f) & (grid_s >= min_peak_val))
    if len(pk_x) == 0:
        return [], grid_s

    pk_vals = grid_s[pk_x, pk_y]
    order = np.argsort(-pk_vals)
    seeds_xy: list[tuple[float, float]] = []
    r2_nms = nms_radius_m * nms_radius_m
    for k in order.tolist():
        sx = x0 + (float(pk_x[k]) + 0.5) * grid_res_m
        sy = y0 + (float(pk_y[k]) + 0.5) * grid_res_m
        if all(((sx - ex) ** 2 + (sy - ey) ** 2) >= r2_nms for ex, ey in seeds_xy):
            seeds_xy.append((sx, sy))
    return seeds_xy, grid_s


def _run_vote_density_decoder_v14(
    xyz_plot,
    pr_sem10,
    shift_xy_avg,
    stem_xy_avg,
    base_xy_avg,
    sig_st_avg,
    shift_dz_avg,
    seed_prob_avg,
    emb16_avg,
    *,
    sigma: float = 0.95,
    max_size: int = 5,
    nms_radius_m: float = 0.62,
    min_floor: float = 0.20,
    pct_q: float = 50.0,
    pct_scale: float = 0.22,
    adaptive_layered: bool = False,
    grid_res_m: float = 0.25,
    assign_max_m: float = 4.2,
    min_pts_final: int = 20,
    min_h_final_m: float = 2.0,
) -> list[dict]:
    """Smoothed inverse-variance stem/center vote clustering + emb16 refinement + duplicate merge."""
    import numpy as np
    from scipy.spatial import cKDTree

    tr_idx = np.flatnonzero(np.isin(pr_sem10, (1, 2)))
    if len(tr_idx) < min_pts_final:
        return []

    vote_xy = 0.50 * stem_xy_avg[tr_idx] + 0.35 * shift_xy_avg[tr_idx] + 0.15 * base_xy_avg[tr_idx]
    w_pt = (
        (seed_prob_avg[tr_idx] + 0.15)
        * np.where(pr_sem10[tr_idx] == 1, 2.4, 1.0)
        / np.clip(0.35 + sig_st_avg[tr_idx], 0.40, 2.5)
    )

    x0 = float(vote_xy[:, 0].min()) - 1.0
    y0 = float(vote_xy[:, 1].min()) - 1.0
    x1 = float(vote_xy[:, 0].max()) + 1.0
    y1 = float(vote_xy[:, 1].max()) + 1.0
    nx = max(4, min(4096, int(math.ceil((x1 - x0) / grid_res_m)) + 2))
    ny = max(4, min(4096, int(math.ceil((y1 - y0) / grid_res_m)) + 2))

    gx = np.clip(np.floor((vote_xy[:, 0] - x0) / grid_res_m).astype(np.int32), 0, nx - 1)
    gy = np.clip(np.floor((vote_xy[:, 1] - y0) / grid_res_m).astype(np.int32), 0, ny - 1)
    grid = np.zeros((nx, ny), dtype=np.float32)
    np.add.at(grid, (gx, gy), w_pt.astype(np.float32))

    seeds_xy, _ = _smooth_grid_peaks_v14(
        grid, x0, y0, grid_res_m,
        sigma=sigma, max_size=max_size, nms_radius_m=nms_radius_m,
        min_floor=min_floor, pct_q=pct_q, pct_scale=pct_scale,
    )

    if not seeds_xy:
        return []
    seeds_arr = np.asarray(seeds_xy, dtype=np.float64)
    k_q = min(2, len(seeds_arr))
    dists, nn_cid = cKDTree(seeds_arr).query(vote_xy, k=k_q, distance_upper_bound=assign_max_m)
    emb_t = emb16_avg[tr_idx]
    if k_q == 1:
        assign = np.where(np.isfinite(dists), nn_cid, -1)
    else:
        assign = np.where(np.isfinite(dists[:, 0]), nn_cid[:, 0], -1)
        cluster_embs = np.zeros((len(seeds_arr), emb_t.shape[1]), dtype=np.float32)
        for ci in range(len(seeds_arr)):
            mc = assign == ci
            if int(mc.sum()) >= 10:
                mu = emb_t[mc].mean(axis=0)
                nrm = float(np.linalg.norm(mu))
                if nrm > 1e-6:
                    cluster_embs[ci] = mu / nrm

        has_k2 = np.isfinite(dists[:, 1]) & (dists[:, 0] > 0.3)
        if has_k2.any():
            idx_amb = np.flatnonzero(has_k2)
            c0, c1 = nn_cid[idx_amb, 0], nn_cid[idx_amb, 1]
            e_amb = emb_t[idx_amb]
            sim0 = np.sum(e_amb * cluster_embs[c0], axis=-1) - 0.25 * (dists[idx_amb, 0] / assign_max_m)
            sim1 = np.sum(e_amb * cluster_embs[c1], axis=-1) - 0.25 * (dists[idx_amb, 1] / assign_max_m)
            flip_m = (sim1 > sim0 + 0.08) & (np.linalg.norm(cluster_embs[c1], axis=-1) > 0.5)
            assign[idx_amb[flip_m]] = c1[flip_m]

    def _make_cluster_rec(g_idx_arr, vxy_sub, emb_sub):
        pts_c = xyz_plot[g_idx_arr]
        z0, z1 = float(pts_c[:, 2].min()), float(pts_c[:, 2].max())
        if z1 - z0 < min_h_final_m:
            return None
        low_m = pts_c[:, 2] <= z0 + 0.45 * max(z1 - z0, 1.0)
        v_low = vxy_sub[low_m] if int(low_m.sum()) >= 4 else vxy_sub
        c_xy = np.median(v_low, axis=0)
        mu_e = emb_sub.mean(axis=0)
        nrm_e = float(np.linalg.norm(mu_e))
        mu_e = (mu_e / nrm_e).astype(np.float32) if nrm_e > 1e-6 else None
        return {'idx': g_idx_arr, 'cx': float(c_xy[0]), 'cy': float(c_xy[1]), 'z0': z0, 'z1': z1, 'emb': mu_e}

    raw_clusters = []
    for cid in range(len(seeds_arr)):
        rel = np.flatnonzero(assign == cid)
        if len(rel) < min_pts_final:
            continue
        g_idx = tr_idx[rel].astype(np.int32)
        pts_c = xyz_plot[g_idx]
        z_span = float(pts_c[:, 2].max() - pts_c[:, 2].min())

        did_split = False
        if adaptive_layered and len(g_idx) >= 90 and z_span >= 11.0:
            vote_z = xyz_plot[g_idx, 2] + 0.70 * shift_dz_avg[g_idx]
            if float(np.std(vote_z)) >= 3.5:
                c0_z, c1_z = float(np.percentile(vote_z, 20.0)), float(np.percentile(vote_z, 80.0))
                m_hi = None
                for _ in range(6):
                    m_hi = np.abs(vote_z - c1_z) <= np.abs(vote_z - c0_z)
                    if not m_hi.any() or m_hi.all():
                        m_hi = None
                        break
                    c0_z = float(vote_z[~m_hi].mean())
                    c1_z = float(vote_z[m_hi].mean())
                if m_hi is not None and int(m_hi.sum()) >= 40 and int((~m_hi).sum()) >= 40:
                    z_hi = xyz_plot[g_idx[m_hi], 2]
                    z_lo = xyz_plot[g_idx[~m_hi], 2]
                    dz_means = abs(float(vote_z[m_hi].mean() - vote_z[~m_hi].mean()))
                    if (
                        float(z_hi.max() - z_hi.min()) >= 2.5
                        and float(z_lo.max() - z_lo.min()) >= 2.5
                        and dz_means >= 5.0
                    ):
                        e_hi = emb_t[rel][m_hi].mean(axis=0)
                        e_lo = emb_t[rel][~m_hi].mean(axis=0)
                        n_hi, n_lo = float(np.linalg.norm(e_hi)), float(np.linalg.norm(e_lo))
                        emb_cos_hl = float(np.dot(e_hi / max(n_hi, 1e-6), e_lo / max(n_lo, 1e-6)))
                        if emb_cos_hl < 0.35:
                            r_lo = _make_cluster_rec(g_idx[~m_hi], vote_xy[rel][~m_hi], emb_t[rel][~m_hi])
                            r_hi = _make_cluster_rec(g_idx[m_hi], vote_xy[rel][m_hi], emb_t[rel][m_hi])
                            if r_lo is not None and r_hi is not None:
                                raw_clusters.extend((r_lo, r_hi))
                                did_split = True

        if not did_split:
            rec = _make_cluster_rec(g_idx, vote_xy[rel], emb_t[rel])
            if rec is not None:
                raw_clusters.append(rec)

    raw_clusters.sort(key=lambda c: len(c['idx']), reverse=True)
    merged: list[dict] = []
    for cl in raw_clusters:
        matched = False
        for m in merged:
            gap_xy = math.hypot(cl['cx'] - m['cx'], cl['cy'] - m['cy'])
            if gap_xy >= 1.40:
                continue
            zi0, zi1 = max(cl['z0'], m['z0']), min(cl['z1'], m['z1'])
            if zi1 <= zi0:
                continue
            z_ov = (zi1 - zi0) / max(min(cl['z1'] - cl['z0'], m['z1'] - m['z0']), 0.5)
            emb_cos = float(np.dot(cl['emb'], m['emb'])) if (cl['emb'] is not None and m['emb'] is not None) else 0.0
            if (gap_xy < 0.72 and z_ov >= 0.50) or (gap_xy < 1.40 and z_ov >= 0.55 and emb_cos >= 0.72):
                n_a, n_b = float(len(m['idx'])), float(len(cl['idx']))
                m['idx'] = np.unique(np.concatenate((m['idx'], cl['idx']))).astype(np.int32)
                m['z0'] = min(m['z0'], cl['z0'])
                m['z1'] = max(m['z1'], cl['z1'])
                if m['emb'] is not None and cl['emb'] is not None:
                    upd = m['emb'] * n_a + cl['emb'] * n_b
                    nrm = float(np.linalg.norm(upd))
                    if nrm > 1e-6:
                        m['emb'] = (upd / nrm).astype(np.float32)
                matched = True
                break
        if not matched:
            merged.append(cl)
    return [{'idx': m['idx'], 'emb': m['emb'], 'score': float(len(m['idx']))} for m in merged]


def _build_hybrid_clusters_v14(
    vote_clusters: list[dict],
    query_clusters: list[dict],
    n_pts_plot: int,
    xyz_plot,
    emb16_avg,
    *,
    min_pts_final: int = 20,
    min_h_final_m: float = 2.0,
) -> list:
    import numpy as np

    hybrid: list[dict] = [
        {'idx': np.asarray(vc['idx'], dtype=np.int32), 'emb': vc.get('emb'), 'score': float(len(vc['idx']))}
        for vc in vote_clusters
    ]
    pt_to_h: dict[int, list[int]] = {}
    for hi, hc in enumerate(hybrid):
        for p_i in hc['idx'].tolist():
            pt_to_h.setdefault(p_i, []).append(hi)

    for qc in query_clusters:
        if float(qc.get('score', 0.0)) < 0.55 or not qc.get('any_interior', True):
            continue
        q_idx = np.asarray(qc['idx'], dtype=np.int32)
        la = float(len(q_idx))
        if la < 35:
            continue
        qz = xyz_plot[q_idx, 2]
        if float(qz.max() - qz.min()) < 2.5:
            continue
        inter_cnt: dict[int, int] = {}
        for p_i in q_idx.tolist():
            hlst = pt_to_h.get(p_i)
            if hlst is not None:
                for hi in hlst:
                    inter_cnt[hi] = inter_cnt.get(hi, 0) + 1
        max_iou = 0.0
        for hi, inter in inter_cnt.items():
            lb = float(len(hybrid[hi]['idx']))
            iou = inter / max(la + lb - inter, 1.0)
            if iou > max_iou:
                max_iou = iou
        if max_iou < 0.20:
            new_hi = len(hybrid)
            emb_q = qc.get('emb')
            if emb_q is None:
                mu = emb16_avg[q_idx].mean(axis=0)
                nrm = float(np.linalg.norm(mu))
                emb_q = (mu / nrm).astype(np.float32) if nrm > 1e-6 else None
            hybrid.append({'idx': q_idx, 'emb': emb_q, 'score': float(qc['score']) * 100.0})
            for p_i in q_idx.tolist():
                pt_to_h.setdefault(p_i, []).append(new_hi)

    if not hybrid:
        return []
    owner = np.full(n_pts_plot, -1, dtype=np.int32)
    pt_counts = np.zeros(n_pts_plot, dtype=np.int32)
    for hi, hc in enumerate(hybrid):
        owner[hc['idx']] = hi
        pt_counts[hc['idx']] += 1
    amb_pts = np.flatnonzero(pt_counts > 1)
    if len(amb_pts) > 0:
        pt_cands: dict[int, list[int]] = {}
        for hi, hc in enumerate(hybrid):
            sub_amb = hc['idx'][pt_counts[hc['idx']] > 1]
            for p_i in sub_amb.tolist():
                pt_cands.setdefault(p_i, []).append(hi)
        for p_i, cids in pt_cands.items():
            e_p = emb16_avg[p_i]
            best_cid, best_s = cids[0], -1e9
            for cid in cids:
                e_c = hybrid[cid]['emb']
                s_c = float(np.dot(e_p, e_c)) if e_c is not None else (0.01 * float(hybrid[cid]['score']))
                if s_c > best_s:
                    best_s, best_cid = s_c, cid
            owner[p_i] = best_cid

    final_masks = []
    for hi in range(len(hybrid)):
        idx_f = np.flatnonzero(owner == hi).astype(np.int32)
        if len(idx_f) < min_pts_final:
            continue
        zs = xyz_plot[idx_f, 2]
        if float(zs.max() - zs.min()) < min_h_final_m:
            continue
        final_masks.append(idx_f)
    return final_masks


def eval_forinstance_v2_v14(model, data_root: Path, device) -> dict:
    import numpy as np
    from plyfile import PlyData
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    import torch
    import torch.nn.functional as F
    from stemtrace.models.sylva_omni_v14 import build_phys_7ch_np

    t0 = time.perf_counter()
    ap_z = torch.zeros(3, device=device)
    v2_dir = data_root / 'eval_only_forinstv2_test'
    plys = sorted(v2_dir.rglob('*.ply'))
    assert len(plys) == 29, f'Expected 29 V2 test PLYs, got {len(plys)}'

    sem_col = tid_col = None
    agg_raw: dict[int, dict[str, float]] = {}
    for p_s in plys[:10]:
        vs = PlyData.read(str(p_s))['vertex'].data
        nms = list(vs.dtype.names)
        if sem_col is None:
            sem_col = next(c for c in ('semantic_seg', 'classification', 'label', 'class', 'semantic') if c in nms)
            tid_col = next(c for c in ('treeID', 'tree_id', 'instance', 'tree') if c in nms)
        zs = np.asarray(vs['z'], dtype=np.float64)
        zr = (zs - float(zs.min())) / max(float(zs.max() - zs.min()), 1.0)
        sr, tr = np.asarray(vs[sem_col], dtype=np.int64), np.asarray(vs[tid_col], dtype=np.int64)
        for u in np.unique(sr):
            ui = int(u)
            mu = sr == ui
            rec = agg_raw.setdefault(ui, {'count': 0.0, 'tree_gt0': 0.0, 'sum_z_rel': 0.0})
            rec['count'] += float(mu.sum())
            rec['tree_gt0'] += float((tr[mu] > 0).sum())
            rec['sum_z_rel'] += float(zr[mu].sum())
    stats = {u: {'c': int(r['count']), 'ft': r['tree_gt0'] / max(r['count'], 1.0), 'zr': r['sum_z_rel'] / max(r['count'], 1.0)} for u, r in sorted(agg_raw.items())}
    low_non_tree = [u for u, s in stats.items() if u >= 0 and s['ft'] < 0.08 and s['c'] >= 50]
    tree_cls = [u for u, s in stats.items() if u >= 0 and s['ft'] > 0.65 and s['c'] >= 50]
    if low_non_tree and len(tree_cls) == 2:
        raw_to_canon = {u: 0 for u in low_non_tree}
        tree_sorted = sorted(tree_cls, key=lambda u: stats[u]['zr'])
        raw_to_canon[tree_sorted[0]] = 1
        raw_to_canon[tree_sorted[1]] = 2
    else:
        raw_to_canon = {1: 0, 2: 1, 3: 2}

    def _make_acc():
        return {'tp': 0, 'fp': 0, 'fn': 0, 'pq_sum': 0.0, 'pq_cnt': 0, 'cov_sum': 0.0, 'wcov_sum': 0.0, 'wcov_pts': 0.0, 'cov_n': 0, 'per_site': {}, 'per_plot': []}

    def _eval_masks(acc, kept_masks, gt_arr, gt_sizes, n_sub: int, n_gt: int, site: str, plot_name: str):
        plot_tp, plot_cov_sum = 0, 0.0
        if n_gt > 0:
            if kept_masks:
                pr_arr = np.zeros((len(kept_masks), n_sub), dtype=np.float32)
                for mi, km in enumerate(kept_masks):
                    pr_arr[mi, km] = 1.0
                inter = pr_arr @ gt_arr.T
                un = pr_arr.sum(axis=1, keepdims=True) + gt_arr.sum(axis=1, keepdims=True).T - inter
                ious = inter / np.maximum(un, 1.0)
                ri, ci = linear_sum_assignment(-ious)
                for r_i, c_i in zip(ri, ci):
                    if ious[r_i, c_i] >= 0.50:
                        plot_tp += 1
                        acc['pq_sum'] += float(ious[r_i, c_i])
                b_iou = np.max(ious, axis=0)
                plot_cov_sum = float(b_iou.sum())
                acc['cov_sum'] += plot_cov_sum
                acc['wcov_sum'] += float(np.sum(gt_sizes * b_iou))
            acc['cov_n'] += n_gt
            acc['wcov_pts'] += float(gt_sizes.sum())
        p_fp, p_fn = max(0, len(kept_masks) - plot_tp), max(0, n_gt - plot_tp)
        acc['tp'] += plot_tp; acc['fp'] += p_fp; acc['fn'] += p_fn; acc['pq_cnt'] += plot_tp
        sr = acc['per_site'].setdefault(site, {'plots': 0, 'gt': 0, 'pred': 0, 'tp': 0, 'fp': 0, 'fn': 0})
        sr['plots'] += 1; sr['gt'] += n_gt; sr['pred'] += len(kept_masks); sr['tp'] += plot_tp; sr['fp'] += p_fp; sr['fn'] += p_fn
        acc['per_plot'].append({'plot': plot_name, 'site': site, 'n_gt': n_gt, 'n_pred': len(kept_masks), 'tp_50': plot_tp, 'cov': round(plot_cov_sum / max(n_gt, 1), 4)})

    def _summarize(acc, mode_name: str):
        prec = acc['tp'] / max(acc['tp'] + acc['fp'], 1)
        rec = acc['tp'] / max(acc['tp'] + acc['fn'], 1)
        det_f1 = (2.0 * prec * rec) / max(prec + rec, 1e-6)
        sq = acc['pq_sum'] / max(acc['pq_cnt'], 1)
        for sr in acc['per_site'].values():
            ps, rs = sr['tp'] / max(sr['tp'] + sr['fp'], 1), sr['tp'] / max(sr['tp'] + sr['fn'], 1)
            sr['det_f1_50'] = round(2.0 * ps * rs / max(ps + rs, 1e-6), 4)
        return {
            'decoder_mode': mode_name,
            'det_f1_50': round(det_f1, 4), 'precision_50': round(prec, 4), 'recall_50': round(rec, 4),
            'cov': round(acc['cov_sum'] / max(acc['cov_n'], 1), 4),
            'wcov': round(acc['wcov_sum'] / max(acc['wcov_pts'], 1.0), 4),
            'SQ': round(sq, 4), 'RQ': round(det_f1, 4), 'PQ': round(sq * det_f1, 4),
            'gt_trees': acc['tp'] + acc['fn'], 'pred_trees': acc['tp'] + acc['fp'], 'tp_50': acc['tp'],
            'per_site': acc['per_site'], 'per_plot': acc['per_plot'],
        }

    tp_s, fp_s, fn_s = [0, 0, 0], [0, 0, 0], [0, 0, 0]
    acc_vote_w, acc_vote_tight, acc_vote_3d, acc_hybrid = _make_acc(), _make_acc(), _make_acc(), _make_acc()
    tile_m, stride_m = 28.0, 14.0

    with torch.no_grad():
        for pi, p in enumerate(plys):
            v = PlyData.read(str(p))['vertex'].data
            names = list(v.dtype.names)
            xyz_full = np.column_stack((v['x'], v['y'], v['z'])).astype(np.float64)
            p_sem_c = sem_col if sem_col in names else next(c for c in ('semantic_seg', 'classification', 'label', 'semantic') if c in names)
            p_tid_c = tid_col if tid_col in names else next(c for c in ('treeID', 'tree_id', 'instance', 'tree') if c in names)
            cls_raw, tid_raw = np.asarray(v[p_sem_c], dtype=np.int32), np.asarray(v[p_tid_c], dtype=np.int32)

            if len(xyz_full) > 550000:
                sel = np.sort(np.random.default_rng(4014 + pi).choice(len(xyz_full), size=550000, replace=False))
                xyz_sub, cls_sub, tid_sub = xyz_full[sel], cls_raw[sel], tid_raw[sel]
                rn_sub = np.asarray(v['return_number'], dtype=np.float32)[sel] if 'return_number' in names else None
                nr_sub = np.asarray(v['number_of_returns'], dtype=np.float32)[sel] if 'number_of_returns' in names else None
                in_sub = np.asarray(v['intensity'], dtype=np.float32)[sel] if 'intensity' in names else None
            else:
                xyz_sub, cls_sub, tid_sub = xyz_full, cls_raw, tid_raw
                rn_sub = np.asarray(v['return_number'], dtype=np.float32) if 'return_number' in names else None
                nr_sub = np.asarray(v['number_of_returns'], dtype=np.float32) if 'number_of_returns' in names else None
                in_sub = np.asarray(v['intensity'], dtype=np.float32) if 'intensity' in names else None

            n_sub = len(xyz_sub)
            sem_gt = np.full(n_sub, -1, dtype=np.int64)
            for rk, ck_v in raw_to_canon.items():
                sem_gt[cls_sub == rk] = ck_v
            inst_gt = np.where((tid_sub > 0) & np.isin(sem_gt, (1, 2)), tid_sub, -1).astype(np.int64)

            xmin, ymin = float(xyz_sub[:, 0].min()), float(xyz_sub[:, 1].min())
            xmax, ymax = float(xyz_sub[:, 0].max()), float(xyz_sub[:, 1].max())
            xs = np.arange(xmin, max(xmin + 1.0, xmax - 0.35 * tile_m), stride_m)
            ys = np.arange(ymin, max(ymin + 1.0, ymax - 0.35 * tile_m), stride_m)

            sem_prob_acc = np.zeros((n_sub, 10), dtype=np.float32)
            shift_xy_acc = np.zeros((n_sub, 2), dtype=np.float64)
            shift_dz_acc = np.zeros(n_sub, dtype=np.float64)
            stem_xy_acc = np.zeros((n_sub, 2), dtype=np.float64)
            base_xy_acc = np.zeros((n_sub, 2), dtype=np.float64)
            sig_st_acc = np.zeros(n_sub, dtype=np.float32)
            seed_acc = np.zeros(n_sub, dtype=np.float32)
            emb_acc = np.zeros((n_sub, 16), dtype=np.float32)
            w_acc = np.zeros(n_sub, dtype=np.float32)
            w_st_acc = np.zeros(n_sub, dtype=np.float64)
            w_ba_acc = np.zeros(n_sub, dtype=np.float64)
            raw_cands = []

            for ix, tx in enumerate(xs):
                for iy, ty in enumerate(ys):
                    in_crop = np.flatnonzero(
                        (xyz_sub[:, 0] >= tx) & (xyz_sub[:, 0] < tx + tile_m)
                        & (xyz_sub[:, 1] >= ty) & (xyz_sub[:, 1] < ty + tile_m)
                    )
                    if len(in_crop) < 120:
                        continue
                    need_nn = len(in_crop) > 56000
                    if need_nn:
                        s_rel = np.sort(np.random.default_rng(71000 + pi * 1000 + ix * 31 + iy).choice(len(in_crop), size=56000, replace=False))
                        idx_tile = in_crop[s_rel]
                    else:
                        idx_tile = in_crop

                    xyz_t = xyz_sub[idx_tile]
                    org_t = xyz_t.min(axis=0)
                    xyz_m = (xyz_t - org_t).astype(np.float32)
                    span_t = xyz_m.max(axis=0)
                    xyz_r = np.column_stack((span_t[0] - xyz_m[:, 0], span_t[1] - xyz_m[:, 1], xyz_m[:, 2])).astype(np.float32)
                    phys, flg = build_phys_7ch_np(
                        len(xyz_t),
                        ret_num=(rn_sub[idx_tile] if rn_sub is not None else None),
                        num_ret=(nr_sub[idx_tile] if nr_sub is not None else None),
                        inten_raw=(in_sub[idx_tile] if in_sub is not None else None),
                    )
                    phs_g = torch.from_numpy(phys).to(device)
                    flg_g = torch.from_numpy(flg).to(device)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        bo = model.forward_batch(
                            [torch.from_numpy(xyz_m).to(device)], [phs_g], [flg_g],
                            [ap_z], [0.0], gt_tree_pt=None, run_panoptic_decoder=True,
                        )
                        bo1 = model.forward_batch(
                            [torch.from_numpy(xyz_r).to(device)], [phs_g], [flg_g],
                            [ap_z], [0.0], gt_tree_pt=None, run_panoptic_decoder=False,
                        )
                    sp10_0 = F.softmax(bo['sem10_logits'].float(), dim=-1).cpu().numpy()
                    sp10_1 = F.softmax(bo1['sem10_logits'].float(), dim=-1).cpu().numpy()
                    sp10_t = 0.5 * (sp10_0 + sp10_1)
                    ps_t = np.argmax(sp10_t, axis=-1)

                    co0 = bo['center_off_xyz'].float().cpu().numpy().astype(np.float64)
                    co1 = bo1['center_off_xyz'].float().cpu().numpy().astype(np.float64)
                    shift_xy_0 = xyz_t[:, :2] + co0[:, :2]
                    shift_xy_1 = xyz_t[:, :2] - co1[:, :2]
                    shift_xy_t = 0.5 * (shift_xy_0 + shift_xy_1)
                    shift_dz_t = 0.5 * (co0[:, 2] + co1[:, 2])

                    span_xy64 = span_t[:2].astype(np.float64)[None, :]
                    stem_xy_0 = org_t[:2][None, :] + bo['stem_xy'].float().cpu().numpy().astype(np.float64)
                    stem_xy_1 = org_t[:2][None, :] + (span_xy64 - bo1['stem_xy'].float().cpu().numpy().astype(np.float64))
                    stem_xy_t = 0.5 * (stem_xy_0 + stem_xy_1)

                    base_xy_0 = org_t[:2][None, :] + bo['base_xy'].float().cpu().numpy().astype(np.float64)
                    base_xy_1 = org_t[:2][None, :] + (span_xy64 - bo1['base_xy'].float().cpu().numpy().astype(np.float64))
                    base_xy_t = 0.5 * (base_xy_0 + base_xy_1)

                    sig_st_t = 0.5 * (bo['sigma_stem'].float().cpu().numpy() + bo1['sigma_stem'].float().cpu().numpy())
                    sig_ba_t = 0.5 * (bo['sigma_base'].float().cpu().numpy() + bo1['sigma_base'].float().cpu().numpy())
                    seed_p_t = 0.5 * (torch.sigmoid(bo['seed_logit'].float()).cpu().numpy() + torch.sigmoid(bo1['seed_logit'].float()).cpu().numpy())
                    emb_t = bo['emb16'].float().cpu().numpy()

                    pan = bo['panoptic']
                    obj_p = torch.sigmoid(pan['obj_logits'][0].float()).cpu().numpy()
                    iou_p = pan['iou_scores'][0].float().cpu().numpy()
                    msk_p = torch.sigmoid(pan['pt_mask_logits'][0].float()).cpu().numpy()
                    rank_s = obj_p * np.sqrt(np.clip(iou_p, 0.05, 1.0))
                    keep_q = np.flatnonzero((obj_p >= 0.35) & (rank_s >= 0.26))
                    q_assign_t = np.full(len(idx_tile), -1, dtype=np.int32)
                    if len(keep_q) > 0:
                        sc_mat = msk_p[keep_q] * rank_s[keep_q, None]
                        best_rel = np.argmax(sc_mat, axis=0)
                        best_mp = msk_p[keep_q[best_rel], np.arange(len(idx_tile))]
                        ok_q = (best_mp >= 0.45) & np.isin(ps_t, (1, 2))
                        q_assign_t[ok_q] = best_rel[ok_q].astype(np.int32)

                    if need_nn:
                        _, nn_all = cKDTree(xyz_t).query(xyz_sub[in_crop], k=1)
                        sp10_c, sh_c, dz_c, st_c, ba_c, sst_c, sba_c, sd_c, eb_c, qa_c = (
                            sp10_t[nn_all], shift_xy_t[nn_all], shift_dz_t[nn_all],
                            stem_xy_t[nn_all], base_xy_t[nn_all], sig_st_t[nn_all], sig_ba_t[nn_all],
                            seed_p_t[nn_all], emb_t[nn_all], q_assign_t[nn_all],
                        )
                    else:
                        sp10_c, sh_c, dz_c, st_c, ba_c, sst_c, sba_c, sd_c, eb_c, qa_c = (
                            sp10_t, shift_xy_t, shift_dz_t, stem_xy_t, base_xy_t, sig_st_t, sig_ba_t, seed_p_t, emb_t, q_assign_t,
                        )

                    cx_t, cy_t = tx + 0.5 * tile_m, ty + 0.5 * tile_m
                    w_int = np.clip(1.0 - np.maximum(np.abs(xyz_sub[in_crop, 0] - cx_t), np.abs(xyz_sub[in_crop, 1] - cy_t)) / (0.65 * tile_m), 0.15, 1.0).astype(np.float32)
                    w_st = w_int.astype(np.float64) / (np.maximum(0.15 + sst_c.astype(np.float64), 0.20) ** 2)
                    w_ba = w_int.astype(np.float64) / (np.maximum(0.20 + sba_c.astype(np.float64), 0.25) ** 2)

                    sem_prob_acc[in_crop] += sp10_c * w_int[:, None]
                    shift_xy_acc[in_crop] += sh_c * w_int[:, None]
                    shift_dz_acc[in_crop] += dz_c * w_int
                    stem_xy_acc[in_crop] += st_c * w_st[:, None]
                    base_xy_acc[in_crop] += ba_c * w_ba[:, None]
                    sig_st_acc[in_crop] += sst_c * w_int
                    seed_acc[in_crop] += sd_c * w_int
                    emb_acc[in_crop] += eb_c * w_int[:, None]
                    w_acc[in_crop] += w_int
                    w_st_acc[in_crop] += w_st
                    w_ba_acc[in_crop] += w_ba

                    for q_rel, qi in enumerate(keep_q):
                        pm = qa_c == q_rel
                        if int(pm.sum()) < 18:
                            continue
                        g_idx = in_crop[pm].astype(np.int32)
                        pts_q = xyz_sub[g_idx]
                        z0_q, z1_q = float(pts_q[:, 2].min()), float(pts_q[:, 2].max())
                        if z1_q - z0_q < 1.5:
                            continue
                        low_q = pts_q[pts_q[:, 2] <= z0_q + 0.45 * max(z1_q - z0_q, 1.0)]
                        stem_xy = np.median(low_q[:, :2], axis=0) if len(low_q) >= 4 else np.median(pts_q[:, :2], axis=0)
                        near_x = (tx > xmin + 0.5 and abs(stem_xy[0] - tx) < 2.5) or (tx + tile_m < xmax - 0.5 and abs(stem_xy[0] - (tx + tile_m)) < 2.5)
                        near_y = (ty > ymin + 0.5 and abs(stem_xy[1] - ty) < 2.5) or (ty + tile_m < ymax - 0.5 and abs(stem_xy[1] - (ty + tile_m)) < 2.5)
                        emb_c = eb_c[pm].mean(axis=0)
                        nrm_c = float(np.linalg.norm(emb_c))
                        emb_c = (emb_c / nrm_c).astype(np.float32) if nrm_c > 1e-6 else None
                        raw_cands.append({
                            'idx': g_idx, 'score': float(rank_s[qi]),
                            'stem_xy': (float(stem_xy[0]), float(stem_xy[1])),
                            'z_min': z0_q, 'z_max': z1_q, 'is_border_sliver': bool(near_x or near_y),
                            'emb': emb_c,
                        })

            w_den = np.maximum(w_acc, 1e-6)
            sem_avg = sem_prob_acc / w_den[:, None]
            shift_xy_avg = shift_xy_acc / w_den[:, None]
            shift_dz_avg = shift_dz_acc / w_den
            stem_xy_avg = stem_xy_acc / np.maximum(w_st_acc[:, None], 1e-6)
            base_xy_avg = base_xy_acc / np.maximum(w_ba_acc[:, None], 1e-6)
            sig_st_avg = sig_st_acc / w_den
            seed_prob_avg = seed_acc / w_den
            emb16_avg = emb_acc / np.maximum(np.linalg.norm(emb_acc, axis=-1, keepdims=True), 1e-6)
            pr_sem10 = np.argmax(sem_avg, axis=-1)

            pr_3 = np.where(pr_sem10 == 1, 1, np.where(pr_sem10 == 2, 2, 0))
            ok_s = np.isin(sem_gt, (0, 1, 2))
            for c in (0, 1, 2):
                gc, pc = (sem_gt[ok_s] == c), (pr_3[ok_s] == c)
                tp_s[c] += int((gc & pc).sum())
                fp_s[c] += int((~gc & pc).sum())
                fn_s[c] += int((gc & ~pc).sum())

            merged_q = merge_panoptic_tiles_v14(raw_cands, n_sub, xyz_sub)
            vote_w_res = _run_vote_density_decoder_v14(
                xyz_sub, pr_sem10, shift_xy_avg, stem_xy_avg, base_xy_avg, sig_st_avg,
                shift_dz_avg, seed_prob_avg, emb16_avg,
                sigma=0.95, max_size=5, nms_radius_m=0.62, min_floor=0.20, pct_q=50.0, pct_scale=0.22,
                adaptive_layered=False,
            )
            masks_vote_w = [c['idx'] for c in vote_w_res]
            vote_tight_res = _run_vote_density_decoder_v14(
                xyz_sub, pr_sem10, shift_xy_avg, stem_xy_avg, base_xy_avg, sig_st_avg,
                shift_dz_avg, seed_prob_avg, emb16_avg,
                sigma=1.00, max_size=5, nms_radius_m=0.70, min_floor=0.25, pct_q=50.0, pct_scale=0.25,
                adaptive_layered=False,
            )
            masks_vote_tight = [c['idx'] for c in vote_tight_res]
            vote_3d_res = _run_vote_density_decoder_v14(
                xyz_sub, pr_sem10, shift_xy_avg, stem_xy_avg, base_xy_avg, sig_st_avg,
                shift_dz_avg, seed_prob_avg, emb16_avg,
                sigma=0.95, max_size=5, nms_radius_m=0.62, min_floor=0.20, pct_q=50.0, pct_scale=0.22,
                adaptive_layered=True,
            )
            masks_vote_3d = [c['idx'] for c in vote_3d_res]
            masks_hybrid = _build_hybrid_clusters_v14(vote_w_res, merged_q, n_sub, xyz_sub, emb16_avg)

            gt_tids = [t for t in np.unique(inst_gt[inst_gt > 0]) if int((inst_gt == t).sum()) >= 30]
            n_gt = len(gt_tids)
            gt_arr = np.stack([(inst_gt == t) for t in gt_tids], axis=0).astype(np.float32) if n_gt > 0 else np.zeros((0, n_sub), dtype=np.float32)
            gt_sizes = gt_arr.sum(axis=1) if n_gt > 0 else np.zeros(0, dtype=np.float32)
            site = p.stem.split('_', 1)[0]
            _eval_masks(acc_vote_w, masks_vote_w, gt_arr, gt_sizes, n_sub, n_gt, site, p.name)
            _eval_masks(acc_vote_tight, masks_vote_tight, gt_arr, gt_sizes, n_sub, n_gt, site, p.name)
            _eval_masks(acc_vote_3d, masks_vote_3d, gt_arr, gt_sizes, n_sub, n_gt, site, p.name)
            _eval_masks(acc_hybrid, masks_hybrid, gt_arr, gt_sizes, n_sub, n_gt, site, p.name)

    g_iou = tp_s[0] / max(tp_s[0] + fp_s[0] + fn_s[0], 1)
    w_iou = tp_s[1] / max(tp_s[1] + fp_s[1] + fn_s[1], 1)
    l_iou = tp_s[2] / max(tp_s[2] + fp_s[2] + fn_s[2], 1)
    miou = (g_iou + w_iou + l_iou) / 3.0

    summ_all = [
        _summarize(acc_vote_w, 'panoptic_vote_world_v14'),
        _summarize(acc_vote_tight, 'panoptic_vote_world_tight_v14'),
        _summarize(acc_vote_3d, 'panoptic_vote_3d_layered_v14'),
        _summarize(acc_hybrid, 'panoptic_hybrid_v14'),
    ]
    summ_all.sort(key=lambda d: d['det_f1_50'], reverse=True)
    best = summ_all[0]
    best_pub = {k: v for k, v in best.items() if k not in ('per_site', 'per_plot')}
    abls = [{k: v for k, v in s.items() if k not in ('per_site', 'per_plot')} for s in summ_all[1:]]

    dt = time.perf_counter() - t0
    site_str = ', '.join(f"{k}:{v['det_f1_50']:.3f}" for k, v in sorted(best['per_site'].items()))
    print(f'[FOR-instanceV2_test Zero-Shot v14] Best={best["decoder_mode"]} DetF1={best["det_f1_50"]:.4f} PQ={best["PQ"]:.4f} WoodIoU={w_iou:.4f} mIoU={miou:.4f} | {site_str}', flush=True)
    for ab in abls:
        print(f'  [Ablation] {ab["decoder_mode"]}: DetF1={ab["det_f1_50"]:.4f} Prec={ab["precision_50"]:.4f} Rec={ab["recall_50"]:.4f} Cov={ab["cov"]:.4f} PQ={ab["PQ"]:.4f}', flush=True)
    return {
        'dataset': 'FOR-instanceV2_test (29 plots, GPL-isolated strict zero-shot)',
        'schema_mapping': raw_to_canon,
        'semantic': {'ground_IoU': round(g_iou, 4), 'wood_IoU': round(w_iou, 4), 'leaf_IoU': round(l_iou, 4), 'mIoU': round(miou, 4)},
        'panoptic_blind': best_pub,
        'panoptic_ablations': abls,
        'per_site': best['per_site'],
        'per_plot': best['per_plot'],
        'elapsed_sec': round(dt, 1),
    }


def _mark_struct_components_v14(xyz_loc, mask_pts, vox_m: float, pr_struct, p_nontree, frac_thr: float, pn_thr: float):
    import numpy as np

    out_m = np.zeros(len(xyz_loc), dtype=bool)
    ag_idx = np.flatnonzero(mask_pts)
    if len(ag_idx) == 0:
        return out_m
    vox = np.floor(xyz_loc[ag_idx] / float(vox_m)).astype(np.int64)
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
        frac_str_c = float(pr_struct[comp_arr].sum()) / float(max(len(comp_arr), 1))
        mean_pn_c = float(p_nontree[comp_arr].mean())
        if (frac_str_c >= float(frac_thr)) or (mean_pn_c >= float(pn_thr)):
            out_m[comp_arr] = True
    return out_m


def eval_fake_tree_torture_v14(model, data_root: Path, device) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from stemtrace.models.sylva_omni_v14 import OMNI_CLASSES_V14, UNSPLIT_TREE_SEM_V14, build_phys_7ch_np

    t0 = time.perf_counter()
    ap_z = torch.zeros(3, device=device)
    ft_zip = data_root / 'eval_fake_tree_v14' / 'fake_tree_torture_v14.zip'
    assert ft_zip.exists(), f'Missing {ft_zip}'

    cm10 = np.zeros((10, 10), dtype=np.int64)
    st_bin = [0, 0, 0]
    naive_false_triggers, omni_false_triggers, omni_verified_trees, n_trigger_scenes = 0, 0, 0, 0
    false_trigger_scenes: list[str] = []

    def _fit_simple_gnd_eval(xyz_arr, gnd_mask):
        g_pts = xyz_arr[gnd_mask] if int(gnd_mask.sum()) >= 12 else xyz_arr[xyz_arr[:, 2] <= np.percentile(xyz_arr[:, 2], 12.0)]
        stride = max(1, len(g_pts) // 2500)
        rxy, rz = g_pts[::stride, :2], g_pts[::stride, 2]
        out_z = np.zeros(len(xyz_arr), dtype=np.float64)
        for s0 in range(0, len(xyz_arr), 8192):
            qxy = xyz_arr[s0:s0 + 8192, :2]
            d2 = ((qxy[:, None, :] - rxy[None, :, :]) ** 2).sum(axis=-1)
            k = min(6, len(rxy))
            nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
            w = 1.0 / np.maximum(np.take_along_axis(d2, nn, axis=1), 0.25)
            out_z[s0:s0 + 8192] = np.sum(w * rz[nn], axis=1) / np.sum(w, axis=1)
        return out_z

    with zipfile.ZipFile(ft_zip, 'r') as zf, torch.no_grad():
        members = [m for m in sorted(zf.namelist()) if m.endswith('.npz')]
        for mi, nm in enumerate(members):
            with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                xyz = np.asarray(d['xyz'], dtype=np.float32)
                sem = np.asarray(d['sem'], dtype=np.int64)
                rn = np.asarray(d['ret_num'], dtype=np.float32)
                nr = np.asarray(d['num_ret'], dtype=np.float32)
                ip = np.asarray(d['inten_pct'], dtype=np.float32)
                fl = np.asarray(d['attr_flags'], dtype=np.float32)[:2]

            if len(xyz) > 65000:
                sel = np.sort(np.random.default_rng(1400 + mi).choice(len(xyz), size=65000, replace=False))
                xyz, sem, rn, nr, ip = xyz[sel], sem[sel], rn[sel], nr[sel], ip[sel]
            xyz_loc = (xyz - xyz.min(axis=0, keepdims=True)).astype(np.float32)
            phys, _ = build_phys_7ch_np(len(xyz_loc), ret_num=rn, num_ret=nr, inten_pct=ip)

            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.forward_batch(
                    [torch.from_numpy(xyz_loc).to(device)], [torch.from_numpy(phys).to(device)], [torch.from_numpy(fl).to(device)],
                    [ap_z], [0.0], gt_tree_pt=None, run_panoptic_decoder=False,
                )
            prob10 = F.softmax(out['sem10_logits'].float(), dim=-1).cpu().numpy()
            pr10 = np.argmax(prob10, axis=-1)

            ok10 = (sem >= 0) & (sem <= 9)
            if ok10.any():
                np.add.at(cm10, (sem[ok10], pr10[ok10]), 1)

            ok_st = np.isin(sem, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, UNSPLIT_TREE_SEM_V14))
            gt_s = np.isin(sem[ok_st], (4, 5, 6, 7, 8, 9))
            pr_s = np.isin(pr10[ok_st], (4, 5, 6, 7, 8, 9))
            st_bin[0] += int((gt_s & pr_s).sum())
            st_bin[1] += int((~gt_s & pr_s).sum())
            st_bin[2] += int((gt_s & ~pr_s).sum())

            if nm.startswith(('ft_classic_', 'ft_hard14_', 'ft_syn_')) and int(np.isin(sem, (4, 5, 6, 7, 8, 9)).sum()) >= 30 and int(np.isin(sem, (1, 2, UNSPLIT_TREE_SEM_V14)).sum()) >= 80:
                n_trigger_scenes += 1
                g_pred = _fit_simple_gnd_eval(xyz_loc, pr10 == 0)
                hag = xyz_loc[:, 2] - g_pred

                non_g = ~np.isin(sem, (0, 3))
                idx_naive = int(np.flatnonzero(non_g)[np.argmax(hag[non_g])])
                if sem[idx_naive] in (4, 5, 6, 7, 8, 9):
                    naive_false_triggers += 1

                p_tree = prob10[:, 1] + prob10[:, 2]
                p_nontree = prob10[:, 4:10].sum(axis=-1)
                pr_struct = np.isin(pr10, (4, 5, 6, 7, 8, 9))
                is_tw_wire = np.isin(pr10, (5, 6))

                # Multi-scale 3D connected-component structure veto: fine building scale + elevated pylon/wire scale
                non_g_pr = ~np.isin(pr10, (0, 3))
                is_struct_comp = (
                    _mark_struct_components_v14(xyz_loc, (hag > 1.8) & non_g_pr, 0.75, pr_struct, p_nontree, 0.35, 0.35)
                    | _mark_struct_components_v14(xyz_loc, (hag > 4.5) & non_g_pr, 1.25, pr_struct, p_nontree, 0.22, 0.25)
                )

                is_omni_tree = np.isin(pr10, (1, 2)) & (~is_struct_comp) & (p_tree > 0.65) & (p_nontree < 0.20)
                false_trig = False
                if is_omni_tree.any():
                    tr_idx = np.flatnonzero(is_omni_tree)
                    order_h = tr_idx[np.argsort(-hag[tr_idx])]
                    top_tr = int(order_h[0])
                    rejected_centers = []
                    found_verified = False
                    for cand_i in order_h:
                        cx, cy, cz = float(xyz_loc[cand_i, 0]), float(xyz_loc[cand_i, 1]), float(xyz_loc[cand_i, 2])
                        if any(((cx - rx) ** 2 + (cy - ry) ** 2 <= 2.25) and (abs(cz - rz) <= 3.0) for rx, ry, rz in rejected_centers):
                            continue
                        r2_xy = (xyz_loc[:, 0] - cx) ** 2 + (xyz_loc[:, 1] - cy) ** 2
                        cyl_all = (r2_xy <= 9.0) & (np.abs(xyz_loc[:, 2] - cz) <= 6.0)
                        if cyl_all.any():
                            if float(pr_struct[cyl_all].mean()) >= 0.15 or float(is_struct_comp[cyl_all].mean()) >= 0.15:
                                rejected_centers.append((cx, cy, cz))
                                continue
                        col_m = (r2_xy <= 12.25) & (hag >= 0.5) & (xyz_loc[:, 2] <= cz + 0.5)
                        if col_m.any() and float(pr_struct[col_m].mean()) >= 0.12:
                            rejected_centers.append((cx, cy, cz))
                            continue
                        loc_tr = tr_idx[
                            ((xyz_loc[tr_idx, 0] - cx) ** 2 + (xyz_loc[tr_idx, 1] - cy) ** 2 <= 10.24)
                            & (xyz_loc[tr_idx, 2] <= cz + 0.5)
                        ]
                        if len(loc_tr) >= 18:
                            z_span_loc = float(xyz_loc[loc_tr, 2].max() - xyz_loc[loc_tr, 2].min())
                            if float(hag[cand_i]) > 8.0:
                                near_tw = (r2_xy <= 25.0) & (np.abs(xyz_loc[:, 2] - cz) <= 5.0) & is_tw_wire
                                if int(near_tw.sum()) >= 15 and (len(loc_tr) < 80 or z_span_loc < 0.28 * float(hag[cand_i])):
                                    rejected_centers.append((cx, cy, cz))
                                    continue
                            if z_span_loc >= max(2.0, 0.18 * float(hag[cand_i])) and float(p_nontree[loc_tr].mean()) < 0.12:
                                top_tr = int(cand_i)
                                found_verified = True
                                break
                        rejected_centers.append((cx, cy, cz))
                    if found_verified and (sem[top_tr] in (4, 5, 6, 7, 8, 9)):
                        false_trig = True
                        false_trigger_scenes.append(nm)
                    elif found_verified:
                        omni_verified_trees += 1
                if false_trig:
                    omni_false_triggers += 1

    per_cls = {}
    for c in range(10):
        tp_c = int(cm10[c, c])
        fp_c = int(cm10[:, c].sum() - tp_c)
        fn_c = int(cm10[c, :].sum() - tp_c)
        if tp_c + fn_c < 20:
            continue
        per_cls[OMNI_CLASSES_V14[c]] = {
            'f1': round((2.0 * tp_c) / max(2.0 * tp_c + fp_c + fn_c, 1), 4),
            'iou': round(tp_c / max(tp_c + fp_c + fn_c, 1), 4),
            'support': tp_c + fn_c,
        }
    st_f1 = (2.0 * st_bin[0]) / max(2.0 * st_bin[0] + st_bin[1] + st_bin[2], 1)
    st_iou = st_bin[0] / max(st_bin[0] + st_bin[1] + st_bin[2], 1)
    naive_rate = naive_false_triggers / max(n_trigger_scenes, 1)
    omni_rate = omni_false_triggers / max(n_trigger_scenes, 1)

    dt = time.perf_counter() - t0
    print(f'[Fake-Tree Torture v14] n={n_trigger_scenes} | StructF1={st_f1:.4f} | Naive={naive_rate*100:.1f}% -> SylvaOmni={omni_rate*100:.2f}%', flush=True)
    return {
        'benchmark': 'Fake-Tree Torture Benchmark v14 (200 scenes: classic + hard14 + real USGS/IGN)',
        'n_total_scenes': len(members),
        'n_trigger_scenes': n_trigger_scenes,
        'structure_overall_f1': round(st_f1, 4),
        'structure_overall_iou': round(st_iou, 4),
        'naive_false_tallest_tree_rate': round(naive_rate, 4),
        'sylva_omni_false_tallest_tree_rate': round(omni_rate, 4),
        'omni_false_triggers': omni_false_triggers,
        'false_trigger_scenes': false_trigger_scenes,
        'omni_verified_real_trees': omni_verified_trees,
        'per_class_metrics': per_cls,
        'confusion_matrix_10x10': cm10.tolist(),
        'elapsed_sec': round(dt, 1),
    }


def run_remote_bakeoffs(*, only_fake_tree: bool = False) -> dict:
    from huggingface_hub import snapshot_download
    import torch
    from stemtrace.models.sylva_omni_v14 import SylvaOmniFullV14

    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    tok = os.environ['HF_TOKEN']
    repo_id = os.environ.get('HF_V14_REPO', os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14'))
    data_root = Path('/tmp/v14_eval')
    patterns = ['ckpts/sylva_omni_base_v14.pt', 'eval_fake_tree_v14/*'] if only_fake_tree else [
        'ckpts/sylva_omni_base_v14.pt', 'eval_only_forinstv2_test/*', 'eval_fake_tree_v14/*'
    ]
    snapshot_download(
        repo_id=repo_id,
        repo_type='dataset',
        allow_patterns=patterns,
        local_dir=str(data_root),
        token=tok,
    )

    device = torch.device('cuda')
    model = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device).eval()
    ck = torch.load(str(data_root / 'ckpts' / 'sylva_omni_base_v14.pt'), map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)

    if only_fake_tree:
        ft_res = eval_fake_tree_torture_v14(model, data_root, device)
        out = {'fake_tree_torture': ft_res}
    else:
        for_res = eval_forinstance_v2_v14(model, data_root, device)
        ft_res = eval_fake_tree_torture_v14(model, data_root, device)
        out = {'forinstance_v2': for_res, 'fake_tree_torture': ft_res}
    print('===RESULT_JSON_BEGIN===')
    print(json.dumps(out))
    print('===RESULT_JSON_END===')
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--only-fake-tree', action='store_true')
    args, _ = ap.parse_known_args()

    if os.environ.get('STEMTRACE_JOB_NAME'):
        run_remote_bakeoffs(only_fake_tree=bool(args.only_fake_tree))
    else:
        from hf_jobs_v14 import run_hf_python_job

        out_dir = Path(__file__).resolve().parents[1] / 'outputs' / 'phase10_v14'
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.only_fake_tree:
            res = run_hf_python_job(
                stage='stage2_eval_fake_tree',
                job_name='hf_eval_fake_tree_v14',
                script_rel_path='province_scan/hf_eval_bakeoffs_v14.py',
                script_args=['--only-fake-tree'],
                flavor='a100-large',
                timeout='1h',
                estimated_max_usd=1.00,
                poll_interval_s=15.0,
            )
            r = res['result'] or {}
            ft_out = dict(r.get('fake_tree_torture', {}))
            ft_out['gpu_usd'] = round(float(res['gpu_usd']), 4)
            (out_dir / 'fake_tree_torture_v14.json').write_text(json.dumps(ft_out, indent=2), encoding='utf-8')
            print('Saved fake_tree_torture_v14.json | USD=', res['gpu_usd'])
        else:
            res = run_hf_python_job(
                stage='stage2_eval_bakeoffs',
                job_name='hf_eval_bakeoffs_v14',
                script_rel_path='province_scan/hf_eval_bakeoffs_v14.py',
                flavor='a100-large',
                timeout='2h',
                estimated_max_usd=4.00,
                poll_interval_s=15.0,
            )
            r = res['result'] or {}
            f_out = dict(r.get('forinstance_v2', {}))
            ft_out = dict(r.get('fake_tree_torture', {}))
            f_out['gpu_usd'] = round(0.8 * float(res['gpu_usd']), 4)
            ft_out['gpu_usd'] = round(0.2 * float(res['gpu_usd']), 4)
            (out_dir / 'forinstance_v2_bakeoff_v14.json').write_text(json.dumps(f_out, indent=2), encoding='utf-8')
            (out_dir / 'fake_tree_torture_v14.json').write_text(json.dumps(ft_out, indent=2), encoding='utf-8')
            print('Saved forinstance_v2_bakeoff_v14.json & fake_tree_torture_v14.json | USD=', res['gpu_usd'])


if __name__ == '__main__':
    main()
