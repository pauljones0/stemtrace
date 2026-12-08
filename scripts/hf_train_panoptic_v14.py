#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 2 on HF Jobs (`h200`, <= $66.00 Main + Polish):

Joint 10-Class Forestry+Urban+Structure + True One-to-Many 3D ISA Panoptic Training of `SylvaOmniFullV14`
(`v0=0.05m`, 12-bit 4-curve, 58-ch multiscale eigen stem, Q=256 3D Panoptic Decoder, `UNSPLIT_TREE_SEM_V14=10`).
Strictly trains on 100% clean-room permissive data (`$HF_V14_REPO`). ZERO `DALES-2` here.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import zipfile

SEED = 2049
HF_HOURLY_RATES = {'a100-large': 2.50, 'h200': 5.00, 'l40sx1': 1.80}


def _stage_corpus_hf(tok: str, repo_id: str, include_last: bool) -> tuple[
    dict[str, list[tuple[str, str]]],
    dict[str, list[tuple[str, str]]],
    list[tuple[str, str, float]],
    list[tuple[str, str]],
    Path,
]:
    from huggingface_hub import snapshot_download

    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    allow = [
        'labeled_omni_v14/*',
        'labeled_struct_v14/*',
        'mit_pretrained/*',
        'ckpts/sylva_omni_ssl_encoder_v14.pt',
    ]
    if include_last:
        allow.append('ckpts/sylva_omni_base_v14*.pt')

    data_root = Path('/tmp/v14_data')
    snapshot_download(
        repo_id=repo_id,
        repo_type='dataset',
        allow_patterns=allow,
        local_dir=str(data_root),
        token=tok,
    )

    tr_groups: dict[str, list[tuple[str, str]]] = {}
    va_groups: dict[str, list[tuple[str, str]]] = {}
    for zsrc in sorted((data_root / 'labeled_omni_v14').glob('*.zip')):
        if zsrc.stat().st_size < 128:
            continue
        is_val = '_val' in zsrc.name
        tgt = va_groups if is_val else tr_groups
        with zipfile.ZipFile(zsrc, 'r') as zf:
            for nm in zf.namelist():
                if not nm.endswith('.npz'):
                    continue
                nlow = nm.lower()
                if nlow.startswith('forinst'):
                    grp = 'forinst_v1'
                elif nlow.startswith('dm_'):
                    grp = 'dense_multilayer'
                elif nlow.startswith('lautx'):
                    grp = 'lautx'
                elif nlow.startswith('cherlet') or nlow.startswith('ch_'):
                    grp = 'cherlet_tls'
                elif nlow.startswith('syn_'):
                    grp = 'synforest_uls'
                elif nlow.startswith('ts10k'):
                    grp = 'treescan10k'
                elif nlow.startswith('segf'):
                    grp = 'segforests'
                elif nlow.startswith(('fsm_', 'uls_')):
                    grp = 'fsm_uls'
                else:
                    grp = 'other_forest'
                tgt.setdefault(grp, []).append((str(zsrc), nm))

    st_tr: list[tuple[str, str, float]] = []
    st_va: list[tuple[str, str]] = []
    for zsrc in sorted((data_root / 'labeled_struct_v14').glob('*.zip')):
        if zsrc.stat().st_size < 128:
            continue
        is_val = '_val' in zsrc.name
        is_vlm = 'vlm_curated' in zsrc.name
        src_mult = 2.0 if is_vlm else 1.0
        with zipfile.ZipFile(zsrc, 'r') as zf:
            for nm in zf.namelist():
                if not nm.endswith('.npz'):
                    continue
                if is_val:
                    st_va.append((str(zsrc), nm))
                else:
                    st_tr.append((str(zsrc), nm, src_mult))

    return tr_groups, va_groups, st_tr, st_va, data_root


def _interp_stem_xy(poly_9x3, z_pts):
    import numpy as np

    ord_z = np.argsort(poly_9x3[:, 2])
    zk = poly_9x3[ord_z, 2]
    sx = np.interp(z_pts, zk, poly_9x3[ord_z, 0])
    sy = np.interp(z_pts, zk, poly_9x3[ord_z, 1])
    return np.column_stack((sx, sy)).astype(np.float32)


def _prepare_omni_sample_v14(
    raw_bytes: bytes,
    rng,
    *,
    is_train: bool = True,
    max_pts: int = 44000,
    force_synth_struct: bool = False,
    polish: bool = False,
) -> dict:
    import numpy as np
    from stemtrace.models.sylva_omni_v14 import UNSPLIT_TREE_SEM_V14, build_phys_7ch_np
    from stemtrace.physics.synthetic_structures_v13 import simulate_multi_sensor_and_cliff_v13
    from stemtrace.physics.synthetic_structures_v14 import inject_synthetic_structures_v14

    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
        xyz = np.asarray(d['xyz'], dtype=np.float64)
        sem = np.asarray(d['sem'], dtype=np.int64)
        inst = np.asarray(d['inst'], dtype=np.int64)
        rn = np.asarray(d['ret_num'], dtype=np.float32) if 'ret_num' in d.files else np.ones(len(xyz), dtype=np.float32)
        nr = np.asarray(d['num_ret'], dtype=np.float32) if 'num_ret' in d.files else np.ones(len(xyz), dtype=np.float32)
        ip = np.asarray(d['inten_pct'], dtype=np.float32) if 'inten_pct' in d.files else np.full(len(xyz), 0.5, dtype=np.float32)
        flgs = np.asarray(d['attr_flags'], dtype=np.float32)[:2].copy() if 'attr_flags' in d.files else np.zeros(2, dtype=np.float32)
        has_gnd = int(d['has_ground_gt'].item()) if 'has_ground_gt' in d.files else 1
        has_wl = int(d['has_wood_leaf_gt'].item()) if 'has_wood_leaf_gt' in d.files else 0
        has_inst = int(d['has_inst_gt'].item()) if 'has_inst_gt' in d.files else 0
        has_struct = int(d['has_struct_gt'].item()) if 'has_struct_gt' in d.files else 0
        t_ids = np.asarray(d['tree_ids'], dtype=np.int64) if 'tree_ids' in d.files else np.zeros(0, dtype=np.int64)
        t_bas = np.asarray(d['tree_bases'], dtype=np.float64) if 'tree_bases' in d.files else np.zeros((0, 3), dtype=np.float64)
        t_apx = np.asarray(d['tree_apices'], dtype=np.float64) if 'tree_apices' in d.files else np.zeros((0, 3), dtype=np.float64)
        t_spl = np.asarray(d['stem_polylines'], dtype=np.float64) if 'stem_polylines' in d.files else np.zeros((0, 9, 3), dtype=np.float64)

    # 1. Rigid XY yaw & mirror invariance
    if is_train and len(xyz) >= 64:
        th = float(rng.uniform(0.0, 2.0 * math.pi))
        ct, st = math.cos(th), math.sin(th)
        R = np.array([[ct, -st], [st, ct]], dtype=np.float64)
        cxy = xyz[:, :2].mean(axis=0, keepdims=True)
        xyz[:, :2] = (xyz[:, :2] - cxy) @ R.T + cxy
        r_flip = bool(rng.random() < 0.5)
        if r_flip:
            xyz[:, 0] = 2.0 * cxy[0, 0] - xyz[:, 0]
        if len(t_ids) > 0:
            t_bas[:, :2] = (t_bas[:, :2] - cxy) @ R.T + cxy
            t_apx[:, :2] = (t_apx[:, :2] - cxy) @ R.T + cxy
            t_spl[:, :, :2] = (t_spl[:, :, :2] - cxy[:, None, :]) @ R.T + cxy[:, None, :]
            if r_flip:
                t_bas[:, 0] = 2.0 * cxy[0, 0] - t_bas[:, 0]
                t_apx[:, 0] = 2.0 * cxy[0, 0] - t_apx[:, 0]
                t_spl[:, :, 0] = 2.0 * cxy[0, 0] - t_spl[:, :, 0]

    # 2. Multi-sensor + height-scale (up to 88m) + 0-55 deg steep-cliff simulator
    sim_prob = 0.25 if (polish and has_wl == 1) else 0.48
    if is_train and has_struct == 0 and len(xyz) >= 800 and rng.random() < sim_prob:
        cur_span_z = max(8.0, float(np.percentile(xyz[:, 2], 99.0) - np.percentile(xyz[:, 2], 2.0)))
        max_hs = min(1.85, 88.0 / cur_span_z)
        h_scale = float(rng.uniform(0.75, max(0.85, max_hs))) if (rng.random() < 0.65 and has_struct == 0) else 1.0
        sensor_mode = str(rng.choice(['als_sparse', 'als_med', 'uls', 'mls_dropout', 'tls'], p=[0.25, 0.30, 0.25, 0.10, 0.10]))
        sim = simulate_multi_sensor_and_cliff_v13(
            xyz,
            sem=sem,
            inst=inst,
            tree_ids=t_ids if (has_inst and len(t_ids) > 0) else None,
            tree_apices=t_apx if (has_inst and len(t_apx) > 0) else None,
            tree_bases=t_bas if (has_inst and len(t_bas) > 0) else None,
            tree_stem_polylines=t_spl if (has_inst and len(t_spl) > 0) else None,
            sensor_mode=sensor_mode,
            slope_deg=float(rng.uniform(0.0, 55.0)),
            upslope_az_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
            ravine_curv=float(rng.uniform(-0.30, 0.30)),
            lean_downslope_deg=float(rng.uniform(-8.0, 14.0)),
            lean_crossslope_deg=float(rng.uniform(-7.0, 7.0)),
            height_scale=h_scale,
            rng=rng,
        )
        if len(sim['xyz']) >= 400:
            xyz = np.asarray(sim['xyz'], dtype=np.float64)
            sem = np.asarray(sim['sem'], dtype=np.int64)
            inst = np.asarray(sim['inst'], dtype=np.int64)
            rn = np.asarray(sim['points'][:, 5], dtype=np.float32)
            nr = np.asarray(sim['points'][:, 4], dtype=np.float32)
            ip = ip[sim['keep_indices']]
            flgs[0] = 1.0 if float(nr.max()) > 1.01 else flgs[0]
            if sim['tree_apices'] is not None:
                t_apx = np.asarray(sim['tree_apices'], dtype=np.float64)
            if sim['tree_bases'] is not None:
                t_bas = np.asarray(sim['tree_bases'], dtype=np.float64)
            if sim['tree_stem_polylines'] is not None:
                t_spl = np.asarray(sim['tree_stem_polylines'], dtype=np.float64)

    # 3. Online composite 10-class WUI / highway / hard-trap structure injection
    inj_prob = 0.55 if polish else 0.40
    do_inject = force_synth_struct or (is_train and has_struct == 0 and has_gnd == 1 and len(xyz) >= 1200 and rng.random() < inj_prob)
    if do_inject:
        span_xy = min(float(xyz[:, 0].max() - xyz[:, 0].min()), float(xyz[:, 1].max() - xyz[:, 1].min()))
        if span_xy >= 14.0:
            inj = inject_synthetic_structures_v14(
                xyz,
                sem=sem.astype(np.int8),
                inst=inst.astype(np.int32),
                rn=rn,
                nr=nr,
                inten=ip,
                tree_ids=t_ids.astype(np.int32) if len(t_ids) > 0 else None,
                tree_bases=t_bas if len(t_bas) > 0 else None,
                tree_apices=t_apx if len(t_apx) > 0 else None,
                tree_stem_polylines=t_spl if len(t_spl) > 0 else None,
                min_height_m=22.0,
                max_height_m=78.0,
                density_scale=float(rng.uniform(0.26, 0.68)),
                rng=rng,
            )
            xyz = np.asarray(inj['xyz'], dtype=np.float64)
            sem = np.asarray(inj['sem'], dtype=np.int64)
            inst = np.asarray(inj['inst'], dtype=np.int64)
            rn = np.asarray(inj['ret_num'], dtype=np.float32)
            nr = np.asarray(inj['num_ret'], dtype=np.float32)
            ip = np.asarray(inj['inten_pct'], dtype=np.float32)
            has_struct = 1
            if inj['tree_ids'] is not None:
                t_ids = np.asarray(inj['tree_ids'], dtype=np.int64)
                t_bas = np.asarray(inj['tree_bases'], dtype=np.float64)
                t_apx = np.asarray(inj['tree_apices'], dtype=np.float64)
                t_spl = np.asarray(inj['stem_polylines'], dtype=np.float64)

    # 4. Uniform cap protecting sparse 10-class structures {4..9}
    if len(xyz) > max_pts:
        st_idx = np.flatnonzero(np.isin(sem, (4, 5, 6, 7, 8, 9)))
        bg_idx = np.flatnonzero(~np.isin(sem, (4, 5, 6, 7, 8, 9)))
        if 0 < len(st_idx) <= max_pts // 2:
            keep_bg = rng.choice(bg_idx, size=max_pts - len(st_idx), replace=False)
            sel = np.sort(np.concatenate((st_idx, keep_bg)))
        else:
            sel = np.sort(rng.choice(len(xyz), size=max_pts, replace=False))
        xyz, sem, inst, rn, nr, ip = xyz[sel], sem[sel], inst[sel], rn[sel], nr[sel], ip[sel]

    org = xyz.min(axis=0)
    xyz_f = (xyz - org[None, :]).astype(np.float32)
    if len(t_ids) > 0:
        t_bas = (t_bas - org[None, :]).astype(np.float32)
        t_apx = (t_apx - org[None, :]).astype(np.float32)
        t_spl = (t_spl - org[None, None, :]).astype(np.float32)

    blank_i = is_train and (rng.random() < 0.16)
    blank_r = is_train and (rng.random() < 0.12)
    if blank_i:
        ip = np.full_like(ip, 0.5)
    if blank_r:
        rn = np.ones_like(rn)
        nr = np.ones_like(nr)

    n = len(xyz_f)
    phys, flgs_c = build_phys_7ch_np(n, ret_num=rn, num_ret=nr, inten_pct=ip)
    flgs_out = np.maximum(flgs, flgs_c)
    if blank_r:
        flgs_out[0] = 0.0
    if blank_i:
        flgs_out[1] = 0.0

    if has_inst and len(t_ids) > 0:
        counts_t = np.array([int((inst == tid).sum()) for tid in t_ids], dtype=np.int32)
        keep_t = counts_t >= 20
        t_ids = t_ids[keep_t]
        t_bas = t_bas[keep_t] if len(t_bas) > 0 else t_bas
        t_apx = t_apx[keep_t] if len(t_apx) > 0 else t_apx
        t_spl = t_spl[keep_t] if len(t_spl) > 0 else t_spl

    tree_pt_idx = np.full(n, -1, dtype=np.int64)
    stem_gt = np.full((n, 2), np.nan, dtype=np.float32)
    base_gt = np.full((n, 2), np.nan, dtype=np.float32)
    apex_gt = np.full((n, 3), np.nan, dtype=np.float32)
    center_off_gt = np.zeros((n, 3), dtype=np.float32)
    seed_gt = np.zeros(n, dtype=np.float32)
    has_prompt = 0.0
    apex_prompt = np.array([float(xyz_f[:, 0].mean()), float(xyz_f[:, 1].mean()), float(xyz_f[:, 2].max())], dtype=np.float32)
    inst_target = np.zeros(n, dtype=np.float32)

    if has_inst and len(t_ids) > 0:
        for k_i, tid in enumerate(t_ids):
            m = inst == tid
            tree_pt_idx[m] = k_i
            pts_t = xyz_f[m]
            ctr = pts_t.mean(axis=0)
            center_off_gt[m] = ctr[None, :] - pts_t
            d_xy = np.hypot(pts_t[:, 0] - ctr[0], pts_t[:, 1] - ctr[1])
            seed_thr = float(np.percentile(d_xy, 25.0))
            seed_gt[m] = (d_xy <= max(seed_thr, 0.35)).astype(np.float32)
            if len(t_spl) > k_i:
                stem_gt[m] = _interp_stem_xy(t_spl[k_i], pts_t[:, 2])
            if len(t_bas) > k_i:
                base_gt[m] = t_bas[k_i, :2]
            if len(t_apx) > k_i:
                apex_gt[m] = t_apx[k_i]

        want_prompt = (rng.random() < 0.50) if is_train else True
        if want_prompt:
            k_pick = 0 if not is_train else int(rng.integers(0, len(t_ids)))
            has_prompt = 1.0
            jit = rng.normal(0.0, [0.35, 0.35, 0.45]).astype(np.float32) if is_train else np.zeros(3, dtype=np.float32)
            apex_prompt = t_apx[k_pick].astype(np.float32) + jit
            inst_target = (inst == t_ids[k_pick]).astype(np.float32)

    gt_tree = np.full(n, -1.0, dtype=np.float32)
    gt_tree[np.isin(sem, (1, 2, UNSPLIT_TREE_SEM_V14))] = 1.0
    gt_tree[np.isin(sem, (0, 3, 4, 5, 6, 7, 8, 9))] = 0.0

    return {
        'xyz': xyz_f,
        'phys': phys,
        'flags': flgs_out.astype(np.float32),
        'apex_prompt': apex_prompt,
        'has_prompt': has_prompt,
        'sem': sem,
        'gt_tree': gt_tree,
        'has_gnd': has_gnd,
        'has_wl': has_wl,
        'has_inst': 1 if (has_inst and len(t_ids) > 0) else 0,
        'has_struct': has_struct,
        'inst_target': inst_target,
        'tree_pt_idx': tree_pt_idx,
        'n_trees': int(len(t_ids)),
        'center_off_gt': center_off_gt,
        'seed_gt': seed_gt,
        'stem_gt': stem_gt,
        'base_gt': base_gt,
        'apex_gt': apex_gt,
    }


def _focal_ce_loss(logits, targets, *, gamma: float = 1.5, class_weights=None):
    import torch
    import torch.nn.functional as F

    log_p = F.log_softmax(logits.float(), dim=-1)
    ce = F.nll_loss(log_p, targets, weight=class_weights, reduction='none')
    pt = torch.exp(log_p.gather(1, targets.unsqueeze(1)).squeeze(1))
    return (((1.0 - pt).clamp_min(0.0) ** gamma) * ce).mean()


def _soft_dice_multiclass(logits, targets, num_classes: int):
    import torch
    import torch.nn.functional as F

    probs = F.softmax(logits.float(), dim=-1)
    one_hot = F.one_hot(targets, num_classes=num_classes).float()
    present = one_hot.sum(dim=0) > 10.0
    if not present.any():
        return logits.float().sum() * 0.0
    inter = (probs * one_hot).sum(dim=0)
    union = probs.sum(dim=0) + one_hot.sum(dim=0)
    dice = (2.0 * inter + 1.0) / (union + 1.0)
    return (1.0 - dice[present]).mean()


def _binary_focal_logits(logits, targets_f, *, gamma: float = 2.0, alpha: float = 0.25):
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits.float(), targets_f, reduction='none')
    p = torch.sigmoid(logits.float())
    pt = torch.where(targets_f > 0.5, p, 1.0 - p)
    at = torch.where(targets_f > 0.5, alpha, 1.0 - alpha)
    return (at * ((1.0 - pt).clamp_min(0.0) ** gamma) * bce).mean()


def _batch_soft_dice(logits, targets_f):
    import torch

    p = torch.sigmoid(logits.float())
    inter = (p * targets_f).sum(dim=-1)
    den = p.sum(dim=-1) + targets_f.sum(dim=-1) + 1.0
    return (1.0 - (2.0 * inter + 1.0) / den).mean()


def _compute_omni_losses_v14(out: dict, batch: list[dict], device, *, polish: bool = False):
    from scipy.optimize import linear_sum_assignment
    import torch
    import torch.nn.functional as F
    from stemtrace.models.sylva_omni_v14 import UNSPLIT_TREE_SEM_V14

    b_pt = out['b_pt']
    sem10 = out['sem10_logits'].float()
    if polish:
        w10 = torch.tensor([1.0, 4.4, 1.0, 1.8, 2.4, 4.2, 4.4, 4.2, 4.4, 4.8], device=device, dtype=torch.float32)
    else:
        w10 = torch.tensor([1.0, 3.8, 1.0, 1.8, 2.4, 3.6, 3.8, 3.6, 3.8, 4.2], device=device, dtype=torch.float32)
    # 9-class collapsed weight: [Ground, Tree(1|2), LowVeg, Building, Tower, Powerline, Pole, Car, TruckBridge]
    w9_c = torch.cat((w10[0:1], w10[2:10]), dim=0)

    sem_losses, pan_losses, iou_losses, seed_ctr_losses, emb_losses, geom_losses = [], [], [], [], [], []
    pan = out['panoptic']
    inv_pt_v1 = pan['inv_pt_v1']
    seed_v1_pt = pan['seed_logit_v1'][inv_pt_v1].float()
    ctr_v1_pt = pan['center_off_v1'][inv_pt_v1].float()

    for b_i, smp in enumerate(batch):
        m_b = b_pt == b_i
        logits_b = sem10[m_b]
        sem_gt_b = torch.from_numpy(smp['sem']).to(device)

        # A. Domain-aware partial-supervision 10-class semantic loss
        if smp['has_gnd'] == 1 and smp['has_wl'] == 1:
            ok10 = (sem_gt_b >= 0) & (sem_gt_b <= 9)
            if int(ok10.sum()) >= 16:
                lg10 = logits_b[ok10]
                tg10 = sem_gt_b[ok10]
                sem_losses.append(_focal_ce_loss(lg10, tg10, gamma=1.5, class_weights=w10) + 0.65 * _soft_dice_multiclass(lg10, tg10, 10))
        elif smp['has_wl'] == 1 and smp['has_gnd'] == 0:
            ok2 = (sem_gt_b == 1) | (sem_gt_b == 2)
            if int(ok2.sum()) >= 16:
                lg2 = logits_b[ok2][:, 1:3]
                tg2 = sem_gt_b[ok2] - 1
                sem_losses.append(_focal_ce_loss(lg2, tg2, gamma=1.5, class_weights=w10[1:3]) + 0.55 * _soft_dice_multiclass(lg2, tg2, 2))
        else:
            # Map (0, 10, 3..9) -> (0, 1, 2..8) with logsumexp Tree = Wood U Leaf
            valid_g = (sem_gt_b == 0) | ((sem_gt_b >= 3) & (sem_gt_b <= UNSPLIT_TREE_SEM_V14))
            if int(valid_g.sum()) >= 16:
                tree_lse = torch.logsumexp(logits_b[:, 1:3], dim=-1, keepdim=True)
                lg9_c = torch.cat((logits_b[:, 0:1], tree_lse, logits_b[:, 3:10]), dim=-1)[valid_g]
                sr = sem_gt_b[valid_g]
                tg9_c = torch.where(sr == UNSPLIT_TREE_SEM_V14, torch.ones_like(sr), torch.where(sr >= 3, sr - 1, sr))
                sem_losses.append(_focal_ce_loss(lg9_c, tg9_c, gamma=1.5, class_weights=w9_c) + 0.60 * _soft_dice_multiclass(lg9_c, tg9_c, 9))

        # Explicit Wood-vs-Leaf & Structure-vs-Tree boundaries from Epoch 1!
        if smp['has_wl'] == 1:
            wl_m = (sem_gt_b == 1) | (sem_gt_b == 2)
            if int(wl_m.sum()) >= 32 and int((sem_gt_b == 1).sum()) >= 4:
                wl_lg = logits_b[wl_m, 1] - logits_b[wl_m, 2]
                wl_tg = (sem_gt_b[wl_m] == 1).float()
                wl_w = 0.85 if polish else 0.60
                sem_losses.append(wl_w * (_binary_focal_logits(wl_lg, wl_tg, gamma=1.5, alpha=0.65) + _batch_soft_dice(wl_lg.unsqueeze(0), wl_tg.unsqueeze(0))))

        has_struct_pts = (smp['has_struct'] == 1) or bool(((sem_gt_b >= 4) & (sem_gt_b <= 9)).any())
        if has_struct_pts and bool(((sem_gt_b >= 4) & (sem_gt_b <= 9)).any()):
            st_tr_m = ((sem_gt_b == 1) | (sem_gt_b == 2) | (sem_gt_b == UNSPLIT_TREE_SEM_V14)) | ((sem_gt_b >= 4) & (sem_gt_b <= 9))
            if int(st_tr_m.sum()) >= 32:
                st_lse = torch.logsumexp(logits_b[st_tr_m, 4:10], dim=-1)
                tr_lse = torch.logsumexp(logits_b[st_tr_m, 1:3], dim=-1)
                st_lg = st_lse - tr_lse
                st_tg = ((sem_gt_b[st_tr_m] >= 4) & (sem_gt_b[st_tr_m] <= 9)).float()
                st_w = 1.25 if polish else 0.90
                sem_losses.append(st_w * (_binary_focal_logits(st_lg, st_tg, gamma=2.0, alpha=0.65) + _batch_soft_dice(st_lg.unsqueeze(0), st_tg.unsqueeze(0))))

        # B. True One-to-Many + One-to-One 3D Panoptic Segmentation (Q=256)
        tidx_b = torch.from_numpy(smp['tree_pt_idx']).to(device)
        gt_tree_b = torch.from_numpy(smp['gt_tree']).to(device)
        if smp['has_inst'] == 1 and smp['n_trees'] >= 1:
            pt_msk_b = pan['pt_mask_logits'][b_i]
            obj_b = pan['obj_logits'][b_i]
            iou_b = pan['iou_scores'][b_i]
            aux_list_b = pan['aux_pt_mask_logits'][b_i]

            gate_b = gt_tree_b > 0.5
            valid_trees = [k_i for k_i in range(smp['n_trees']) if int((tidx_b[gate_b] == k_i).sum()) >= 15]
            if valid_trees and int(gate_b.sum()) >= 32 and len(aux_list_b) > 0:
                gt_masks_g = torch.stack([(tidx_b[gate_b] == k_i).float() for k_i in valid_trees], dim=0)
                fin_g = pt_msk_b[:, gate_b]
                n_g = fin_g.shape[1]
                if n_g > 4096:
                    sub_idx = torch.randperm(n_g, device=device)[:4096]
                    fin_sub, gt_sub = fin_g[:, sub_idx], gt_masks_g[:, sub_idx]
                else:
                    fin_sub, gt_sub = fin_g, gt_masks_g

                with torch.no_grad():
                    fin_sub_f = fin_sub.float()
                    p_sub = torch.sigmoid(fin_sub_f)
                    n_s_pts = float(max(fin_sub_f.shape[1], 1))
                    pos_c = F.softplus(fin_sub_f).mean(dim=1, keepdim=True) - (fin_sub_f @ gt_sub.T) / n_s_pts
                    inter_s = p_sub @ gt_sub.T
                    den_s = p_sub.sum(dim=1, keepdim=True) + gt_sub.sum(dim=1, keepdim=True).T + 1.0
                    dice_c = 1.0 - (2.0 * inter_s + 1.0) / den_s
                    obj_c = -0.35 * torch.sigmoid(obj_b).unsqueeze(1)
                    cost_mat_t = 1.2 * pos_c + 2.0 * dice_c + obj_c
                    cost_mat = cost_mat_t.cpu().numpy()

                row_ind, col_ind = linear_sum_assignment(cost_mat)
                mq = torch.as_tensor(row_ind, device=device, dtype=torch.long)
                mg = torch.as_tensor(col_ind, device=device, dtype=torch.long)
                m_alpha = 0.50 if polish else 0.28

                # One-to-One final mask, objectness, IoU regression
                fin_m = fin_g[mq]
                gt_m = gt_masks_g[mg]
                l_mask = 1.5 * _binary_focal_logits(fin_m, gt_m, alpha=m_alpha) + 2.5 * _batch_soft_dice(fin_m, gt_m)

                obj_tgt = torch.zeros_like(obj_b)
                obj_tgt[mq] = 1.0
                l_obj = F.binary_cross_entropy_with_logits(obj_b.float(), obj_tgt, pos_weight=torch.tensor(5.0, device=device))

                with torch.no_grad():
                    pr_bin = (fin_m > 0.0).float()
                    inter_m = (pr_bin * gt_m).sum(dim=-1)
                    un_m = (pr_bin + gt_m - pr_bin * gt_m).sum(dim=-1).clamp_min(1.0)
                    actual_iou = inter_m / un_m
                iou_losses.append(F.smooth_l1_loss(iou_b[mq], actual_iou))

                # One-to-Many (K=3 top queries per GT tree) over all 6 auxiliary decoder layers
                k_otm = min(3, cost_mat_t.shape[0])
                top_q = torch.topk(cost_mat_t, k=k_otm, dim=0, largest=False).indices
                otm_q = top_q.reshape(-1)
                otm_g = torch.arange(len(valid_trees), device=device).repeat(k_otm)
                if len(otm_q) > 280:
                    perm_o = torch.randperm(len(otm_q), device=device)[:280]
                    otm_q, otm_g = otm_q[perm_o], otm_g[perm_o]

                aux_sub = torch.randperm(n_g, device=device)[:16384] if n_g > 16384 else None
                gt_otm = gt_masks_g[otm_g][:, aux_sub] if aux_sub is not None else gt_masks_g[otm_g]
                aux_terms = []
                for ax_l in aux_list_b:
                    ax_g = ax_l[:, gate_b]
                    ax_p = ax_g[otm_q][:, aux_sub] if aux_sub is not None else ax_g[otm_q]
                    aux_terms.append(1.2 * _binary_focal_logits(ax_p, gt_otm, alpha=m_alpha) + 2.0 * _batch_soft_dice(ax_p, gt_otm))
                l_aux = 0.55 * torch.stack(aux_terms).mean() if aux_terms else (l_mask * 0.0)
                pan_losses.append(l_mask + l_aux + 0.8 * l_obj)

        # C. Seed saliency, 3D center offset & 16-D Pull/Push Embeddings
        seed_tgt_b = torch.from_numpy(smp['seed_gt']).to(device)
        ctr_gt_b = torch.from_numpy(smp['center_off_gt']).to(device)
        non_ign_tree = gt_tree_b >= 0.0
        has_t = tidx_b >= 0
        if int(non_ign_tree.sum()) >= 32:
            sd_gt = torch.where(has_t, seed_tgt_b, torch.zeros_like(seed_tgt_b))
            sp_w = torch.tensor(3.0, device=device)
            l_sd_pt = F.binary_cross_entropy_with_logits(out['seed_logit'][m_b][non_ign_tree].float(), sd_gt[non_ign_tree], pos_weight=sp_w)
            l_sd_v1 = F.binary_cross_entropy_with_logits(seed_v1_pt[m_b][non_ign_tree].float(), sd_gt[non_ign_tree], pos_weight=sp_w)
            seed_ctr_losses.append(0.5 * (l_sd_pt + l_sd_v1))

        if int(has_t.sum()) >= 20:
            l_ct_pt = F.smooth_l1_loss(out['center_off_xyz'][m_b][has_t].float(), ctr_gt_b[has_t])
            l_ct_v1 = F.smooth_l1_loss(ctr_v1_pt[m_b][has_t], ctr_gt_b[has_t])
            seed_ctr_losses.append(0.6 * (l_ct_pt + l_ct_v1))

            emb_b = out['emb16'][m_b]
            means_e, pulls = [], []
            for k_i in range(smp['n_trees']):
                mk = tidx_b == k_i
                if int(mk.sum()) < 10:
                    continue
                ek = emb_b[mk]
                mu_k = F.normalize(ek.mean(dim=0, keepdim=True), dim=-1)
                means_e.append(mu_k.squeeze(0))
                pulls.append((1.0 - torch.sum(ek * mu_k, dim=-1)).mean())
            if pulls:
                l_pull = torch.stack(pulls).mean()
                if len(means_e) >= 2:
                    M_e = torch.stack(means_e, dim=0)
                    sim = torch.matmul(M_e, M_e.T)
                    eye_m = ~torch.eye(len(means_e), device=device, dtype=torch.bool)
                    l_push = F.relu(sim[eye_m] - 0.05).mean()
                else:
                    l_push = l_pull * 0.0
                emb_losses.append(l_pull + l_push)

        # D. Prompted Segmentation + Heteroscedastic Stem/Base/Apex NLL
        if smp['has_prompt'] > 0.5 and int(non_ign_tree.sum()) >= 32:
            inst_t_b = torch.from_numpy(smp['inst_target']).to(device)
            il_b = out['inst_logit'][m_b][non_ign_tree].float()
            it_b = inst_t_b[non_ign_tree]
            geom_losses.append(0.9 * _binary_focal_logits(il_b, it_b) + 1.1 * _batch_soft_dice(il_b.unsqueeze(0), it_b.unsqueeze(0)))

        if int(has_t.sum()) >= 16:
            st_gt = torch.from_numpy(smp['stem_gt']).to(device)[has_t]
            ba_gt = torch.from_numpy(smp['base_gt']).to(device)[has_t]
            ap_gt = torch.from_numpy(smp['apex_gt']).to(device)[has_t]
            ok_st = torch.isfinite(st_gt).all(dim=-1)
            if ok_st.any():
                err_st = torch.linalg.norm(out['stem_xy'][m_b][has_t][ok_st].float() - st_gt[ok_st], dim=-1)
                sig_st = out['sigma_stem'][m_b][has_t][ok_st].float().clamp_min(0.06)
                l_st = (err_st / sig_st + torch.log(sig_st)).mean()
                err_c = F.smooth_l1_loss(out['stem_coarse_xy'][m_b][has_t][ok_st].float(), st_gt[ok_st])
                geom_losses.append(0.35 * l_st + 0.25 * err_c)
            ok_ba = torch.isfinite(ba_gt).all(dim=-1)
            if ok_ba.any():
                err_ba = torch.linalg.norm(out['base_xy'][m_b][has_t][ok_ba].float() - ba_gt[ok_ba], dim=-1)
                sig_ba = out['sigma_base'][m_b][has_t][ok_ba].float().clamp_min(0.10)
                geom_losses.append(0.28 * (err_ba / sig_ba + torch.log(sig_ba)).mean())
            ok_ap = torch.isfinite(ap_gt).all(dim=-1)
            if ok_ap.any():
                err_ap = torch.linalg.norm(out['apex_xyz'][m_b][has_t][ok_ap].float() - ap_gt[ok_ap], dim=-1)
                sig_ap = out['sigma_apex'][m_b][has_t][ok_ap].float().clamp_min(0.10)
                geom_losses.append(0.25 * (err_ap / sig_ap + torch.log(sig_ap)).mean())

    zero = sem10.sum() * 0.0
    l_s = torch.stack(sem_losses).mean() if sem_losses else zero
    l_p = torch.stack(pan_losses).mean() if pan_losses else zero
    l_i = torch.stack(iou_losses).mean() if iou_losses else zero
    l_c = torch.stack(seed_ctr_losses).mean() if seed_ctr_losses else zero
    l_e = torch.stack(emb_losses).mean() if emb_losses else zero
    l_g = torch.stack(geom_losses).mean() if geom_losses else zero

    total = (1.8 * l_s + 1.8 * l_p + 0.8 * l_i + 1.1 * l_c + 0.7 * l_e + 0.8 * l_g) if polish else (
        1.6 * l_s + 1.6 * l_p + 0.8 * l_i + 0.7 * l_c + 0.5 * l_e + 0.5 * l_g
    )
    return total, {
        'sem': float(l_s.item()), 'pan': float(l_p.item()), 'iou': float(l_i.item()),
        'seed_ctr': float(l_c.item()), 'emb': float(l_e.item()), 'geom': float(l_g.item()),
        'total': float(total.item()),
    }


def _validate_omni_epoch_v14(model, val_forest: list, val_struct: list, device) -> dict[str, float]:
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    import torch
    from stemtrace.models.sylva_omni_v14 import UNSPLIT_TREE_SEM_V14

    model.eval()
    zc = {}
    tp_wl, fp_wl, fn_wl = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    det_tp, det_fp, det_fn = 0, 0, 0
    cov_sum, cov_n = 0.0, 0
    max_obj_vals, mean_iou_vals, n_pred_vals = [], [], []
    ap_zero = torch.zeros(3, device=device)

    with torch.no_grad():
        for vi, (zp, nm) in enumerate(val_forest):
            zf = zc.setdefault(zp, zipfile.ZipFile(zp, 'r'))
            smp = _prepare_omni_sample_v14(zf.read(nm), np.random.default_rng(1000 + vi), is_train=False, max_pts=44000)
            pts_g = torch.from_numpy(smp['xyz']).to(device)
            phs_g = torch.from_numpy(smp['phys']).to(device)
            flg_g = torch.from_numpy(smp['flags']).to(device)

            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.forward_batch([pts_g], [phs_g], [flg_g], [ap_zero], [0.0], gt_tree_pt=None, run_panoptic_decoder=True)

            pred_s = out['sem10_logits'].float().argmax(dim=-1).cpu().numpy()
            sem = smp['sem']
            if smp['has_gnd'] == 1 and smp['has_wl'] == 1:
                pred_4 = np.where((pred_s >= 0) & (pred_s <= 3), pred_s, 2)
                for c in (0, 1, 2, 3):
                    gt_c, pr_c = (sem == c), (pred_4 == c)
                    tp_wl[c] += int((gt_c & pr_c).sum())
                    fp_wl[c] += int((~gt_c & pr_c).sum())
                    fn_wl[c] += int((gt_c & ~pr_c).sum())

            if smp['has_inst'] == 1 and smp['n_trees'] >= 1:
                pan = out['panoptic']
                obj_p = torch.sigmoid(pan['obj_logits'][0].float()).cpu().numpy()
                iou_p = pan['iou_scores'][0].float().cpu().numpy()
                msk_p = torch.sigmoid(pan['pt_mask_logits'][0].float()).cpu().numpy()
                rank_s = obj_p * np.sqrt(np.clip(iou_p, 0.05, 1.0))
                keep_q = np.flatnonzero((obj_p >= 0.35) & (rank_s >= 0.25))
                is_tree_pred = np.isin(pred_s, (1, 2))
                max_obj_vals.append(float(obj_p.max()))
                mean_iou_vals.append(float(iou_p[keep_q].mean()) if len(keep_q) > 0 else float(iou_p.max()))

                pred_masks = []
                if len(keep_q) > 0:
                    sc_mat = msk_p[keep_q] * rank_s[keep_q, None]
                    best_qi = np.argmax(sc_mat, axis=0)
                    best_mp = msk_p[keep_q[best_qi], np.arange(len(pred_s))]
                    assign = np.where((best_mp >= 0.45) & is_tree_pred, best_qi, -1)
                    for qi_rel in range(len(keep_q)):
                        pm = assign == qi_rel
                        if int(pm.sum()) >= 20:
                            pred_masks.append(pm.astype(np.float32))
                n_pred_vals.append(len(pred_masks))

                tidx = smp['tree_pt_idx']
                gt_masks = [(tidx == k_i).astype(np.float32) for k_i in range(smp['n_trees']) if int((tidx == k_i).sum()) >= 20]
                if gt_masks:
                    gt_a = np.stack(gt_masks, axis=0)
                    if pred_masks:
                        pr_a = np.stack(pred_masks, axis=0)
                        inter = pr_a @ gt_a.T
                        un = pr_a.sum(axis=1, keepdims=True) + gt_a.sum(axis=1, keepdims=True).T - inter
                        ious = inter / np.maximum(un, 1.0)
                        ri, ci = linear_sum_assignment(-ious)
                        tp_i = int(sum(1 for r, c in zip(ri, ci) if ious[r, c] >= 0.50))
                        cov_sum += float(np.max(ious, axis=0).sum())
                    else:
                        tp_i = 0
                    cov_n += len(gt_masks)
                    det_tp += tp_i
                    det_fp += max(0, len(pred_masks) - tp_i)
                    det_fn += max(0, len(gt_masks) - tp_i)

        st_tp, st_fp, st_fn = 0, 0, 0
        for si, (zp, nm) in enumerate(val_struct):
            zf = zc.setdefault(zp, zipfile.ZipFile(zp, 'r'))
            inj_synth = si < 24 and '_st_' not in nm and 'usgs' not in nm and 'ign' not in nm and 'vlm' not in nm
            smp = _prepare_omni_sample_v14(zf.read(nm), np.random.default_rng(5000 + si), is_train=False, max_pts=44000, force_synth_struct=inj_synth)
            pts_g = torch.from_numpy(smp['xyz']).to(device)
            phs_g = torch.from_numpy(smp['phys']).to(device)
            flg_g = torch.from_numpy(smp['flags']).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.forward_batch([pts_g], [phs_g], [flg_g], [ap_zero], [0.0], gt_tree_pt=None, run_panoptic_decoder=False)
            pr = out['sem10_logits'].float().argmax(dim=-1).cpu().numpy()
            sem = smp['sem']
            gt_str = np.isin(sem, (4, 5, 6, 7, 8, 9))
            pr_str = np.isin(pr, (4, 5, 6, 7, 8, 9))
            ok_ev = np.isin(sem, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, UNSPLIT_TREE_SEM_V14))
            st_tp += int((gt_str & pr_str & ok_ev).sum())
            st_fp += int((~gt_str & pr_str & ok_ev).sum())
            st_fn += int((gt_str & ~pr_str & ok_ev).sum())

    for zf in zc.values():
        zf.close()

    ious_4 = [tp_wl[c] / max(tp_wl[c] + fp_wl[c] + fn_wl[c], 1) for c in (0, 1, 2, 3)]
    prec = det_tp / max(det_tp + det_fp, 1)
    rec = det_tp / max(det_tp + det_fn, 1)
    det_f1 = 2.0 * prec * rec / max(prec + rec, 1e-6)
    struct_f1 = (2.0 * st_tp) / max(2.0 * st_tp + st_fp + st_fn, 1)
    return {
        'val_det_f1_50': round(det_f1, 4),
        'val_det_prec': round(prec, 4),
        'val_det_rec': round(rec, 4),
        'val_cov': round(cov_sum / max(cov_n, 1), 4),
        'val_wood_iou': round(ious_4[1], 4),
        'val_leaf_iou': round(ious_4[2], 4),
        'val_lowveg_iou': round(ious_4[3], 4),
        'val_sem_miou': round(float(np.mean(ious_4)), 4),
        'val_struct_f1': round(struct_f1, 4),
        'val_max_obj': round(float(np.mean(max_obj_vals)) if max_obj_vals else 0.0, 4),
        'val_mean_iou_q': round(float(np.mean(mean_iou_vals)) if mean_iou_vals else 0.0, 4),
        'val_n_pred_avg': round(float(np.mean(n_pred_vals)) if n_pred_vals else 0.0, 2),
    }


def _upload_ckpt_hf(local_p: Path, path_in_repo: str, tok: str, repo_id: str, msg: str) -> bool:
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    for att in range(3):
        try:
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type='dataset',
                commit_message=msg,
            )
            return True
        except Exception as e:
            print(f'[HF Upload warn {att+1}/3] {path_in_repo}: {e}', flush=True)
            time.sleep(3.0 * (att + 1))
    return False


def run_remote_panoptic(max_epochs: int = 20, max_budget_usd: float = 46.0, polish: bool = False, hourly_usd: float = 5.00) -> dict:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from stemtrace.models.sylva_omni_v14 import SylvaOmniFullV14, transfer_mit_ptv3_weights_v14

    tok = os.environ['HF_TOKEN']
    repo_id = os.environ.get('HF_V14_REPO', os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14'))
    device = torch.device('cuda')
    torch.manual_seed(SEED + (101 if polish else 0))

    tr_groups, va_groups, st_tr, st_va, data_root = _stage_corpus_hf(tok, repo_id, include_last=True)
    t_wall0 = time.perf_counter()
    print(f'[Stage 2 v14{" Polish" if polish else ""}] Train groups: { {k: len(v) for k, v in tr_groups.items()} } | StructTr={len(st_tr)}', flush=True)
    print(f'[Stage 2 v14{" Polish" if polish else ""}] Val groups:   { {k: len(v) for k, v in va_groups.items()} } | StructVa={len(st_va)}', flush=True)

    if polish:
        grp_mult = {
            'forinst_v1': 4.8, 'dense_multilayer': 3.5, 'lautx': 2.2, 'cherlet_tls': 1.5,
            'synforest_uls': 2.2, 'segforests': 2.4, 'fsm_uls': 2.2, 'treescan10k': 1.0, 'other_forest': 1.0,
        }
        st_share = 0.26
    else:
        grp_mult = {
            'forinst_v1': 4.0, 'dense_multilayer': 3.0, 'lautx': 2.0, 'cherlet_tls': 1.5,
            'synforest_uls': 2.0, 'segforests': 2.0, 'fsm_uls': 1.8, 'treescan10k': 1.2, 'other_forest': 1.0,
        }
        st_share = 0.24

    tr_items, tr_weights, tot_forest_w = [], [], 0.0
    for grp, lst in tr_groups.items():
        if not lst:
            continue
        per_item = grp_mult.get(grp, 1.0) / max(math.sqrt(len(lst)), 1.0)
        for it in lst:
            tr_items.append(it)
            tr_weights.append(per_item)
            tot_forest_w += per_item

    if st_tr:
        sum_st_m = sum(m for _, _, m in st_tr)
        tgt_st = st_share * (tot_forest_w / (1.0 - st_share))
        for zp, nm, mult in st_tr:
            tr_items.append((zp, nm))
            tr_weights.append(tgt_st * (mult / max(sum_st_m, 1.0)))

    w_tensor = torch.tensor(tr_weights, dtype=torch.double)
    w_tensor = w_tensor / w_tensor.sum()

    va_rng = random.Random(2049)
    val_forest = []
    for grp in sorted(va_groups.keys()):
        gl = list(va_groups[grp])
        va_rng.shuffle(gl)
        limit = 18 if grp in ('dense_multilayer', 'cherlet_tls', 'treescan10k') else (14 if grp in ('forinst_v1', 'synforest_uls', 'fsm_uls') else 12)
        val_forest.extend(gl[:limit])
    val_struct = list(va_groups.get('forinst_v1', []))[:4] + list(va_groups.get('treescan10k', []))[:12] + list(va_groups.get('dense_multilayer', []))[:8] + list(st_va)[:36]

    class OmniDatasetV14(Dataset):
        def __init__(self, items):
            self.items = items
            self._zcache: dict[str, zipfile.ZipFile] = {}
            self._cnt = 0

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            self._cnt += 1
            seed = (int(torch.initial_seed() % (2 ** 31)) + idx * 1000003 + self._cnt * 7919) % (2 ** 31 - 1)
            zp, nm = self.items[idx]
            zf = self._zcache.get(zp)
            if zf is None:
                zf = zipfile.ZipFile(zp, 'r')
                self._zcache[zp] = zf
            return _prepare_omni_sample_v14(zf.read(nm), np.random.default_rng(seed), is_train=True, max_pts=44000, polish=polish)

    ds_tr = OmniDatasetV14(tr_items)
    epoch_samples = 4800
    sampler_tr = torch.utils.data.WeightedRandomSampler(w_tensor, num_samples=epoch_samples, replacement=True)
    loader_tr = DataLoader(ds_tr, batch_size=4, sampler=sampler_tr, num_workers=8, collate_fn=lambda b: b, pin_memory=True, persistent_workers=True, drop_last=True)

    model = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device)
    model.encoder.use_grad_ckpt = False
    mit_ckpt = torch.load(str(data_root / 'mit_pretrained' / 'nuscenes_ptv3_base.pth'), map_location='cpu', weights_only=False)
    t_rep, _ = transfer_mit_ptv3_weights_v14(model, mit_ckpt.get('state_dict', mit_ckpt.get('model', mit_ckpt)))
    ssl_ckpt = torch.load(str(data_root / 'ckpts' / 'sylva_omni_ssl_encoder_v14.pt'), map_location='cpu', weights_only=False)
    model.encoder.load_state_dict(ssl_ckpt['encoder'], strict=True)
    print(f'[Stage 2 v14] MIT dec ({t_rep["matched_tensors"]} tensors) + Stage 1 SSL encoder loaded', flush=True)

    enc_ids = {id(p) for p in model.encoder.parameters()}
    enc_params = [p for p in model.parameters() if id(p) in enc_ids]
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    enc_lr, dec_lr = (5.5e-5, 1.5e-4) if polish else (1.3e-4, 3.0e-4)
    opt = torch.optim.AdamW([
        {'params': enc_params, 'lr': enc_lr, 'weight_decay': 0.03},
        {'params': dec_params, 'lr': dec_lr, 'weight_decay': 0.02},
    ])
    accum = 3
    steps_per_ep = max(1, (len(loader_tr) + accum - 1) // accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[enc_lr, dec_lr], total_steps=max_epochs * steps_per_ep, pct_start=0.15 if polish else 0.12)

    ckpt_dir = Path('/tmp/v14_ckpts')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_p = ckpt_dir / 'sylva_omni_base_v14.pt'
    last_name = 'sylva_omni_base_polish_last_v14.pt' if polish else 'sylva_omni_base_last_v14.pt'
    last_p = ckpt_dir / last_name
    hub_best = data_root / 'ckpts' / 'sylva_omni_base_v14.pt'
    hub_last = data_root / 'ckpts' / last_name

    start_ep, best_score, history = 1, -999.0, []
    if hub_last.exists():
        prev = torch.load(str(hub_last), map_location='cpu', weights_only=False)
        model.load_state_dict(prev['model'], strict=True)
        if 'optimizer' in prev:
            opt.load_state_dict(prev['optimizer'])
        if 'scheduler' in prev:
            sched.load_state_dict(prev['scheduler'])
        start_ep = int(prev.get('epoch', 0)) + 1
        best_score = float(prev.get('best_score', -999.0))
        history = list(prev.get('history', []))
        print(f'[Stage 2 v14] Resuming from HF Hub epoch {start_ep} (best_score={best_score:.4f})', flush=True)
    elif polish and hub_best.exists():
        prev = torch.load(str(hub_best), map_location='cpu', weights_only=False)
        model.load_state_dict(prev['model'], strict=True)
        v_pre = _validate_omni_epoch_v14(model, val_forest, val_struct, device)
        best_score = round(0.40 * v_pre['val_det_f1_50'] + 0.25 * v_pre['val_wood_iou'] + 0.20 * v_pre['val_struct_f1'] + 0.15 * v_pre['val_sem_miou'], 4)
        print(f'[Stage 2 Polish Pre-Diag] DetF1={v_pre["val_det_f1_50"]:.4f} Wood={v_pre["val_wood_iou"]:.4f} StructF1={v_pre["val_struct_f1"]:.4f} mIoU={v_pre["val_sem_miou"]:.4f} score={best_score:.4f}', flush=True)

    def _save_local(payload: dict, target_p: Path) -> None:
        tmp = target_p.with_suffix('.pt.tmp')
        torch.save(payload, str(tmp))
        os.replace(tmp, target_p)

    budget_stop = False
    for ep in range(start_ep, max_epochs + 1):
        elapsed_usd = hourly_usd * (time.perf_counter() - t_wall0) / 3600.0
        if elapsed_usd >= max_budget_usd - 2.0:
            print(f'[Stage 2 v14] Clean budget stop at ${elapsed_usd:.2f}', flush=True)
            break

        model.train()
        ep_t0, win_t0 = time.perf_counter(), time.perf_counter()
        tr_stats: dict[str, list[float]] = {'total': [], 'sem': [], 'pan': [], 'iou': [], 'seed_ctr': [], 'emb': [], 'geom': []}
        opt.zero_grad(set_to_none=True)

        for bi, batch in enumerate(loader_tr):
            pts_l = [torch.from_numpy(s['xyz']).to(device, non_blocking=True) for s in batch]
            phs_l = [torch.from_numpy(s['phys']).to(device, non_blocking=True) for s in batch]
            fls_l = [torch.from_numpy(s['flags']).to(device, non_blocking=True) for s in batch]
            apx_l = [torch.from_numpy(s['apex_prompt']).to(device, non_blocking=True) for s in batch]
            hp_l = [float(s['has_prompt']) for s in batch]
            gt_tree_cat = torch.cat([torch.from_numpy(s['gt_tree']).to(device, non_blocking=True) for s in batch], dim=0)

            try:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = model.forward_batch(pts_l, phs_l, fls_l, apx_l, hp_l, gt_tree_pt=gt_tree_cat, run_panoptic_decoder=True)
                    loss, d_loss = _compute_omni_losses_v14(out, batch, device, polish=polish)
                (loss / float(accum)).backward()
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                model.encoder.use_grad_ckpt = True
                print('[Stage 2 v14] OOM -> enabled use_grad_ckpt=True cleanly', flush=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = model.forward_batch(pts_l, phs_l, fls_l, apx_l, hp_l, gt_tree_pt=gt_tree_cat, run_panoptic_decoder=True)
                    loss, d_loss = _compute_omni_losses_v14(out, batch, device, polish=polish)
                (loss / float(accum)).backward()

            for k, v in d_loss.items():
                tr_stats[k].append(v)

            if ((bi + 1) % accum == 0) or (bi + 1 == len(loader_tr)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if sched.last_epoch < sched.total_steps - 1:
                    sched.step()

            nb = bi + 1
            if (nb == 20) or (nb % 250 == 0):
                now = time.perf_counter()
                elapsed_usd = hourly_usd * (now - t_wall0) / 3600.0
                win_cnt = 20 if nb == 20 else 250
                ms_per_b = 1000.0 * (now - win_t0) / float(win_cnt)
                win_t0 = now
                w_k = min(len(tr_stats['total']), 250)
                print(
                    f"[Stage 2 v14 Ep {ep:02d} b {nb}/{len(loader_tr)}] "
                    f"loss={float(np.mean(tr_stats['total'][-w_k:])):.4f} "
                    f"sem={float(np.mean(tr_stats['sem'][-w_k:])):.3f} pan={float(np.mean(tr_stats['pan'][-w_k:])):.3f} "
                    f"ms/b={ms_per_b:.1f} usd={elapsed_usd:.2f}",
                    flush=True,
                )

            if nb % 100 == 0:
                elapsed_usd = hourly_usd * (time.perf_counter() - t_wall0) / 3600.0
                if elapsed_usd >= max_budget_usd - 2.0:
                    _save_local({
                        'epoch': max(0, ep - 1), 'model': model.state_dict(), 'optimizer': opt.state_dict(),
                        'scheduler': sched.state_dict(), 'best_score': best_score, 'history': history,
                    }, last_p)
                    _upload_ckpt_hf(last_p, f'ckpts/{last_name}', tok, repo_id, f'Budget save {last_name} ep={ep-1}')
                    budget_stop = True
                    break

        if budget_stop:
            break

        val_m = _validate_omni_epoch_v14(model, val_forest, val_struct, device)
        comp_score = (
            0.40 * val_m['val_det_f1_50']
            + 0.25 * val_m['val_wood_iou']
            + 0.20 * val_m['val_struct_f1']
            + 0.15 * val_m['val_sem_miou']
        )
        ep_s = time.perf_counter() - ep_t0
        tot_usd = hourly_usd * (time.perf_counter() - t_wall0) / 3600.0
        rec = {
            'epoch': ep,
            'train': {k: round(float(np.mean(v)), 4) for k, v in tr_stats.items()},
            'val': val_m,
            'composite_score': round(comp_score, 4),
            'ep_sec': round(ep_s, 1),
            'total_usd': round(tot_usd, 3),
        }
        history.append(rec)
        print(
            f"[Stage 2 v14 Ep {ep:02d}/{max_epochs}] loss={rec['train']['total']:.4f} "
            f"(sem={rec['train']['sem']:.3f}, pan={rec['train']['pan']:.3f}) | "
            f"DetF1={val_m['val_det_f1_50']:.4f} Cov={val_m['val_cov']:.4f} "
            f"Wood={val_m['val_wood_iou']:.4f} StructF1={val_m['val_struct_f1']:.4f} "
            f"mIoU={val_m['val_sem_miou']:.4f} maxObj={val_m['val_max_obj']:.3f} "
            f"nPred={val_m['val_n_pred_avg']:.1f} ({ep_s:.1f}s, ${tot_usd:.2f})",
            flush=True,
        )

        if comp_score > best_score:
            best_score = comp_score
            _save_local({'epoch': ep, 'model': model.state_dict(), 'val': val_m, 'history': history, 'v0': 0.05}, best_p)
            _upload_ckpt_hf(best_p, 'ckpts/sylva_omni_base_v14.pt', tok, repo_id, f'Best SylvaOmni-v2 ep={ep} score={best_score:.4f}')

        if ep % 4 == 0 or ep == max_epochs:
            _save_local({
                'epoch': ep, 'model': model.state_dict(), 'optimizer': opt.state_dict(),
                'scheduler': sched.state_dict(), 'best_score': best_score, 'val': val_m, 'history': history,
            }, last_p)
            _upload_ckpt_hf(last_p, f'ckpts/{last_name}', tok, repo_id, f'Periodic save {last_name} ep={ep}')

    out = {
        'phase': 'polish' if polish else 'main',
        'best_score': round(best_score, 4),
        'grad_ckpt_enabled': bool(model.encoder.use_grad_ckpt),
        'history': history,
        'gpu_usd_est': round(hourly_usd * (time.perf_counter() - t_wall0) / 3600.0, 4),
    }
    print('===RESULT_JSON_BEGIN===')
    print(json.dumps(out, indent=2))
    print('===RESULT_JSON_END===')
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('main', 'polish'), default='main')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--budget', type=float, default=46.0)
    ap.add_argument('--flavor', type=str, default='h200')
    ap.add_argument('--timeout', type=str, default='10h')
    ap.add_argument('--attach-job-id', type=str, default='')
    args, _ = ap.parse_known_args()

    if os.environ.get('STEMTRACE_JOB_NAME'):
        run_remote_panoptic(
            max_epochs=args.epochs,
            max_budget_usd=args.budget,
            polish=(args.phase == 'polish'),
            hourly_usd=HF_HOURLY_RATES.get(args.flavor, 5.00),
        )
    else:
        from hf_jobs_v14 import HF_REPO_ID, reattach_hf_python_job, run_hf_python_job
        from cost_ledger_v14 import load_env_secrets
        from huggingface_hub import hf_hub_download

        out_dir = Path(__file__).resolve().parents[1] / 'outputs' / 'phase10_v14'
        out_dir.mkdir(parents=True, exist_ok=True)
        w_dir = out_dir / 'weights'
        w_dir.mkdir(parents=True, exist_ok=True)
        stage_n = 'stage2_panoptic_polish' if args.phase == 'polish' else 'stage2_panoptic_main'
        job_n = f'hf_{stage_n}_v14'
        if args.attach_job_id:
            res = reattach_hf_python_job(
                job_id=args.attach_job_id,
                stage=stage_n,
                job_name=job_n,
                flavor=args.flavor,
                poll_interval_s=30.0,
            )
        else:
            res = run_hf_python_job(
                stage=stage_n,
                job_name=job_n,
                script_rel_path='province_scan/hf_train_panoptic_v14.py',
                script_args=['--phase', args.phase, '--epochs', str(args.epochs), '--budget', str(args.budget), '--flavor', args.flavor],
                flavor=args.flavor,
                timeout=args.timeout,
                estimated_max_usd=args.budget + 2.0,
                poll_interval_s=20.0,
            )
        log_name = 'panoptic_polish_log_v14.json' if args.phase == 'polish' else 'panoptic_train_log_v14.json'
        out = dict(res['result'] or {})
        out['gpu_usd'] = res['gpu_usd']
        (out_dir / log_name).write_text(json.dumps(out, indent=2), encoding='utf-8')
        print(f'Saved {log_name} (best_score={out.get("best_score")}, USD={res["gpu_usd"]})', flush=True)

        # Download best checkpoint locally
        tok = load_env_secrets()['HF_TOKEN']
        dl_p = hf_hub_download(repo_id=HF_REPO_ID, filename='ckpts/sylva_omni_base_v14.pt', repo_type='dataset', token=tok, local_dir=str(w_dir / '_hf_tmp'), force_download=True)
        import shutil
        shutil.copy2(dl_p, w_dir / 'sylva_omni_base_v14.pt')
        shutil.rmtree(w_dir / '_hf_tmp', ignore_errors=True)
        print(f'Synced weights -> {w_dir / "sylva_omni_base_v14.pt"}', flush=True)


if __name__ == '__main__':
    main()
