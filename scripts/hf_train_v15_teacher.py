#!/usr/bin/env python3
"""Phase B2a: Multi-Task Training & OOS Evaluation for `SylvaOmniFullV15` (Teacher)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gzip
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from stemtrace.models.sylva_omni_v14 import (  # noqa: E402
    SylvaOmniFullV14,
    UNSPLIT_TREE_SEM_V14,
    build_phys_7ch_np,
)
from stemtrace.models.sylva_omni_v15 import SylvaOmniFullV15  # noqa: E402
from stemtrace.physics.synthetic_structures_v13 import simulate_multi_sensor_and_cliff_v13  # noqa: E402
from stemtrace.physics.synthetic_structures_v14 import inject_synthetic_structures_v14  # noqa: E402

SEED = 2049


def _autocast_ctx(device: torch.device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


def _init_trait_head_biases(model: SylvaOmniFullV15) -> None:
    """Keep step-0 log-DBH inside the unclamped (1.0, 6.5) linear regime."""
    with torch.no_grad():
        dbh_last = model.trait_head.pt_dbh_head[-1]
        if hasattr(dbh_last, 'bias') and dbh_last.bias is not None and len(dbh_last.bias) >= 2:
            dbh_last.bias.data[0] = 3.5  # exp(3.5) ~= 33.1 cm
            dbh_last.bias.data[1] = -1.2
        cr_last = model.trait_head.pt_crown_head[-1]
        if hasattr(cr_last, 'bias') and cr_last.bias is not None and len(cr_last.bias) >= 2:
            cr_last.bias.data[0] = 4.0
            cr_last.bias.data[1] = 3.5


def _augment_xy_yaw_mirror(
    xyz: np.ndarray,
    rng: np.random.Generator,
    extra_pts: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    out_extra = [e.copy() for e in (extra_pts or [])]
    if len(xyz) < 16:
        return xyz, out_extra
    th = float(rng.uniform(0.0, 2.0 * math.pi))
    ct, st = math.cos(th), math.sin(th)
    R = np.array([[ct, -st], [st, ct]], dtype=np.float64)
    cxy = xyz[:, :2].mean(axis=0, keepdims=True)
    xyz = xyz.copy()
    xyz[:, :2] = (xyz[:, :2] - cxy) @ R.T + cxy
    flip = bool(rng.random() < 0.5)
    if flip:
        xyz[:, 0] = 2.0 * cxy[0, 0] - xyz[:, 0]
    for i, arr in enumerate(out_extra):
        if len(arr) == 0:
            continue
        if arr.ndim == 1:
            arr[:2] = (arr[:2] - cxy[0]) @ R.T + cxy[0]
            if flip:
                arr[0] = 2.0 * cxy[0, 0] - arr[0]
        else:
            arr[..., :2] = (arr[..., :2] - cxy) @ R.T + cxy
            if flip:
                arr[..., 0] = 2.0 * cxy[0, 0] - arr[..., 0]
        out_extra[i] = arr
    return xyz, out_extra


def _prepare_omni_or_struct_sample(
    raw_bytes: bytes,
    trait_recs: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    is_train: bool,
    max_pts: int = 40000,
    force_synth_struct: bool = False,
) -> dict[str, Any]:
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
        xyz = np.asarray(d['xyz'], dtype=np.float64)
        sem = np.asarray(d['sem'], dtype=np.int64)
        inst = np.asarray(d['inst'], dtype=np.int64) if 'inst' in d.files else np.full(len(xyz), -1, dtype=np.int64)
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

    if is_train and len(xyz) >= 64:
        xyz, extras = _augment_xy_yaw_mirror(xyz, rng, [t_bas, t_apx, t_spl])
        t_bas, t_apx, t_spl = extras

    # Multi-sensor & 0-55 deg cliff simulation with height_scale=1.0 so GT DBH/Crown remain metrically exact
    if is_train and has_struct == 0 and len(xyz) >= 800 and rng.random() < 0.35:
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
            height_scale=1.0,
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

    do_inject = force_synth_struct or (is_train and has_struct == 0 and has_gnd == 1 and len(xyz) >= 1200 and rng.random() < 0.20)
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
                density_scale=float(rng.uniform(0.26, 0.65)),
                rng=rng,
            )
            xyz = np.asarray(inj['xyz'], dtype=np.float64)
            sem = np.asarray(inj['sem'], dtype=np.int64)
            inst = np.asarray(inj['inst'], dtype=np.int64)
            rn = np.asarray(inj['ret_num'], dtype=np.float32)
            nr = np.asarray(inj['num_ret'], dtype=np.float32)
            ip = np.asarray(inj['inten_pct'], dtype=np.float32)
            has_struct = 1
            if inj['tree_apices'] is not None:
                t_apx = np.asarray(inj['tree_apices'], dtype=np.float64)
                t_ids = np.asarray(inj['tree_ids'], dtype=np.int64)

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
    if len(t_apx) > 0:
        t_apx = (t_apx - org[None, :]).astype(np.float32)

    if is_train and rng.random() < 0.16:
        ip = np.full_like(ip, 0.5)
        flgs[1] = 0.0
    if is_train and rng.random() < 0.12:
        rn = np.ones_like(rn)
        nr = np.ones_like(nr)
        flgs[0] = 0.0

    n = len(xyz_f)
    phys, flgs_c = build_phys_7ch_np(n, ret_num=rn, num_ret=nr, inten_pct=ip)
    flgs_out = np.maximum(flgs, flgs_c).astype(np.float32)

    has_prompt = 0.0
    apex_prompt = np.array([float(xyz_f[:, 0].mean()), float(xyz_f[:, 1].mean()), float(xyz_f[:, 2].max())], dtype=np.float32)
    if has_inst and len(t_apx) > 0 and ((rng.random() < 0.50) if is_train else False):
        k_pick = int(rng.integers(0, len(t_apx)))
        has_prompt = 1.0
        apex_prompt = t_apx[k_pick].astype(np.float32) + rng.normal(0.0, [0.35, 0.35, 0.45]).astype(np.float32)

    # Map trait supervision cleanly by surviving inst_id
    species_gt = np.full(n, -1, dtype=np.int64)
    dbh_gt_cm = np.full(n, -1.0, dtype=np.float32)
    crown_gt_m = np.full(n, -1.0, dtype=np.float32)
    crown_sqa_gt = np.full(n, -1.0, dtype=np.float32)
    is_tree_pt = np.isin(sem, (1, 2, UNSPLIT_TREE_SEM_V14))

    if trait_recs and is_tree_pt.any():
        by_iid = {int(t['inst_id']): t for t in trait_recs}
        for iid in np.unique(inst):
            iid_i = int(iid)
            if iid_i <= 0 or iid_i not in by_iid:
                continue
            tr = by_iid[iid_i]
            m_tr = (inst == iid_i) & is_tree_pt
            if not m_tr.any():
                continue
            sp = tr.get('species_cls')
            if sp in (0, 1):
                species_gt[m_tr] = int(sp)
            dv = tr.get('dbh_cm')
            if tr.get('dbh_valid') == 1 and dv is not None and 4.0 <= float(dv) <= 550.0:
                dbh_gt_cm[m_tr] = float(dv)
            cd = tr.get('crown_eq_diam_m')
            if cd is not None and 1.0 <= float(cd) <= 45.0:
                crown_gt_m[m_tr] = float(cd)
                ca = tr.get('crown_area_m2')
                sqa = math.sqrt(float(ca)) if (ca is not None and float(ca) > 0.5) else (math.sqrt(math.pi / 4.0) * float(cd))
                crown_sqa_gt[m_tr] = float(sqa)

    return {
        'domain': 'struct' if has_struct and has_gnd == 0 and has_wl == 0 else 'omni',
        'xyz': xyz_f,
        'phys': phys,
        'flags': flgs_out,
        'apex_prompt': apex_prompt,
        'has_prompt': has_prompt,
        'sem': sem,
        'sem_pt_w': np.ones(n, dtype=np.float32),
        'is_spire_pt': np.zeros(n, dtype=bool),
        'has_gnd': has_gnd,
        'has_wl': has_wl,
        'has_struct': has_struct,
        'species_gt': species_gt,
        'dbh_gt_cm': dbh_gt_cm,
        'crown_gt_m': crown_gt_m,
        'crown_sqa_gt': crown_sqa_gt,
        'inst': inst,
    }


def _prepare_bcbt_sample(
    raw_bytes: bytes,
    rng: np.random.Generator,
    *,
    is_train: bool,
    max_pts: int = 40000,
) -> dict[str, Any]:
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
        xyz = np.asarray(d['xyz'], dtype=np.float64)
        cls_a = np.asarray(d['cls'], dtype=np.int64)
        rn = np.asarray(d['ret_num'], dtype=np.float32) if 'ret_num' in d.files else np.ones(len(xyz), dtype=np.float32)
        nr = np.asarray(d['num_ret'], dtype=np.float32) if 'num_ret' in d.files else np.ones(len(xyz), dtype=np.float32)
        ip = np.asarray(d['inten_pct'], dtype=np.float32) if 'inten_pct' in d.files else np.full(len(xyz), 0.5, dtype=np.float32)
        apex_pt = np.asarray(d['apex_xyz'], dtype=np.float64).reshape(3)
        gz = float(d['nadir_ground_z'].item())
        field_h = float(d['field_h_m'].item())
        field_dbh_m = float(d['field_dbh_m'].item())
        field_crown_m = float(d['field_crown_m'].item())
        iso_crown_m = float(d['iso_crown_diam_m'].item())
        sp_cls = int(d['species_cls'].item())

    if is_train and len(xyz) >= 64:
        xyz, extras = _augment_xy_yaw_mirror(xyz, rng, [apex_pt])
        apex_pt = extras[0]

    crown_ref = field_crown_m if field_crown_m > 1.0 else (iso_crown_m if iso_crown_m > 1.0 else -1.0)
    r_core = float(np.clip(0.45 * crown_ref, 4.0, 9.5)) if crown_ref > 1.0 else 6.5

    if len(xyz) > max_pts:
        r_xy0 = np.hypot(xyz[:, 0] - apex_pt[0], xyz[:, 1] - apex_pt[1])
        keep_p = (cls_a == 2) | ((cls_a != 2) & (r_xy0 <= r_core + 1.0))
        prot = np.flatnonzero(keep_p)
        rest = np.flatnonzero(~keep_p)
        if len(prot) >= max_pts:
            sel = np.sort(rng.choice(prot, size=max_pts, replace=False))
        else:
            take_r = min(len(rest), max_pts - len(prot))
            sel_r = rng.choice(rest, size=take_r, replace=False) if take_r > 0 else np.zeros(0, dtype=np.int64)
            sel = np.sort(np.concatenate((prot, sel_r)))
        xyz, cls_a, rn, nr, ip = xyz[sel], cls_a[sel], rn[sel], nr[sel], ip[sel]

    org = xyz.min(axis=0)
    xyz_f = (xyz - org[None, :]).astype(np.float32)
    apex_f = (apex_pt - org).astype(np.float32)
    gz_f = float(gz - org[2])

    if is_train and rng.random() < 0.16:
        ip = np.full_like(ip, 0.5)
    if is_train and rng.random() < 0.12:
        rn = np.ones_like(rn)
        nr = np.ones_like(nr)

    n = len(xyz_f)
    phys, flgs = build_phys_7ch_np(n, ret_num=rn, num_ret=nr, inten_pct=ip)
    r_xy = np.hypot(xyz_f[:, 0] - apex_f[0], xyz_f[:, 1] - apex_f[1])
    m_core = (cls_a != 2) & (r_xy <= r_core) & (xyz_f[:, 2] >= gz_f + 2.0)
    m_spire = (cls_a != 2) & (r_xy <= 4.5) & (xyz_f[:, 2] >= float(apex_f[2]) - 12.0)
    m_tree = m_core | m_spire

    sem = np.full(n, -1, dtype=np.int64)
    sem[cls_a == 2] = 0
    sem[m_tree] = UNSPLIT_TREE_SEM_V14

    is_emerg_conifer = (sp_cls == 0) and (field_h >= 55.0)
    sem_pt_w = np.ones(n, dtype=np.float32)
    if is_emerg_conifer:
        sem_pt_w[m_spire] = 2.0

    is_spire_pt = m_spire & is_emerg_conifer

    species_gt = np.full(n, -1, dtype=np.int64)
    dbh_gt_cm = np.full(n, -1.0, dtype=np.float32)
    crown_gt_m = np.full(n, -1.0, dtype=np.float32)
    crown_sqa_gt = np.full(n, -1.0, dtype=np.float32)

    if sp_cls in (0, 1):
        species_gt[m_tree] = sp_cls
    if 0.04 <= field_dbh_m <= 5.5:
        dbh_gt_cm[m_tree] = float(field_dbh_m * 100.0)
    if 1.0 <= crown_ref <= 45.0:
        crown_gt_m[m_tree] = float(crown_ref)
        crown_sqa_gt[m_tree] = float(math.sqrt(math.pi / 4.0) * crown_ref)

    if is_train and rng.random() < 0.70:
        has_prompt = 1.0
        jit = rng.normal(0.0, [0.75, 0.75, 0.50]).astype(np.float32)
        apex_prompt = (apex_f + jit).astype(np.float32)
    else:
        has_prompt = 0.0
        apex_prompt = np.array([float(xyz_f[:, 0].mean()), float(xyz_f[:, 1].mean()), float(xyz_f[:, 2].max())], dtype=np.float32)

    return {
        'domain': 'bcbt',
        'xyz': xyz_f,
        'phys': phys,
        'flags': flgs.astype(np.float32),
        'apex_prompt': apex_prompt,
        'has_prompt': has_prompt,
        'sem': sem,
        'sem_pt_w': sem_pt_w,
        'is_spire_pt': is_spire_pt,
        'has_gnd': 1,
        'has_wl': 0,
        'has_struct': 0,
        'species_gt': species_gt,
        'dbh_gt_cm': dbh_gt_cm,
        'crown_gt_m': crown_gt_m,
        'crown_sqa_gt': crown_sqa_gt,
        'm_tree': m_tree,
        'field_dbh_cm': field_dbh_m * 100.0 if 0.04 <= field_dbh_m <= 5.5 else None,
        'crown_ref_m': crown_ref if 1.0 <= crown_ref <= 45.0 else None,
        'sp_cls': sp_cls,
        'is_emerg_conifer': is_emerg_conifer,
    }


def _compute_batch_losses(
    model: SylvaOmniFullV15,
    teacher_ref: SylvaOmniFullV14 | None,
    batch: list[dict[str, Any]],
    device: torch.device,
    *,
    stage1_only: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    pts_g = [torch.from_numpy(s['xyz']).to(device, non_blocking=True) for s in batch]
    ph_g = [torch.from_numpy(s['phys']).to(device, non_blocking=True) for s in batch]
    fl_g = [torch.from_numpy(s['flags']).to(device, non_blocking=True) for s in batch]
    ap_g = [torch.from_numpy(s['apex_prompt']).to(device, non_blocking=True) for s in batch]
    hp_g = [s['has_prompt'] for s in batch]

    with _autocast_ctx(device):
        out = model.forward_batch(pts_g, ph_g, fl_g, ap_g, hp_g, run_panoptic_decoder=False)

    z_zero = out['species_logits'].new_zeros(())
    b_pt = out['b_pt']
    sem10 = out['sem10_logits'].float()
    sp_logits = out['species_logits'].float()
    dbh_cm_pt = out['dbh_cm_pt'].float()
    dbh_sig_pt = out['dbh_sigma_cm_pt'].float()
    crown_diam_pt = out['crown_eq_diam_m_pt'].float()
    crown_sqa_pt = out['crown_pred'][:, 1].float()

    # 1. Anti-forgetting KL & geometric anchor (active once backbone is unfrozen in Stage 2)
    l_kl_v14 = z_zero
    l_geom_anchor = z_zero
    if not stage1_only and teacher_ref is not None:
        with torch.no_grad(), _autocast_ctx(device):
            ref = teacher_ref.forward_batch(pts_g, ph_g, fl_g, ap_g, hp_g, run_panoptic_decoder=False)
        anchor_m = ~torch.cat([torch.from_numpy(s['is_spire_pt']).to(device) for s in batch])
        if anchor_m.any():
            T = 2.0
            p_ref = F.softmax(ref['sem10_logits'].float()[anchor_m] / T, dim=-1)
            lp_cur = F.log_softmax(sem10[anchor_m] / T, dim=-1)
            l_kl_v14 = -(p_ref * lp_cur).sum(dim=-1).mean() * (T * T)
            l_geom_anchor = (
                F.smooth_l1_loss(out['stem_xy'].float()[anchor_m], ref['stem_xy'].float()[anchor_m], beta=0.15)
                + F.smooth_l1_loss(out['base_xy'].float()[anchor_m], ref['base_xy'].float()[anchor_m], beta=0.35)
                + F.smooth_l1_loss(out['apex_xyz'].float()[anchor_m], ref['apex_xyz'].float()[anchor_m], beta=0.35)
            ) / 3.0

    # 2. Exact & Unsplit/Spire semantic supervision
    sem_ex_list, sem_un_list = [], []
    if not stage1_only:
        for bi, smp in enumerate(batch):
            mb = b_pt == bi
            lb = sem10[mb]
            yb = torch.from_numpy(smp['sem']).to(device)
            wb = torch.from_numpy(smp['sem_pt_w']).to(device)

            if smp['domain'] == 'bcbt':
                valid_u = (yb == 0) | (yb == UNSPLIT_TREE_SEM_V14)
                if int(valid_u.sum()) >= 8:
                    tree_lse = torch.logsumexp(lb[:, 1:3], dim=-1, keepdim=True)
                    lg9 = torch.cat((lb[:, 0:1], tree_lse, lb[:, 3:10]), dim=-1)[valid_u]
                    yr = yb[valid_u]
                    tg9 = torch.where(yr == UNSPLIT_TREE_SEM_V14, torch.ones_like(yr), yr)
                    ce = F.cross_entropy(lg9, tg9, reduction='none')
                    sem_un_list.append((ce * wb[valid_u]).mean())
            elif smp['has_gnd'] == 1 and smp['has_wl'] == 1:
                ok10 = (yb >= 0) & (yb <= 9)
                if int(ok10.sum()) >= 16:
                    sem_ex_list.append(F.cross_entropy(lb[ok10], yb[ok10], label_smoothing=0.02))
            elif smp['has_wl'] == 1 and smp['has_gnd'] == 0:
                ok2 = (yb == 1) | (yb == 2)
                if int(ok2.sum()) >= 16:
                    sem_ex_list.append(F.cross_entropy(lb[ok2][:, 1:3], yb[ok2] - 1, label_smoothing=0.02))
            else:
                vg = (yb == 0) | ((yb >= 3) & (yb <= UNSPLIT_TREE_SEM_V14))
                if int(vg.sum()) >= 16:
                    tree_lse = torch.logsumexp(lb[:, 1:3], dim=-1, keepdim=True)
                    lg9 = torch.cat((lb[:, 0:1], tree_lse, lb[:, 3:10]), dim=-1)[vg]
                    sr = yb[vg]
                    tg9 = torch.where(sr == UNSPLIT_TREE_SEM_V14, torch.ones_like(sr), torch.where(sr >= 3, sr - 1, sr))
                    sem_ex_list.append(F.cross_entropy(lg9, tg9, label_smoothing=0.02))

    l_sem_exact = torch.stack(sem_ex_list).mean() if sem_ex_list else z_zero
    l_sem_unsplit = torch.stack(sem_un_list).mean() if sem_un_list else z_zero

    # 3. Trait Heads (Species, Heteroscedastic DBH, Crown)
    sp_gt = torch.cat([torch.from_numpy(s['species_gt']).to(device) for s in batch])
    dbh_gt = torch.cat([torch.from_numpy(s['dbh_gt_cm']).to(device) for s in batch])
    cr_gt = torch.cat([torch.from_numpy(s['crown_gt_m']).to(device) for s in batch])
    sqa_gt = torch.cat([torch.from_numpy(s['crown_sqa_gt']).to(device) for s in batch])

    m_sp = (sp_gt == 0) | (sp_gt == 1)
    if m_sp.any():
        y_sp = sp_gt[m_sp]
        n0 = float(int((y_sp == 0).sum()))
        n1 = float(int((y_sp == 1).sum()))
        tot_sp = max(n0 + n1, 1.0)
        w0 = min(2.0, max(0.5, 0.5 * tot_sp / max(n0, 1.0))) if n0 > 0 else 1.0
        w1 = min(2.0, max(0.5, 0.5 * tot_sp / max(n1, 1.0))) if n1 > 0 else 1.0
        sp_w = torch.tensor([w0, w1], device=device, dtype=torch.float32)
        l_species = F.cross_entropy(sp_logits[m_sp], y_sp, weight=sp_w, label_smoothing=0.05)
    else:
        l_species = z_zero

    m_db = dbh_gt > 0.0
    if m_db.any():
        pred_log = torch.log(dbh_cm_pt[m_db].clamp_min(2.0))
        gt_log = torch.log(dbh_gt[m_db].clamp_min(2.0))
        err_log = torch.abs(pred_log - gt_log)
        rel_sig = (dbh_sig_pt[m_db] / dbh_cm_pt[m_db].detach().clamp_min(4.0)).clamp(0.05, 1.5)
        l_dbh = (err_log / rel_sig + torch.log(rel_sig)).mean() + 0.5 * F.smooth_l1_loss(pred_log, gt_log, beta=0.15)
    else:
        l_dbh = z_zero

    m_cr = cr_gt > 0.0
    if m_cr.any():
        l_crown = (
            F.smooth_l1_loss(crown_diam_pt[m_cr], cr_gt[m_cr], beta=1.0)
            + 0.5 * F.smooth_l1_loss(crown_sqa_pt[m_cr], sqa_gt[m_cr], beta=1.0)
        )
    else:
        l_crown = z_zero

    if stage1_only:
        loss = 0.60 * l_species + 0.40 * l_dbh + 0.35 * l_crown
    else:
        loss = (
            0.35 * l_kl_v14
            + 0.15 * l_geom_anchor
            + 0.50 * l_sem_exact
            + 0.45 * l_sem_unsplit
            + 0.60 * l_species
            + 0.40 * l_dbh
            + 0.35 * l_crown
        )

    stats = {
        'total': float(loss.detach().item()),
        'kl_v14': float(l_kl_v14.detach().item()),
        'geom': float(l_geom_anchor.detach().item()),
        'sem_ex': float(l_sem_exact.detach().item()),
        'sem_un': float(l_sem_unsplit.detach().item()),
        'species': float(l_species.detach().item()),
        'dbh': float(l_dbh.detach().item()),
        'crown': float(l_crown.detach().item()),
    }
    return loss, stats


@torch.no_grad()
def _validate_v15(
    model: SylvaOmniFullV15,
    bcbt_val_items: list[tuple[str, str]],
    omni_val_items: list[tuple[str, str]],
    struct_val_items: list[tuple[str, str]],
    trait_map: dict[str, list[dict[str, Any]]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    zcache: dict[str, zipfile.ZipFile] = {}

    sp_tp, sp_fp, sp_fn = [0, 0], [0, 0], [0, 0]
    b_sp_tp, b_sp_fp, b_sp_fn = [0, 0], [0, 0], [0, 0]
    dbh_errs, cr_errs, spire_p_structs = [], [], []
    b_dbh_errs, b_cr_errs = [], []
    tp_wl, fp_wl, fn_wl = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    st_tp, st_fp, st_fn = 0, 0, 0
    ap_zero = torch.zeros(3, device=device)

    def _get_z(zp: str) -> zipfile.ZipFile:
        zf = zcache.get(zp)
        if zf is None:
            zf = zipfile.ZipFile(zp, 'r')
            zcache[zp] = zf
        return zf

    # 1. Blind BCBT val evaluation (all 60 crops)
    for bi, (zp, nm) in enumerate(bcbt_val_items):
        smp = _prepare_bcbt_sample(_get_z(zp).read(nm), np.random.default_rng(7000 + bi), is_train=False, max_pts=40000)
        pts_g = torch.from_numpy(smp['xyz']).to(device)
        phs_g = torch.from_numpy(smp['phys']).to(device)
        flg_g = torch.from_numpy(smp['flags']).to(device)
        with _autocast_ctx(device):
            out = model.forward_batch([pts_g], [phs_g], [flg_g], [ap_zero], [0.0], run_panoptic_decoder=False)

        p10 = F.softmax(out['sem10_logits'].float(), dim=-1).cpu().numpy()
        p_sp = F.softmax(out['species_logits'].float(), dim=-1).cpu().numpy()
        p_db = out['dbh_cm_pt'].float().cpu().numpy()
        p_cr = out['crown_eq_diam_m_pt'].float().cpu().numpy()

        mt = smp['m_tree']
        if mt.any():
            if smp['sp_cls'] in (0, 1):
                pr_c = int(np.argmax(p_sp[mt].mean(axis=0)))
                gt_c = int(smp['sp_cls'])
                if pr_c == gt_c:
                    sp_tp[gt_c] += 1
                    b_sp_tp[gt_c] += 1
                else:
                    sp_fp[pr_c] += 1
                    sp_fn[gt_c] += 1
                    b_sp_fp[pr_c] += 1
                    b_sp_fn[gt_c] += 1
            if smp['field_dbh_cm'] is not None:
                d_err = float(np.median(p_db[mt])) - float(smp['field_dbh_cm'])
                dbh_errs.append(d_err)
                b_dbh_errs.append(d_err)
            if smp['crown_ref_m'] is not None:
                c_err = float(np.median(p_cr[mt])) - float(smp['crown_ref_m'])
                cr_errs.append(c_err)
                b_cr_errs.append(c_err)
        ms = smp['is_spire_pt']
        if ms.any():
            spire_p_structs.append(float(p10[ms, 4:10].sum(axis=1).mean()))

    # 2. Labeled omni val evaluation (traits + wood/leaf/ground)
    for oi, (zp, nm) in enumerate(omni_val_items):
        tkey = f'{Path(zp).name}::{nm}'
        trecs = trait_map.get(tkey, [])
        smp = _prepare_omni_or_struct_sample(_get_z(zp).read(nm), trecs, np.random.default_rng(8000 + oi), is_train=False, max_pts=40000)
        pts_g = torch.from_numpy(smp['xyz']).to(device)
        phs_g = torch.from_numpy(smp['phys']).to(device)
        flg_g = torch.from_numpy(smp['flags']).to(device)
        with _autocast_ctx(device):
            out = model.forward_batch([pts_g], [phs_g], [flg_g], [ap_zero], [0.0], run_panoptic_decoder=False)

        pr_s = out['sem10_logits'].float().argmax(dim=-1).cpu().numpy()
        sem = smp['sem']
        if smp['has_gnd'] == 1 and smp['has_wl'] == 1:
            pred_4 = np.where((pr_s >= 0) & (pr_s <= 3), pr_s, 2)
            for c in (0, 1, 2, 3):
                gc_m, pc_m = (sem == c), (pred_4 == c)
                tp_wl[c] += int((gc_m & pc_m).sum())
                fp_wl[c] += int((~gc_m & pc_m).sum())
                fn_wl[c] += int((gc_m & ~pc_m).sum())

        p_sp = F.softmax(out['species_logits'].float(), dim=-1).cpu().numpy()
        p_db = out['dbh_cm_pt'].float().cpu().numpy()
        p_cr = out['crown_eq_diam_m_pt'].float().cpu().numpy()
        inst = smp['inst']
        by_iid = {int(t['inst_id']): t for t in trecs}
        for iid in np.unique(inst):
            iid_i = int(iid)
            if iid_i <= 0 or iid_i not in by_iid:
                continue
            mt = (inst == iid_i) & np.isin(sem, (1, 2, UNSPLIT_TREE_SEM_V14))
            if int(mt.sum()) < 15:
                continue
            tr = by_iid[iid_i]
            if tr.get('species_cls') in (0, 1):
                pr_c = int(np.argmax(p_sp[mt].mean(axis=0)))
                gt_c = int(tr['species_cls'])
                if pr_c == gt_c:
                    sp_tp[gt_c] += 1
                else:
                    sp_fp[pr_c] += 1
                    sp_fn[gt_c] += 1
            dv = tr.get('dbh_cm')
            if tr.get('dbh_valid') == 1 and dv is not None and 4.0 <= float(dv) <= 550.0:
                dbh_errs.append(float(np.median(p_db[mt])) - float(dv))
            cd = tr.get('crown_eq_diam_m')
            if cd is not None and 1.0 <= float(cd) <= 45.0:
                cr_errs.append(float(np.median(p_cr[mt])) - float(cd))

    # 3. Structure preservation val sample
    for si, (zp, nm) in enumerate(struct_val_items):
        inj = si < 16 and '_st_' not in nm and 'usgs' not in nm and 'ign' not in nm and 'vlm' not in nm
        smp = _prepare_omni_or_struct_sample(_get_z(zp).read(nm), [], np.random.default_rng(9000 + si), is_train=False, max_pts=40000, force_synth_struct=inj)
        pts_g = torch.from_numpy(smp['xyz']).to(device)
        phs_g = torch.from_numpy(smp['phys']).to(device)
        flg_g = torch.from_numpy(smp['flags']).to(device)
        with _autocast_ctx(device):
            out = model.forward_batch([pts_g], [phs_g], [flg_g], [ap_zero], [0.0], run_panoptic_decoder=False)
        pr = out['sem10_logits'].float().argmax(dim=-1).cpu().numpy()
        sem = smp['sem']
        ok_ev = np.isin(sem, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, UNSPLIT_TREE_SEM_V14))
        gt_str = np.isin(sem, (4, 5, 6, 7, 8, 9))
        pr_str = np.isin(pr, (4, 5, 6, 7, 8, 9))
        st_tp += int((gt_str & pr_str & ok_ev).sum())
        st_fp += int((~gt_str & pr_str & ok_ev).sum())
        st_fn += int((gt_str & ~pr_str & ok_ev).sum())

    for zf in zcache.values():
        zf.close()

    f1_sp = [2.0 * sp_tp[c] / max(2.0 * sp_tp[c] + sp_fp[c] + sp_fn[c], 1.0) for c in (0, 1)]
    sp_acc = (sp_tp[0] + sp_tp[1]) / max(sum(sp_tp) + sum(sp_fn), 1)
    bf1_sp = [2.0 * b_sp_tp[c] / max(2.0 * b_sp_tp[c] + b_sp_fp[c] + b_sp_fn[c], 1.0) for c in (0, 1)]
    b_sp_acc = (b_sp_tp[0] + b_sp_tp[1]) / max(sum(b_sp_tp) + sum(b_sp_fn), 1)
    ious_4 = [tp_wl[c] / max(tp_wl[c] + fp_wl[c] + fn_wl[c], 1) for c in (0, 1, 2, 3)]
    st_f1 = (2.0 * st_tp) / max(2.0 * st_tp + st_fp + st_fn, 1)

    return {
        'species_macro_f1': round(0.5 * (f1_sp[0] + f1_sp[1]), 4),
        'species_acc': round(sp_acc, 4),
        'conifer_f1': round(f1_sp[0], 4),
        'broadleaf_f1': round(f1_sp[1], 4),
        'species_support': int(sum(sp_tp) + sum(sp_fn)),
        'dbh_mae_cm': round(float(np.mean(np.abs(dbh_errs))) if dbh_errs else 99.0, 2),
        'dbh_rmse_cm': round(float(np.sqrt(np.mean(np.square(dbh_errs)))) if dbh_errs else 99.0, 2),
        'dbh_support': len(dbh_errs),
        'crown_diam_mae_m': round(float(np.mean(np.abs(cr_errs))) if cr_errs else 99.0, 2),
        'crown_diam_rmse_m': round(float(np.sqrt(np.mean(np.square(cr_errs)))) if cr_errs else 99.0, 2),
        'crown_support': len(cr_errs),
        'bcbt_species_macro_f1': round(0.5 * (bf1_sp[0] + bf1_sp[1]), 4),
        'bcbt_species_acc': round(b_sp_acc, 4),
        'bcbt_conifer_f1': round(bf1_sp[0], 4),
        'bcbt_broadleaf_f1': round(bf1_sp[1], 4),
        'bcbt_species_support': int(sum(b_sp_tp) + sum(b_sp_fn)),
        'bcbt_dbh_mae_cm': round(float(np.mean(np.abs(b_dbh_errs))) if b_dbh_errs else 99.0, 2),
        'bcbt_dbh_rmse_cm': round(float(np.sqrt(np.mean(np.square(b_dbh_errs)))) if b_dbh_errs else 99.0, 2),
        'bcbt_dbh_support': len(b_dbh_errs),
        'bcbt_crown_diam_mae_m': round(float(np.mean(np.abs(b_cr_errs))) if b_cr_errs else 99.0, 2),
        'bcbt_spire_p_struct_mean': round(float(np.mean(spire_p_structs)) if spire_p_structs else 0.0, 4),
        'val_ground_iou': round(ious_4[0], 4),
        'val_wood_iou': round(ious_4[1], 4),
        'val_leaf_iou': round(ious_4[2], 4),
        'val_sem_miou': round(float(np.mean(ious_4)), 4),
        'val_struct_f1': round(st_f1, 4),
    }


def run_smoke_test() -> None:
    """Zero-cost local CPU smoke test verifying Stage 1 & Stage 2 backward passes and finite gradients."""
    torch.manual_seed(15)
    rng = np.random.default_rng(15)
    device = torch.device('cpu')

    m14 = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=False, patch_size=1024).eval()
    for p in m14.parameters():
        p.requires_grad_(False)
    m15 = SylvaOmniFullV15(v0=0.05, n_blind_queries=256, use_spconv=False, patch_size=1024)
    wres = m15.load_v14_warmstart(m14.state_dict())
    assert wres['missing_backbone_keys'] == [] and wres['unexpected_keys'] == [], wres
    _init_trait_head_biases(m15)

    n = 128
    xyz0 = np.column_stack((rng.uniform(0, 12, n), rng.uniform(0, 12, n), rng.uniform(0, 28, n))).astype(np.float32)
    rn0 = np.ones(n, dtype=np.float32)
    nr0 = np.ones(n, dtype=np.float32)
    ip0 = np.full(n, 0.4, dtype=np.float32)

    buf_omni = io.BytesIO()
    sem0 = np.where(xyz0[:, 2] < 2.0, 0, np.where(np.arange(n) % 4 == 0, 1, 2)).astype(np.int64)
    inst0 = np.where(sem0 > 0, 11, -1).astype(np.int64)
    np.savez_compressed(
        buf_omni, xyz=xyz0, sem=sem0, inst=inst0, ret_num=rn0, num_ret=nr0, inten_pct=ip0,
        attr_flags=np.array([1.0, 1.0], np.float32), has_ground_gt=np.array(1), has_wood_leaf_gt=np.array(1),
        has_inst_gt=np.array(1), has_struct_gt=np.array(0),
        tree_ids=np.array([11]), tree_bases=np.array([[6.0, 6.0, 0.5]]), tree_apices=np.array([[6.0, 6.0, 28.0]]),
    )
    trecs = [{'inst_id': 11, 'species_cls': 0, 'dbh_cm': 48.0, 'dbh_valid': 1, 'crown_eq_diam_m': 7.5, 'crown_area_m2': 44.0}]
    s_omni = _prepare_omni_or_struct_sample(buf_omni.getvalue(), trecs, np.random.default_rng(1), is_train=True, max_pts=n)

    buf_bcbt = io.BytesIO()
    cls1 = np.where(xyz0[:, 2] < 2.0, 2, 1).astype(np.int8)
    np.savez_compressed(
        buf_bcbt, xyz=xyz0, origin_xyz=np.zeros(3, np.float64), cls=cls1, ret_num=rn0, num_ret=nr0, inten_pct=ip0,
        apex_xyz=np.array([6.0, 6.0, 28.0], np.float32), nadir_ground_z=np.array(0.5, np.float32),
        field_h_m=np.array(62.0, np.float32), field_dbh_m=np.array(1.65, np.float32),
        field_crown_m=np.array(14.0, np.float32), iso_crown_diam_m=np.array(14.5, np.float32),
        species_cls=np.array(1, np.int8), is_emergent_giant=np.array(0, np.int8),
    )
    s_bcbt = _prepare_bcbt_sample(buf_bcbt.getvalue(), np.random.default_rng(2), is_train=True, max_pts=n)
    batch = [s_omni, s_bcbt]

    # Stage 1 step
    for p in m15.backbone.parameters():
        p.requires_grad_(False)
    for p in m15.trait_head.parameters():
        p.requires_grad_(True)
    m15.train()
    opt1 = torch.optim.AdamW(m15.trait_head.parameters(), lr=1e-3)
    l1, st1 = _compute_batch_losses(m15, None, batch, device, stage1_only=True)
    l1.backward()
    for nm_p, prm in m15.trait_head.named_parameters():
        assert prm.grad is not None and torch.isfinite(prm.grad).all() and float(prm.grad.abs().max()) > 0.0, (
            f'Stage1 bad/zero grad on {nm_p}'
        )
    opt1.step()
    opt1.zero_grad(set_to_none=True)

    # Stage 1 empty-trait (struct-only) batch guard verification
    buf_empty = io.BytesIO()
    sem_e = np.full(n, 4, dtype=np.int64)
    np.savez_compressed(
        buf_empty, xyz=xyz0, sem=sem_e, inst=np.full(n, -1, np.int64),
        ret_num=rn0, num_ret=nr0, inten_pct=ip0, attr_flags=np.array([1.0, 1.0], np.float32),
        has_ground_gt=np.array(0), has_wood_leaf_gt=np.array(0), has_inst_gt=np.array(0), has_struct_gt=np.array(1),
    )
    s_empty = _prepare_omni_or_struct_sample(buf_empty.getvalue(), [], np.random.default_rng(3), is_train=True, max_pts=n)
    l_empty, _ = _compute_batch_losses(m15, None, [s_empty], device, stage1_only=True)
    assert l_empty.requires_grad is False, 'Expected requires_grad=False for empty-trait Stage 1 batch'
    skipped_empty = not l_empty.requires_grad or not torch.isfinite(l_empty)
    assert skipped_empty is True

    # Stage 2 step
    for nm_p, prm in m15.backbone.named_parameters():
        prm.requires_grad_(not nm_p.startswith('panoptic_decoder.'))
    opt2 = torch.optim.AdamW([p for p in m15.parameters() if p.requires_grad], lr=2e-5)
    l2, st2 = _compute_batch_losses(m15, m14, batch, device, stage1_only=False)
    l2.backward()
    for k, v in st2.items():
        assert math.isfinite(v), (k, v)
    bb_grads = [float(p.grad.abs().max()) for p in m15.backbone.parameters() if p.requires_grad and p.grad is not None]
    assert bb_grads and max(bb_grads) > 0.0
    opt2.step()
    print(f'[SMOKE_TEST PASSED] Stage1={st1} | Stage2={st2}')


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download
    from hf_eval_bakeoffs_v14 import eval_fake_tree_torture_v14

    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    tok = os.environ['HF_TOKEN']
    repo_id = os.environ.get('HF_V15_REPO', 'pauljones0/sylva-omni-v14-private')
    device = torch.device('cuda')
    torch.manual_seed(SEED)
    random.seed(SEED)

    data_root = Path('/tmp/v15_data')
    snapshot_download(
        repo_id=repo_id,
        repo_type='dataset',
        allow_patterns=[
            'ckpts/sylva_omni_base_v14.pt',
            'labeled_omni_v14/*',
            'labeled_struct_v14/*',
            'eval_fake_tree_v14/fake_tree_torture_v14.zip',
            'v3_datasets/*',
        ],
        local_dir=str(data_root),
        token=tok,
    )

    with gzip.open(str(data_root / 'v3_datasets' / 'v3_trait_supervision.json.gz'), 'rt', encoding='utf-8') as f:
        trait_map: dict[str, list[dict[str, Any]]] = json.load(f)

    omni_tr, omni_va, struct_tr, struct_va = [], [], [], []
    for zsrc in sorted((data_root / 'labeled_omni_v14').glob('*.zip')):
        if zsrc.stat().st_size < 128:
            continue
        with zipfile.ZipFile(zsrc, 'r') as zf:
            members = [(str(zsrc), m) for m in sorted(zf.namelist()) if m.endswith('.npz')]
        if '_val' in zsrc.name:
            omni_va.extend(members)
        else:
            omni_tr.extend(members)

    for zsrc in sorted((data_root / 'labeled_struct_v14').glob('*.zip')):
        if zsrc.stat().st_size < 128:
            continue
        with zipfile.ZipFile(zsrc, 'r') as zf:
            members = [(str(zsrc), m) for m in sorted(zf.namelist()) if m.endswith('.npz')]
        if '_val' in zsrc.name:
            struct_va.extend(members)
        else:
            struct_tr.extend(members)

    bcbt_tr, bcbt_tr_w = [], []
    bcbt_tr_zip = data_root / 'v3_datasets' / 'bcbt_v3_train.zip'
    with zipfile.ZipFile(bcbt_tr_zip, 'r') as zf:
        for nm in sorted(zf.namelist()):
            if not nm.endswith('.npz'):
                continue
            with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                is_eg = int(d['is_emergent_giant'].item())
                spc = int(d['species_cls'].item())
            w_item = 1.8 if is_eg == 1 else (1.2 if spc == 1 else 1.0)
            bcbt_tr.append((str(bcbt_tr_zip), nm))
            bcbt_tr_w.append(w_item)

    bcbt_va = []
    bcbt_va_zip = data_root / 'v3_datasets' / 'bcbt_v3_val.zip'
    with zipfile.ZipFile(bcbt_va_zip, 'r') as zf:
        bcbt_va = [(str(bcbt_va_zip), nm) for nm in sorted(zf.namelist()) if nm.endswith('.npz')]

    rng_val = random.Random(SEED)
    omni_val_sub = list(omni_va)
    rng_val.shuffle(omni_val_sub)
    omni_val_sub = omni_val_sub[:60]
    struct_val_sub = list(omni_val_sub[:16]) + list(struct_va)[:24]

    # Stage 2 sampler weights: 52% labeled_omni, 26% bcbt_v3, 22% labeled_struct
    items: list[tuple[str, str, str]] = []
    weights: list[float] = []
    weights_s1: list[float] = []

    def _has_valid_traits(recs: list[dict[str, Any]]) -> bool:
        for tr in recs:
            if tr.get('species_cls') in (0, 1):
                return True
            dv = tr.get('dbh_cm')
            if tr.get('dbh_valid') == 1 and dv is not None and 4.0 <= float(dv) <= 550.0:
                return True
            cd = tr.get('crown_eq_diam_m')
            if cd is not None and 1.0 <= float(cd) <= 45.0:
                return True
        return False

    omni_trait_flags = [_has_valid_traits(trait_map.get(f'{Path(zp).name}::{nm}', [])) for zp, nm in omni_tr]
    n_omni_trait = max(sum(1 for f in omni_trait_flags if f), 1)
    for (zp, nm), has_tr in zip(omni_tr, omni_trait_flags):
        items.append(('omni', zp, nm))
        weights.append(0.52 / max(len(omni_tr), 1))
        weights_s1.append((0.55 / n_omni_trait) if has_tr else 0.0)
    bcbt_w_sum = max(sum(bcbt_tr_w), 1.0)
    for (zp, nm), wb in zip(bcbt_tr, bcbt_tr_w):
        items.append(('bcbt', zp, nm))
        weights.append(0.26 * (wb / bcbt_w_sum))
        weights_s1.append(0.45 * (wb / bcbt_w_sum))
    for zp, nm in struct_tr:
        items.append(('struct', zp, nm))
        weights.append(0.22 / max(len(struct_tr), 1))
        weights_s1.append(0.0)

    w_t = torch.tensor(weights, dtype=torch.double)
    w_t = w_t / w_t.sum()
    w_s1 = torch.tensor(weights_s1, dtype=torch.double)
    w_s1 = w_s1 / w_s1.sum()
    print(
        f'[V15 Data] omni_tr={len(omni_tr)} (trait_eligible={sum(omni_trait_flags)}) '
        f'bcbt_tr={len(bcbt_tr)} struct_tr={len(struct_tr)} | bcbt_va={len(bcbt_va)}',
        flush=True,
    )

    class _MixedDS(Dataset):
        def __init__(self):
            self._zcache: dict[str, zipfile.ZipFile] = {}
            self._cnt = 0

        def __len__(self) -> int:
            return len(items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            self._cnt += 1
            seed = (int(torch.initial_seed() % (2 ** 31)) + idx * 1000003 + self._cnt * 7919) % (2 ** 31 - 1)
            dom, zp, nm = items[idx]
            zf = self._zcache.get(zp)
            if zf is None:
                zf = zipfile.ZipFile(zp, 'r')
                self._zcache[zp] = zf
            raw = zf.read(nm)
            r = np.random.default_rng(seed)
            if dom == 'bcbt':
                return _prepare_bcbt_sample(raw, r, is_train=True, max_pts=40000)
            trecs = trait_map.get(f'{Path(zp).name}::{nm}', [])
            return _prepare_omni_or_struct_sample(raw, trecs, r, is_train=True, max_pts=40000)

    ds_mixed = _MixedDS()
    sampler_s1 = WeightedRandomSampler(w_s1, num_samples=args.epoch_samples, replacement=True)
    loader_s1 = DataLoader(ds_mixed, batch_size=4, sampler=sampler_s1, num_workers=6, collate_fn=lambda b: b, pin_memory=True, persistent_workers=True, drop_last=True)
    sampler = WeightedRandomSampler(w_t, num_samples=args.epoch_samples, replacement=True)
    loader = DataLoader(ds_mixed, batch_size=4, sampler=sampler, num_workers=6, collate_fn=lambda b: b, pin_memory=True, persistent_workers=True, drop_last=True)

    ckpt_v14_p = data_root / 'ckpts' / 'sylva_omni_base_v14.pt'
    teacher_ref = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device).eval()
    sd_v14 = torch.load(str(ckpt_v14_p), map_location='cpu', weights_only=False)
    sd_v14 = sd_v14['model'] if isinstance(sd_v14, dict) and 'model' in sd_v14 else sd_v14
    teacher_ref.load_state_dict(sd_v14, strict=True)
    for p in teacher_ref.parameters():
        p.requires_grad_(False)

    model = SylvaOmniFullV15(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device)
    wres = model.load_v14_warmstart(sd_v14)
    assert wres['missing_backbone_keys'] == [] and wres['unexpected_keys'] == [], wres
    _init_trait_head_biases(model)
    model.backbone.encoder.use_grad_ckpt = False
    for p in model.backbone.panoptic_decoder.parameters():
        p.requires_grad_(False)

    t_wall0 = time.perf_counter()
    base_metrics = _validate_v15(model, bcbt_va, omni_val_sub, struct_val_sub, trait_map, device)
    print(f'[Epoch 0 v14-Baseline] {json.dumps(base_metrics)}', flush=True)

    best_p = Path('/tmp/v15_ckpts/sylva_omni_base_v15.pt')
    best_p.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1e9
    best_metrics = dict(base_metrics)
    best_epoch = 0
    history = [{'epoch': 0, **base_metrics}]

    accum = 2
    stage1_ep = 2
    stage2_ep = max(1, args.epochs - stage1_ep)
    steps_per_ep = max(1, (len(loader) + accum - 1) // accum)

    # Stage 1: train only trait_head (epochs 1-2)
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    for p in model.trait_head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.trait_head.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, stage2_ep * steps_per_ep), eta_min=5e-6)

    for ep in range(1, args.epochs + 1):
        elapsed_usd = args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0)
        if elapsed_usd >= args.max_budget_usd - 0.80:
            print(f'[V15 Budget Stop] Stopping before epoch {ep} at ${elapsed_usd:.2f}', flush=True)
            break

        is_st1 = ep <= stage1_ep
        if ep == stage1_ep + 1:
            for nm_p, prm in model.backbone.named_parameters():
                prm.requires_grad_(not nm_p.startswith('panoptic_decoder.'))
            for prm in model.trait_head.parameters():
                prm.requires_grad_(True)
            opt = torch.optim.AdamW([
                {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': 2.0e-5, 'weight_decay': 2e-2},
                {'params': model.trait_head.parameters(), 'lr': 4.0e-4, 'weight_decay': 1e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, stage2_ep * steps_per_ep), eta_min=5e-6)
            print(f'[Stage 2 Unfreeze] epoch {ep} | backbone lr=2e-5, trait_head lr=4e-4', flush=True)

        if is_st1:
            model.backbone.eval()
            model.trait_head.train()
            active_loader = loader_s1
        else:
            model.train()
            model.backbone.panoptic_decoder.eval()
            active_loader = loader

        ep_t0 = time.perf_counter()
        acc_stats: dict[str, list[float]] = {}
        opt.zero_grad(set_to_none=True)
        accum_count = 0

        for bi, batch in enumerate(active_loader):
            loss, st = _compute_batch_losses(model, teacher_ref, batch, device, stage1_only=is_st1)
            if not loss.requires_grad or not torch.isfinite(loss):
                continue
            (loss / float(accum)).backward()
            accum_count += 1
            for k, v in st.items():
                acc_stats.setdefault(k, []).append(v)
            if accum_count >= accum or ((bi + 1) == len(active_loader) and accum_count > 0):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                if not is_st1:
                    sched.step()
        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if not is_st1:
                sched.step()

        ep_mean = {k: round(float(np.mean(v)), 4) for k, v in acc_stats.items()}
        usd_now = args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0)
        print(f'[V15 Ep {ep:02d}/{args.epochs} {"S1" if is_st1 else "S2"}] {json.dumps(ep_mean)} ({time.perf_counter()-ep_t0:.1f}s, ${usd_now:.2f})', flush=True)

        if ep in (2, 4, 6, 8) or ep == args.epochs:
            vm = _validate_v15(model, bcbt_va, omni_val_sub, struct_val_sub, trait_map, device)
            score = (
                vm['species_macro_f1']
                - 0.02 * (vm['dbh_mae_cm'] / 15.0)
                - 0.02 * (vm['crown_diam_mae_m'] / 3.0)
                + 0.25 * vm['val_struct_f1']
            )
            ok_struct = vm['val_struct_f1'] >= (base_metrics['val_struct_f1'] - 0.015)
            history.append({'epoch': ep, **vm, 'score': round(score, 4), 'ok_struct': ok_struct})
            print(f'[Val Ep {ep:02d}] score={score:.4f} ok_struct={ok_struct} | {json.dumps(vm)}', flush=True)
            if ok_struct and score > best_score:
                best_score = score
                best_metrics = vm
                best_epoch = ep
                torch.save({'model': model.state_dict(), 'epoch': ep, 'metrics': vm}, str(best_p))

    if best_p.exists():
        ck_best = torch.load(str(best_p), map_location='cpu', weights_only=False)
        model.load_state_dict(ck_best['model'], strict=True)
    else:
        torch.save({'model': model.state_dict(), 'epoch': args.epochs, 'metrics': best_metrics}, str(best_p))

    model.eval()
    ft_v14 = eval_fake_tree_torture_v14(teacher_ref, data_root, device)
    ft_v15 = eval_fake_tree_torture_v14(model, data_root, device)

    eval_out = {
        'stage': 'phase_b2a_teacher_v15',
        'best_epoch': best_epoch,
        'best_score': round(best_score, 4),
        'v14_baseline_val': base_metrics,
        'v15_best_val': best_metrics,
        'history': history,
        'fake_tree_torture_v14_baseline': {k: v for k, v in ft_v14.items() if k != 'confusion_matrix_10x10'},
        'fake_tree_torture_v15': {k: v for k, v in ft_v15.items() if k != 'confusion_matrix_10x10'},
        'elapsed_s': round(time.perf_counter() - t_wall0, 1),
        'gpu_usd_est': round(args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0), 4),
    }

    eval_p = Path('/tmp/v15_ckpts/b2_teacher_eval.json')
    eval_p.write_text(json.dumps(eval_out, indent=2), encoding='utf-8')

    api = HfApi(token=tok)
    api.upload_file(path_or_fileobj=str(best_p), path_in_repo='ckpts/sylva_omni_base_v15.pt', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2 teacher ckpt sylva_omni_base_v15.pt')
    api.upload_file(path_or_fileobj=str(eval_p), path_in_repo='outputs_v15/b2_teacher_eval.json', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2 teacher eval JSON')

    print('===RESULT_JSON_BEGIN===')
    print(json.dumps(eval_out))
    print('===RESULT_JSON_END===')
    return eval_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke-test', action='store_true')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--epoch-samples', type=int, default=2000)
    ap.add_argument('--max-budget-usd', type=float, default=4.20)
    ap.add_argument('--hourly-usd', type=float, default=2.50)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
    else:
        run_training(args)


if __name__ == '__main__':
    main()
