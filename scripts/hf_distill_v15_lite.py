#!/usr/bin/env python3
"""Phase B2b-4: 3-view cached-feature geometry-only trait training & ONNX export for SylvaOmniLiteV15."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hf_train_v15_teacher import (  # noqa: E402
    SEED,
    _autocast_ctx,
    _prepare_bcbt_sample,
    _prepare_omni_or_struct_sample,
)
from stemtrace.models.onnx_runtime import (  # noqa: E402
    SylvaOmniLiteV15OnnxRunner,
    pack_onnx_feed_dict_v14,
)
from stemtrace.models.sylva_omni_v14 import (  # noqa: E402
    SylvaOmniLiteV14,
    UNSPLIT_TREE_SEM_V14,
    build_onnx_static_inputs_v14,
)
from stemtrace.models.sylva_omni_v15 import (  # noqa: E402
    SylvaOmniLiteOnnxWrapperV15,
    SylvaOmniLiteV15,
    onnx_io_names_v15,
)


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


def _omni_group_name(zip_path: str) -> str:
    nm = Path(zip_path).name.lower()
    if 'treescan' in nm:
        return 'treescan10k'
    if 'forinst' in nm:
        return 'forinst_v1'
    if 'lautx' in nm:
        return 'lautx'
    if 'cherlet' in nm:
        return 'cherlet_tls'
    return 'other_forest'


def _state_dict_sha256(mod: nn.Module) -> str:
    h = hashlib.sha256()
    sd = mod.state_dict()
    for k in sorted(sd.keys()):
        h.update(k.encode('utf-8'))
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _scale_sample_xyz_and_traits(smp: dict[str, Any], s: float) -> None:
    smp['xyz'] = (smp['xyz'] * s).astype(np.float32)
    smp['apex_prompt'] = (smp['apex_prompt'] * s).astype(np.float32)
    m_db = smp['dbh_gt_cm'] > 0.0
    if m_db.any():
        dbh_new = smp['dbh_gt_cm'].copy()
        dbh_new[m_db] = np.clip(dbh_new[m_db] * s, 4.0, 500.0)
        smp['dbh_gt_cm'] = dbh_new
    m_cr = smp['crown_gt_m'] > 0.0
    if m_cr.any():
        cr_new = smp['crown_gt_m'].copy()
        sq_new = smp['crown_sqa_gt'].copy()
        cr_new[m_cr] = np.clip(cr_new[m_cr] * s, 1.0, 42.0)
        sq_new[m_cr] = np.clip(sq_new[m_cr] * s, 0.8, 38.0)
        smp['crown_gt_m'] = cr_new
        smp['crown_sqa_gt'] = sq_new


def _apply_synthetic_multiret(smp: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    phys = smp['phys'].copy()
    flags = smp['flags'].copy()
    n = len(phys)
    if n > 0:
        z = smp['xyz'][:, 2]
        z_span = max(float(z.max() - z.min()), 1.0)
        z_rel = np.clip((z - float(z.min())) / z_span, 0.0, 1.0)
        nr = rng.choice(
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            size=n,
            p=[0.25, 0.35, 0.25, 0.15],
        )
        frac = np.clip((1.0 - z_rel) + rng.normal(0.0, 0.25, size=n), 0.0, 1.0)
        rn = np.where(nr <= 1.5, 1.0, np.clip(np.round(1.0 + frac * (nr - 1.0)), 1.0, nr)).astype(np.float32)
        phys[:, 0] = np.clip(rn / nr, 0.0, 1.0).astype(np.float32)
        phys[:, 1] = np.clip(nr / 6.0, 0.0, 1.0).astype(np.float32)
        phys[:, 2] = (rn >= nr).astype(np.float32)
        phys[:, 6] = (rn <= 1.01).astype(np.float32)
        flags[0] = 1.0 if float(nr.max()) > 1.01 else 0.0
    smp['phys'] = phys.astype(np.float32)
    smp['flags'] = flags.astype(np.float32)
    return smp


def _apply_view_aug(smp: dict[str, Any], dom: str, view_id: int, rng: np.random.Generator) -> dict[str, Any]:
    """Deterministic 3-view scale + return/intensity/prompt decorrelation before frozen-core caching."""
    if view_id == 0:
        smp['has_prompt'] = 0.0
        return smp

    if view_id == 1:
        if dom == 'omni':
            _scale_sample_xyz_and_traits(smp, float(rng.uniform(0.85, 1.38)))
        _apply_synthetic_multiret(smp, rng)
        if len(smp['phys']) > 0 and rng.random() < 0.45:
            smp['phys'][:, 3] = 0.5
            smp['flags'][1] = 0.0
        if rng.random() < 0.50:
            smp['has_prompt'] = 0.0
        return smp

    # view_id == 2: forced single-return + dropped intensity
    if dom == 'omni':
        _scale_sample_xyz_and_traits(smp, float(rng.uniform(0.75, 1.30)))
    phys = smp['phys'].copy()
    if len(phys) > 0:
        phys[:, 0] = 1.0
        phys[:, 1] = np.float32(1.0 / 6.0)
        phys[:, 2] = 1.0
        phys[:, 3] = 0.5
        phys[:, 5] = 0.0
        phys[:, 6] = 1.0
    smp['phys'] = phys.astype(np.float32)
    smp['flags'] = np.array([0.0, 0.0], dtype=np.float32)
    if rng.random() < 0.50:
        smp['has_prompt'] = 0.0
    return smp


def _init_student_frozen_core(
    student: SylvaOmniLiteV15,
    lite_v14_ckpt: str | Path | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load `student.core` from `sylva_omni_lite_v14.pt`, freeze it permanently, and init `trait_head` biases."""
    if lite_v14_ckpt is not None:
        wres = student.load_v14_warmstart(lite_v14_ckpt)
        assert wres['missing_core_keys'] == [] and wres['unexpected_keys'] == [], wres
    else:
        lite14_sd = SylvaOmniLiteV14(v0=student.v0).state_dict()
        wres = student.load_v14_warmstart(lite14_sd)
        assert wres['missing_core_keys'] == [] and wres['unexpected_keys'] == [], wres

    for p in student.core.parameters():
        p.requires_grad_(False)
    student.core.eval()

    with torch.no_grad():
        dbh_last = student.trait_head.pt_dbh_head[-1]
        if hasattr(dbh_last, 'bias') and dbh_last.bias is not None and len(dbh_last.bias) >= 2:
            dbh_last.bias.data[0] = 3.5  # exp(3.5) ~= 33.1 cm inside unclamped (1.0, 6.5) regime
            dbh_last.bias.data[1] = -1.2
        cr_last = student.trait_head.pt_crown_head[-1]
        if hasattr(cr_last, 'bias') and cr_last.bias is not None and len(cr_last.bias) >= 2:
            cr_last.bias.data[0] = 4.0
            cr_last.bias.data[1] = 3.5
    return wres


@torch.no_grad()
def _extract_core_features_batch(
    core: SylvaOmniLiteV14,
    batch: list[dict[str, Any]],
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    pts_g = [torch.from_numpy(s['xyz']).to(device, non_blocking=True) for s in batch]
    ph_g = [torch.from_numpy(s['phys']).to(device, non_blocking=True) for s in batch]
    fl_g = [torch.from_numpy(s['flags']).to(device, non_blocking=True) for s in batch]
    ap_g = [torch.from_numpy(s['apex_prompt']).to(device, non_blocking=True) for s in batch]
    hp_g = [s['has_prompt'] for s in batch]

    with _autocast_ctx(device):
        cout = core.forward_batch(pts_g, ph_g, fl_g, ap_g, hp_g, fixed_zero_origin=True)
        d2_pt = cout['student_d2'][cout['student_inv_pt_v2']]
        f3_pt = cout['student_f3'][cout['student_inv_pt_v3']]
        feat_552 = torch.cat(
            (
                cout['pt_hidden_128'],
                d2_pt,
                f3_pt,
                cout['pt_in'][:, :14],
                cout['geo_ms0_pt'],
            ),
            dim=-1,
        ).to(dtype=torch.float16)
        sem10 = cout['sem10_logits'].float()

    feats_out: list[torch.Tensor] = []
    sems_out: list[torch.Tensor] = []
    off = 0
    for s in batch:
        n_i = len(s['xyz'])
        feats_out.append(feat_552[off:off + n_i])
        sems_out.append(sem10[off:off + n_i])
        off += n_i
    return feats_out, sems_out


def _loss_from_trait_out(
    out: dict[str, torch.Tensor],
    sp_gt: torch.Tensor,
    dbh_gt: torch.Tensor,
    cr_gt: torch.Tensor,
    sqa_gt: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    sp_logits_s = out['species_logits'].float()
    dbh_cm_s = out['dbh_cm_pt'].float()
    dbh_sig_s = out['dbh_sigma_cm_pt'].float()
    cr_diam_s = out['crown_eq_diam_m_pt'].float()
    cr_sqa_s = out['crown_pred'][:, 1].float()
    z_zero = sp_logits_s.new_zeros(())

    m_sp = (sp_gt == 0) | (sp_gt == 1)
    if m_sp.any():
        y_sp = sp_gt[m_sp].long()
        n0 = float(int((y_sp == 0).sum()))
        n1 = float(int((y_sp == 1).sum()))
        tot_sp = max(n0 + n1, 1.0)
        w0 = min(2.5, max(0.5, 0.5 * tot_sp / max(n0, 1.0))) if n0 > 0 else 1.0
        w1 = min(2.5, max(0.5, 0.5 * tot_sp / max(n1, 1.0))) if n1 > 0 else 1.0
        sp_w = torch.tensor([w0, w1], device=device, dtype=torch.float32)
        l_sp_gt = F.cross_entropy(sp_logits_s[m_sp], y_sp, weight=sp_w, label_smoothing=0.05)
    else:
        l_sp_gt = z_zero

    m_db = dbh_gt > 0.0
    if m_db.any():
        p_log = torch.log(dbh_cm_s[m_db].clamp_min(2.0))
        g_log = torch.log(dbh_gt[m_db].clamp_min(2.0))
        err_log = torch.abs(p_log - g_log)
        rel_sig = (dbh_sig_s[m_db] / dbh_cm_s[m_db].detach().clamp_min(4.0)).clamp(0.05, 1.5)
        l_dbh_gt = (
            0.5 * (err_log / rel_sig + torch.log(rel_sig)).mean()
            + 1.0 * F.smooth_l1_loss(p_log, g_log, beta=0.12)
        )
    else:
        l_dbh_gt = z_zero

    m_cr = cr_gt > 0.0
    if m_cr.any():
        l_cr_gt = (
            F.smooth_l1_loss(cr_diam_s[m_cr], cr_gt[m_cr], beta=1.0)
            + 0.5 * F.smooth_l1_loss(cr_sqa_s[m_cr], sqa_gt[m_cr], beta=1.0)
        )
    else:
        l_cr_gt = z_zero

    loss = 1.20 * l_sp_gt + 0.65 * l_dbh_gt + 0.55 * l_cr_gt
    stats = {
        'total': float(loss.detach().item()),
        'sp_gt': float(l_sp_gt.detach().item()),
        'dbh_gt': float(l_dbh_gt.detach().item()),
        'cr_gt': float(l_cr_gt.detach().item()),
    }
    return loss, stats


def _forward_head_from_552(
    trait_head: nn.Module,
    feat_552: torch.Tensor,
    *,
    is_train: bool = False,
) -> dict[str, torch.Tensor]:
    x = feat_552.float()
    h = x[:, :128]
    d2 = x[:, 128:256]
    f3 = x[:, 256:512]
    pt14 = x[:, 512:526]
    geo = x[:, 526:552]
    if is_train:
        h = F.dropout(h + 0.06 * torch.randn_like(h), p=0.18, training=True)
        d2 = F.dropout(d2 + 0.06 * torch.randn_like(d2), p=0.18, training=True)
        f3 = F.dropout(f3 + 0.06 * torch.randn_like(f3), p=0.18, training=True)
        geo = geo + 0.015 * torch.randn_like(geo)
    return trait_head(h, d2, f3, pt14, geo)


@torch.no_grad()
def _build_val_cache(
    core: SylvaOmniLiteV14,
    bcbt_val_items: list[tuple[str, str]],
    omni_val_items: list[tuple[str, str]],
    trait_map: dict[str, list[dict[str, Any]]],
    device: torch.device,
) -> dict[str, Any]:
    core.eval()
    zcache: dict[str, zipfile.ZipFile] = {}
    ap_zero = np.zeros(3, dtype=np.float32)

    def _gz(zp: str) -> zipfile.ZipFile:
        return zcache.setdefault(zp, zipfile.ZipFile(zp, 'r'))

    bcbt_trees: list[dict[str, Any]] = []
    tp_wl, fp_wl, fn_wl = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    spire_ps: list[float] = []

    for bi, (zp, nm) in enumerate(bcbt_val_items):
        smp = _prepare_bcbt_sample(_gz(zp).read(nm), np.random.default_rng(7000 + bi), is_train=False, max_pts=28000)
        smp['has_prompt'] = 0.0
        smp['apex_prompt'] = ap_zero.copy()
        feats_l, sems_l = _extract_core_features_batch(core, [smp], device)
        feat_i, sem_i = feats_l[0], sems_l[0]
        p10 = F.softmax(sem_i, dim=-1).cpu().numpy()
        if smp['is_spire_pt'].any():
            spire_ps.append(float(p10[smp['is_spire_pt'], 4:10].sum(axis=1).mean()))
        idx_t = np.flatnonzero(smp['m_tree'])
        if len(idx_t) > 0:
            if len(idx_t) > 512:
                sel = np.sort(np.random.default_rng(7100 + bi).choice(idx_t, size=512, replace=False))
            else:
                sel = idx_t
            bcbt_trees.append({
                'feat': feat_i[torch.from_numpy(sel).to(device)].contiguous(),
                'sp_cls': int(smp['sp_cls']) if smp['sp_cls'] in (0, 1) else None,
                'dbh_cm': float(smp['field_dbh_cm']) if smp['field_dbh_cm'] is not None else None,
                'crown_m': float(smp['crown_ref_m']) if smp['crown_ref_m'] is not None else None,
            })

    omni_native_trees: list[dict[str, Any]] = []
    omni_multiret_trees: list[dict[str, Any]] = []
    for oi, (zp, nm) in enumerate(omni_val_items):
        trecs = trait_map.get(f'{Path(zp).name}::{nm}', [])
        raw_bytes = _gz(zp).read(nm)
        for is_mr in (False, True):
            smp = _prepare_omni_or_struct_sample(
                raw_bytes, trecs, np.random.default_rng(8000 + oi), is_train=False, max_pts=28000,
            )
            smp['has_prompt'] = 0.0
            smp['apex_prompt'] = ap_zero.copy()
            if is_mr:
                _apply_synthetic_multiret(smp, np.random.default_rng(8500 + oi))
            feats_l, sems_l = _extract_core_features_batch(core, [smp], device)
            feat_i, sem_i = feats_l[0], sems_l[0]
            prs = sem_i.argmax(dim=-1).cpu().numpy()
            sem = smp['sem']
            if not is_mr and smp['has_gnd'] == 1 and smp['has_wl'] == 1:
                pr4 = np.where((prs >= 0) & (prs <= 3), prs, 2)
                for c in (0, 1, 2, 3):
                    gc, pc = (sem == c), (pr4 == c)
                    tp_wl[c] += int((gc & pc).sum())
                    fp_wl[c] += int((~gc & pc).sum())
                    fn_wl[c] += int((gc & ~pc).sum())

            by_iid = {int(t['inst_id']): t for t in trecs}
            tgt_list = omni_multiret_trees if is_mr else omni_native_trees
            for iid in np.unique(smp['inst']):
                iid_i = int(iid)
                if iid_i <= 0 or iid_i not in by_iid:
                    continue
                mt_idx = np.flatnonzero((smp['inst'] == iid_i) & np.isin(sem, (1, 2, UNSPLIT_TREE_SEM_V14)))
                if len(mt_idx) < 15:
                    continue
                if len(mt_idx) > 512:
                    sel = np.sort(np.random.default_rng(8100 + oi * 1000 + iid_i).choice(mt_idx, size=512, replace=False))
                else:
                    sel = mt_idx
                tr = by_iid[iid_i]
                sp_v = int(tr['species_cls']) if tr.get('species_cls') in (0, 1) else None
                dv = tr.get('dbh_cm')
                db_v = float(dv) if (tr.get('dbh_valid') == 1 and dv is not None and 4.0 <= float(dv) <= 550.0) else None
                cd = tr.get('crown_eq_diam_m')
                cr_v = float(cd) if (cd is not None and 1.0 <= float(cd) <= 45.0) else None
                if sp_v is None and db_v is None and cr_v is None:
                    continue
                tgt_list.append({
                    'feat': feat_i[torch.from_numpy(sel).to(device)].contiguous(),
                    'sp_cls': sp_v,
                    'dbh_cm': db_v,
                    'crown_m': cr_v,
                })

    for zf in zcache.values():
        zf.close()

    def _pack_trees(tree_list: list[dict[str, Any]]) -> dict[str, Any]:
        if not tree_list:
            return {'feats': torch.empty((0, 552), device=device, dtype=torch.float16), 'slices': []}
        feats_cat = torch.cat([t['feat'] for t in tree_list], dim=0)
        slices = []
        off = 0
        for t in tree_list:
            ln = len(t['feat'])
            slices.append((off, off + ln, t['sp_cls'], t['dbh_cm'], t['crown_m']))
            off += ln
        return {'feats': feats_cat, 'slices': slices}

    ious_4 = [tp_wl[c] / max(tp_wl[c] + fp_wl[c] + fn_wl[c], 1) for c in (0, 1, 2, 3)]
    return {
        'bcbt': _pack_trees(bcbt_trees),
        'omni_native': _pack_trees(omni_native_trees),
        'omni_multiret': _pack_trees(omni_multiret_trees),
        'static_core_metrics': {
            'bcbt_spire_p_struct_mean': round(float(np.mean(spire_ps)) if spire_ps else 0.0, 4),
            'val_ground_iou': round(ious_4[0], 4),
            'val_wood_iou': round(ious_4[1], 4),
            'val_leaf_iou': round(ious_4[2], 4),
            'val_sem_miou': round(float(np.mean(ious_4)), 4),
            'val_struct_f1_frozen': True,
        },
    }


@torch.no_grad()
def _eval_cached_val(trait_head: nn.Module, val_cache: dict[str, Any]) -> dict[str, Any]:
    trait_head.eval()

    def _eval_set(packed: dict[str, Any]):
        tp, fp, fn = [0, 0], [0, 0], [0, 0]
        dbh_e, cr_e = [], []
        feats = packed['feats']
        if len(feats) > 0:
            out = _forward_head_from_552(trait_head, feats, is_train=False)
            p_sp = F.softmax(out['species_logits'].float(), dim=-1).cpu().numpy()
            p_db = out['dbh_cm_pt'].float().cpu().numpy()
            p_cr = out['crown_eq_diam_m_pt'].float().cpu().numpy()
            for s0, s1, sp_gt, db_gt, cr_gt in packed['slices']:
                if sp_gt in (0, 1):
                    pr = int(np.argmax(p_sp[s0:s1].mean(axis=0)))
                    if pr == sp_gt:
                        tp[sp_gt] += 1
                    else:
                        fp[pr] += 1
                        fn[sp_gt] += 1
                if db_gt is not None:
                    dbh_e.append(float(np.median(p_db[s0:s1])) - float(db_gt))
                if cr_gt is not None:
                    cr_e.append(float(np.median(p_cr[s0:s1])) - float(cr_gt))
        return tp, fp, fn, dbh_e, cr_e

    def _sp_metrics(tp, fp, fn):
        f1 = [2.0 * tp[c] / max(2.0 * tp[c] + fp[c] + fn[c], 1.0) for c in (0, 1)]
        acc = (tp[0] + tp[1]) / max(sum(tp) + sum(fn), 1)
        return round(0.5 * (f1[0] + f1[1]), 4), round(acc, 4), round(f1[0], 4), round(f1[1], 4)

    b_tp, b_fp, b_fn, b_dbh_e, b_cr_e = _eval_set(val_cache['bcbt'])
    o_tp, o_fp, o_fn, o_dbh_e, o_cr_e = _eval_set(val_cache['omni_native'])
    m_tp, m_fp, m_fn, m_dbh_e, m_cr_e = _eval_set(val_cache['omni_multiret'])

    bf1, bacc, bf0, bf1b = _sp_metrics(b_tp, b_fp, b_fn)
    of1, oacc, of0, of1b = _sp_metrics(o_tp, o_fp, o_fn)
    mf1, macc, mf0, mf1b = _sp_metrics(m_tp, m_fp, m_fn)
    comb_tp = [b_tp[0] + o_tp[0], b_tp[1] + o_tp[1]]
    comb_fp = [b_fp[0] + o_fp[0], b_fp[1] + o_fp[1]]
    comb_fn = [b_fn[0] + o_fn[0], b_fn[1] + o_fn[1]]
    cf1, cacc, _, _ = _sp_metrics(comb_tp, comb_fp, comb_fn)

    out_d = {
        'species_macro_f1': cf1,
        'species_acc': cacc,
        'bcbt_species_macro_f1': bf1,
        'bcbt_species_acc': bacc,
        'bcbt_conifer_f1': bf0,
        'bcbt_broadleaf_f1': bf1b,
        'omni_species_macro_f1': of1,
        'omni_species_acc': oacc,
        'omni_conifer_f1': of0,
        'omni_broadleaf_f1': of1b,
        'omni_multiret_species_macro_f1': mf1,
        'omni_multiret_species_acc': macc,
        'omni_multiret_conifer_f1': mf0,
        'omni_multiret_broadleaf_f1': mf1b,
        'bcbt_dbh_mae_cm': round(float(np.mean(np.abs(b_dbh_e))) if b_dbh_e else 99.0, 2),
        'omni_dbh_mae_cm': round(float(np.mean(np.abs(o_dbh_e))) if o_dbh_e else 99.0, 2),
        'omni_multiret_dbh_mae_cm': round(float(np.mean(np.abs(m_dbh_e))) if m_dbh_e else 99.0, 2),
        'bcbt_crown_diam_mae_m': round(float(np.mean(np.abs(b_cr_e))) if b_cr_e else 99.0, 2),
        'omni_crown_diam_mae_m': round(float(np.mean(np.abs(o_cr_e))) if o_cr_e else 99.0, 2),
        'omni_multiret_crown_diam_mae_m': round(float(np.mean(np.abs(m_cr_e))) if m_cr_e else 99.0, 2),
    }
    out_d.update(val_cache['static_core_metrics'])
    return out_d


def _quantize_einsum_weights_qdq(in_path: Path, out_path: Path) -> int:
    """Symmetric per-tensor INT8 QDQ compression on large `Einsum` FP32 weight initializers."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(in_path))
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}

    ref_counts: dict[str, int] = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                ref_counts[inp] = ref_counts.get(inp, 0) + 1
    for out in graph.output:
        if out.name:
            ref_counts[out.name] = ref_counts.get(out.name, 0) + 1
    for ginp in graph.input:
        if ginp.name:
            ref_counts[ginp.name] = ref_counts.get(ginp.name, 0) + 1

    new_nodes = []
    added_inits = []
    q_cache: dict[str, tuple[str, str]] = {}
    emitted_dq: set[str] = set()
    q_count = 0

    for node in graph.node:
        if node.op_type == 'Einsum':
            for idx, inp_name in enumerate(list(node.input)):
                init_p = init_map.get(inp_name)
                if init_p is None or init_p.data_type != TensorProto.FLOAT:
                    continue
                arr = numpy_helper.to_array(init_p)
                if arr.size < 4096:
                    continue

                if inp_name not in q_cache:
                    arr_f = arr.astype(np.float32)
                    scale = np.float32(max(float(np.max(np.abs(arr_f))), 1e-8) / 127.0)
                    wq = np.clip(np.round(arr_f / scale), -127, 127).astype(np.int8)
                    safe_tag = inp_name.replace('/', '_').replace('.', '_').lstrip('_') or f'einsum_w_{len(q_cache)}'
                    q_name = f'{safe_tag}__qint8'
                    s_name = f'{safe_tag}__scale'
                    zp_name = f'{safe_tag}__zp'
                    dq_name = f'{safe_tag}__dequant'

                    added_inits.append(numpy_helper.from_array(wq, name=q_name))
                    added_inits.append(numpy_helper.from_array(np.array(scale, dtype=np.float32), name=s_name))
                    added_inits.append(numpy_helper.from_array(np.array(0, dtype=np.int8), name=zp_name))
                    dq_node = helper.make_node(
                        'DequantizeLinear',
                        inputs=[q_name, s_name, zp_name],
                        outputs=[dq_name],
                        name=f'{safe_tag}__DequantizeLinear',
                    )
                    new_nodes.append(dq_node)
                    emitted_dq.add(dq_name)
                    q_cache[inp_name] = (dq_name, safe_tag)
                    q_count += 1
                else:
                    dq_name, _ = q_cache[inp_name]
                    if dq_name not in emitted_dq:
                        emitted_dq.add(dq_name)

                node.input[idx] = dq_name
                ref_counts[inp_name] = ref_counts.get(inp_name, 1) - 1

        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)

    kept_inits = [
        init for init in graph.initializer
        if not (init.name in q_cache and ref_counts.get(init.name, 0) <= 0)
    ]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    graph.initializer.extend(added_inits)

    onnx.save(model, str(out_path))
    return q_count


def _export_and_verify_onnx(
    student_cpu: SylvaOmniLiteV15,
    sample_dicts: list[dict[str, Any]],
    onnx_fp32_p: Path,
    onnx_int8_p: Path,
) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    student_cpu.eval()
    wrapper = SylvaOmniLiteOnnxWrapperV15(student_cpu).eval()
    in_names, out_names, dyn = onnx_io_names_v15()
    s0 = sample_dicts[0]
    ex_args = build_onnx_static_inputs_v14(
        torch.from_numpy(s0['xyz']),
        torch.from_numpy(s0['phys']),
        torch.from_numpy(s0['flags']),
        torch.from_numpy(s0['apex_prompt']),
        s0['has_prompt'],
        v0=0.05,
    )
    onnx_fp32_p.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            ex_args,
            str(onnx_fp32_p),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dyn,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    sess_fp32 = ort.InferenceSession(str(onnx_fp32_p), providers=['CPUExecutionProvider'])

    diffs_pt: list[float] = []
    diffs_c99: list[float] = []
    diffs_pt_core: list[float] = []
    diffs_c99_core: list[float] = []
    diffs_sem_prob_pt: list[float] = []
    diffs_sp_prob_pt: list[float] = []
    diffs_sem_prob_c99: list[float] = []
    diffs_sp_prob_c99: list[float] = []
    c99_sem_agree: list[float] = []
    c99_sp_agree: list[float] = []
    diffs_dbh_pt: list[float] = []
    diffs_dbh_c99: list[float] = []
    diffs_crown_pt: list[float] = []
    diffs_crown_c99: list[float] = []

    val_c99_feeds: list[tuple[dict[str, np.ndarray], list[np.ndarray]]] = []
    for sk in sample_dicts[:5]:
        pt_t = torch.from_numpy(sk['xyz'])
        ph_t = torch.from_numpy(sk['phys'])
        fl_t = torch.from_numpy(sk['flags'])
        ap_t = torch.from_numpy(sk['apex_prompt'])
        ak = build_onnx_static_inputs_v14(pt_t, ph_t, fl_t, ap_t, sk['has_prompt'], v0=0.05)
        feed_c99 = pack_onnx_feed_dict_v14(
            sk['xyz'], sk['phys'], sk['flags'], sk['apex_prompt'], has_prompt=sk['has_prompt'], v0=0.05, use_c99=True,
        )
        with torch.no_grad():
            ref = student_cpu.forward_batch([pt_t], [ph_t], [fl_t], [ap_t], [sk['has_prompt']], fixed_zero_origin=True)
        ort_pt = sess_fp32.run(None, {kn: vn.numpy() for kn, vn in zip(in_names, ak)})
        ort_c99 = sess_fp32.run(None, feed_c99)
        val_c99_feeds.append((feed_c99, ort_c99))

        ref_dbh_raw = ref['dbh_raw'].numpy()
        ref_log_dbh = np.log(np.maximum(ref_dbh_raw[:, 0], 1.0))
        ref_sig_scaled = ref_dbh_raw[:, 1] / 80.0
        core_tensors = (
            (0, ref['sem10_logits'].numpy()),
            (1, ref['inst_logit'].numpy()),
            (5, ref['stem_xy'].numpy()),
            (7, ref['base_xy'].numpy()),
            (9, ref['apex_xyz'].numpy()),
        )
        ref_tensors = core_tensors + (
            (11, ref['species_logits'].numpy()),
            (13, ref['crown_pred'].numpy() / 10.0),
        )

        def _core_diff(ort_out: list[np.ndarray]) -> float:
            return max(float(np.max(np.abs(ort_out[oi] - rv))) for oi, rv in core_tensors)

        def _norm_diff(ort_out: list[np.ndarray]) -> float:
            d_core = max(
                float(np.max(np.abs((ort_out[oi] / 10.0 if oi == 13 else ort_out[oi]) - rv)))
                for oi, rv in ref_tensors
            )
            d_log = float(np.max(np.abs(np.log(np.maximum(ort_out[12][:, 0], 1.0)) - ref_log_dbh)))
            d_sig = float(np.max(np.abs(ort_out[12][:, 1] / 80.0 - ref_sig_scaled)))
            return max(d_core, d_log, d_sig)

        diffs_pt_core.append(_core_diff(ort_pt))
        diffs_c99_core.append(_core_diff(ort_c99))
        diffs_pt.append(_norm_diff(ort_pt))
        diffs_c99.append(_norm_diff(ort_c99))

        ref_sem_p = F.softmax(ref['sem10_logits'], dim=-1).numpy()
        pt_sem_p = np.exp(ort_pt[0] - ort_pt[0].max(axis=-1, keepdims=True))
        pt_sem_p = pt_sem_p / pt_sem_p.sum(axis=-1, keepdims=True)
        ref_sp_p = F.softmax(ref['species_logits'], dim=-1).numpy()
        pt_sp_p = np.exp(ort_pt[11] - ort_pt[11].max(axis=-1, keepdims=True))
        pt_sp_p = pt_sp_p / pt_sp_p.sum(axis=-1, keepdims=True)

        diffs_sem_prob_pt.append(float(np.max(np.abs(pt_sem_p - ref_sem_p))))
        diffs_sp_prob_pt.append(float(np.max(np.abs(pt_sp_p - ref_sp_p))))

        c99_sem_p = np.exp(ort_c99[0] - ort_c99[0].max(axis=-1, keepdims=True))
        c99_sem_p = c99_sem_p / c99_sem_p.sum(axis=-1, keepdims=True)
        c99_sp_p = np.exp(ort_c99[11] - ort_c99[11].max(axis=-1, keepdims=True))
        c99_sp_p = c99_sp_p / c99_sp_p.sum(axis=-1, keepdims=True)
        diffs_sem_prob_c99.append(float(np.max(np.abs(c99_sem_p - ref_sem_p))))
        diffs_sp_prob_c99.append(float(np.max(np.abs(c99_sp_p - ref_sp_p))))
        c99_sem_agree.append(float(np.mean(np.argmax(ort_c99[0], axis=-1) == np.argmax(ref['sem10_logits'].numpy(), axis=-1))))
        c99_sp_agree.append(float(np.mean(np.argmax(ort_c99[11], axis=-1) == np.argmax(ref['species_logits'].numpy(), axis=-1))))
        diffs_dbh_pt.append(float(np.max(np.abs(ort_pt[12][:, 0] - ref['dbh_cm_pt'].numpy()))))
        diffs_dbh_c99.append(float(np.max(np.abs(ort_c99[12][:, 0] - ref['dbh_cm_pt'].numpy()))))
        diffs_crown_pt.append(float(np.max(np.abs(ort_pt[13][:, 0] - ref['crown_eq_diam_m_pt'].numpy()))))
        diffs_crown_c99.append(float(np.max(np.abs(ort_c99[13][:, 0] - ref['crown_eq_diam_m_pt'].numpy()))))

    m_fp32 = onnx.load(str(onnx_fp32_p), load_external_data=False)
    exclude_trait_nodes = sorted({
        nd.name for nd in m_fp32.graph.node
        if nd.name and (
            'trait_head' in nd.name
            or any('trait_head' in x for x in nd.input)
            or any('trait_head' in x for x in nd.output)
        )
    })

    onnx_int8_raw_p = onnx_int8_p.with_name(f'{onnx_int8_p.stem}.raw{onnx_int8_p.suffix}')
    int8_ok = False
    qdq_einsum_tensors = 0
    int8_raw_bytes = 0
    i8_sem_agree: list[float] = []
    i8_sp_agree: list[float] = []
    i8_dbh_mae: list[float] = []
    i8_dbh_rel_pct: list[float] = []

    def _eval_i8_session(
        sess_cand: ort.InferenceSession,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        sa, spa, dm, dr = [], [], [], []
        for feed_c99, ort_c99 in val_c99_feeds:
            oi8 = sess_cand.run(None, feed_c99)
            sa.append(float(np.mean(np.argmax(oi8[0], axis=-1) == np.argmax(ort_c99[0], axis=-1))))
            spa.append(float(np.mean(np.argmax(oi8[11], axis=-1) == np.argmax(ort_c99[11], axis=-1))))
            dm.append(float(np.mean(np.abs(oi8[12][:, 0] - ort_c99[12][:, 0]))))
            dr.append(float(np.median(np.abs(oi8[12][:, 0] - ort_c99[12][:, 0]) / np.maximum(ort_c99[12][:, 0], 4.0)) * 100.0))
        return sa, spa, dm, dr

    try:
        quantize_dynamic(
            model_input=str(onnx_fp32_p),
            model_output=str(onnx_int8_raw_p),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=['MatMul', 'Gemm'],
            nodes_to_exclude=exclude_trait_nodes,
        )
        int8_raw_bytes = int(onnx_int8_raw_p.stat().st_size)

        used_qdq = False
        try:
            q_cnt = _quantize_einsum_weights_qdq(onnx_int8_raw_p, onnx_int8_p)
            sess_qdq = ort.InferenceSession(str(onnx_int8_p), providers=['CPUExecutionProvider'])
            sa_q, spa_q, dm_q, dr_q = _eval_i8_session(sess_qdq)
            if float(np.mean(sa_q)) >= 0.96 and float(np.mean(spa_q)) >= 0.96:
                qdq_einsum_tensors = int(q_cnt)
                i8_sem_agree, i8_sp_agree, i8_dbh_mae, i8_dbh_rel_pct = sa_q, spa_q, dm_q, dr_q
                int8_ok = True
                used_qdq = True
            else:
                print(
                    f'[ONNX Einsum QDQ fallback] sem_agree={np.mean(sa_q):.4f} sp_agree={np.mean(spa_q):.4f} < 0.96; reverting to MatMul+Gemm',
                    flush=True,
                )
        except Exception as exc_qdq:
            print(f'[ONNX Einsum QDQ fallback] {exc_qdq}', flush=True)

        if not used_qdq:
            shutil.copy2(onnx_int8_raw_p, onnx_int8_p)
            sess_i8 = ort.InferenceSession(str(onnx_int8_p), providers=['CPUExecutionProvider'])
            i8_sem_agree, i8_sp_agree, i8_dbh_mae, i8_dbh_rel_pct = _eval_i8_session(sess_i8)
            qdq_einsum_tensors = 0
            int8_ok = True
    except Exception as exc:
        print(f'[ONNX INT8 quant warn] {exc}', flush=True)
    finally:
        if onnx_int8_raw_p.exists():
            onnx_int8_raw_p.unlink()

    runner_fp32 = SylvaOmniLiteV15OnnxRunner(onnx_path=onnx_fp32_p, providers=['CPUExecutionProvider'])
    assert runner_fp32.has_v3_traits is True
    live_out = runner_fp32.predict_crop(
        s0['xyz'], s0['phys'], s0['flags'], apex_xyz=s0['apex_prompt'], has_prompt=s0['has_prompt'], tta_folds=1,
    )
    assert live_out['has_v3_traits'] is True
    for k in ('sem10_probs', 'species_probs', 'dbh_cm_pt', 'crown_eq_diam_m_pt'):
        assert np.all(np.isfinite(live_out[k])), f'Non-finite {k} in runner_fp32 output'

    fp32_bytes = int(onnx_fp32_p.stat().st_size)
    int8_bytes = int(onnx_int8_p.stat().st_size) if int8_ok and onnx_int8_p.exists() else 0
    max_diff_pt = max(diffs_pt)
    max_diff_c99 = max(diffs_c99)
    max_diff_pt_core = max(diffs_pt_core)
    max_diff_c99_core = max(diffs_c99_core)
    max_diff_crown_diam_m_pt = max(diffs_crown_pt)

    rep = {
        'fp32_bytes': fp32_bytes,
        'int8_bytes': int8_bytes,
        'int8_raw_bytes': int8_raw_bytes,
        'qdq_einsum_tensors': int(qdq_einsum_tensors),
        'exclude_trait_nodes_count': int(len(exclude_trait_nodes)),
        'int8_ok': int8_ok,
        'max_diff_pt_core': round(max_diff_pt_core, 7),
        'max_diff_c99_core': round(max_diff_c99_core, 7),
        'max_diff_pt': round(max_diff_pt, 7),
        'max_diff_c99': round(max_diff_c99, 7),
        'max_diff_sem10_prob_pt': round(max(diffs_sem_prob_pt), 7),
        'max_diff_species_prob_pt': round(max(diffs_sp_prob_pt), 7),
        'max_diff_sem10_prob_c99': round(max(diffs_sem_prob_c99), 7),
        'max_diff_species_prob_c99': round(max(diffs_sp_prob_c99), 7),
        'c99_sem_agree': round(float(min(c99_sem_agree)), 5),
        'c99_species_agree': round(float(min(c99_sp_agree)), 5),
        'max_diff_dbh_cm_pt': round(max(diffs_dbh_pt), 6),
        'max_diff_dbh_cm_c99': round(max(diffs_dbh_c99), 6),
        'max_diff_crown_diam_m_pt': round(max_diff_crown_diam_m_pt, 6),
        'max_diff_crown_diam_m_c99': round(max(diffs_crown_c99), 6),
        'int8_sem_agree': round(float(np.mean(i8_sem_agree)) if i8_sem_agree else 0.0, 4),
        'int8_species_agree': round(float(np.mean(i8_sp_agree)) if i8_sp_agree else 0.0, 4),
        'int8_dbh_mae_diff_cm': round(float(np.mean(i8_dbh_mae)) if i8_dbh_mae else 0.0, 4),
        'int8_dbh_rel_diff_pct': round(float(np.mean(i8_dbh_rel_pct)) if i8_dbh_rel_pct else 0.0, 4),
    }
    print(f'[ONNX Export v15] {json.dumps(rep)}', flush=True)
    assert fp32_bytes <= 35_500_000, f'FP32 ONNX too large: {fp32_bytes}'
    assert max_diff_pt_core < 2e-4, f'PyTorch vs ORT FP32 core parity failed: {max_diff_pt_core}'
    assert max(diffs_sem_prob_pt) < 5e-5, f'PyTorch vs ORT sem10 prob parity failed: {max(diffs_sem_prob_pt)}'
    assert max(diffs_sp_prob_pt) < 5e-5, f'PyTorch vs ORT species prob parity failed: {max(diffs_sp_prob_pt)}'
    assert max_diff_crown_diam_m_pt < 1e-3, f'PyTorch vs ORT FP32 crown parity failed: {max_diff_crown_diam_m_pt}'
    assert max_diff_c99_core < 0.05, f'C99 vs ORT FP32 core parity failed: {max_diff_c99_core}'
    assert min(c99_sem_agree) >= 0.998, f'C99 vs PyTorch sem10 agree failed: {min(c99_sem_agree)}'
    assert min(c99_sp_agree) >= 0.998, f'C99 vs PyTorch species agree failed: {min(c99_sp_agree)}'
    assert max(diffs_dbh_c99) < 1.0, f'C99 vs ORT FP32 DBH parity failed: {max(diffs_dbh_c99)}'
    assert max(diffs_crown_c99) < 0.1, f'C99 vs ORT FP32 crown parity failed: {max(diffs_crown_c99)}'
    return rep


def run_smoke_test() -> None:
    """Zero-cost CPU smoke verification of 3-view augs, cached-feature step, bit-exact frozen core & 14-tuple parity."""
    torch.manual_seed(15)
    rng = np.random.default_rng(15)
    device = torch.device('cpu')

    student = SylvaOmniLiteV15(v0=0.05)
    wres = _init_student_frozen_core(student, None)
    assert wres['missing_core_keys'] == [] and wres['unexpected_keys'] == [], wres

    core_sha_before = _state_dict_sha256(student.core)
    core_snapshot = {k: v.detach().clone() for k, v in student.core.state_dict().items()}

    n = 128
    xyz0 = np.column_stack((rng.uniform(0, 12, n), rng.uniform(0, 12, n), rng.uniform(0, 28, n))).astype(np.float32)
    rn0 = np.where(np.arange(n) % 2 == 0, 1.0, 2.0).astype(np.float32)
    nr0 = np.where(np.arange(n) % 3 == 0, 2.0, 1.0).astype(np.float32)
    ip0 = rng.uniform(0.2, 0.8, n).astype(np.float32)

    buf_omni = io.BytesIO()
    sem0 = np.where(xyz0[:, 2] < 2.0, 0, np.where(np.arange(n) % 4 == 0, 1, 2)).astype(np.int64)
    inst0 = np.where(sem0 > 0, 11, -1).astype(np.int64)
    np.savez_compressed(
        buf_omni, xyz=xyz0, sem=sem0, inst=inst0, ret_num=rn0, num_ret=nr0, inten_pct=ip0,
        attr_flags=np.array([1.0, 1.0], np.float32), has_ground_gt=np.array(1), has_wood_leaf_gt=np.array(1),
        has_inst_gt=np.array(1), has_struct_gt=np.array(0),
        tree_ids=np.array([11]), tree_bases=np.array([[6.0, 6.0, 0.5]]), tree_apices=np.array([[6.0, 6.0, 28.0]]),
    )
    omni_views = [
        _apply_view_aug(
            _prepare_omni_or_struct_sample(
                buf_omni.getvalue(),
                [{'inst_id': 11, 'species_cls': 0, 'dbh_cm': 48.0, 'dbh_valid': 1, 'crown_eq_diam_m': 7.5, 'crown_area_m2': 44.0}],
                np.random.default_rng(1), is_train=True, max_pts=n,
            ),
            'omni',
            vid,
            np.random.default_rng(10 + vid),
        )
        for vid in (0, 1, 2)
    ]
    assert omni_views[0]['has_prompt'] == 0.0
    assert float(omni_views[2]['flags'].max()) == 0.0

    buf_bcbt = io.BytesIO()
    cls1 = np.where(xyz0[:, 2] < 2.0, 2, 1).astype(np.int8)
    np.savez_compressed(
        buf_bcbt, xyz=xyz0, origin_xyz=np.zeros(3, np.float64), cls=cls1, ret_num=rn0, num_ret=nr0, inten_pct=ip0,
        apex_xyz=np.array([6.0, 6.0, 28.0], np.float32), nadir_ground_z=np.array(0.5, np.float32),
        field_h_m=np.array(62.0, np.float32), field_dbh_m=np.array(1.65, np.float32),
        field_crown_m=np.array(14.0, np.float32), iso_crown_diam_m=np.array(14.5, np.float32),
        species_cls=np.array(1, np.int8), is_emergent_giant=np.array(0, np.int8),
    )
    s_bcbt = _apply_view_aug(
        _prepare_bcbt_sample(buf_bcbt.getvalue(), np.random.default_rng(2), is_train=True, max_pts=n),
        'bcbt',
        1,
        np.random.default_rng(22),
    )

    assert student.trait_head.ln_pt.normalized_shape == (14,)
    assert student.trait_head.in_proj[0].in_features == 552

    batch = [omni_views[1], s_bcbt]
    feats_l, _ = _extract_core_features_batch(student.core, batch, device)
    assert len(feats_l) == 2 and feats_l[0].shape == (n, 552) and feats_l[1].shape == (n, 552)

    feat_cat = torch.cat(feats_l, dim=0)
    sp_cat = torch.cat([torch.from_numpy(s['species_gt']).to(device) for s in batch])
    db_cat = torch.cat([torch.from_numpy(s['dbh_gt_cm']).to(device) for s in batch])
    cr_cat = torch.cat([torch.from_numpy(s['crown_gt_m']).to(device) for s in batch])
    sq_cat = torch.cat([torch.from_numpy(s['crown_sqa_gt']).to(device) for s in batch])

    opt = torch.optim.AdamW(student.trait_head.parameters(), lr=2.5e-3, weight_decay=2e-2)
    student.trait_head.train()
    out_tr = _forward_head_from_552(student.trait_head, feat_cat, is_train=True)
    loss, st = _loss_from_trait_out(out_tr, sp_cat, db_cat, cr_cat, sq_cat, device)
    assert loss.requires_grad and all(math.isfinite(v) for v in st.values()), st
    loss.backward()
    for nm_p, prm in student.core.named_parameters():
        assert prm.requires_grad is False and prm.grad is None, nm_p
    for nm_p, prm in student.trait_head.named_parameters():
        assert prm.grad is not None and torch.isfinite(prm.grad).all() and float(prm.grad.abs().max()) > 0.0, (
            f'Zero/missing grad in {nm_p}'
        )
    opt.step()
    opt.zero_grad(set_to_none=True)

    for k, v_before in core_snapshot.items():
        v_after = student.core.state_dict()[k]
        assert torch.equal(v_before, v_after), f'Frozen core mutated: {k}'
    assert _state_dict_sha256(student.core) == core_sha_before

    # Empty-trait struct-only guard
    buf_e = io.BytesIO()
    np.savez_compressed(
        buf_e, xyz=xyz0, sem=np.full(n, 4, np.int64), inst=np.full(n, -1, np.int64),
        ret_num=rn0, num_ret=nr0, inten_pct=ip0, attr_flags=np.array([1.0, 1.0], np.float32),
        has_ground_gt=np.array(0), has_wood_leaf_gt=np.array(0), has_inst_gt=np.array(0), has_struct_gt=np.array(1),
    )
    s_empty = _prepare_omni_or_struct_sample(buf_e.getvalue(), [], np.random.default_rng(3), is_train=True, max_pts=n)
    feats_e, _ = _extract_core_features_batch(student.core, [s_empty], device)
    out_e = _forward_head_from_552(student.trait_head, feats_e[0], is_train=True)
    l_empty, _ = _loss_from_trait_out(
        out_e,
        torch.from_numpy(s_empty['species_gt']).to(device),
        torch.from_numpy(s_empty['dbh_gt_cm']).to(device),
        torch.from_numpy(s_empty['crown_gt_m']).to(device),
        torch.from_numpy(s_empty['crown_sqa_gt']).to(device),
        device,
    )
    assert l_empty.requires_grad is False

    # Check SylvaOmniLiteOnnxWrapperV15 14-tuple parity vs forward_batch
    student.eval()
    wrapper = SylvaOmniLiteOnnxWrapperV15(student).eval()
    _, out_names, _ = onnx_io_names_v15()
    pt_t = torch.from_numpy(s_bcbt['xyz'])
    ph_t = torch.from_numpy(s_bcbt['phys'])
    fl_t = torch.from_numpy(s_bcbt['flags'])
    ap_t = torch.from_numpy(s_bcbt['apex_prompt'])
    ex_args = build_onnx_static_inputs_v14(pt_t, ph_t, fl_t, ap_t, s_bcbt['has_prompt'], v0=0.05)
    with torch.no_grad():
        ref = student.forward_batch([pt_t], [ph_t], [fl_t], [ap_t], [s_bcbt['has_prompt']], fixed_zero_origin=True)
        wo = wrapper(*ex_args)
    assert len(wo) == len(out_names) == 14
    non_dbh_pairs = [
        (wo[0], ref['sem10_logits']),
        (wo[1], ref['inst_logit']),
        (wo[2], ref['seed_logit']),
        (wo[3], ref['center_off_xyz']),
        (wo[4], ref['emb16']),
        (wo[5], ref['stem_xy']),
        (wo[6], ref['sigma_stem']),
        (wo[7], ref['base_xy']),
        (wo[8], ref['sigma_base']),
        (wo[9], ref['apex_xyz']),
        (wo[10], ref['sigma_apex']),
        (wo[11], ref['species_logits']),
        (wo[13], ref['crown_pred']),
    ]
    log_dbh_diff = (torch.log(wo[12][:, 0].clamp_min(1.0)) - torch.log(ref['dbh_raw'][:, 0].clamp_min(1.0))).abs().max()
    sig_dbh_diff = ((wo[12][:, 1] - ref['dbh_raw'][:, 1]).abs() / 80.0).max()
    max_w_diff = max(
        [float((w_i - r_i).abs().max().item()) for w_i, r_i in non_dbh_pairs]
        + [float(log_dbh_diff.item()), float(sig_dbh_diff.item())]
    )
    raw_dbh_cm_diff = float((wo[12][:, 0] - ref['dbh_raw'][:, 0]).abs().max().item())
    assert max_w_diff < 1e-5, f'Wrapper vs forward_batch max diff too large: {max_w_diff}'
    assert raw_dbh_cm_diff < 1e-2, f'Wrapper vs forward_batch raw DBH diff too large: {raw_dbh_cm_diff}'
    print(
        f'[DISTILL SMOKE_TEST PASSED] stats={st} | wrapper_max_diff={max_w_diff:.2e} | raw_dbh_cm_diff={raw_dbh_cm_diff:.2e}',
        flush=True,
    )


def run_distill(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download

    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    tok = os.environ['HF_TOKEN']
    repo_id = os.environ.get('HF_V15_REPO', 'pauljones0/sylva-omni-v14-private')
    device = torch.device('cuda')
    torch.manual_seed(SEED)
    random.seed(SEED)

    data_root = Path('/tmp/v15_distill')
    snapshot_download(
        repo_id=repo_id,
        repo_type='dataset',
        allow_patterns=[
            'ckpts/sylva_omni_lite_v14.pt',
            'labeled_omni_v14/*',
            'v3_datasets/*',
        ],
        local_dir=str(data_root),
        token=tok,
    )

    with gzip.open(str(data_root / 'v3_datasets' / 'v3_trait_supervision.json.gz'), 'rt', encoding='utf-8') as f:
        trait_map: dict[str, list[dict[str, Any]]] = json.load(f)

    omni_tr_by_grp: dict[str, list[tuple[str, str]]] = {
        'treescan10k': [], 'forinst_v1': [], 'lautx': [], 'cherlet_tls': [], 'other_forest': [],
    }
    omni_va_by_grp: dict[str, list[tuple[str, str]]] = {
        'treescan10k': [], 'forinst_v1': [], 'lautx': [], 'cherlet_tls': [], 'other_forest': [],
    }
    for zsrc in sorted((data_root / 'labeled_omni_v14').glob('*.zip')):
        if zsrc.stat().st_size < 128:
            continue
        grp = _omni_group_name(str(zsrc))
        with zipfile.ZipFile(zsrc, 'r') as zf:
            members = [(str(zsrc), m) for m in sorted(zf.namelist()) if m.endswith('.npz')]
        tgt = omni_va_by_grp if '_val' in zsrc.name else omni_tr_by_grp
        tgt[grp].extend(members)

    with zipfile.ZipFile(data_root / 'v3_datasets' / 'bcbt_v3_train.zip', 'r') as zf:
        bcbt_tr = [(str(data_root / 'v3_datasets' / 'bcbt_v3_train.zip'), nm) for nm in sorted(zf.namelist()) if nm.endswith('.npz')]
    with zipfile.ZipFile(data_root / 'v3_datasets' / 'bcbt_v3_val.zip', 'r') as zf:
        bcbt_va = [(str(data_root / 'v3_datasets' / 'bcbt_v3_val.zip'), nm) for nm in sorted(zf.namelist()) if nm.endswith('.npz')]

    rng_v = random.Random(SEED)
    omni_val_sub: list[tuple[str, str]] = list(omni_va_by_grp['forinst_v1'])
    for g in ('treescan10k', 'cherlet_tls', 'other_forest', 'lautx'):
        lst = list(omni_va_by_grp[g])
        rng_v.shuffle(lst)
        omni_val_sub.extend(lst[:15])

    active_crops: list[tuple[str, str, str, str]] = []
    for grp in ('treescan10k', 'forinst_v1', 'lautx', 'cherlet_tls'):
        for zp, nm in omni_tr_by_grp[grp]:
            if _has_valid_traits(trait_map.get(f'{Path(zp).name}::{nm}', [])):
                active_crops.append((grp, 'omni', zp, nm))
    for zp, nm in bcbt_tr:
        active_crops.append(('bcbt', 'bcbt', zp, nm))

    view_tasks: list[tuple[str, str, str, str, int]] = []
    for grp, dom, zp, nm in active_crops:
        for vid in (0, 1, 2):
            view_tasks.append((grp, dom, zp, nm, vid))

    print(
        f'[Distill V15 3-View Cache] active_crops={len(active_crops)} view_tasks={len(view_tasks)} '
        f'| omni_val={len(omni_val_sub)} bcbt_va={len(bcbt_va)}',
        flush=True,
    )

    student = SylvaOmniLiteV15(v0=0.05).to(device)
    _init_student_frozen_core(student, data_root / 'ckpts' / 'sylva_omni_lite_v14.pt')
    core_sha256_before = _state_dict_sha256(student.core)
    t_wall0 = time.perf_counter()

    class _CacheExtractDS(Dataset):
        def __init__(self):
            self._zcache: dict[str, zipfile.ZipFile] = {}

        def __len__(self) -> int:
            return len(view_tasks)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            grp, dom, zp, nm, vid = view_tasks[idx]
            zf = self._zcache.setdefault(zp, zipfile.ZipFile(zp, 'r'))
            raw = zf.read(nm)
            r_prep = np.random.default_rng(100003 + idx * 31)
            r_view = np.random.default_rng(700009 + idx * 97 + vid * 13)
            if dom == 'bcbt':
                smp = _prepare_bcbt_sample(raw, r_prep, is_train=True, max_pts=24000)
            else:
                trecs = trait_map.get(f'{Path(zp).name}::{nm}', [])
                smp = _prepare_omni_or_struct_sample(raw, trecs, r_prep, is_train=True, max_pts=24000, force_synth_struct=False)
            smp = _apply_view_aug(smp, dom, vid, r_view)
            smp['grp_key'] = grp
            smp['task_idx'] = idx
            return smp

    ext_loader = DataLoader(
        _CacheExtractDS(),
        batch_size=8,
        shuffle=False,
        num_workers=6,
        collate_fn=lambda b: b,
        pin_memory=True,
    )

    t_cache0 = time.perf_counter()
    feat_chunks: list[torch.Tensor] = []
    sp_chunks: list[torch.Tensor] = []
    dbh_chunks: list[torch.Tensor] = []
    cr_chunks: list[torch.Tensor] = []
    sqa_chunks: list[torch.Tensor] = []
    grp_names: list[str] = []

    for batch in ext_loader:
        feats_l, _ = _extract_core_features_batch(student.core, batch, device)
        for smp, feat_i in zip(batch, feats_l):
            sp_np = smp['species_gt']
            db_np = smp['dbh_gt_cm']
            cr_np = smp['crown_gt_m']
            sq_np = smp['crown_sqa_gt']
            m_keep = (sp_np >= 0) | (db_np > 0.0) | (cr_np > 0.0)
            idx_keep = np.flatnonzero(m_keep)
            if len(idx_keep) == 0:
                continue
            if len(idx_keep) > 1024:
                r_sub = np.random.default_rng(900001 + int(smp['task_idx']))
                idx_con = idx_keep[sp_np[idx_keep] == 0]
                idx_bro = idx_keep[sp_np[idx_keep] == 1]
                if len(idx_con) > 0 and len(idx_bro) > 0:
                    take_c = min(len(idx_con), 480)
                    take_b = min(len(idx_bro), 480)
                    sel_c = idx_con if len(idx_con) == take_c else r_sub.choice(idx_con, size=take_c, replace=False)
                    sel_b = idx_bro if len(idx_bro) == take_b else r_sub.choice(idx_bro, size=take_b, replace=False)
                    chosen_mask = np.zeros(len(sp_np), dtype=bool)
                    chosen_mask[sel_c] = True
                    chosen_mask[sel_b] = True
                    rem_pool = idx_keep[~chosen_mask[idx_keep]]
                    rem_n = max(0, 1024 - int(chosen_mask.sum()))
                    if rem_n > 0 and len(rem_pool) > 0:
                        sel_r = rem_pool if len(rem_pool) <= rem_n else r_sub.choice(rem_pool, size=rem_n, replace=False)
                        sel = np.sort(np.concatenate((sel_c, sel_b, sel_r)))
                    else:
                        sel = np.sort(np.concatenate((sel_c, sel_b)))
                else:
                    sel = np.sort(r_sub.choice(idx_keep, size=1024, replace=False))
            else:
                sel = idx_keep

            feat_chunks.append(feat_i[torch.from_numpy(sel).to(device)].contiguous())
            sp_chunks.append(torch.from_numpy(sp_np[sel].astype(np.int8)))
            dbh_chunks.append(torch.from_numpy(db_np[sel].astype(np.float32)))
            cr_chunks.append(torch.from_numpy(cr_np[sel].astype(np.float32)))
            sqa_chunks.append(torch.from_numpy(sq_np[sel].astype(np.float32)))
            grp_names.extend([str(smp['grp_key'])] * len(sel))

    feat_all = torch.cat(feat_chunks, dim=0)
    sp_all = torch.cat(sp_chunks, dim=0).to(device)
    dbh_all = torch.cat(dbh_chunks, dim=0).to(device)
    cr_all = torch.cat(cr_chunks, dim=0).to(device)
    sqa_all = torch.cat(sqa_chunks, dim=0).to(device)
    del feat_chunks, sp_chunks, dbh_chunks, cr_chunks, sqa_chunks

    grp_arr = np.asarray(grp_names)
    sp_np_all = sp_all.cpu().numpy()
    grp_shares = {'treescan10k': 0.36, 'forinst_v1': 0.24, 'lautx': 0.16, 'cherlet_tls': 0.06, 'bcbt': 0.18}
    pt_w_np = np.zeros(len(grp_arr), dtype=np.float64)

    for g, sh in grp_shares.items():
        mg = grp_arr == g
        if not mg.any():
            continue
        m_con = mg & (sp_np_all == 0)
        m_bro = mg & (sp_np_all == 1)
        m_oth = mg & (sp_np_all < 0)
        n_c, n_b, n_o = int(m_con.sum()), int(m_bro.sum()), int(m_oth.sum())
        if n_c > 0 and n_b > 0:
            c_sh, b_sh, o_sh = (0.45 * sh, 0.45 * sh, 0.10 * sh) if n_o > 0 else (0.50 * sh, 0.50 * sh, 0.0)
            pt_w_np[m_con] = c_sh / n_c
            pt_w_np[m_bro] = b_sh / n_b
            if n_o > 0:
                pt_w_np[m_oth] = o_sh / n_o
        elif n_c > 0:
            c_sh, o_sh = (0.85 * sh, 0.15 * sh) if n_o > 0 else (sh, 0.0)
            pt_w_np[m_con] = c_sh / n_c
            if n_o > 0:
                pt_w_np[m_oth] = o_sh / n_o
        elif n_b > 0:
            b_sh, o_sh = (0.85 * sh, 0.15 * sh) if n_o > 0 else (sh, 0.0)
            pt_w_np[m_bro] = b_sh / n_b
            if n_o > 0:
                pt_w_np[m_oth] = o_sh / n_o
        elif n_o > 0:
            pt_w_np[m_oth] = sh / n_o

    pt_w_sum = max(float(pt_w_np.sum()), 1e-12)
    pt_weights = torch.from_numpy((pt_w_np / pt_w_sum)).to(device=device, dtype=torch.float64)

    vram_mb = (feat_all.numel() * feat_all.element_size()) / (1024.0 * 1024.0)
    print(
        f'[Train Cache Ready] pts={len(feat_all):,} vram={vram_mb:.1f} MiB '
        f'con={int((sp_all==0).sum()):,} bro={int((sp_all==1).sum()):,} ({time.perf_counter()-t_cache0:.1f}s)',
        flush=True,
    )

    t_vc0 = time.perf_counter()
    val_cache = _build_val_cache(student.core, bcbt_va, omni_val_sub, trait_map, device)
    print(
        f'[Val Cache Ready] bcbt={len(val_cache["bcbt"]["slices"])} '
        f'omni_nat={len(val_cache["omni_native"]["slices"])} '
        f'omni_mr={len(val_cache["omni_multiret"]["slices"])} ({time.perf_counter()-t_vc0:.1f}s)',
        flush=True,
    )

    ckpt_dir = Path('/tmp/v15_distill_ckpts')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_p = ckpt_dir / 'sylva_omni_lite_v15.pt'
    best_score, best_metrics, best_ep = -1e9, {}, 0
    history: list[dict[str, Any]] = []

    base_lr = 2.5e-3
    min_lr_ratio = 2.5e-5 / base_lr
    total_steps = max(20, args.epochs * args.steps_per_epoch)
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    opt = torch.optim.AdamW(student.trait_head.parameters(), lr=base_lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    for ep in range(1, args.epochs + 1):
        elapsed_usd = args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0)
        if elapsed_usd >= args.max_budget_usd - 0.05:
            print(f'[Distill Budget Stop] Stopping before epoch {ep} at ${elapsed_usd:.3f}', flush=True)
            break

        student.trait_head.train()
        ep_t0 = time.perf_counter()
        acc_stats: dict[str, list[float]] = {}
        for _ in range(args.steps_per_epoch):
            idx = torch.multinomial(pt_weights, args.batch_pts, replacement=True)
            opt.zero_grad(set_to_none=True)
            out = _forward_head_from_552(student.trait_head, feat_all[idx], is_train=True)
            loss, st = _loss_from_trait_out(out, sp_all[idx], dbh_all[idx], cr_all[idx], sqa_all[idx], device)
            if not loss.requires_grad or not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.trait_head.parameters(), 3.0)
            opt.step()
            sched.step()
            for k, v in st.items():
                acc_stats.setdefault(k, []).append(v)

        if ep >= 4 or ep == args.epochs:
            ep_mean = {k: round(float(np.mean(v)), 4) for k, v in acc_stats.items()}
            vm = _eval_cached_val(student.trait_head, val_cache)
            score = (
                0.35 * vm['omni_species_macro_f1']
                + 0.35 * vm['omni_multiret_species_macro_f1']
                + 0.25 * vm['bcbt_species_macro_f1']
                - 0.05 * (vm['omni_dbh_mae_cm'] / 15.0)
                - 0.05 * (vm['omni_multiret_dbh_mae_cm'] / 15.0)
                - 0.03 * (vm['bcbt_dbh_mae_cm'] / 45.0)
                - 0.08 * (vm['omni_crown_diam_mae_m'] / 2.0)
            )
            history.append({'epoch': ep, **vm, 'score': round(score, 4)})
            improved = score > best_score
            if ep % 5 == 0 or ep == args.epochs or improved:
                usd_now = args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0)
                print(
                    f'[Distill Ep {ep:02d}/{args.epochs} Cached] lr={sched.get_last_lr()[0]:.2e} '
                    f'train={json.dumps(ep_mean)} score={score:.4f} | '
                    f'omni_f1={vm["omni_species_macro_f1"]:.4f} mr_f1={vm["omni_multiret_species_macro_f1"]:.4f} '
                    f'bcbt_f1={vm["bcbt_species_macro_f1"]:.4f} dbh={vm["omni_dbh_mae_cm"]:.2f}/{vm["omni_multiret_dbh_mae_cm"]:.2f} '
                    f'cr={vm["omni_crown_diam_mae_m"]:.2f} ({time.perf_counter()-ep_t0:.2f}s, ${usd_now:.3f})',
                    flush=True,
                )
            if improved:
                best_score, best_metrics, best_ep = score, vm, ep
                torch.save({'model': student.state_dict(), 'epoch': ep, 'metrics': vm}, str(best_p))

    if best_p.exists():
        student.load_state_dict(torch.load(str(best_p), map_location='cpu', weights_only=False)['model'], strict=True)
    else:
        best_metrics = _eval_cached_val(student.trait_head, val_cache)
        best_ep = args.epochs
        torch.save({'model': student.state_dict(), 'epoch': best_ep, 'metrics': best_metrics}, str(best_p))

    core_sha256_after = _state_dict_sha256(student.core)
    assert core_sha256_after == core_sha256_before, 'Frozen core weights mutated!'

    del feat_all, sp_all, dbh_all, cr_all, sqa_all, pt_weights, val_cache
    torch.cuda.empty_cache()

    sample_dicts = []
    with zipfile.ZipFile(bcbt_va[0][0], 'r') as zf:
        for _, nm in bcbt_va[:5]:
            sample_dicts.append(_prepare_bcbt_sample(zf.read(nm), np.random.default_rng(999), is_train=False, max_pts=28000))
    student_cpu = student.cpu().eval()
    onnx_fp32_p = ckpt_dir / 'sylva_omni_lite_v15.onnx'
    onnx_int8_p = ckpt_dir / 'sylva_omni_lite_v15_int8.onnx'
    onnx_rep = _export_and_verify_onnx(student_cpu, sample_dicts, onnx_fp32_p, onnx_int8_p)

    eval_out = {
        'stage': 'phase_b2b4_student_cached3v_geom_only_v15',
        'best_epoch': best_ep,
        'best_score': round(best_score, 4),
        'core_sha256': core_sha256_after,
        'fake_tree_torture_frozen_core_ref': '6b1e174583f78225c4a20396',
        'student_best_val': best_metrics,
        'history': history,
        'onnx_export': onnx_rep,
        'elapsed_s': round(time.perf_counter() - t_wall0, 1),
        'gpu_usd_est': round(args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0), 4),
    }

    eval_p = ckpt_dir / 'b2_distill_eval.json'
    eval_p.write_text(json.dumps(eval_out, indent=2), encoding='utf-8')

    api = HfApi(token=tok)
    api.upload_file(path_or_fileobj=str(best_p), path_in_repo='ckpts/sylva_omni_lite_v15.pt', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2b-4 3-view cached geom-only student ckpt')
    api.upload_file(path_or_fileobj=str(onnx_fp32_p), path_in_repo='ckpts/sylva_omni_lite_v15.onnx', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2b-4 3-view cached geom-only FP32 ONNX')
    if onnx_rep.get('int8_ok') and onnx_int8_p.exists():
        api.upload_file(path_or_fileobj=str(onnx_int8_p), path_in_repo='ckpts/sylva_omni_lite_v15_int8.onnx', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2b-4 3-view cached geom-only INT8 ONNX')
    api.upload_file(path_or_fileobj=str(eval_p), path_in_repo='outputs_v15/b2_distill_eval.json', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2b-4 student eval JSON')

    print('===RESULT_JSON_BEGIN===')
    print(json.dumps(eval_out))
    print('===RESULT_JSON_END===')
    return eval_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke-test', action='store_true')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--steps-per-epoch', type=int, default=100)
    ap.add_argument('--batch-pts', type=int, default=8192)
    ap.add_argument('--max-budget-usd', type=float, default=0.40)
    ap.add_argument('--hourly-usd', type=float, default=1.80)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
    else:
        run_distill(args)


if __name__ == '__main__':
    main()
