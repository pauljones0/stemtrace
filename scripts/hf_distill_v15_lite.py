#!/usr/bin/env python3
"""Phase B2b: Group-balanced Teacher->Student distillation & opset-17 FP32/INT8 ONNX export for SylvaOmniLiteV15."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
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
    CliffAdapterV14,
    SylvaOmniLiteV14,
    UNSPLIT_TREE_SEM_V14,
    build_onnx_static_inputs_v14,
)
from stemtrace.models.sylva_omni_v15 import (  # noqa: E402
    SylvaOmniFullV15,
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


class _LiteEvalAdapter(nn.Module):
    """Thin adapter exposing `run_panoptic_decoder` keyword compatibility for `eval_fake_tree_torture_v14`."""

    def __init__(self, student: SylvaOmniLiteV15):
        super().__init__()
        self.student = student

    def forward_batch(
        self,
        pts_list: list[torch.Tensor],
        phys_list: list[torch.Tensor],
        flags_list: list[torch.Tensor],
        apex_list: list[torch.Tensor],
        has_prompt_list: list[float] | torch.Tensor,
        *,
        gt_tree_pt: torch.Tensor | None = None,
        run_panoptic_decoder: bool = False,
    ) -> dict[str, Any]:
        del gt_tree_pt, run_panoptic_decoder
        return self.student.forward_batch(
            pts_list,
            phys_list,
            flags_list,
            apex_list,
            has_prompt_list,
            fixed_zero_origin=True,
        )


def _init_student_from_teacher(
    student: SylvaOmniLiteV15,
    teacher: SylvaOmniFullV15,
    lite_v14_ckpt: str | Path | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Warm-start `student.core` from `sylva_omni_lite_v14.pt` and copy `teacher.trait_head`."""
    if lite_v14_ckpt is not None:
        wres = student.load_v14_warmstart(lite_v14_ckpt)
        assert wres['missing_core_keys'] == [] and wres['unexpected_keys'] == [], wres
    else:
        lite14_sd = SylvaOmniLiteV14(v0=student.v0).state_dict()
        wres = student.load_v14_warmstart(lite14_sd)
        assert wres['missing_core_keys'] == [] and wres['unexpected_keys'] == [], wres
    student.trait_head.load_state_dict(teacher.trait_head.state_dict(), strict=True)
    return wres


def _compute_distill_losses(
    student: SylvaOmniLiteV15,
    teacher: SylvaOmniFullV15,
    cliff_ad: CliffAdapterV14 | None,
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

    with torch.no_grad(), _autocast_ctx(device):
        tout = teacher.forward_batch(pts_g, ph_g, fl_g, ap_g, hp_g, run_panoptic_decoder=False)
        b_pt = tout['b_pt']
        t_sem10 = tout['sem10_logits'].float().clone()
        t_inst = tout['inst_logit'].float().clone()
        t_stem = tout['stem_xy'].float().clone()
        t_base = tout['base_xy'].float().clone()
        t_apx = tout['apex_xyz'].float().clone()
        if cliff_ad is not None:
            ao = cliff_ad(
                pt_hidden_128=tout['pt_hidden_128'],
                d1_pt=tout['d1_pt'],
                pt_in=tout['pt_in'],
                geo_fine6=tout['geo_fine6_pt'],
                base_out=tout,
            )
            is_pr = torch.zeros(len(b_pt), device=device, dtype=torch.bool)
            for bi, hp_v in enumerate(hp_g):
                if float(hp_v) > 0.5:
                    is_pr |= (b_pt == bi)
            if is_pr.any():
                t_sem10[is_pr, 1] = t_sem10[is_pr, 1] + ao['wood_logit_delta'].float()[is_pr]
                t_inst = torch.where(is_pr, ao['inst_logit'].float(), t_inst)
                t_stem = torch.where(is_pr[:, None], ao['stem_xy'].float(), t_stem)
                t_base = torch.where(is_pr[:, None], ao['base_xy'].float(), t_base)
                t_apx = torch.where(is_pr[:, None], ao['apex_xyz'].float(), t_apx)

    with _autocast_ctx(device):
        sout = student.forward_batch(pts_g, ph_g, fl_g, ap_g, hp_g, fixed_zero_origin=True)

    z_zero = sout['species_logits'].new_zeros(())
    sem10_s = sout['sem10_logits'].float()
    sp_logits_s = sout['species_logits'].float()
    dbh_cm_s = sout['dbh_cm_pt'].float()
    dbh_sig_s = sout['dbh_sigma_cm_pt'].float()
    cr_diam_s = sout['crown_eq_diam_m_pt'].float()
    cr_sqa_s = sout['crown_pred'][:, 1].float()

    # Ground-truth trait losses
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
        l_sp_gt = F.cross_entropy(sp_logits_s[m_sp], y_sp, weight=sp_w, label_smoothing=0.05)
    else:
        l_sp_gt = z_zero

    m_db = dbh_gt > 0.0
    if m_db.any():
        p_log = torch.log(dbh_cm_s[m_db].clamp_min(2.0))
        g_log = torch.log(dbh_gt[m_db].clamp_min(2.0))
        err_log = torch.abs(p_log - g_log)
        rel_sig = (dbh_sig_s[m_db] / dbh_cm_s[m_db].detach().clamp_min(4.0)).clamp(0.05, 1.5)
        l_dbh_gt = (err_log / rel_sig + torch.log(rel_sig)).mean() + 0.5 * F.smooth_l1_loss(p_log, g_log, beta=0.15)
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

    # Teacher -> Student trait KD on tree points (where teacher predictions are meaningful)
    sem_cat = torch.cat([torch.from_numpy(s['sem']).to(device) for s in batch])
    m_tree_kd = (sem_cat == 1) | (sem_cat == 2) | (sem_cat == UNSPLIT_TREE_SEM_V14) | m_sp | m_db | m_cr
    if m_tree_kd.any():
        T = 2.0
        p_sp_t = F.softmax(tout['species_logits'].float().detach()[m_tree_kd] / T, dim=-1)
        lp_sp_s = F.log_softmax(sp_logits_s[m_tree_kd] / T, dim=-1)
        l_sp_kl = -(p_sp_t * lp_sp_s).sum(dim=-1).mean() * (T * T)
        l_dbh_kd = F.smooth_l1_loss(
            torch.log(dbh_cm_s[m_tree_kd].clamp_min(2.0)),
            torch.log(tout['dbh_cm_pt'].float().detach()[m_tree_kd].clamp_min(2.0)),
            beta=0.15,
        )
        l_cr_kd = F.smooth_l1_loss(
            cr_diam_s[m_tree_kd],
            tout['crown_eq_diam_m_pt'].float().detach()[m_tree_kd],
            beta=1.0,
        )
    else:
        l_sp_kl = z_zero
        l_dbh_kd = z_zero
        l_cr_kd = z_zero

    l_sem_kl = z_zero
    l_inst_kl = z_zero
    l_seed_kl = z_zero
    l_cen_kd = z_zero
    l_emb_kd = z_zero
    l_stem_kd = z_zero
    l_base_kd = z_zero
    l_apx_kd = z_zero
    l_sem_ex = z_zero
    l_sem_un = z_zero

    if not stage1_only:
        non_spire = ~torch.cat([torch.from_numpy(s['is_spire_pt']).to(device) for s in batch])
        T = 2.0
        if non_spire.any():
            p_t = F.softmax(t_sem10[non_spire] / T, dim=-1)
            lp_s = F.log_softmax(sem10_s[non_spire] / T, dim=-1)
            l_sem_kl = -(p_t * lp_s).sum(dim=-1).mean() * (T * T)

        l_inst_kl = F.binary_cross_entropy_with_logits(sout['inst_logit'].float(), torch.sigmoid(t_inst))
        l_seed_kl = F.binary_cross_entropy_with_logits(sout['seed_logit'].float(), torch.sigmoid(tout['seed_logit'].float().detach()))
        l_cen_kd = F.smooth_l1_loss(sout['center_off_xyz'].float(), tout['center_off_xyz'].float().detach(), beta=0.2)
        l_emb_kd = (1.0 - F.cosine_similarity(sout['emb16'].float(), tout['emb16'].float().detach(), dim=-1)).mean()
        l_stem_kd = F.smooth_l1_loss(sout['stem_xy'].float(), t_stem, beta=0.15)
        l_base_kd = F.smooth_l1_loss(sout['base_xy'].float(), t_base, beta=0.35)
        l_apx_kd = F.smooth_l1_loss(sout['apex_xyz'].float(), t_apx, beta=0.35)

        ex_list, un_list = [], []
        for bi, smp in enumerate(batch):
            mb = b_pt == bi
            lb = sem10_s[mb]
            yb = torch.from_numpy(smp['sem']).to(device)
            wb = torch.from_numpy(smp['sem_pt_w']).to(device)
            if smp['domain'] == 'bcbt':
                vu = (yb == 0) | (yb == UNSPLIT_TREE_SEM_V14)
                if int(vu.sum()) >= 8:
                    tl = torch.logsumexp(lb[:, 1:3], dim=-1, keepdim=True)
                    lg9 = torch.cat((lb[:, 0:1], tl, lb[:, 3:10]), dim=-1)[vu]
                    yr = yb[vu]
                    tg9 = torch.where(yr == UNSPLIT_TREE_SEM_V14, torch.ones_like(yr), yr)
                    un_list.append((F.cross_entropy(lg9, tg9, reduction='none') * wb[vu]).mean())
            elif smp['has_gnd'] == 1 and smp['has_wl'] == 1:
                ok10 = (yb >= 0) & (yb <= 9)
                if int(ok10.sum()) >= 16:
                    ex_list.append(F.cross_entropy(lb[ok10], yb[ok10], label_smoothing=0.02))
            elif smp['has_wl'] == 1 and smp['has_gnd'] == 0:
                ok2 = (yb == 1) | (yb == 2)
                if int(ok2.sum()) >= 16:
                    ex_list.append(F.cross_entropy(lb[ok2][:, 1:3], yb[ok2] - 1, label_smoothing=0.02))
            else:
                vg = (yb == 0) | ((yb >= 3) & (yb <= UNSPLIT_TREE_SEM_V14))
                if int(vg.sum()) >= 16:
                    tl = torch.logsumexp(lb[:, 1:3], dim=-1, keepdim=True)
                    lg9 = torch.cat((lb[:, 0:1], tl, lb[:, 3:10]), dim=-1)[vg]
                    sr = yb[vg]
                    tg9 = torch.where(sr == UNSPLIT_TREE_SEM_V14, torch.ones_like(sr), torch.where(sr >= 3, sr - 1, sr))
                    ex_list.append(F.cross_entropy(lg9, tg9, label_smoothing=0.02))
        l_sem_ex = torch.stack(ex_list).mean() if ex_list else z_zero
        l_sem_un = torch.stack(un_list).mean() if un_list else z_zero

        loss = (
            0.50 * l_sem_kl
            + 0.35 * l_inst_kl
            + 0.20 * l_seed_kl
            + 0.25 * l_cen_kd
            + 0.20 * l_emb_kd
            + 0.35 * l_stem_kd
            + 0.20 * l_base_kd
            + 0.25 * l_apx_kd
            + 0.50 * l_sem_ex
            + 0.45 * l_sem_un
            + 0.70 * l_sp_gt
            + 0.25 * l_sp_kl
            + 0.45 * l_dbh_gt
            + 0.15 * l_dbh_kd
            + 0.35 * l_cr_gt
            + 0.15 * l_cr_kd
        )
    else:
        loss = (
            0.70 * l_sp_gt
            + 0.45 * l_dbh_gt
            + 0.35 * l_cr_gt
            + 0.25 * l_sp_kl
            + 0.15 * l_dbh_kd
            + 0.15 * l_cr_kd
        )

    stats = {
        'total': float(loss.detach().item()),
        'sem_kl': float(l_sem_kl.detach().item()),
        'sp_gt': float(l_sp_gt.detach().item()),
        'sp_kl': float(l_sp_kl.detach().item()),
        'dbh_gt': float(l_dbh_gt.detach().item()),
        'cr_gt': float(l_cr_gt.detach().item()),
        'sem_un': float(l_sem_un.detach().item()),
    }
    return loss, stats


@torch.no_grad()
def _validate_student(
    student: SylvaOmniLiteV15,
    bcbt_val_items: list[tuple[str, str]],
    omni_val_items: list[tuple[str, str]],
    struct_val_items: list[tuple[str, str]],
    trait_map: dict[str, list[dict[str, Any]]],
    device: torch.device,
) -> dict[str, Any]:
    student.eval()
    zcache: dict[str, zipfile.ZipFile] = {}
    b_sp_tp, b_sp_fp, b_sp_fn = [0, 0], [0, 0], [0, 0]
    o_sp_tp, o_sp_fp, o_sp_fn = [0, 0], [0, 0], [0, 0]
    b_dbh_e, o_dbh_e, b_cr_e, o_cr_e, spire_ps = [], [], [], [], []
    tp_wl, fp_wl, fn_wl = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    st_tp, st_fp, st_fn = 0, 0, 0
    ap_zero = torch.zeros(3, device=device)

    def _gz(zp: str) -> zipfile.ZipFile:
        return zcache.setdefault(zp, zipfile.ZipFile(zp, 'r'))

    for bi, (zp, nm) in enumerate(bcbt_val_items):
        smp = _prepare_bcbt_sample(_gz(zp).read(nm), np.random.default_rng(7000 + bi), is_train=False, max_pts=40000)
        with _autocast_ctx(device):
            out = student.forward_batch(
                [torch.from_numpy(smp['xyz']).to(device)],
                [torch.from_numpy(smp['phys']).to(device)],
                [torch.from_numpy(smp['flags']).to(device)],
                [ap_zero],
                [0.0],
                fixed_zero_origin=True,
            )
        p10 = F.softmax(out['sem10_logits'].float(), dim=-1).cpu().numpy()
        p_sp = F.softmax(out['species_logits'].float(), dim=-1).cpu().numpy()
        p_db = out['dbh_cm_pt'].float().cpu().numpy()
        p_cr = out['crown_eq_diam_m_pt'].float().cpu().numpy()
        mt = smp['m_tree']
        if mt.any():
            if smp['sp_cls'] in (0, 1):
                pr, gt = int(np.argmax(p_sp[mt].mean(axis=0))), int(smp['sp_cls'])
                if pr == gt:
                    b_sp_tp[gt] += 1
                else:
                    b_sp_fp[pr] += 1
                    b_sp_fn[gt] += 1
            if smp['field_dbh_cm'] is not None:
                b_dbh_e.append(float(np.median(p_db[mt])) - float(smp['field_dbh_cm']))
            if smp['crown_ref_m'] is not None:
                b_cr_e.append(float(np.median(p_cr[mt])) - float(smp['crown_ref_m']))
        if smp['is_spire_pt'].any():
            spire_ps.append(float(p10[smp['is_spire_pt'], 4:10].sum(axis=1).mean()))

    for oi, (zp, nm) in enumerate(omni_val_items):
        trecs = trait_map.get(f'{Path(zp).name}::{nm}', [])
        smp = _prepare_omni_or_struct_sample(_gz(zp).read(nm), trecs, np.random.default_rng(8000 + oi), is_train=False, max_pts=40000)
        with _autocast_ctx(device):
            out = student.forward_batch(
                [torch.from_numpy(smp['xyz']).to(device)],
                [torch.from_numpy(smp['phys']).to(device)],
                [torch.from_numpy(smp['flags']).to(device)],
                [ap_zero],
                [0.0],
                fixed_zero_origin=True,
            )
        prs = out['sem10_logits'].float().argmax(dim=-1).cpu().numpy()
        sem = smp['sem']
        if smp['has_gnd'] == 1 and smp['has_wl'] == 1:
            pr4 = np.where((prs >= 0) & (prs <= 3), prs, 2)
            for c in (0, 1, 2, 3):
                gc, pc = (sem == c), (pr4 == c)
                tp_wl[c] += int((gc & pc).sum())
                fp_wl[c] += int((~gc & pc).sum())
                fn_wl[c] += int((gc & ~pc).sum())
        p_sp = F.softmax(out['species_logits'].float(), dim=-1).cpu().numpy()
        p_db = out['dbh_cm_pt'].float().cpu().numpy()
        p_cr = out['crown_eq_diam_m_pt'].float().cpu().numpy()
        by_iid = {int(t['inst_id']): t for t in trecs}
        for iid in np.unique(smp['inst']):
            iid_i = int(iid)
            if iid_i <= 0 or iid_i not in by_iid:
                continue
            mt = (smp['inst'] == iid_i) & np.isin(sem, (1, 2, UNSPLIT_TREE_SEM_V14))
            if int(mt.sum()) < 15:
                continue
            tr = by_iid[iid_i]
            if tr.get('species_cls') in (0, 1):
                pr, gt = int(np.argmax(p_sp[mt].mean(axis=0))), int(tr['species_cls'])
                if pr == gt:
                    o_sp_tp[gt] += 1
                else:
                    o_sp_fp[pr] += 1
                    o_sp_fn[gt] += 1
            dv = tr.get('dbh_cm')
            if tr.get('dbh_valid') == 1 and dv is not None and 4.0 <= float(dv) <= 550.0:
                o_dbh_e.append(float(np.median(p_db[mt])) - float(dv))
            cd = tr.get('crown_eq_diam_m')
            if cd is not None and 1.0 <= float(cd) <= 45.0:
                o_cr_e.append(float(np.median(p_cr[mt])) - float(cd))

    for si, (zp, nm) in enumerate(struct_val_items):
        inj = si < 16 and '_st_' not in nm and 'usgs' not in nm and 'ign' not in nm and 'vlm' not in nm
        smp = _prepare_omni_or_struct_sample(_gz(zp).read(nm), [], np.random.default_rng(9000 + si), is_train=False, max_pts=40000, force_synth_struct=inj)
        with _autocast_ctx(device):
            out = student.forward_batch(
                [torch.from_numpy(smp['xyz']).to(device)],
                [torch.from_numpy(smp['phys']).to(device)],
                [torch.from_numpy(smp['flags']).to(device)],
                [ap_zero],
                [0.0],
                fixed_zero_origin=True,
            )
        pr = out['sem10_logits'].float().argmax(dim=-1).cpu().numpy()
        sem = smp['sem']
        ok_ev = np.isin(sem, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, UNSPLIT_TREE_SEM_V14))
        gt_s = np.isin(sem, (4, 5, 6, 7, 8, 9))
        pr_s = np.isin(pr, (4, 5, 6, 7, 8, 9))
        st_tp += int((gt_s & pr_s & ok_ev).sum())
        st_fp += int((~gt_s & pr_s & ok_ev).sum())
        st_fn += int((gt_s & ~pr_s & ok_ev).sum())

    for zf in zcache.values():
        zf.close()

    def _sp_metrics(tp, fp, fn):
        f1 = [2.0 * tp[c] / max(2.0 * tp[c] + fp[c] + fn[c], 1.0) for c in (0, 1)]
        acc = (tp[0] + tp[1]) / max(sum(tp) + sum(fn), 1)
        return round(0.5 * (f1[0] + f1[1]), 4), round(acc, 4), round(f1[0], 4), round(f1[1], 4)

    bf1, bacc, bf0, bf1b = _sp_metrics(b_sp_tp, b_sp_fp, b_sp_fn)
    of1, oacc, of0, of1b = _sp_metrics(o_sp_tp, o_sp_fp, o_sp_fn)
    comb_tp = [b_sp_tp[0] + o_sp_tp[0], b_sp_tp[1] + o_sp_tp[1]]
    comb_fp = [b_sp_fp[0] + o_sp_fp[0], b_sp_fp[1] + o_sp_fp[1]]
    comb_fn = [b_sp_fn[0] + o_sp_fn[0], b_sp_fn[1] + o_sp_fn[1]]
    cf1, cacc, _, _ = _sp_metrics(comb_tp, comb_fp, comb_fn)
    ious_4 = [tp_wl[c] / max(tp_wl[c] + fp_wl[c] + fn_wl[c], 1) for c in (0, 1, 2, 3)]
    st_f1 = (2.0 * st_tp) / max(2.0 * st_tp + st_fp + st_fn, 1)

    return {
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
        'bcbt_dbh_mae_cm': round(float(np.mean(np.abs(b_dbh_e))) if b_dbh_e else 99.0, 2),
        'omni_dbh_mae_cm': round(float(np.mean(np.abs(o_dbh_e))) if o_dbh_e else 99.0, 2),
        'bcbt_crown_diam_mae_m': round(float(np.mean(np.abs(b_cr_e))) if b_cr_e else 99.0, 2),
        'omni_crown_diam_mae_m': round(float(np.mean(np.abs(o_cr_e))) if o_cr_e else 99.0, 2),
        'bcbt_spire_p_struct_mean': round(float(np.mean(spire_ps)) if spire_ps else 0.0, 4),
        'val_ground_iou': round(ious_4[0], 4),
        'val_wood_iou': round(ious_4[1], 4),
        'val_leaf_iou': round(ious_4[2], 4),
        'val_sem_miou': round(float(np.mean(ious_4)), 4),
        'val_struct_f1': round(st_f1, 4),
    }


def _export_and_verify_onnx(
    student_cpu: SylvaOmniLiteV15,
    sample_dicts: list[dict[str, Any]],
    onnx_fp32_p: Path,
    onnx_int8_p: Path,
) -> dict[str, Any]:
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

    int8_ok = False
    try:
        quantize_dynamic(
            model_input=str(onnx_fp32_p),
            model_output=str(onnx_int8_p),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=['MatMul'],
        )
        sess_i8 = ort.InferenceSession(str(onnx_int8_p), providers=['CPUExecutionProvider'])
        int8_ok = True
    except Exception as exc:
        print(f'[ONNX INT8 quant warn] {exc}', flush=True)
        sess_i8 = None

    runner_fp32 = SylvaOmniLiteV15OnnxRunner(onnx_path=onnx_fp32_p, providers=['CPUExecutionProvider'])
    assert runner_fp32.has_v3_traits is True
    runner_i8 = SylvaOmniLiteV15OnnxRunner(onnx_path=onnx_int8_p, providers=['CPUExecutionProvider']) if int8_ok else None

    diffs_sem, diffs_sp, diffs_dbh, i8_sem_agree, i8_sp_agree = [], [], [], [], []
    for sk in sample_dicts[:5]:
        pt_t = torch.from_numpy(sk['xyz'])
        ph_t = torch.from_numpy(sk['phys'])
        fl_t = torch.from_numpy(sk['flags'])
        ap_t = torch.from_numpy(sk['apex_prompt'])
        with torch.no_grad():
            ref = student_cpu.forward_batch([pt_t], [ph_t], [fl_t], [ap_t], [sk['has_prompt']], fixed_zero_origin=True)
        ofp = runner_fp32.predict_crop(sk['xyz'], sk['phys'], sk['flags'], apex_xyz=sk['apex_prompt'], has_prompt=sk['has_prompt'], tta_folds=1)
        ref_sem_p = F.softmax(ref['sem10_logits'], dim=-1).numpy()
        ref_sp_p = F.softmax(ref['species_logits'], dim=-1).numpy()
        diffs_sem.append(float(np.max(np.abs(ofp['sem10_probs'] - ref_sem_p))))
        diffs_sp.append(float(np.max(np.abs(ofp['species_probs'] - ref_sp_p))))
        diffs_dbh.append(float(np.max(np.abs(ofp['dbh_cm_pt'] - ref['dbh_cm_pt'].numpy()))))
        if runner_i8 is not None and sess_i8 is not None:
            oi8 = runner_i8.predict_crop(sk['xyz'], sk['phys'], sk['flags'], apex_xyz=sk['apex_prompt'], has_prompt=sk['has_prompt'], tta_folds=1)
            i8_sem_agree.append(float(np.mean(np.argmax(oi8['sem10_probs'], axis=-1) == np.argmax(ofp['sem10_probs'], axis=-1))))
            i8_sp_agree.append(float(np.mean(np.argmax(oi8['species_probs'], axis=-1) == np.argmax(ofp['species_probs'], axis=-1))))

    return {
        'fp32_bytes': int(onnx_fp32_p.stat().st_size),
        'int8_bytes': int(onnx_int8_p.stat().st_size) if int8_ok and onnx_int8_p.exists() else 0,
        'int8_ok': int8_ok,
        'max_diff_sem10_prob': round(max(diffs_sem), 6),
        'max_diff_species_prob': round(max(diffs_sp), 6),
        'max_diff_dbh_cm': round(max(diffs_dbh), 5),
        'int8_sem_agree': round(float(np.mean(i8_sem_agree)) if i8_sem_agree else 0.0, 4),
        'int8_species_agree': round(float(np.mean(i8_sp_agree)) if i8_sp_agree else 0.0, 4),
    }


def run_smoke_test() -> None:
    """Zero-cost CPU smoke verification of Stage 1/2 distill backward passes, empty-trait guard, adapter, & wrapper."""
    torch.manual_seed(15)
    rng = np.random.default_rng(15)
    device = torch.device('cpu')

    teacher = SylvaOmniFullV15(v0=0.05, n_blind_queries=256, use_spconv=False, patch_size=1024).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = SylvaOmniLiteV15(v0=0.05)
    wres = _init_student_from_teacher(student, teacher, None)
    assert wres['missing_core_keys'] == [] and wres['unexpected_keys'] == [], wres

    # Set live-gradient bias on synthetic teacher copy for smoke verification
    with torch.no_grad():
        teacher.trait_head.pt_dbh_head[-1].bias.data[0] = 3.5
        student.trait_head.pt_dbh_head[-1].bias.data[0] = 3.5

    n = 128
    xyz0 = np.column_stack((rng.uniform(0, 12, n), rng.uniform(0, 12, n), rng.uniform(0, 28, n))).astype(np.float32)
    rn0, nr0, ip0 = np.ones(n, np.float32), np.ones(n, np.float32), np.full(n, 0.4, np.float32)

    buf_omni = io.BytesIO()
    sem0 = np.where(xyz0[:, 2] < 2.0, 0, np.where(np.arange(n) % 4 == 0, 1, 2)).astype(np.int64)
    inst0 = np.where(sem0 > 0, 11, -1).astype(np.int64)
    np.savez_compressed(
        buf_omni, xyz=xyz0, sem=sem0, inst=inst0, ret_num=rn0, num_ret=nr0, inten_pct=ip0,
        attr_flags=np.array([1.0, 1.0], np.float32), has_ground_gt=np.array(1), has_wood_leaf_gt=np.array(1),
        has_inst_gt=np.array(1), has_struct_gt=np.array(0),
        tree_ids=np.array([11]), tree_bases=np.array([[6.0, 6.0, 0.5]]), tree_apices=np.array([[6.0, 6.0, 28.0]]),
    )
    s_omni = _prepare_omni_or_struct_sample(
        buf_omni.getvalue(),
        [{'inst_id': 11, 'species_cls': 0, 'dbh_cm': 48.0, 'dbh_valid': 1, 'crown_eq_diam_m': 7.5, 'crown_area_m2': 44.0}],
        np.random.default_rng(1), is_train=True, max_pts=n,
    )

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

    # Stage 1 forward + backward
    for p in student.core.parameters():
        p.requires_grad_(False)
    for p in student.trait_head.parameters():
        p.requires_grad_(True)
    student.core.eval()
    student.trait_head.train()
    l1, st1 = _compute_distill_losses(student, teacher, None, batch, device, stage1_only=True)
    assert l1.requires_grad
    l1.backward()
    for nm_p, prm in student.trait_head.named_parameters():
        assert prm.grad is not None and torch.isfinite(prm.grad).all() and float(prm.grad.abs().max()) > 0.0, nm_p
    student.zero_grad(set_to_none=True)

    # Stage 1 empty-trait struct-only guard
    buf_e = io.BytesIO()
    np.savez_compressed(
        buf_e, xyz=xyz0, sem=np.full(n, 4, np.int64), inst=np.full(n, -1, np.int64),
        ret_num=rn0, num_ret=nr0, inten_pct=ip0, attr_flags=np.array([1.0, 1.0], np.float32),
        has_ground_gt=np.array(0), has_wood_leaf_gt=np.array(0), has_inst_gt=np.array(0), has_struct_gt=np.array(1),
    )
    s_empty = _prepare_omni_or_struct_sample(buf_e.getvalue(), [], np.random.default_rng(3), is_train=True, max_pts=n)
    l_empty, _ = _compute_distill_losses(student, teacher, None, [s_empty], device, stage1_only=True)
    assert l_empty.requires_grad is False

    # Stage 2 full distill forward + backward
    for p in student.parameters():
        p.requires_grad_(True)
    student.train()
    l2, st2 = _compute_distill_losses(student, teacher, None, batch, device, stage1_only=False)
    assert l2.requires_grad
    l2.backward()
    assert all(math.isfinite(v) for v in st2.values())
    core_grads = [float(p.grad.abs().max()) for p in student.core.parameters() if p.grad is not None]
    assert core_grads and max(core_grads) > 0.0
    student.zero_grad(set_to_none=True)

    # Check _LiteEvalAdapter + SylvaOmniLiteOnnxWrapperV15 14-tuple parity
    student.eval()
    adp = _LiteEvalAdapter(student)
    with torch.no_grad():
        ao = adp.forward_batch(
            [torch.from_numpy(s_bcbt['xyz'])], [torch.from_numpy(s_bcbt['phys'])],
            [torch.from_numpy(s_bcbt['flags'])], [torch.zeros(3)], [0.0], run_panoptic_decoder=False,
        )
    assert 'sem10_logits' in ao and 'species_logits' in ao

    wrapper = SylvaOmniLiteOnnxWrapperV15(student).eval()
    _, out_names, _ = onnx_io_names_v15()
    ex_args = build_onnx_static_inputs_v14(
        torch.from_numpy(s_bcbt['xyz']), torch.from_numpy(s_bcbt['phys']),
        torch.from_numpy(s_bcbt['flags']), torch.from_numpy(s_bcbt['apex_prompt']), s_bcbt['has_prompt'], v0=0.05,
    )
    with torch.no_grad():
        wo = wrapper(*ex_args)
    assert len(wo) == len(out_names) == 14
    print(f'[DISTILL SMOKE_TEST PASSED] Stage1={st1} | Stage2={st2}')


def run_distill(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download
    from hf_eval_bakeoffs_v14 import eval_fake_tree_torture_v14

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
            'ckpts/sylva_omni_base_v15.pt',
            'ckpts/cliff_adapter_v14.pt',
            'ckpts/sylva_omni_lite_v14.pt',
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

    struct_tr, struct_va = [], []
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
    with zipfile.ZipFile(data_root / 'v3_datasets' / 'bcbt_v3_train.zip', 'r') as zf:
        for nm in sorted(zf.namelist()):
            if not nm.endswith('.npz'):
                continue
            with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                wb = 1.8 if int(d['is_emergent_giant'].item()) == 1 else (1.2 if int(d['species_cls'].item()) == 1 else 1.0)
            bcbt_tr.append((str(data_root / 'v3_datasets' / 'bcbt_v3_train.zip'), nm))
            bcbt_tr_w.append(wb)
    with zipfile.ZipFile(data_root / 'v3_datasets' / 'bcbt_v3_val.zip', 'r') as zf:
        bcbt_va = [(str(data_root / 'v3_datasets' / 'bcbt_v3_val.zip'), nm) for nm in sorted(zf.namelist()) if nm.endswith('.npz')]

    # Stratified omni validation across all groups (conifers + broadleaves + dense)
    rng_v = random.Random(SEED)
    omni_val_sub: list[tuple[str, str]] = list(omni_va_by_grp['forinst_v1'])
    for g in ('treescan10k', 'cherlet_tls', 'other_forest', 'lautx'):
        lst = list(omni_va_by_grp[g])
        rng_v.shuffle(lst)
        omni_val_sub.extend(lst[:15])
    struct_val_sub = list(omni_val_sub[:16]) + list(struct_va)[:24]

    # Build Stage 1 (trait-only balanced) & Stage 2 (full group-balanced distill) samplers
    items: list[tuple[str, str, str]] = []
    weights_s1: list[float] = []
    weights_s2: list[float] = []

    s1_grp_shares = {'treescan10k': 0.25, 'forinst_v1': 0.15, 'lautx': 0.15, 'cherlet_tls': 0.15, 'other_forest': 0.0}
    s2_grp_shares = {'treescan10k': 0.18, 'forinst_v1': 0.10, 'lautx': 0.10, 'cherlet_tls': 0.10, 'other_forest': 0.14}

    for grp, members in omni_tr_by_grp.items():
        if not members:
            continue
        elig = [_has_valid_traits(trait_map.get(f'{Path(zp).name}::{nm}', [])) for zp, nm in members]
        n_elig = max(sum(1 for e in elig if e), 1)
        sh1, sh2 = s1_grp_shares[grp], s2_grp_shares[grp]
        for (zp, nm), ok_tr in zip(members, elig):
            items.append(('omni', zp, nm))
            weights_s1.append((sh1 / n_elig) if ok_tr else 0.0)
            weights_s2.append(sh2 / len(members))

    bw_sum = max(sum(bcbt_tr_w), 1.0)
    for (zp, nm), wb in zip(bcbt_tr, bcbt_tr_w):
        items.append(('bcbt', zp, nm))
        weights_s1.append(0.30 * (wb / bw_sum))
        weights_s2.append(0.20 * (wb / bw_sum))

    for zp, nm in struct_tr:
        items.append(('struct', zp, nm))
        weights_s1.append(0.0)
        weights_s2.append(0.18 / max(len(struct_tr), 1))

    w_s1 = torch.tensor(weights_s1, dtype=torch.double)
    w_s1 = w_s1 / w_s1.sum()
    w_s2 = torch.tensor(weights_s2, dtype=torch.double)
    w_s2 = w_s2 / w_s2.sum()
    grp_counts = {g: len(v) for g, v in omni_tr_by_grp.items()}
    print(f'[Distill V15 Data] grp_counts={grp_counts} bcbt_tr={len(bcbt_tr)} struct_tr={len(struct_tr)} | omni_val={len(omni_val_sub)} bcbt_va={len(bcbt_va)}', flush=True)

    class _DistillDS(Dataset):
        def __init__(self):
            self._zcache: dict[str, zipfile.ZipFile] = {}
            self._cnt = 0

        def __len__(self) -> int:
            return len(items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            self._cnt += 1
            seed = (int(torch.initial_seed() % (2 ** 31)) + idx * 1000003 + self._cnt * 7919) % (2 ** 31 - 1)
            dom, zp, nm = items[idx]
            zf = self._zcache.setdefault(zp, zipfile.ZipFile(zp, 'r'))
            raw = zf.read(nm)
            r = np.random.default_rng(seed)
            if dom == 'bcbt':
                return _prepare_bcbt_sample(raw, r, is_train=True, max_pts=40000)
            trecs = trait_map.get(f'{Path(zp).name}::{nm}', [])
            return _prepare_omni_or_struct_sample(raw, trecs, r, is_train=True, max_pts=40000)

    ds = _DistillDS()
    loader_s1 = DataLoader(ds, batch_size=4, sampler=WeightedRandomSampler(w_s1, args.epoch_samples, replacement=True), num_workers=6, collate_fn=lambda b: b, pin_memory=True, persistent_workers=True, drop_last=True)
    loader_s2 = DataLoader(ds, batch_size=4, sampler=WeightedRandomSampler(w_s2, args.epoch_samples, replacement=True), num_workers=6, collate_fn=lambda b: b, pin_memory=True, persistent_workers=True, drop_last=True)

    teacher = SylvaOmniFullV15(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device).eval()
    ck_t = torch.load(str(data_root / 'ckpts' / 'sylva_omni_base_v15.pt'), map_location='cpu', weights_only=False)
    teacher.load_state_dict(ck_t['model'] if isinstance(ck_t, dict) and 'model' in ck_t else ck_t, strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_struct_f1 = float((ck_t.get('metrics') or {}).get('val_struct_f1', 0.92)) if isinstance(ck_t, dict) else 0.92

    cliff_ad = CliffAdapterV14(in_hidden_dim=128, d1_dim=64, pt_in_dim=31).to(device).eval()
    cliff_ad.load_state_dict(torch.load(str(data_root / 'ckpts' / 'cliff_adapter_v14.pt'), map_location='cpu', weights_only=False)['model'], strict=True)
    for p in cliff_ad.parameters():
        p.requires_grad_(False)

    student = SylvaOmniLiteV15(v0=0.05).to(device)
    _init_student_from_teacher(student, teacher, data_root / 'ckpts' / 'sylva_omni_lite_v14.pt')

    t_wall0 = time.perf_counter()
    base_metrics = _validate_student(student, bcbt_va, omni_val_sub, struct_val_sub, trait_map, device)
    print(f'[Student Ep 0 Warmstart] teacher_struct_f1={t_struct_f1:.4f} | {json.dumps(base_metrics)}', flush=True)

    ckpt_dir = Path('/tmp/v15_distill_ckpts')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_p = ckpt_dir / 'sylva_omni_lite_v15.pt'
    best_score, best_metrics, best_ep = -1e9, dict(base_metrics), 0
    history = [{'epoch': 0, **base_metrics}]

    accum = 2
    stage1_ep = 2
    stage2_ep = max(1, args.epochs - stage1_ep)
    steps_per_ep = max(1, (len(loader_s2) + accum - 1) // accum)

    for p in student.core.parameters():
        p.requires_grad_(False)
    for p in student.trait_head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(student.trait_head.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, stage2_ep * steps_per_ep), eta_min=5e-6)

    for ep in range(1, args.epochs + 1):
        elapsed_usd = args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0)
        if elapsed_usd >= args.max_budget_usd - 0.80:
            print(f'[Distill Budget Stop] Stopping before epoch {ep} at ${elapsed_usd:.2f}', flush=True)
            break

        is_st1 = ep <= stage1_ep
        if ep == stage1_ep + 1:
            for p in student.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW([
                {'params': student.core.parameters(), 'lr': 6.0e-5, 'weight_decay': 2e-2},
                {'params': student.trait_head.parameters(), 'lr': 4.0e-4, 'weight_decay': 1e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, stage2_ep * steps_per_ep), eta_min=5e-6)
            print(f'[Distill Stage 2 Unfreeze] epoch {ep} | core lr=6e-5, trait lr=4e-4', flush=True)

        if is_st1:
            student.core.eval()
            student.trait_head.train()
            active_loader = loader_s1
        else:
            student.train()
            active_loader = loader_s2

        ep_t0 = time.perf_counter()
        acc_stats: dict[str, list[float]] = {}
        opt.zero_grad(set_to_none=True)
        accum_count = 0

        for bi, batch in enumerate(active_loader):
            loss, st = _compute_distill_losses(student, teacher, cliff_ad, batch, device, stage1_only=is_st1)
            if not loss.requires_grad or not torch.isfinite(loss):
                continue
            (loss / float(accum)).backward()
            accum_count += 1
            for k, v in st.items():
                acc_stats.setdefault(k, []).append(v)
            if accum_count >= accum or ((bi + 1) == len(active_loader) and accum_count > 0):
                torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                if not is_st1:
                    sched.step()
        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if not is_st1:
                sched.step()

        ep_mean = {k: round(float(np.mean(v)), 4) for k, v in acc_stats.items()}
        usd_now = args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0)
        print(f'[Distill Ep {ep:02d}/{args.epochs} {"S1" if is_st1 else "S2"}] {json.dumps(ep_mean)} ({time.perf_counter()-ep_t0:.1f}s, ${usd_now:.2f})', flush=True)

        if ep in (2, 4, 6, 8) or ep == args.epochs:
            vm = _validate_student(student, bcbt_va, omni_val_sub, struct_val_sub, trait_map, device)
            ok_struct = vm['val_struct_f1'] >= (t_struct_f1 - 0.02)
            score = (
                0.55 * vm['species_macro_f1']
                + 0.45 * vm['bcbt_species_macro_f1']
                - 0.02 * (vm['omni_dbh_mae_cm'] / 15.0)
                - 0.02 * (vm['bcbt_dbh_mae_cm'] / 40.0)
                + 0.25 * vm['val_struct_f1']
            )
            history.append({'epoch': ep, **vm, 'score': round(score, 4), 'ok_struct': ok_struct})
            print(f'[Student Val Ep {ep:02d}] score={score:.4f} ok_struct={ok_struct} | {json.dumps(vm)}', flush=True)
            if ok_struct and score > best_score:
                best_score, best_metrics, best_ep = score, vm, ep
                torch.save({'model': student.state_dict(), 'epoch': ep, 'metrics': vm}, str(best_p))

    if best_p.exists():
        student.load_state_dict(torch.load(str(best_p), map_location='cpu', weights_only=False)['model'], strict=True)
    else:
        torch.save({'model': student.state_dict(), 'epoch': args.epochs, 'metrics': best_metrics}, str(best_p))

    student.eval()
    ft_student = eval_fake_tree_torture_v14(_LiteEvalAdapter(student), data_root, device)

    # CPU ONNX FP32 + INT8 export & parity check
    sample_dicts = []
    with zipfile.ZipFile(bcbt_va[0][0], 'r') as zf:
        for _, nm in bcbt_va[:5]:
            sample_dicts.append(_prepare_bcbt_sample(zf.read(nm), np.random.default_rng(999), is_train=False, max_pts=40000))
    student_cpu = student.cpu().eval()
    onnx_fp32_p = ckpt_dir / 'sylva_omni_lite_v15.onnx'
    onnx_int8_p = ckpt_dir / 'sylva_omni_lite_v15_int8.onnx'
    onnx_rep = _export_and_verify_onnx(student_cpu, sample_dicts, onnx_fp32_p, onnx_int8_p)

    eval_out = {
        'stage': 'phase_b2b_student_distill_v15',
        'best_epoch': best_ep,
        'best_score': round(best_score, 4),
        'teacher_struct_f1_ref': round(t_struct_f1, 4),
        'student_warmstart_val': base_metrics,
        'student_best_val': best_metrics,
        'history': history,
        'fake_tree_torture_student_v15': {k: v for k, v in ft_student.items() if k != 'confusion_matrix_10x10'},
        'onnx_export': onnx_rep,
        'elapsed_s': round(time.perf_counter() - t_wall0, 1),
        'gpu_usd_est': round(args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0), 4),
    }

    eval_p = ckpt_dir / 'b2_distill_eval.json'
    eval_p.write_text(json.dumps(eval_out, indent=2), encoding='utf-8')

    api = HfApi(token=tok)
    api.upload_file(path_or_fileobj=str(best_p), path_in_repo='ckpts/sylva_omni_lite_v15.pt', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2 student ckpt sylva_omni_lite_v15.pt')
    api.upload_file(path_or_fileobj=str(onnx_fp32_p), path_in_repo='ckpts/sylva_omni_lite_v15.onnx', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2 student FP32 ONNX')
    if onnx_rep.get('int8_ok') and onnx_int8_p.exists():
        api.upload_file(path_or_fileobj=str(onnx_int8_p), path_in_repo='ckpts/sylva_omni_lite_v15_int8.onnx', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2 student INT8 ONNX')
    api.upload_file(path_or_fileobj=str(eval_p), path_in_repo='outputs_v15/b2_distill_eval.json', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2 student distill eval JSON')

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
        run_distill(args)


if __name__ == '__main__':
    main()
