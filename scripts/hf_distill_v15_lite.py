#!/usr/bin/env python3
"""Phase B2b-2: Frozen-core multi-scale distillation & opset-17 FP32/INT8 ONNX export for SylvaOmniLiteV15."""

from __future__ import annotations

import argparse
import gzip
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
            freeze_core_no_grad=True,
        )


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


def _compute_trait_distill_loss(
    student: SylvaOmniLiteV15,
    teacher_v15: SylvaOmniFullV15,
    batch: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    pts_g = [torch.from_numpy(s['xyz']).to(device, non_blocking=True) for s in batch]
    ph_g = [torch.from_numpy(s['phys']).to(device, non_blocking=True) for s in batch]
    fl_g = [torch.from_numpy(s['flags']).to(device, non_blocking=True) for s in batch]
    ap_g = [torch.from_numpy(s['apex_prompt']).to(device, non_blocking=True) for s in batch]
    hp_g = [s['has_prompt'] for s in batch]

    with torch.no_grad(), _autocast_ctx(device):
        tout15 = teacher_v15.forward_batch(pts_g, ph_g, fl_g, ap_g, hp_g, run_panoptic_decoder=False)
        t_sp15 = tout15['species_logits'].float().detach()
        t_dbh15 = tout15['dbh_cm_pt'].float().detach()
        t_cr15 = tout15['crown_eq_diam_m_pt'].float().detach()
        t_sqa15 = tout15['crown_pred'][:, 1].float().detach()

    student.core.eval()
    student.trait_head.train()
    with _autocast_ctx(device):
        sout = student.forward_batch(
            pts_g, ph_g, fl_g, ap_g, hp_g, fixed_zero_origin=True, freeze_core_no_grad=True,
        )

    z_zero = sout['species_logits'].new_zeros(())
    sp_logits_s = sout['species_logits'].float()
    dbh_cm_s = sout['dbh_cm_pt'].float()
    dbh_sig_s = sout['dbh_sigma_cm_pt'].float()
    cr_diam_s = sout['crown_eq_diam_m_pt'].float()
    cr_sqa_s = sout['crown_pred'][:, 1].float()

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

    sem_cat = torch.cat([torch.from_numpy(s['sem']).to(device) for s in batch])
    m_tree_kd = (sem_cat == 1) | (sem_cat == 2) | (sem_cat == UNSPLIT_TREE_SEM_V14) | m_sp | m_db | m_cr
    if m_tree_kd.any():
        T = 2.0
        p_sp_t = F.softmax(t_sp15[m_tree_kd] / T, dim=-1)
        lp_sp_s = F.log_softmax(sp_logits_s[m_tree_kd] / T, dim=-1)
        l_sp_kl = -(p_sp_t * lp_sp_s).sum(dim=-1).mean() * (T * T)
        l_dbh_kd = F.smooth_l1_loss(
            torch.log(dbh_cm_s[m_tree_kd].clamp_min(2.0)),
            torch.log(t_dbh15[m_tree_kd].clamp_min(2.0)),
            beta=0.12,
        )
        l_cr_kd = (
            F.smooth_l1_loss(cr_diam_s[m_tree_kd], t_cr15[m_tree_kd], beta=1.0)
            + 0.5 * F.smooth_l1_loss(cr_sqa_s[m_tree_kd], t_sqa15[m_tree_kd], beta=1.0)
        )
    else:
        l_sp_kl = z_zero
        l_dbh_kd = z_zero
        l_cr_kd = z_zero

    loss = (
        1.00 * l_sp_gt
        + 0.50 * l_sp_kl
        + 0.55 * l_dbh_gt
        + 0.25 * l_dbh_kd
        + 0.40 * l_cr_gt
        + 0.20 * l_cr_kd
    )
    stats = {
        'total': float(loss.detach().item()),
        'sp_gt': float(l_sp_gt.detach().item()),
        'sp_kl': float(l_sp_kl.detach().item()),
        'dbh_gt': float(l_dbh_gt.detach().item()),
        'dbh_kd': float(l_dbh_kd.detach().item()),
        'cr_gt': float(l_cr_gt.detach().item()),
        'cr_kd': float(l_cr_kd.detach().item()),
    }
    return loss, stats


@torch.no_grad()
def _validate_student(
    student: SylvaOmniLiteV15,
    bcbt_val_items: list[tuple[str, str]],
    omni_val_items: list[tuple[str, str]],
    trait_map: dict[str, list[dict[str, Any]]],
    device: torch.device,
) -> dict[str, Any]:
    student.eval()
    zcache: dict[str, zipfile.ZipFile] = {}
    b_sp_tp, b_sp_fp, b_sp_fn = [0, 0], [0, 0], [0, 0]
    o_sp_tp, o_sp_fp, o_sp_fn = [0, 0], [0, 0], [0, 0]
    b_dbh_e, o_dbh_e, b_cr_e, o_cr_e, spire_ps = [], [], [], [], []
    tp_wl, fp_wl, fn_wl = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    ap_zero = torch.zeros(3, device=device)

    def _gz(zp: str) -> zipfile.ZipFile:
        return zcache.setdefault(zp, zipfile.ZipFile(zp, 'r'))

    for bi, (zp, nm) in enumerate(bcbt_val_items):
        smp = _prepare_bcbt_sample(_gz(zp).read(nm), np.random.default_rng(7000 + bi), is_train=False, max_pts=32000)
        with _autocast_ctx(device):
            out = student.forward_batch(
                [torch.from_numpy(smp['xyz']).to(device)],
                [torch.from_numpy(smp['phys']).to(device)],
                [torch.from_numpy(smp['flags']).to(device)],
                [ap_zero],
                [0.0],
                fixed_zero_origin=True,
                freeze_core_no_grad=True,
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
        smp = _prepare_omni_or_struct_sample(_gz(zp).read(nm), trecs, np.random.default_rng(8000 + oi), is_train=False, max_pts=32000)
        with _autocast_ctx(device):
            out = student.forward_batch(
                [torch.from_numpy(smp['xyz']).to(device)],
                [torch.from_numpy(smp['phys']).to(device)],
                [torch.from_numpy(smp['flags']).to(device)],
                [ap_zero],
                [0.0],
                fixed_zero_origin=True,
                freeze_core_no_grad=True,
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
        'val_struct_f1_frozen': True,
    }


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
    diffs_sem_prob_pt: list[float] = []
    diffs_sp_prob_pt: list[float] = []
    diffs_dbh_pt: list[float] = []
    diffs_dbh_c99: list[float] = []
    diffs_crown_pt: list[float] = []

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
        ref_tensors = (
            (0, ref['sem10_logits'].numpy()),
            (1, ref['inst_logit'].numpy()),
            (5, ref['stem_xy'].numpy()),
            (7, ref['base_xy'].numpy()),
            (9, ref['apex_xyz'].numpy()),
            (11, ref['species_logits'].numpy()),
            (13, ref['crown_pred'].numpy()),
        )

        def _norm_diff(ort_out: list[np.ndarray]) -> float:
            d_core = max(float(np.max(np.abs(ort_out[oi] - rv))) for oi, rv in ref_tensors)
            d_log = float(np.max(np.abs(np.log(np.maximum(ort_out[12][:, 0], 1.0)) - ref_log_dbh)))
            d_sig = float(np.max(np.abs(ort_out[12][:, 1] / 80.0 - ref_sig_scaled)))
            return max(d_core, d_log, d_sig)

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
        diffs_dbh_pt.append(float(np.max(np.abs(ort_pt[12][:, 0] - ref['dbh_cm_pt'].numpy()))))
        diffs_dbh_c99.append(float(np.max(np.abs(ort_c99[12][:, 0] - ref['dbh_cm_pt'].numpy()))))
        diffs_crown_pt.append(float(np.max(np.abs(ort_pt[13][:, 0] - ref['crown_eq_diam_m_pt'].numpy()))))

    onnx_int8_raw_p = onnx_int8_p.with_name(f'{onnx_int8_p.stem}.raw{onnx_int8_p.suffix}')
    int8_ok = False
    qdq_einsum_tensors = 0
    sess_i8 = None
    int8_raw_bytes = 0
    i8_sem_agree: list[float] = []
    i8_sp_agree: list[float] = []
    i8_dbh_mae: list[float] = []

    def _eval_i8_session(sess_cand: ort.InferenceSession) -> tuple[list[float], list[float], list[float]]:
        sa, spa, dm = [], [], []
        for feed_c99, ort_c99 in val_c99_feeds:
            oi8 = sess_cand.run(None, feed_c99)
            sa.append(float(np.mean(np.argmax(oi8[0], axis=-1) == np.argmax(ort_c99[0], axis=-1))))
            spa.append(float(np.mean(np.argmax(oi8[11], axis=-1) == np.argmax(ort_c99[11], axis=-1))))
            dm.append(float(np.mean(np.abs(oi8[12][:, 0] - ort_c99[12][:, 0]))))
        return sa, spa, dm

    try:
        quantize_dynamic(
            model_input=str(onnx_fp32_p),
            model_output=str(onnx_int8_raw_p),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=['MatMul', 'Gemm'],
        )
        int8_raw_bytes = int(onnx_int8_raw_p.stat().st_size)

        used_qdq = False
        try:
            q_cnt = _quantize_einsum_weights_qdq(onnx_int8_raw_p, onnx_int8_p)
            sess_qdq = ort.InferenceSession(str(onnx_int8_p), providers=['CPUExecutionProvider'])
            sa_q, spa_q, dm_q = _eval_i8_session(sess_qdq)
            if float(np.mean(sa_q)) >= 0.96 and float(np.mean(spa_q)) >= 0.96:
                sess_i8 = sess_qdq
                qdq_einsum_tensors = int(q_cnt)
                i8_sem_agree, i8_sp_agree, i8_dbh_mae = sa_q, spa_q, dm_q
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
            i8_sem_agree, i8_sp_agree, i8_dbh_mae = _eval_i8_session(sess_i8)
            qdq_einsum_tensors = 0
            int8_ok = True
    except Exception as exc:
        print(f'[ONNX INT8 quant warn] {exc}', flush=True)
        sess_i8 = None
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

    rep = {
        'fp32_bytes': fp32_bytes,
        'int8_bytes': int8_bytes,
        'int8_raw_bytes': int8_raw_bytes,
        'qdq_einsum_tensors': int(qdq_einsum_tensors),
        'int8_ok': int8_ok,
        'max_diff_pt': round(max_diff_pt, 7),
        'max_diff_c99': round(max_diff_c99, 7),
        'max_diff_sem10_prob_pt': round(max(diffs_sem_prob_pt), 7),
        'max_diff_species_prob_pt': round(max(diffs_sp_prob_pt), 7),
        'max_diff_dbh_cm_pt': round(max(diffs_dbh_pt), 6),
        'max_diff_dbh_cm_c99': round(max(diffs_dbh_c99), 6),
        'max_diff_crown_diam_m_pt': round(max(diffs_crown_pt), 6),
        'int8_sem_agree': round(float(np.mean(i8_sem_agree)) if i8_sem_agree else 0.0, 4),
        'int8_species_agree': round(float(np.mean(i8_sp_agree)) if i8_sp_agree else 0.0, 4),
        'int8_dbh_mae_diff_cm': round(float(np.mean(i8_dbh_mae)) if i8_dbh_mae else 0.0, 4),
    }
    print(f'[ONNX Export v15] {json.dumps(rep)}', flush=True)
    assert fp32_bytes <= 35_500_000, f'FP32 ONNX too large: {fp32_bytes}'
    assert max_diff_pt < 1e-4, f'PyTorch vs ORT FP32 parity failed: {max_diff_pt}'
    assert max_diff_c99 < 5e-3, f'C99 vs ORT FP32 parity failed: {max_diff_c99}'
    return rep


def run_smoke_test() -> None:
    """Zero-cost CPU smoke verification of frozen-core multi-scale gradients, bit-exact core, empty guard & 14-tuple wrapper parity."""
    torch.manual_seed(15)
    rng = np.random.default_rng(15)
    device = torch.device('cpu')

    teacher = SylvaOmniFullV15(v0=0.05, n_blind_queries=256, use_spconv=False, patch_size=1024).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = SylvaOmniLiteV15(v0=0.05)
    wres = _init_student_frozen_core(student, None)
    assert wres['missing_core_keys'] == [] and wres['unexpected_keys'] == [], wres

    with torch.no_grad():
        teacher.trait_head.pt_dbh_head[-1].bias.data[0] = 3.5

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

    # Frozen-core backward + 1 AdamW step
    opt = torch.optim.AdamW(student.trait_head.parameters(), lr=2.0e-3, weight_decay=1e-2)
    loss, st = _compute_trait_distill_loss(student, teacher, batch, device)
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

    # Empty-trait struct-only guard
    buf_e = io.BytesIO()
    np.savez_compressed(
        buf_e, xyz=xyz0, sem=np.full(n, 4, np.int64), inst=np.full(n, -1, np.int64),
        ret_num=rn0, num_ret=nr0, inten_pct=ip0, attr_flags=np.array([1.0, 1.0], np.float32),
        has_ground_gt=np.array(0), has_wood_leaf_gt=np.array(0), has_inst_gt=np.array(0), has_struct_gt=np.array(1),
    )
    s_empty = _prepare_omni_or_struct_sample(buf_e.getvalue(), [], np.random.default_rng(3), is_train=True, max_pts=n)
    l_empty, _ = _compute_trait_distill_loss(student, teacher, [s_empty], device)
    assert l_empty.requires_grad is False

    # _LiteEvalAdapter + SylvaOmniLiteOnnxWrapperV15 14-tuple bit parity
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
            'ckpts/sylva_omni_lite_v14.pt',
            'labeled_omni_v14/*',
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

    rng_v = random.Random(SEED)
    omni_val_sub: list[tuple[str, str]] = list(omni_va_by_grp['forinst_v1'])
    for g in ('treescan10k', 'cherlet_tls', 'other_forest', 'lautx'):
        lst = list(omni_va_by_grp[g])
        rng_v.shuffle(lst)
        omni_val_sub.extend(lst[:15])

    # Trait-balanced sampler across forest datasets + BCBT (zero unlabeled struct crops)
    items: list[tuple[str, str, str]] = []
    weights: list[float] = []
    grp_shares = {'treescan10k': 0.28, 'forinst_v1': 0.20, 'lautx': 0.10, 'cherlet_tls': 0.12, 'other_forest': 0.0}

    for grp, members in omni_tr_by_grp.items():
        if not members:
            continue
        elig = [_has_valid_traits(trait_map.get(f'{Path(zp).name}::{nm}', [])) for zp, nm in members]
        n_elig = max(sum(1 for e in elig if e), 1)
        sh = grp_shares[grp]
        for (zp, nm), ok_tr in zip(members, elig):
            if not ok_tr or sh <= 0.0:
                continue
            items.append(('omni', zp, nm))
            weights.append(sh / n_elig)

    bw_sum = max(sum(bcbt_tr_w), 1.0)
    for (zp, nm), wb in zip(bcbt_tr, bcbt_tr_w):
        items.append(('bcbt', zp, nm))
        weights.append(0.30 * (wb / bw_sum))

    w_tensor = torch.tensor(weights, dtype=torch.double)
    w_tensor = w_tensor / w_tensor.sum()
    grp_counts = {g: len(v) for g, v in omni_tr_by_grp.items()}
    print(
        f'[Distill V15 FrozenCore Data] grp_counts={grp_counts} active_items={len(items)} '
        f'bcbt_tr={len(bcbt_tr)} | omni_val={len(omni_val_sub)} bcbt_va={len(bcbt_va)}',
        flush=True,
    )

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
                return _prepare_bcbt_sample(raw, r, is_train=True, max_pts=32000)
            trecs = trait_map.get(f'{Path(zp).name}::{nm}', [])
            return _prepare_omni_or_struct_sample(raw, trecs, r, is_train=True, max_pts=32000, force_synth_struct=False)

    ds = _DistillDS()
    loader = DataLoader(
        ds,
        batch_size=4,
        sampler=WeightedRandomSampler(w_tensor, args.epoch_samples, replacement=True),
        num_workers=6,
        collate_fn=lambda b: b,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    teacher = SylvaOmniFullV15(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device).eval()
    ck_t = torch.load(str(data_root / 'ckpts' / 'sylva_omni_base_v15.pt'), map_location='cpu', weights_only=False)
    teacher.load_state_dict(ck_t['model'] if isinstance(ck_t, dict) and 'model' in ck_t else ck_t, strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_struct_f1 = float((ck_t.get('metrics') or {}).get('val_struct_f1', 0.9309)) if isinstance(ck_t, dict) else 0.9309

    student = SylvaOmniLiteV15(v0=0.05).to(device)
    _init_student_frozen_core(student, data_root / 'ckpts' / 'sylva_omni_lite_v14.pt')

    t_wall0 = time.perf_counter()
    ckpt_dir = Path('/tmp/v15_distill_ckpts')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_p = ckpt_dir / 'sylva_omni_lite_v15.pt'
    best_score, best_metrics, best_ep = -1e9, {}, 0
    history: list[dict[str, Any]] = []

    accum = 2
    base_lr = 2.0e-3
    min_lr_ratio = 2.0e-5 / base_lr
    opt_steps_per_ep = max(1, math.ceil(len(loader) / accum))
    total_opt_steps = max(10, args.epochs * opt_steps_per_ep)
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    opt = torch.optim.AdamW(student.trait_head.parameters(), lr=base_lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    last_completed_ep = 0
    last_val_ep = 0

    for ep in range(1, args.epochs + 1):
        elapsed_usd = args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0)
        if elapsed_usd >= args.max_budget_usd - 0.38:
            print(f'[Distill Budget Stop] Stopping before epoch {ep} at ${elapsed_usd:.2f}', flush=True)
            break

        student.core.eval()
        student.trait_head.train()
        ep_t0 = time.perf_counter()
        acc_stats: dict[str, list[float]] = {}
        opt.zero_grad(set_to_none=True)
        accum_count = 0

        for bi, batch in enumerate(loader):
            loss, st = _compute_trait_distill_loss(student, teacher, batch, device)
            if not loss.requires_grad or not torch.isfinite(loss):
                continue
            (loss / float(accum)).backward()
            accum_count += 1
            for k, v in st.items():
                acc_stats.setdefault(k, []).append(v)
            if accum_count >= accum or ((bi + 1) == len(loader) and accum_count > 0):
                torch.nn.utils.clip_grad_norm_(student.trait_head.parameters(), 3.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum_count = 0
        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(student.trait_head.parameters(), 3.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        last_completed_ep = ep
        ep_mean = {k: round(float(np.mean(v)), 4) for k, v in acc_stats.items()}
        usd_now = args.hourly_usd * ((time.perf_counter() - t_wall0) / 3600.0)
        print(
            f'[Distill Ep {ep:02d}/{args.epochs} FrozenCore] lr={sched.get_last_lr()[0]:.2e} '
            f'{json.dumps(ep_mean)} ({time.perf_counter()-ep_t0:.1f}s, ${usd_now:.2f})',
            flush=True,
        )

        if ep in (2, 4, 6) or ep == args.epochs:
            vm = _validate_student(student, bcbt_va, omni_val_sub, trait_map, device)
            last_val_ep = ep
            score = (
                0.55 * vm['omni_species_macro_f1']
                + 0.45 * vm['bcbt_species_macro_f1']
                - 0.04 * (vm['omni_dbh_mae_cm'] / 15.0)
                - 0.03 * (vm['bcbt_dbh_mae_cm'] / 45.0)
                - 0.03 * (vm['omni_crown_diam_mae_m'] / 2.0)
                - 0.02 * (vm['bcbt_crown_diam_mae_m'] / 4.0)
            )
            history.append({'epoch': ep, **vm, 'score': round(score, 4)})
            print(f'[Student Val Ep {ep:02d}] score={score:.4f} | {json.dumps(vm)}', flush=True)
            if score > best_score:
                best_score, best_metrics, best_ep = score, vm, ep
                torch.save({'model': student.state_dict(), 'epoch': ep, 'metrics': vm}, str(best_p))

    if last_completed_ep > last_val_ep or not best_p.exists():
        vm = _validate_student(student, bcbt_va, omni_val_sub, trait_map, device)
        score = (
            0.55 * vm['omni_species_macro_f1']
            + 0.45 * vm['bcbt_species_macro_f1']
            - 0.04 * (vm['omni_dbh_mae_cm'] / 15.0)
            - 0.03 * (vm['bcbt_dbh_mae_cm'] / 45.0)
            - 0.03 * (vm['omni_crown_diam_mae_m'] / 2.0)
            - 0.02 * (vm['bcbt_crown_diam_mae_m'] / 4.0)
        )
        history.append({'epoch': last_completed_ep, **vm, 'score': round(score, 4)})
        if not best_p.exists() or score > best_score:
            best_score, best_metrics, best_ep = score, vm, last_completed_ep
            torch.save({'model': student.state_dict(), 'epoch': last_completed_ep, 'metrics': vm}, str(best_p))

    if best_p.exists():
        student.load_state_dict(torch.load(str(best_p), map_location='cpu', weights_only=False)['model'], strict=True)

    student.eval()
    ft_student = eval_fake_tree_torture_v14(_LiteEvalAdapter(student), data_root, device)

    # Free GPU memory before CPU ONNX export & parity check
    del teacher
    torch.cuda.empty_cache()

    sample_dicts = []
    with zipfile.ZipFile(bcbt_va[0][0], 'r') as zf:
        for _, nm in bcbt_va[:5]:
            sample_dicts.append(_prepare_bcbt_sample(zf.read(nm), np.random.default_rng(999), is_train=False, max_pts=32000))
    student_cpu = student.cpu().eval()
    onnx_fp32_p = ckpt_dir / 'sylva_omni_lite_v15.onnx'
    onnx_int8_p = ckpt_dir / 'sylva_omni_lite_v15_int8.onnx'
    onnx_rep = _export_and_verify_onnx(student_cpu, sample_dicts, onnx_fp32_p, onnx_int8_p)

    eval_out = {
        'stage': 'phase_b2b2_student_distill_frozen_core_v15',
        'best_epoch': best_ep,
        'best_score': round(best_score, 4),
        'teacher_struct_f1_ref': round(t_struct_f1, 4),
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
    api.upload_file(path_or_fileobj=str(best_p), path_in_repo='ckpts/sylva_omni_lite_v15.pt', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2b-2 frozen-core student ckpt sylva_omni_lite_v15.pt')
    api.upload_file(path_or_fileobj=str(onnx_fp32_p), path_in_repo='ckpts/sylva_omni_lite_v15.onnx', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2b-2 student FP32 ONNX')
    if onnx_rep.get('int8_ok') and onnx_int8_p.exists():
        api.upload_file(path_or_fileobj=str(onnx_int8_p), path_in_repo='ckpts/sylva_omni_lite_v15_int8.onnx', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2b-2 student INT8 ONNX')
    api.upload_file(path_or_fileobj=str(eval_p), path_in_repo='outputs_v15/b2_distill_eval.json', repo_id=repo_id, repo_type='dataset', commit_message='Upload B2b-2 student distill eval JSON')

    print('===RESULT_JSON_BEGIN===')
    print(json.dumps(eval_out))
    print('===RESULT_JSON_END===')
    return eval_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke-test', action='store_true')
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--epoch-samples', type=int, default=1000)
    ap.add_argument('--max-budget-usd', type=float, default=1.35)
    ap.add_argument('--hourly-usd', type=float, default=2.50)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
    else:
        run_distill(args)


if __name__ == '__main__':
    main()
