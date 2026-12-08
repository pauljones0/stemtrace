#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 4 on Modal H100 (<= $9.50):

1. Procrustes + logits/geometry distillation of (`SylvaOmniFullV14 + CliffAdapterV14`) -> `SylvaOmniLiteV14`
   (`v0=0.05m`, 12-bit 4-curve, 26-ch multiscale eigen-geo, 10 classes + `UNSPLIT_TREE_SEM_V14=10`).
2. Export static opset-17 FP32 ONNX (`<= 35 MB`, `< 5e-5` parity across both PyTorch & C99/NumPy packers)
   plus dynamic INT8 quantized ONNX (`<= 15 MB`).
3. Run 4x D4 TTA `SylvaOmniLiteV14` inference across all 157 Track A/B/C ROIs -> `preds_v14_lite.zip` +
   H100 batched throughput benchmark (`tile_batch_gpu_bench_v14.json`).
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any
import zipfile

import modal

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'outputs' / 'phase10_v14'
H100_USD_PER_HR = 3.95
HF_REPO_ID = os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14')

app = modal.App('sylva-distill-onnx-v14')
vol_v14 = modal.Volume.from_name('als-v14-vol')

distill_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('gcc', 'libc6-dev')
    .pip_install('torch==2.5.1', index_url='https://download.pytorch.org/whl/cu124')
    .pip_install(
        'spconv-cu124',
        'numpy',
        'scipy',
        'onnx>=1.16.0',
        'onnxscript',
        'onnxruntime>=1.19.0',
        'huggingface_hub>=0.34.0',
        'hf_transfer',
    )
    .add_local_python_source('stemtrace', 'province_scan')
    .add_local_file(str(ROOT / 'stemtrace' / 'physics' / '_v14_kernels.c'), '/root/stemtrace/physics/_v14_kernels.c')
)


def _d4_apply_np(xyz, apx, k_tta: int, *, c0=None):
    import numpy as np

    c_use = xyz[:, :2].mean(axis=0).astype(np.float32) if c0 is None else np.asarray(c0, dtype=np.float32)[:2]
    p = xyz.astype(np.float32).copy()
    a = apx.astype(np.float32).copy()
    flip = (k_tta // 4) == 1
    ang = (k_tta % 4) * (math.pi / 2.0)
    ca, sa = math.cos(ang), math.sin(ang)
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    if flip:
        p[:, 0] = 2.0 * c_use[0] - p[:, 0]
        a[0] = 2.0 * c_use[0] - a[0]
    p[:, :2] = ((p[:, :2] - c_use[None, :]) @ R.T) + c_use[None, :]
    a[:2] = ((a[:2] - c_use) @ R.T) + c_use
    return p, a, c_use


def _d4_inv_xy_np(xy_pred, c0, k_tta: int):
    import numpy as np

    ang = (k_tta % 4) * (math.pi / 2.0)
    flip = (k_tta // 4) == 1
    ca, sa = math.cos(ang), math.sin(ang)
    R_inv = np.array([[ca, sa], [-sa, ca]], dtype=np.float32)
    d = (xy_pred - c0[None, :]) @ R_inv.T
    if flip:
        d[:, 0] = -d[:, 0]
    return d + c0[None, :]


def _interp_stem_xy_np(poly, z_pts):
    import numpy as np

    if poly.shape[0] < 2 or not np.isfinite(poly).all():
        return np.zeros((len(z_pts), 2), dtype=np.float32)
    p = poly[::-1] if poly[-1, 2] < poly[0, 2] else poly
    return np.column_stack((np.interp(z_pts, p[:, 2], p[:, 0]), np.interp(z_pts, p[:, 2], p[:, 1]))).astype(np.float32)


def _prep_distill_sample_v14(
    blob: bytes,
    rng: Any,
    *,
    is_train: bool = True,
    inject_struct_p: float = 0.35,
    sim_cliff_p: float = 0.50,
    max_pts: int = 34000,
) -> dict[str, Any]:
    """Load labeled `.npz` tile, optionally apply steep-cliff/sensor sim + 10-class structure injection."""
    import numpy as np
    from stemtrace.models.sylva_omni_v14 import build_phys_7ch_np
    from stemtrace.physics.synthetic_structures_v13 import simulate_multi_sensor_and_cliff_v13
    from stemtrace.physics.synthetic_structures_v14 import inject_synthetic_structures_v14

    with np.load(io.BytesIO(blob), allow_pickle=False) as d:
        xyz = np.asarray(d['xyz'], dtype=np.float64)
        sem = np.asarray(d['sem'], dtype=np.int64)
        inst = np.asarray(d['inst'], dtype=np.int64)
        has_gnd = bool(int(d['has_ground_gt'].item())) if 'has_ground_gt' in d.files else True
        has_wl = bool(int(d['has_wood_leaf_gt'].item())) if 'has_wood_leaf_gt' in d.files else False
        has_inst = bool(int(d['has_inst_gt'].item())) if 'has_inst_gt' in d.files else False
        has_st = bool(int(d['has_struct_gt'].item())) if 'has_struct_gt' in d.files else False
        rn = np.asarray(d['ret_num'], dtype=np.float32) if 'ret_num' in d.files else np.ones(len(xyz), dtype=np.float32)
        nr = np.asarray(d['num_ret'], dtype=np.float32) if 'num_ret' in d.files else np.ones(len(xyz), dtype=np.float32)
        inten = np.asarray(d['inten_pct'], dtype=np.float32) if 'inten_pct' in d.files else np.full(len(xyz), 0.5, dtype=np.float32)
        flgs = np.asarray(d['attr_flags'], dtype=np.float32)[:2].copy() if 'attr_flags' in d.files else np.zeros(2, dtype=np.float32)
        tids = np.asarray(d['tree_ids'], dtype=np.int64) if 'tree_ids' in d.files else np.zeros(0, dtype=np.int64)
        bases = np.asarray(d['tree_bases'], dtype=np.float64) if 'tree_bases' in d.files else np.zeros((0, 3))
        apxs = np.asarray(d['tree_apices'], dtype=np.float64) if 'tree_apices' in d.files else np.zeros((0, 3))
        polys = np.asarray(d['stem_polylines'], dtype=np.float64) if 'stem_polylines' in d.files else np.zeros((0, 9, 3))

    if len(xyz) > max_pts:
        st_idx = np.flatnonzero(np.isin(sem, (4, 5, 6, 7, 8, 9)))
        bg_idx = np.flatnonzero(~np.isin(sem, (4, 5, 6, 7, 8, 9)))
        if 0 < len(st_idx) <= max_pts // 2:
            keep = np.sort(np.concatenate((st_idx, rng.choice(bg_idx, size=max_pts - len(st_idx), replace=False))))
        else:
            keep = np.sort(rng.choice(len(xyz), size=max_pts, replace=False))
        xyz, sem, inst = xyz[keep], sem[keep], inst[keep]
        rn, nr, inten = rn[keep], nr[keep], inten[keep]

    if is_train and (not has_st) and len(xyz) >= 800 and rng.random() < sim_cliff_p:
        sensor_mode = ('als_sparse', 'als_med', 'uls', 'mls_dropout', 'tls')[int(rng.integers(0, 5))]
        cur_z = max(8.0, float(np.percentile(xyz[:, 2], 99.0) - np.percentile(xyz[:, 2], 2.0)))
        h_scale = float(rng.uniform(0.80, min(1.85, 92.0 / cur_z))) if rng.random() < 0.60 else 1.0
        sim_out = simulate_multi_sensor_and_cliff_v13(
            xyz, sem=sem, inst=inst,
            tree_ids=tids if (has_inst and len(tids) > 0) else None,
            tree_bases=bases if (has_inst and len(bases) > 0) else None,
            tree_apices=apxs if (has_inst and len(apxs) > 0) else None,
            tree_stem_polylines=polys if (has_inst and len(polys) > 0) else None,
            sensor_mode=sensor_mode,
            slope_deg=float(rng.uniform(14.0, 52.0)),
            upslope_az_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
            ravine_curv=float(rng.uniform(-0.28, 0.28)),
            lean_downslope_deg=float(rng.uniform(-6.0, 22.0)),
            lean_crossslope_deg=float(rng.uniform(-9.0, 9.0)),
            height_scale=h_scale,
            rng=rng,
        )
        if len(sim_out['xyz']) >= 400:
            xyz = np.asarray(sim_out['xyz'], dtype=np.float64)
            sem = np.asarray(sim_out['sem'], dtype=np.int64)
            inst = np.asarray(sim_out['inst'], dtype=np.int64)
            rn = np.asarray(sim_out['points'][:, 5], dtype=np.float32)
            nr = np.asarray(sim_out['points'][:, 4], dtype=np.float32)
            inten = inten[sim_out['keep_indices']]
            if sim_out['tree_bases'] is not None:
                bases = np.asarray(sim_out['tree_bases'], dtype=np.float64)
            if sim_out['tree_apices'] is not None:
                apxs = np.asarray(sim_out['tree_apices'], dtype=np.float64)
            if sim_out['tree_stem_polylines'] is not None:
                polys = np.asarray(sim_out['tree_stem_polylines'], dtype=np.float64)

    if is_train and (not has_st) and has_gnd and len(xyz) >= 1200 and rng.random() < inject_struct_p:
        span_xy = min(float(xyz[:, 0].max() - xyz[:, 0].min()), float(xyz[:, 1].max() - xyz[:, 1].min()))
        if span_xy >= 14.0:
            inj = inject_synthetic_structures_v14(
                xyz, sem=sem.astype(np.int8), inst=inst.astype(np.int32), rn=rn, nr=nr, inten=inten,
                tree_ids=tids.astype(np.int32) if len(tids) > 0 else None,
                tree_bases=bases if len(bases) > 0 else None,
                tree_apices=apxs if len(apxs) > 0 else None,
                tree_stem_polylines=polys if len(polys) > 0 else None,
                min_height_m=22.0, max_height_m=78.0, density_scale=float(rng.uniform(0.28, 0.65)), rng=rng,
            )
            xyz = np.asarray(inj['xyz'], dtype=np.float64)
            sem = np.asarray(inj['sem'], dtype=np.int64)
            inst = np.asarray(inj['inst'], dtype=np.int64)
            rn, nr, inten = np.asarray(inj['ret_num'], dtype=np.float32), np.asarray(inj['num_ret'], dtype=np.float32), np.asarray(inj['inten_pct'], dtype=np.float32)
            if inj['tree_ids'] is not None:
                tids = np.asarray(inj['tree_ids'], dtype=np.int64)
                bases = np.asarray(inj['tree_bases'], dtype=np.float64)
                apxs = np.asarray(inj['tree_apices'], dtype=np.float64)
                polys = np.asarray(inj['stem_polylines'], dtype=np.float64)
            has_st = True

    if len(xyz) > max_pts:
        st_idx = np.flatnonzero(np.isin(sem, (4, 5, 6, 7, 8, 9)))
        bg_idx = np.flatnonzero(~np.isin(sem, (4, 5, 6, 7, 8, 9)))
        if 0 < len(st_idx) <= max_pts // 2:
            keep = np.sort(np.concatenate((st_idx, rng.choice(bg_idx, size=max_pts - len(st_idx), replace=False))))
        else:
            keep = np.sort(rng.choice(len(xyz), size=max_pts, replace=False))
        xyz, sem, inst = xyz[keep], sem[keep], inst[keep]
        rn, nr, inten = rn[keep], nr[keep], inten[keep]

    apx_prompt = xyz.mean(axis=0).astype(np.float64)
    has_prompt = 0.0
    stem_gt = np.zeros((len(xyz), 2), dtype=np.float32)
    base_gt = np.zeros((len(xyz), 2), dtype=np.float32)
    apx_gt = np.zeros((len(xyz), 3), dtype=np.float32)
    center_gt = np.zeros((len(xyz), 3), dtype=np.float32)
    valid_t = np.zeros(len(xyz), dtype=bool)
    tgt_inst = np.zeros(len(xyz), dtype=np.float32)

    if has_inst and len(tids) > 0:
        ti = int(rng.integers(0, len(tids)))
        tid = int(tids[ti])
        m_t = inst == tid
        if int(m_t.sum()) >= 24 and ti < len(apxs) and ti < len(bases):
            apx_prompt = apxs[ti].copy()
            has_prompt = 1.0 if (not is_train or rng.random() < 0.72) else 0.0
            tgt_inst[m_t] = 1.0
            valid_t[m_t] = True
            if ti < len(polys) and np.isfinite(polys[ti]).all():
                stem_gt[m_t] = _interp_stem_xy_np(polys[ti], xyz[m_t, 2])
            else:
                stem_gt[m_t] = bases[ti, :2].astype(np.float32)
            base_gt[m_t] = bases[ti, :2].astype(np.float32)
            apx_gt[m_t] = apxs[ti].astype(np.float32)
            cen = xyz[m_t].mean(axis=0)
            center_gt[m_t] = (cen[None, :] - xyz[m_t]).astype(np.float32)

    if is_train and rng.random() < 0.8:
        k_t = int(rng.integers(0, 8))
        xyz_w, ap_w, c0 = _d4_apply_np(xyz, apx_prompt, k_t)
        org = xyz_w.min(axis=0)
        xyz_m = (xyz_w - org[None, :]).astype(np.float32)
        ap_m = (ap_w - org).astype(np.float32)
        if valid_t.any():
            sb_sub, _, _ = _d4_apply_np(np.column_stack((stem_gt[valid_t], np.zeros(int(valid_t.sum())))), apx_prompt, k_t, c0=c0)
            stem_gt[valid_t] = sb_sub[:, :2] - org[:2]
            bs_sub, _, _ = _d4_apply_np(np.column_stack((base_gt[valid_t], np.zeros(int(valid_t.sum())))), apx_prompt, k_t, c0=c0)
            base_gt[valid_t] = bs_sub[:, :2] - org[:2]
            ag_sub, _, _ = _d4_apply_np(apx_gt[valid_t], apx_prompt, k_t, c0=c0)
            apx_gt[valid_t] = ag_sub - org[None, :]
            cen_r = xyz_m[valid_t].mean(axis=0)
            center_gt[valid_t] = (cen_r[None, :] - xyz_m[valid_t]).astype(np.float32)
    else:
        org = xyz.min(axis=0)
        xyz_m = (xyz - org[None, :]).astype(np.float32)
        ap_m = (apx_prompt - org).astype(np.float32)
        if valid_t.any():
            stem_gt[valid_t] = (stem_gt[valid_t] - org[:2]).astype(np.float32)
            base_gt[valid_t] = (base_gt[valid_t] - org[:2]).astype(np.float32)
            apx_gt[valid_t] = (apx_gt[valid_t] - org[None, :]).astype(np.float32)

    phys, flgs_c = build_phys_7ch_np(len(xyz_m), ret_num=rn, num_ret=nr, inten_pct=inten)
    flgs_out = np.maximum(flgs, flgs_c).astype(np.float32)
    return {
        'xyz': xyz_m,
        'phys': phys,
        'flags': flgs_out,
        'apex_prompt': ap_m,
        'has_prompt': has_prompt,
        'sem': sem,
        'tgt_inst': tgt_inst,
        'valid_t': valid_t,
        'stem_gt': stem_gt,
        'base_gt': base_gt,
        'apx_gt': apx_gt,
        'center_gt': center_gt,
        'has_gnd': has_gnd,
        'has_wl': has_wl,
        'has_inst': has_inst,
        'has_st': has_st,
    }


@app.function(
    image=distill_image,
    volumes={'/vol_v14': vol_v14},
    gpu='H100',
    cpu=10.0,
    memory=65536,
    timeout=10800,
)
def run_stage4_distill_and_eval_v14_remote(
    max_epochs: int = 12,
    max_budget_usd: float = 9.0,
    export_only: bool = False,
) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    from stemtrace.models.onnx_runtime import pack_onnx_feed_dict_v14
    from stemtrace.models.sylva_omni_v14 import (
        CliffAdapterV14,
        SylvaOmniFullV14,
        SylvaOmniLiteOnnxWrapperV14,
        SylvaOmniLiteV14,
        UNSPLIT_TREE_SEM_V14,
        build_onnx_static_inputs_v14,
        onnx_io_names_v14,
    )

    t_wall0 = time.perf_counter()
    device = torch.device('cuda')
    torch.manual_seed(2049)

    ckpt_dir = Path('/vol_v14/ckpts')
    out_vol = Path('/vol_v14/outputs_v14')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_vol.mkdir(parents=True, exist_ok=True)

    base_ckpt_p = ckpt_dir / 'sylva_omni_base_v14.pt'
    ad_ckpt_p = ckpt_dir / 'cliff_adapter_v14.pt'
    lite_pt_p = ckpt_dir / 'sylva_omni_lite_v14.pt'
    onnx_out_p = ckpt_dir / 'sylva_omni_lite_v14.onnx'
    onnx_int8_p = ckpt_dir / 'sylva_omni_lite_v14_int8.onnx'
    assert base_ckpt_p.exists() and ad_ckpt_p.exists(), f'Missing Stage 2/3 ckpts in {ckpt_dir}'

    # Stage zips to NVMe `/tmp/v14_distill` for fast zero-network DataLoader I/O
    nvme_root = Path('/tmp/v14_distill')
    shutil.rmtree(nvme_root, ignore_errors=True)
    (nvme_root / 'omni').mkdir(parents=True, exist_ok=True)
    (nvme_root / 'struct').mkdir(parents=True, exist_ok=True)
    for zp in sorted(Path('/vol_v14/labeled_omni_v14').glob('*.zip')):
        if zp.stat().st_size >= 128:
            shutil.copy2(zp, nvme_root / 'omni' / zp.name)
    for zp in sorted(Path('/vol_v14/labeled_struct_v14').glob('*.zip')):
        if zp.stat().st_size >= 128:
            shutil.copy2(zp, nvme_root / 'struct' / zp.name)

    tr_list: list[tuple[str, str, float]] = []
    va_list: list[tuple[str, str]] = []
    for zp in sorted((nvme_root / 'omni').glob('*.zip')):
        is_val = '_val' in zp.name
        w = 2.8 if 'forinst' in zp.name else (1.8 if ('cherlet' in zp.name or 'treescan' in zp.name) else 1.2)
        with zipfile.ZipFile(zp, 'r') as zf:
            members = sorted(m for m in zf.namelist() if m.endswith('.npz'))
            if is_val:
                va_list.extend((str(zp), m) for m in members[:24])
            else:
                tr_list.extend((str(zp), m, w) for m in members)
    for zp in sorted((nvme_root / 'struct').glob('*.zip')):
        is_val = '_val' in zp.name
        w = 2.4 if 'vlm_curated' in zp.name else 1.5
        with zipfile.ZipFile(zp, 'r') as zf:
            members = sorted(m for m in zf.namelist() if m.endswith('.npz'))
            if is_val:
                va_list.extend((str(zp), m) for m in members[:12])
            else:
                tr_list.extend((str(zp), m, w) for m in members)

    va_list = va_list[:120]
    print(f'[Distill v14] NVMe staged: train={len(tr_list)}, val={len(va_list)} ({time.perf_counter()-t_wall0:.1f}s)', flush=True)

    class _DistillDS(Dataset):
        def __init__(self, items, *, is_train: bool):
            self.items = items
            self.is_train = is_train
            self._zcache: dict[str, zipfile.ZipFile] = {}

        def _get_zf(self, zp: str) -> zipfile.ZipFile:
            zf = self._zcache.get(zp)
            if zf is None:
                zf = zipfile.ZipFile(zp, 'r')
                self._zcache[zp] = zf
            return zf

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx: int):
            item = self.items[idx]
            zp, nm = item[0], item[1]
            wi = torch.utils.data.get_worker_info()
            seed = (42 if not self.is_train else int(time.time_ns() & 0xFFFFFFFF)) + idx * 17 + (wi.id if wi else 0)
            rng = np.random.default_rng(seed)
            return _prep_distill_sample_v14(self._get_zf(zp).read(nm), rng, is_train=self.is_train)

    ds_tr = _DistillDS(tr_list, is_train=True)
    wts = torch.tensor([x[2] for x in tr_list], dtype=torch.double)
    sampler = WeightedRandomSampler(wts, num_samples=min(2800, max(1600, len(tr_list) * 2)), replacement=True)
    loader = DataLoader(ds_tr, batch_size=4, sampler=sampler, num_workers=8, collate_fn=lambda b: b, pin_memory=True, persistent_workers=True)

    teacher = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device).eval()
    teacher.load_state_dict(torch.load(str(base_ckpt_p), map_location='cpu', weights_only=False)['model'], strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)

    cliff_ad = CliffAdapterV14(in_hidden_dim=128, d1_dim=64, pt_in_dim=31).to(device).eval()
    cliff_ad.load_state_dict(torch.load(str(ad_ckpt_p), map_location='cpu', weights_only=False)['model'], strict=True)
    for p in cliff_ad.parameters():
        p.requires_grad_(False)

    student = SylvaOmniLiteV14(v0=0.05).to(device)
    # Initialize matching encoder/decoder/head weights cleanly from teacher
    t_sd = teacher.state_dict()
    s_sd = student.state_dict()
    matched = {}
    for k, v in s_sd.items():
        cands = (f'encoder.{k}', k)
        if k.startswith(('dec2.', 'dec1.', 'dec0.')) and not k.startswith('dec0_conv'):
            parts = k.split('.', 1)
            cands = (f'{parts[0]}.0.{parts[1]}',) + cands
        for tk in cands:
            if tk in t_sd and tuple(t_sd[tk].shape) == tuple(v.shape):
                matched[k] = t_sd[tk].clone()
                break
    student.load_state_dict(matched, strict=False)
    print(f'[Distill v14] Initialized SylvaOmniLiteV14 from Teacher: {len(matched)}/{len(s_sd)} tensors matched', flush=True)

    def _procrustes_loss(f_s: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
        if len(f_s) < 32:
            return f_s.new_zeros(())
        if len(f_s) > 4096:
            idx = torch.linspace(0, len(f_s) - 1, steps=4096, device=f_s.device).long()
            f_s, f_t = f_s[idx], f_t[idx]
        with torch.autocast('cuda', enabled=False):
            xs = F.normalize(f_s.float(), dim=-1)
            yt = F.normalize(f_t.float().detach(), dim=-1)
            with torch.no_grad():
                cov = torch.matmul(xs.T, yt)
                U, _, Vt = torch.linalg.svd(cov, full_matrices=False)
                R_orth = torch.matmul(U, Vt)
            return (1.0 - F.cosine_similarity(torch.matmul(xs, R_orth), yt, dim=-1)).mean()

    if export_only and lite_pt_p.exists():
        student.load_state_dict(torch.load(str(lite_pt_p), map_location='cpu', weights_only=False)['model'], strict=True)
    else:
        start_ep = 0
        if lite_pt_p.exists():
            sd_l = torch.load(str(lite_pt_p), map_location='cpu', weights_only=False)
            student.load_state_dict(sd_l['model'], strict=True)
            start_ep = int(sd_l.get('epoch', 0))
            print(f'[Distill v14] Resuming Lite from epoch {start_ep}/{max_epochs}', flush=True)
        rem_ep = max(1, max_epochs - start_ep)
        init_lr = 1.8e-4 if start_ep > 0 else 2.5e-4
        opt = torch.optim.AdamW(student.parameters(), lr=init_lr, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, rem_ep * (len(loader) // 2)), eta_min=5e-6)

        for ep in range(start_ep, max_epochs):
            ep_t0 = time.perf_counter()
            if (ep_t0 - t_wall0) / 3600.0 * H100_USD_PER_HR >= max_budget_usd - 1.5:
                print(f'[Distill v14] Budget margin reached cleanly at ep {ep}.', flush=True)
                break
            student.train()
            ep_l = []
            opt.zero_grad(set_to_none=True)
            for bi, batch in enumerate(loader):
                pts_g = [torch.from_numpy(s['xyz']).to(device, non_blocking=True) for s in batch]
                phys_g = [torch.from_numpy(s['phys']).to(device, non_blocking=True) for s in batch]
                flg_g = [torch.from_numpy(s['flags']).to(device, non_blocking=True) for s in batch]
                apx_g = [torch.from_numpy(s['apex_prompt']).to(device, non_blocking=True) for s in batch]
                hp_g = [s['has_prompt'] for s in batch]

                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    tout = teacher.forward_batch(
                        pts_g, phys_g, flg_g, apx_g, hp_g,
                        run_panoptic_decoder=False, return_teacher_feats=True,
                    )
                    ao = cliff_ad(
                        pt_hidden_128=tout['pt_hidden_128'], d1_pt=tout['d1_pt'],
                        pt_in=tout['pt_in'], geo_fine6=tout['geo_fine6_pt'], base_out=tout,
                    )
                    # Blend CliffAdapter outputs strictly onto prompted samples in batch
                    b_pt = tout['b_pt']
                    is_pr_pt = torch.zeros(len(b_pt), device=device, dtype=torch.bool)
                    for b_i, hp_v in enumerate(hp_g):
                        if hp_v > 0.5:
                            is_pr_pt |= (b_pt == b_i)

                    t_sem10 = tout['sem10_logits'].float().clone()
                    t_sem10[is_pr_pt, 1] = t_sem10[is_pr_pt, 1] + ao['wood_logit_delta'][is_pr_pt]
                    t_inst = torch.where(is_pr_pt, ao['inst_logit'].float(), tout['inst_logit'].float())
                    t_stem = torch.where(is_pr_pt[:, None], ao['stem_xy'].float(), tout['stem_xy'].float())
                    t_sig_s = torch.where(is_pr_pt, ao['sigma_stem'].float(), tout['sigma_stem'].float())
                    t_base = torch.where(is_pr_pt[:, None], ao['base_xy'].float(), tout['base_xy'].float())
                    t_apx = torch.where(is_pr_pt[:, None], ao['apex_xyz'].float(), tout['apex_xyz'].float())

                with torch.autocast('cuda', dtype=torch.bfloat16):
                    sout = student.forward_batch(pts_g, phys_g, flg_g, apx_g, hp_g, fixed_zero_origin=True)
                    l_proc_pt = _procrustes_loss(sout['pt_hidden_128'], tout['pt_hidden_128'])
                    l_proc_d2 = _procrustes_loss(
                        sout['student_d2'][sout['student_inv_pt_v2']],
                        tout['teacher_d2'][tout['teacher_inv_pt_v2']],
                    )

                    T = 2.0
                    p_t = F.softmax(t_sem10.detach() / T, dim=-1)
                    lp_s = F.log_softmax(sout['sem10_logits'].float() / T, dim=-1)
                    l_kl = -(p_t * lp_s).sum(dim=-1).mean() * (T ** 2)

                    l_inst_kl = F.binary_cross_entropy_with_logits(sout['inst_logit'].float(), torch.sigmoid(t_inst.detach()))
                    l_seed_kl = F.binary_cross_entropy_with_logits(sout['seed_logit'].float(), torch.sigmoid(tout['seed_logit'].float().detach()))
                    l_cen_kd = F.smooth_l1_loss(sout['center_off_xyz'].float(), tout['center_off_xyz'].float().detach(), beta=0.2)
                    l_emb_kd = (1.0 - F.cosine_similarity(sout['emb16'].float(), tout['emb16'].float().detach(), dim=-1)).mean()
                    l_stem_kd = F.smooth_l1_loss(sout['stem_xy'].float(), t_stem.detach(), beta=0.15)
                    l_sig_kd = F.smooth_l1_loss(sout['sigma_stem'].float(), t_sig_s.detach())
                    l_base_kd = F.smooth_l1_loss(sout['base_xy'].float(), t_base.detach())
                    l_apx_kd = F.smooth_l1_loss(sout['apex_xyz'].float(), t_apx.detach())

                    y_sem_cat = torch.cat([torch.from_numpy(s['sem']).long().to(device) for s in batch])
                    vt_cat = torch.cat([torch.from_numpy(s['valid_t']).to(device) for s in batch])
                    sgt_cat = torch.cat([torch.from_numpy(s['stem_gt']).to(device) for s in batch])
                    bgt_cat = torch.cat([torch.from_numpy(s['base_gt']).to(device) for s in batch])

                    m_exact = torch.cat([
                        torch.from_numpy(
                            ((s['sem'] == 0) & bool(s['has_gnd']))
                            | (((s['sem'] == 1) | (s['sem'] == 2)) & bool(s['has_wl']))
                            | ((s['sem'] == 3) & bool(s['has_gnd'] and s['has_wl']))
                            | ((s['sem'] >= 4) & (s['sem'] <= 9) & bool(s['has_st']))
                        ).to(device)
                        for s in batch
                    ])
                    l_sup_sem = F.cross_entropy(sout['sem10_logits'].float()[m_exact], y_sem_cat[m_exact]) if m_exact.any() else sout['sem10_logits'].new_zeros(())
                    # Handle UNSPLIT_TREE_SEM_V14 == 10 safely via tree=Wood+Leaf probability
                    m_unspl = (y_sem_cat == UNSPLIT_TREE_SEM_V14) & (~m_exact)
                    if m_unspl.any():
                        p10_u = F.softmax(sout['sem10_logits'].float()[m_unspl], dim=-1)
                        l_sup_unspl = -torch.log((p10_u[:, 1] + p10_u[:, 2]).clamp_min(1e-6)).mean()
                    else:
                        l_sup_unspl = sout['sem10_logits'].new_zeros(())
                    l_sup_stem = F.smooth_l1_loss(sout['stem_xy'].float()[vt_cat], sgt_cat[vt_cat], beta=0.15) if vt_cat.any() else sout['stem_xy'].new_zeros(())
                    l_sup_base = F.smooth_l1_loss(sout['base_xy'].float()[vt_cat], bgt_cat[vt_cat], beta=0.35) if vt_cat.any() else sout['base_xy'].new_zeros(())

                    loss = (
                        0.50 * l_kl
                        + 0.60 * l_sup_sem
                        + 0.25 * l_sup_unspl
                        + 0.35 * l_inst_kl
                        + 0.20 * l_seed_kl
                        + 0.20 * l_cen_kd
                        + 0.25 * l_emb_kd
                        + 0.35 * (l_proc_pt + l_proc_d2)
                        + 0.45 * (l_stem_kd + l_sup_stem + 0.35 * l_sup_base + 0.25 * l_sig_kd + 0.35 * l_base_kd + 0.25 * l_apx_kd)
                    ) / 2.0

                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    continue
                loss.backward()
                ep_l.append(float(loss.item() * 2.0))
                if (bi + 1) % 2 == 0 or (bi + 1) == len(loader):
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if sched.last_epoch < sched.T_max:
                        sched.step()

            usd = (time.perf_counter() - t_wall0) / 3600.0 * H100_USD_PER_HR
            print(f'[Distill v14 ep {ep+1:02d}/{max_epochs}] loss={np.mean(ep_l):.4f} ({time.perf_counter()-ep_t0:.1f}s, ${usd:.2f})', flush=True)
            if (ep + 1) % 2 == 0 or (ep + 1) == max_epochs:
                tmp_lp = lite_pt_p.with_suffix('.tmp')
                torch.save({'model': student.state_dict(), 'epoch': ep + 1}, tmp_lp)
                tmp_lp.replace(lite_pt_p)

    # Validate Base vs Lite across val set
    student.eval()
    teacher.eval()
    ds_val = _DistillDS(va_list, is_train=False)

    @torch.no_grad()
    def _score_val(mdl, extra_kw: dict):
        tp = [0] * 10
        fp = [0] * 10
        fn = [0] * 10
        stem_errs, base_errs = [], []
        for i0 in range(0, len(ds_val), 4):
            batch = [ds_val[k] for k in range(i0, min(i0 + 4, len(ds_val)))]
            pts_g = [torch.from_numpy(s['xyz']).to(device) for s in batch]
            ph_g = [torch.from_numpy(s['phys']).to(device) for s in batch]
            fl_g = [torch.from_numpy(s['flags']).to(device) for s in batch]
            ap_g = [torch.from_numpy(s['apex_prompt']).to(device) for s in batch]
            hp_g = [s['has_prompt'] for s in batch]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ro = mdl.forward_batch(pts_g, ph_g, fl_g, ap_g, hp_g, **extra_kw)
            b_pt = ro['b_pt'].cpu().numpy() if 'b_pt' in ro else None
            pred_s = ro['sem10_logits'].float().argmax(dim=-1).cpu().numpy()
            pred_xy = ro['stem_xy'].float().cpu().numpy()
            pred_bs = ro['base_xy'].float().cpu().numpy()
            off = 0
            for bi, sk in enumerate(batch):
                nb = len(sk['xyz'])
                mb = (b_pt == bi) if b_pt is not None else slice(off, off + nb)
                off += nb
                ps = pred_s[mb]
                px = pred_xy[mb]
                pb = pred_bs[mb]
                ys = sk['sem']
                ok = (ys >= 0) & (ys <= 9) & (
                    ((ys == 0) & sk['has_gnd'])
                    | (((ys == 1) | (ys == 2)) & sk['has_wl'])
                    | ((ys >= 4) & (ys <= 9) & sk['has_st'])
                )
                for c in range(10):
                    tp[c] += int(((ps[ok] == c) & (ys[ok] == c)).sum())
                    fp[c] += int(((ps[ok] == c) & (ys[ok] != c)).sum())
                    fn[c] += int(((ps[ok] != c) & (ys[ok] == c)).sum())
                if sk['valid_t'].any():
                    wood_m = sk['valid_t'] & (ys == 1)
                    mask_s = wood_m if int(wood_m.sum()) >= 8 else sk['valid_t']
                    stem_errs.append(float(np.mean(np.hypot(px[mask_s, 0] - sk['stem_gt'][mask_s, 0], px[mask_s, 1] - sk['stem_gt'][mask_s, 1]))))
                    base_errs.append(float(np.mean(np.hypot(pb[mask_s, 0] - sk['base_gt'][mask_s, 0], pb[mask_s, 1] - sk['base_gt'][mask_s, 1]))))
        f1 = [2 * tp[c] / max(2 * tp[c] + fp[c] + fn[c], 1) for c in range(10)]
        st_tp, st_fp, st_fn = sum(tp[4:10]), sum(fp[4:10]), sum(fn[4:10])
        st_f1 = 2 * st_tp / max(2 * st_tp + st_fp + st_fn, 1)
        return {
            'ground_F1': round(f1[0], 4),
            'wood_F1': round(f1[1], 4),
            'leaf_F1': round(f1[2], 4),
            'struct_micro_F1': round(st_f1, 4),
            'stem_mae_m': round(float(np.mean(stem_errs)) if stem_errs else 9.9, 4),
            'base_mae_m': round(float(np.mean(base_errs)) if base_errs else 9.9, 4),
        }

    m_base = _score_val(teacher, {'run_panoptic_decoder': False})
    m_lite = _score_val(student, {'fixed_zero_origin': True})
    print(f'[Distill v14 Val] Base={m_base} | Lite={m_lite}', flush=True)

    # Export static opset-17 FP32 ONNX + INT8 QDQ
    student_cpu = student.cpu().eval()
    teacher.cpu()
    cliff_ad.cpu()
    torch.cuda.empty_cache()

    wrapper = SylvaOmniLiteOnnxWrapperV14(student_cpu).eval()
    in_names, out_names, dyn = onnx_io_names_v14()
    s0 = ds_val[0]
    ex_args = build_onnx_static_inputs_v14(
        torch.from_numpy(s0['xyz']), torch.from_numpy(s0['phys']), torch.from_numpy(s0['flags']),
        torch.from_numpy(s0['apex_prompt']), s0['has_prompt'], v0=0.05,
    )
    with torch.no_grad():
        torch.onnx.export(
            wrapper, ex_args, str(onnx_out_p),
            input_names=in_names, output_names=out_names, dynamic_axes=dyn,
            opset_version=17, do_constant_folding=True, dynamo=False,
        )

    int8_ok = False
    try:
        quantize_dynamic(
            model_input=str(onnx_out_p),
            model_output=str(onnx_int8_p),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=['MatMul'],
        )
        sess_int8 = ort.InferenceSession(str(onnx_int8_p), providers=['CPUExecutionProvider'])
        int8_ok = True
    except Exception as exc:
        print(f'[ONNX INT8 quant warning] {exc}', flush=True)
        sess_int8 = None

    sess_fp32 = ort.InferenceSession(str(onnx_out_p), providers=['CPUExecutionProvider'])
    diffs_pt, diffs_c99, diffs_int8_logit, agree_int8 = [], [], [], []
    for k in range(min(5, len(ds_val))):
        sk = ds_val[k]
        pt_t, ph_t, fl_t, ap_t = (
            torch.from_numpy(sk['xyz']), torch.from_numpy(sk['phys']),
            torch.from_numpy(sk['flags']), torch.from_numpy(sk['apex_prompt']),
        )
        ak = build_onnx_static_inputs_v14(pt_t, ph_t, fl_t, ap_t, sk['has_prompt'], v0=0.05)
        feed_c99 = pack_onnx_feed_dict_v14(sk['xyz'], sk['phys'], sk['flags'], sk['apex_prompt'], has_prompt=sk['has_prompt'], v0=0.05, use_c99=True)
        with torch.no_grad():
            ref = student_cpu.forward_batch([pt_t], [ph_t], [fl_t], [ap_t], [sk['has_prompt']], fixed_zero_origin=True)
        ort_pt = sess_fp32.run(None, {kn: vn.numpy() for kn, vn in zip(in_names, ak)})
        ort_c99 = sess_fp32.run(None, feed_c99)

        d_pt = max(
            float(np.max(np.abs(ort_pt[0] - ref['sem10_logits'].numpy()))),
            float(np.max(np.abs(ort_pt[1] - ref['inst_logit'].numpy()))),
            float(np.max(np.abs(ort_pt[5] - ref['stem_xy'].numpy()))),
            float(np.max(np.abs(ort_pt[7] - ref['base_xy'].numpy()))),
            float(np.max(np.abs(ort_pt[9] - ref['apex_xyz'].numpy()))),
        )
        d_c99 = max(
            float(np.max(np.abs(ort_c99[0] - ref['sem10_logits'].numpy()))),
            float(np.max(np.abs(ort_c99[1] - ref['inst_logit'].numpy()))),
            float(np.max(np.abs(ort_c99[5] - ref['stem_xy'].numpy()))),
            float(np.max(np.abs(ort_c99[7] - ref['base_xy'].numpy()))),
            float(np.max(np.abs(ort_c99[9] - ref['apex_xyz'].numpy()))),
        )
        diffs_pt.append(d_pt)
        diffs_c99.append(d_c99)
        if sess_int8 is not None:
            ort_i8 = sess_int8.run(None, feed_c99)
            diffs_int8_logit.append(float(np.max(np.abs(ort_i8[0] - ort_c99[0]))))
            agree_int8.append(float(np.mean(np.argmax(ort_i8[0], axis=-1) == np.argmax(ort_c99[0], axis=-1))))

    max_diff_pt = max(diffs_pt)
    max_diff_c99 = max(diffs_c99)
    int8_cls_agree = float(np.mean(agree_int8)) if agree_int8 else 0.0
    size_fp32_mb = round(onnx_out_p.stat().st_size / 1e6, 2)
    size_int8_mb = round(onnx_int8_p.stat().st_size / 1e6, 2) if int8_ok and onnx_int8_p.exists() else None
    print(
        f'[ONNX Export v14] FP32={size_fp32_mb}MB (diff_pt={max_diff_pt:.2e}, diff_c99={max_diff_c99:.2e}) | '
        f'INT8={size_int8_mb}MB (cls_agree={int8_cls_agree:.4f})',
        flush=True,
    )
    assert size_fp32_mb <= 35.0, f'ONNX too large: {size_fp32_mb} MB > 35 MB'
    assert max_diff_pt < 5e-5 and max_diff_c99 < 5e-4, f'ONNX parity failed: pt={max_diff_pt}, c99={max_diff_c99}'

    # Run 4x D4 TTA SylvaOmniLiteV14 on all 157 eval ROIs + H100 throughput bench
    student.to(device).eval()
    teacher.to(device).eval()

    eval_zip = zipfile.ZipFile('/vol_v14/staging_v14/all_v14_eval_rois.zip', 'r')
    manifest = json.loads(Path('/vol_v14/staging_v14/manifest_eval_v14.json').read_text(encoding='utf-8'))
    zl_path = out_vol / 'preds_v14_lite.zip'
    z_lite = zipfile.ZipFile(zl_path, 'w', compression=zipfile.ZIP_STORED)
    bench_batches = []

    with torch.no_grad():
        for ci, (key, meta) in enumerate(sorted(manifest['crops'].items())):
            with np.load(io.BytesIO(eval_zip.read(f'{key}.npz')), allow_pickle=False) as d:
                xyz = np.asarray(d['xyz'], dtype=np.float32)
                phys = np.asarray(d['phys_feats'], dtype=np.float32)
                flgs = np.asarray(d['attr_flags'], dtype=np.float32)
                apx = np.asarray(d['apex_metric'], dtype=np.float32)
                origin_xyz = (
                    np.asarray(d['origin_xyz'], dtype=np.float64)
                    if 'origin_xyz' in d.files
                    else np.asarray(meta.get('origin_xyz', [0.0, 0.0, 0.0]), dtype=np.float64)
                )

            if len(xyz) > 65000:
                sub_idx = np.sort(np.random.default_rng(100 + ci).choice(len(xyz), size=65000, replace=False))
                xyz_in, phys_in = xyz[sub_idx], phys[sub_idx]
            else:
                sub_idx = np.arange(len(xyz), dtype=np.int64)
                xyz_in, phys_in = xyz, phys

            if len(bench_batches) < 8:
                bench_batches.append((xyz_in[:24000], phys_in[:24000], flgs, apx))

            l_sems10, l_insts, l_seeds, l_cens, l_embs = [], [], [], [], []
            l_stems, l_sigs, l_bases, l_sig_b, l_apxs, l_sig_a = [], [], [], [], [], []
            for k_t in range(4):
                pt_t, ap_t, c0 = _d4_apply_np(xyz_in, apx, k_t)
                min_xyz = pt_t.min(axis=0)
                pts_r = pt_t - min_xyz[None, :]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lo = student.forward_batch(
                        [torch.from_numpy(pts_r).to(device)],
                        [torch.from_numpy(phys_in).to(device)],
                        [torch.from_numpy(flgs).to(device)],
                        [torch.from_numpy(ap_t - min_xyz).to(device)],
                        [1.0],
                        fixed_zero_origin=True,
                    )
                l_sems10.append(F.softmax(lo['sem10_logits'].float(), dim=-1).cpu().numpy())
                l_insts.append(torch.sigmoid(lo['inst_logit'].float()).cpu().numpy())
                l_seeds.append(torch.sigmoid(lo['seed_logit'].float()).cpu().numpy())
                cen_r = lo['center_off_xyz'].float().cpu().numpy()
                cen_abs = pts_r + cen_r + min_xyz[None, :]
                cen_abs[:, :2] = _d4_inv_xy_np(cen_abs[:, :2], c0, k_t)
                l_cens.append((cen_abs - xyz_in).astype(np.float32))
                l_embs.append(lo['emb16'].float().cpu().numpy())

                l_stems.append(_d4_inv_xy_np(lo['stem_xy'].float().cpu().numpy() + min_xyz[:2], c0, k_t))
                l_sigs.append(lo['sigma_stem'].float().cpu().numpy())
                l_bases.append(_d4_inv_xy_np(lo['base_xy'].float().cpu().numpy() + min_xyz[:2], c0, k_t))
                l_sig_b.append(lo['sigma_base'].float().cpu().numpy())
                ap_l = lo['apex_xyz'].float().cpu().numpy() + min_xyz[None, :]
                ap_l[:, :2] = _d4_inv_xy_np(ap_l[:, :2], c0, k_t)
                l_apxs.append(ap_l)
                l_sig_a.append(lo['sigma_apex'].float().cpu().numpy())

            l_sem10_st = np.stack(l_sems10, axis=0)
            l_sem9_st = np.concatenate((l_sem10_st[:, :, :8], (l_sem10_st[:, :, 8] + l_sem10_st[:, :, 9])[:, :, None]), axis=-1)
            l_inst_st = np.stack(l_insts, axis=0)
            ls_s = np.stack(l_stems, axis=0)
            ls_b = np.stack(l_bases, axis=0)
            ls_a = np.stack(l_apxs, axis=0)
            l_sem_ep = l_sem9_st.std(axis=0).astype(np.float32)
            l_inst_ep = l_inst_st.std(axis=0).astype(np.float32)
            l_stem_m = ls_s.mean(axis=0).astype(np.float32)
            l_base_m = ls_b.mean(axis=0).astype(np.float32)
            l_apx_m = ls_a.mean(axis=0).astype(np.float32)
            l_emb_m = np.mean(l_embs, axis=0).astype(np.float32)
            l_emb_m = (l_emb_m / np.maximum(np.linalg.norm(l_emb_m, axis=1, keepdims=True), 1e-6)).astype(np.float32)

            buf_l = io.BytesIO()
            np.savez_compressed(
                buf_l,
                sub_idx=sub_idx,
                raw_xyz_rel=xyz_in.astype(np.float32),
                origin_xyz=origin_xyz,
                sem10_probs=l_sem10_st.mean(axis=0).astype(np.float32),
                sem9_probs=l_sem9_st.mean(axis=0).astype(np.float32),
                sem9_epistemic_std=l_sem_ep,
                p_ground_std=l_sem_ep[:, 0],
                p_wood_std=l_sem_ep[:, 1],
                inst_prob=l_inst_st.mean(axis=0).astype(np.float32),
                inst_epistemic_std=l_inst_ep,
                p_inst_std=l_inst_ep,
                seed_prob=np.mean(l_seeds, axis=0).astype(np.float32),
                center_off_xyz=np.mean(l_cens, axis=0).astype(np.float32),
                emb16=l_emb_m,
                stem_xy=l_stem_m,
                stem_offset_xy=(l_stem_m - xyz_in[:, :2]).astype(np.float32),
                sigma_stem=np.mean(l_sigs, axis=0).astype(np.float32),
                sigma_stem_epistemic=np.hypot(ls_s.std(axis=0)[:, 0], ls_s.std(axis=0)[:, 1]).astype(np.float32),
                base_xy=l_base_m,
                base_offset_xy=(l_base_m - xyz_in[:, :2]).astype(np.float32),
                sigma_base=np.mean(l_sig_b, axis=0).astype(np.float32),
                sigma_base_epistemic=np.hypot(ls_b.std(axis=0)[:, 0], ls_b.std(axis=0)[:, 1]).astype(np.float32),
                apex_xyz=l_apx_m,
                apex_offset_xyz=(l_apx_m - xyz_in).astype(np.float32),
                sigma_apex=np.mean(l_sig_a, axis=0).astype(np.float32),
            )
            z_lite.writestr(f'{key}.npz', buf_l.getvalue())

    z_lite.close()
    eval_zip.close()

    # H100 batched B=8 GPU throughput benchmark
    bench_res: dict[str, Any] = {'device': torch.cuda.get_device_name(0), 'n_eval_crops': len(manifest['crops'])}
    with torch.no_grad():
        pts_b = [torch.from_numpy(x[0] - x[0].min(axis=0, keepdims=True)).to(device) for x in bench_batches]
        ph_b = [torch.from_numpy(x[1]).to(device) for x in bench_batches]
        fl_b = [torch.from_numpy(x[2]).to(device) for x in bench_batches]
        ap_b = [torch.from_numpy(x[3] - x[0].min(axis=0)).to(device) for x in bench_batches]
        hp_b = [1.0] * len(pts_b)
        tot_pts_b = sum(len(x) for x in pts_b)
        for _ in range(2):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _ = teacher.forward_batch(pts_b, ph_b, fl_b, ap_b, hp_b, run_panoptic_decoder=True)
                _ = student.forward_batch(pts_b, ph_b, fl_b, ap_b, hp_b, fixed_zero_origin=True)
        torch.cuda.synchronize()
        tb0 = time.perf_counter()
        for _ in range(10):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _ = teacher.forward_batch(pts_b, ph_b, fl_b, ap_b, hp_b, run_panoptic_decoder=True)
        torch.cuda.synchronize()
        base_ms = (time.perf_counter() - tb0) * 1000.0 / (10 * len(pts_b))

        tl0 = time.perf_counter()
        for _ in range(10):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _ = student.forward_batch(pts_b, ph_b, fl_b, ap_b, hp_b, fixed_zero_origin=True)
        torch.cuda.synchronize()
        lite_ms = (time.perf_counter() - tl0) * 1000.0 / (10 * len(pts_b))

    bench_res['base_ms_per_crop'] = round(base_ms, 2)
    bench_res['lite_ms_per_crop'] = round(lite_ms, 2)
    bench_res['base_pts_per_sec'] = int(tot_pts_b / len(pts_b) / (base_ms / 1000.0))
    bench_res['lite_pts_per_sec'] = int(tot_pts_b / len(pts_b) / (lite_ms / 1000.0))
    bench_res['projected_1km2_base_sec'] = round(1100.0 * base_ms / 1000.0, 2)
    bench_res['projected_1km2_lite_sec'] = round(1100.0 * lite_ms / 1000.0, 2)
    (out_vol / 'tile_batch_gpu_bench_v14.json').write_text(json.dumps(bench_res, indent=2), encoding='utf-8')
    vol_v14.commit()
    shutil.rmtree(nvme_root, ignore_errors=True)

    elapsed = time.perf_counter() - t_wall0
    gpu_usd = round(elapsed / 3600.0 * H100_USD_PER_HR, 4)
    return {
        'onnx_size_mb': size_fp32_mb,
        'onnx_int8_size_mb': size_int8_mb,
        'onnx_max_abs_diff_5_val_pt': round(max_diff_pt, 7),
        'onnx_max_abs_diff_5_val_c99': round(max_diff_c99, 7),
        'onnx_parity_ok': bool(max_diff_pt < 5e-5 and max_diff_c99 < 5e-4),
        'int8_cls_agreement_5_val': round(int8_cls_agree, 4),
        'val_base': m_base,
        'val_lite': m_lite,
        'lite_wood_ratio_vs_base': round(m_lite['wood_F1'] / max(m_base['wood_F1'], 1e-6), 4),
        'gpu_bench': bench_res,
        'elapsed_sec': round(elapsed, 2),
        'gpu_usd': gpu_usd,
    }


@app.local_entrypoint()
def main(epochs: int = 12, budget: float = 9.0, export_only: bool = False):
    import subprocess
    import sys

    sys.path.insert(0, str(ROOT / 'province_scan'))
    from cost_ledger_v14 import assert_budget_available, record_cost_event

    assert_budget_available('modal', budget)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w_dir = OUT_DIR / 'weights'
    w_dir.mkdir(parents=True, exist_ok=True)
    stem_w = ROOT / 'stemtrace' / 'weights'
    stem_w.mkdir(parents=True, exist_ok=True)

    res = run_stage4_distill_and_eval_v14_remote.remote(
        max_epochs=epochs, max_budget_usd=budget, export_only=export_only,
    )
    (OUT_DIR / 'distill_onnx_audit_v14.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    (OUT_DIR / 'tile_batch_gpu_bench_v14.json').write_text(json.dumps(res.get('gpu_bench', {}), indent=2), encoding='utf-8')

    record_cost_event(
        provider='modal',
        stage='stage4_distill_onnx',
        job_name='modal_distill_v14',
        usd=float(res['gpu_usd']),
        details=f"fp32={res['onnx_size_mb']}MB int8={res['onnx_int8_size_mb']}MB diff_pt={res['onnx_max_abs_diff_5_val_pt']} wood_ratio={res['lite_wood_ratio_vs_base']}",
    )

    downloads = [
        ('ckpts/sylva_omni_lite_v14.pt', w_dir / 'sylva_omni_lite_v14.pt'),
        ('ckpts/sylva_omni_lite_v14.onnx', stem_w / 'sylva_omni_lite_v14.onnx'),
        ('ckpts/sylva_omni_lite_v14_int8.onnx', stem_w / 'sylva_omni_lite_v14_int8.onnx'),
        ('outputs_v14/preds_v14_lite.zip', OUT_DIR / 'preds_v14_lite.zip'),
    ]
    for rpath, lpath in downloads:
        if 'int8' in rpath and not res.get('onnx_int8_size_mb'):
            continue
        lpath.parent.mkdir(parents=True, exist_ok=True)
        with open(lpath, 'wb') as f:
            for chunk in vol_v14.read_file(rpath):
                f.write(chunk)
        print(f'[Stage4 Download] {rpath} -> {lpath} ({lpath.stat().st_size / 1e6:.2f} MB)', flush=True)

    venv_py = 'sys.executable'
    sync_code = (
        "import sys; from pathlib import Path; sys.path.insert(0, 'province_scan'); "
        "from cost_ledger_v14 import load_env_secrets; "
        "tok = load_env_secrets().get('HF_TOKEN', ''); "
        "from huggingface_hub import HfApi; "
        "api = HfApi(token=tok) if tok else None; "
        "[api.upload_file(path_or_fileobj=lp, path_in_repo=rp, repo_id=os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14'), repo_type='dataset') "
        "for lp, rp in ["
        "('outputs/phase10_v14/weights/sylva_omni_lite_v14.pt', 'ckpts/sylva_omni_lite_v14.pt'),"
        "('stemtrace/weights/sylva_omni_lite_v14.onnx', 'ckpts/sylva_omni_lite_v14.onnx'),"
        "('stemtrace/weights/sylva_omni_lite_v14_int8.onnx', 'ckpts/sylva_omni_lite_v14_int8.onnx')"
        "] if Path(lp).exists()] if api else None"
    )
    subprocess.run([venv_py, '-c', sync_code], cwd=str(ROOT), check=True)
    print(f"[Stage 4 DONE] USD=${res['gpu_usd']:.2f} ONNX={res['onnx_size_mb']}MB parity={res['onnx_parity_ok']}", flush=True)
