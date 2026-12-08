#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 1 (Modal H100, <= $24.00 cap): v0=0.05m Sonata/Utonia SSL + Gate 1A/1B Frozen Probes."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import zipfile

import modal

PROVINCE_DIR = Path(__file__).resolve().parent
ROOT = PROVINCE_DIR.parent
OUT_DIR = ROOT / 'outputs' / 'phase10_v14'
H100_USD_PER_HR = 3.95
SEED = 2049

if str(PROVINCE_DIR) not in sys.path:
    sys.path.insert(0, str(PROVINCE_DIR))

try:
    from cost_ledger_v14 import (  # noqa: E402
        assert_budget_available,
        get_provider_totals,
        load_env_secrets,
        record_cost_event,
    )
    _LOCAL_ENV_SECRETS = load_env_secrets()
except ImportError:
    def assert_budget_available(*_a, **_kw):
        return 0.0

    def get_provider_totals(*_a, **_kw):
        return {'modal': 0.0, 'hf_jobs': 0.0, 'nebius': 0.0}

    def load_env_secrets():
        return {'HF_TOKEN': os.environ.get('HF_TOKEN', '')}

    def record_cost_event(*_a, **_kw):
        return {}

    _LOCAL_ENV_SECRETS = load_env_secrets()

HF_REPO_ID = os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14')
app = modal.App('als-v14-app')
vol_v14 = modal.Volume.from_name('als-v14-vol', create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.5.1', index_url='https://download.pytorch.org/whl/cu124')
    .pip_install(
        'spconv-cu124',
        'numpy',
        'scipy',
        'laspy',
        'lazrs',
        'plyfile',
        'requests',
        'huggingface_hub>=0.34.0',
        'hf_transfer',
    )
    .add_local_python_source('stemtrace')
)


def _stage_zips_to_nvme(src_subdir: str, dst_subdir: str, *, pattern: str = '*.zip') -> list[tuple[str, str]]:
    src = Path(f'/vol_v14/{src_subdir}')
    dst = Path(f'/tmp/{dst_subdir}')
    dst.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, str]] = []
    for zp in sorted(src.glob(pattern)):
        lp = dst / zp.name
        if not lp.exists() or lp.stat().st_size != zp.stat().st_size:
            shutil.copy2(zp, lp)
        with zipfile.ZipFile(lp, 'r') as zf:
            for nm in zf.namelist():
                if nm.endswith('.npz'):
                    items.append((str(lp), nm))
    return items


@app.function(
    image=gpu_image,
    gpu='H100',
    cpu=12.0,
    memory=65536,
    volumes={'/vol_v14': vol_v14},
    secrets=[modal.Secret.from_dict({'HF_TOKEN': _LOCAL_ENV_SECRETS.get('HF_TOKEN', '')})],
    timeout=36000,
)
def run_ssl_v14_remote(max_epochs: int = 6, max_budget_usd: float = 21.0, resume: bool = True) -> dict:
    """Clean-room Sonata/Utonia multi-domain EMA masked-voxel SSL (`v0=0.05m`, 12-bit, spconv + FlashSDPA)."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    from stemtrace.models.sylva_omni_v14 import (
        SylvaOmniEncoderV14,
        build_phys_7ch_from_npz_v14,
        transfer_mit_ptv3_weights_v14,
    )

    t_wall0 = time.perf_counter()
    vol_v14.reload()
    device = torch.device('cuda')
    torch.manual_seed(SEED)

    ssl_items = _stage_zips_to_nvme('ssl_omni_v14', 'nvme_v14_ssl')
    random.Random(SEED).shuffle(ssl_items)
    print(f'[SSL v14] Staged {len(ssl_items):,} multi-domain SSL tiles (v0=0.05m) on local NVMe', flush=True)
    assert len(ssl_items) >= 4000

    class SSLMultiDomainDatasetV14(Dataset):
        def __init__(self, items):
            self.items = items
            self._zcache: dict[str, zipfile.ZipFile] = {}
            self._cnt = 0

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            self._cnt += 1
            rng = np.random.default_rng((idx * 1000003 + self._cnt * 7919) % (2 ** 31 - 1))
            zp, nm = self.items[idx]
            zf = self._zcache.get(zp)
            if zf is None:
                zf = zipfile.ZipFile(zp, 'r')
                self._zcache[zp] = zf
            with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                xyz, phys, flgs = build_phys_7ch_from_npz_v14(d)

            th = float(rng.uniform(0.0, 2.0 * math.pi))
            ct, st = math.cos(th), math.sin(th)
            R = np.array([[ct, -st], [st, ct]], dtype=np.float32)
            cxy = xyz[:, :2].mean(axis=0, keepdims=True)
            xyz[:, :2] = (xyz[:, :2] - cxy) @ R.T + cxy
            xyz = xyz - xyz.min(axis=0, keepdims=True)

            if len(xyz) > 48000:
                sel_t = np.sort(rng.choice(len(xyz), size=48000, replace=False))
                xyz_t, ph_t = xyz[sel_t], phys[sel_t]
            else:
                xyz_t, ph_t = xyz, phys

            drop_rate = float(rng.uniform(0.35, 0.62))
            keep_s = rng.random(len(xyz_t)) >= drop_rate
            xmin, xmax = float(xyz_t[:, 0].min()), float(xyz_t[:, 0].max())
            ymin, ymax = float(xyz_t[:, 1].min()), float(xyz_t[:, 1].max())
            for _ in range(3):
                bx = float(rng.uniform(xmin, max(xmin + 1.0, xmax)))
                by = float(rng.uniform(ymin, max(ymin + 1.0, ymax)))
                keep_s &= (np.abs(xyz_t[:, 0] - bx) > 2.2) | (np.abs(xyz_t[:, 1] - by) > 2.2)
            if int(keep_s.sum()) < 800:
                sel_s = np.sort(rng.choice(len(xyz_t), size=min(len(xyz_t), 2000), replace=False))
                xyz_s, ph_s = xyz_t[sel_s].copy(), ph_t[sel_s].copy()
            else:
                xyz_s, ph_s = xyz_t[keep_s].copy(), ph_t[keep_s].copy()
            xyz_s += rng.normal(0.0, 0.015, size=xyz_s.shape).astype(np.float32)

            return {
                'xyz_t': xyz_t, 'phys_t': ph_t, 'flags_t': flgs.copy(),
                'xyz_s': xyz_s, 'phys_s': ph_s, 'flags_s': flgs.copy(),
            }

    ds = SSLMultiDomainDatasetV14(ssl_items)
    sampler = torch.utils.data.RandomSampler(ds, replacement=False, num_samples=min(len(ds), 32000))
    loader = DataLoader(
        ds, batch_size=4, sampler=sampler, num_workers=8, collate_fn=lambda b: b,
        pin_memory=True, persistent_workers=True, drop_last=True,
    )

    student = SylvaOmniEncoderV14(v0=0.05, use_spconv=True, patch_size=1024).to(device)
    teacher = SylvaOmniEncoderV14(v0=0.05, use_spconv=True, patch_size=1024).to(device)
    student.use_grad_ckpt = False  # Verified 10.63 GB peak on A100 @ 42k no-ckpt

    mit_p = Path('/vol_v14/mit_pretrained/nuscenes_ptv3_base.pth')
    ckpt_m = torch.load(str(mit_p), map_location='cpu', weights_only=False)
    sd_raw = ckpt_m.get('state_dict', ckpt_m.get('model', ckpt_m))
    t_rep, _ = transfer_mit_ptv3_weights_v14(student, sd_raw)
    print(f'[SSL v14] MIT PTv3 init: {t_rep["matched_tensors"]} tensors ({t_rep["transfer_fraction"]*100:.1f}%)', flush=True)
    assert float(t_rep['transfer_fraction']) >= 0.98, f'MIT transfer fraction too low: {t_rep}'

    pred_s3 = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256)).to(device)
    pred_s4 = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512)).to(device)
    # 10 channels = fine 0.05m geo_ms0[:, 3:8] + macro 0.75m geo_ms0[:, 14:19]
    geo_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 10)).to(device)

    ckpt_dir = Path('/vol_v14/ckpts')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = ckpt_dir / 'sylva_omni_ssl_encoder_v14.pt'
    start_ep = 1
    history = []

    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    opt = torch.optim.AdamW([
        {'params': list(student.parameters()), 'lr': 1.8e-4, 'weight_decay': 0.04},
        {'params': list(pred_s3.parameters()) + list(pred_s4.parameters()) + list(geo_head.parameters()), 'lr': 3.5e-4, 'weight_decay': 0.02},
    ])
    accum = 2
    steps_per_ep = max(1, (len(loader) + accum - 1) // accum)
    tot_steps = max_epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1.8e-4, 3.5e-4], total_steps=tot_steps, pct_start=0.12)

    if resume and ckpt_p.exists():
        prev = torch.load(str(ckpt_p), map_location='cpu', weights_only=False)
        student.load_state_dict(prev['encoder'], strict=True)
        teacher.load_state_dict(prev.get('teacher', prev['encoder']), strict=False)
        if 'pred_s3' in prev:
            pred_s3.load_state_dict(prev['pred_s3'])
        if 'pred_s4' in prev:
            pred_s4.load_state_dict(prev['pred_s4'])
        if 'geo_head' in prev:
            geo_head.load_state_dict(prev['geo_head'])
        start_ep = int(prev.get('epoch', 0)) + 1
        history = list(prev.get('history', []))
        print(f'[SSL v14] Resuming from epoch {start_ep}', flush=True)

    def _save_ckpt(ep_num: int, batch_done: int = 0) -> None:
        tmp_p = ckpt_p.with_suffix('.pt.tmp')
        torch.save({
            'epoch': ep_num,
            'batch': batch_done,
            'encoder': student.state_dict(),
            'teacher': teacher.state_dict(),
            'pred_s3': pred_s3.state_dict(),
            'pred_s4': pred_s4.state_dict(),
            'geo_head': geo_head.state_dict(),
            'history': history,
            'v0': 0.05,
        }, str(tmp_p))
        os.replace(tmp_p, ckpt_p)
        vol_v14.commit()

    def _pack_12bit_keys(bs: torch.Tensor, qs: torch.Tensor) -> torch.Tensor:
        return (bs.long() << 36) | (qs[:, 0].clamp(0, 4095) << 24) | (qs[:, 1].clamp(0, 4095) << 12) | qs[:, 2].clamp(0, 4095)

    def _match_voxel_loss(fs, qs, bs, ft, qt, bt, pred_h):
        ks = _pack_12bit_keys(bs, qs)
        kt = _pack_12bit_keys(bt, qt)
        ord_t = torch.argsort(kt)
        kt_s = kt[ord_t]
        pos = torch.clamp(torch.searchsorted(kt_s, ks), 0, max(len(kt_s) - 1, 0))
        m = kt_s[pos] == ks
        if int(m.sum()) < 16:
            return fs.float().sum() * 0.0
        p_s = pred_h(fs[m]).float()
        t_v = ft[ord_t[pos[m]]].float().detach()
        t_v = F.layer_norm(t_v, (t_v.shape[-1],))
        cos_l = 1.0 - F.cosine_similarity(p_s, t_v, dim=-1).mean()
        l1_l = F.smooth_l1_loss(F.normalize(p_s, dim=-1), F.normalize(t_v, dim=-1))
        return cos_l + l1_l

    def _forward_and_loss(pts_s, phs_s, fls_s, pts_t, phs_t, fls_t, ap_b, hp_b):
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            t_enc = teacher.forward_hierarchy(pts_t, phs_t, fls_t, ap_b, hp_b, fixed_zero_origin=True)

        with torch.autocast('cuda', dtype=torch.bfloat16):
            s_enc = student.forward_hierarchy(pts_s, phs_s, fls_s, ap_b, hp_b, fixed_zero_origin=True)
            f4_s, _, q4_s, b4_s = s_enc['s4'][:4]
            f4_t, _, q4_t, b4_t = t_enc['s4'][:4]
            f3_s, _, q3_s, b3_s = s_enc['s3'][:4]
            f3_t, _, q3_t, b3_t = t_enc['s3'][:4]
            f2_s, _, q2_s, b2_s = s_enc['s2'][:4]

            l4 = _match_voxel_loss(f4_s, q4_s, b4_s, f4_t, q4_t, b4_t, pred_s4)
            l3 = _match_voxel_loss(f3_s, q3_s, b3_s, f3_t, q3_t, b3_t, pred_s3)

            _, _, q2_t, b2_t, t_inv_1to2 = t_enc['s2'][:5]
            t_inv_0to1 = t_enc['s1'][4]
            t_inv_0to2 = t_inv_1to2[t_inv_0to1]
            t_geo_ms = torch.cat((t_enc['geo_ms0'][:, 3:8], t_enc['geo_ms0'][:, 14:19]), dim=-1).float()
            geo_t2 = torch.zeros((len(q2_t), 10), device=device, dtype=torch.float32)
            den2_t = torch.bincount(t_inv_0to2, minlength=len(q2_t)).float().clamp_min(1.0).unsqueeze(-1)
            geo_t2.index_add_(0, t_inv_0to2, t_geo_ms)
            geo_t2 = geo_t2 / den2_t

            ks2 = _pack_12bit_keys(b2_s, q2_s)
            kt2 = _pack_12bit_keys(b2_t, q2_t)
            ord_t2 = torch.argsort(kt2)
            kt2_s = kt2[ord_t2]
            pos2 = torch.clamp(torch.searchsorted(kt2_s, ks2), 0, max(len(kt2_s) - 1, 0))
            m_g = kt2_s[pos2] == ks2
            if int(m_g.sum()) >= 16:
                l_geo = F.smooth_l1_loss(torch.sigmoid(geo_head(f2_s[m_g]).float()), geo_t2[ord_t2[pos2[m_g]]].detach())
            else:
                l_geo = f2_s.float().sum() * 0.0

            return (l4 + l3 + 0.5 * l_geo) / float(accum)

    apx_zero = torch.zeros(3, device=device)
    budget_stop = False
    for ep in range(start_ep, max_epochs + 1):
        elapsed_usd = H100_USD_PER_HR * (time.perf_counter() - t_wall0) / 3600.0
        if elapsed_usd >= max_budget_usd - 1.2:
            print(f'[SSL v14] Clean budget stop at ${elapsed_usd:.2f}', flush=True)
            break

        student.train()
        ep_t0 = time.perf_counter()
        win_t0 = ep_t0
        losses = []
        opt.zero_grad(set_to_none=True)

        for bi, batch in enumerate(loader):
            pts_s = [torch.from_numpy(x['xyz_s']).to(device, non_blocking=True) for x in batch]
            phs_s = [torch.from_numpy(x['phys_s']).to(device, non_blocking=True) for x in batch]
            fls_s = [torch.from_numpy(x['flags_s']).to(device, non_blocking=True) for x in batch]
            pts_t = [torch.from_numpy(x['xyz_t']).to(device, non_blocking=True) for x in batch]
            phs_t = [torch.from_numpy(x['phys_t']).to(device, non_blocking=True) for x in batch]
            fls_t = [torch.from_numpy(x['flags_t']).to(device, non_blocking=True) for x in batch]
            B = len(batch)
            ap_b, hp_b = [apx_zero] * B, [0.0] * B

            try:
                loss = _forward_and_loss(pts_s, phs_s, fls_s, pts_t, phs_t, fls_t, ap_b, hp_b)
                loss.backward()
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                student.use_grad_ckpt = True
                print('[SSL v14] OOM triggered -> enabling student.use_grad_ckpt=True cleanly', flush=True)
                loss = _forward_and_loss(pts_s, phs_s, fls_s, pts_t, phs_t, fls_t, ap_b, hp_b)
                loss.backward()

            losses.append(float(loss.item()) * accum)

            if ((bi + 1) % accum == 0) or (bi + 1 == len(loader)):
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                prog = float(len(history) * steps_per_ep + bi // accum) / max(float(tot_steps), 1.0)
                ema = 0.994 + 0.0055 * min(max(prog, 0.0), 1.0)
                with torch.no_grad():
                    for ps, pt in zip(student.parameters(), teacher.parameters()):
                        pt.data.mul_(ema).add_(ps.data, alpha=1.0 - ema)

            nb = bi + 1
            if (nb == 20) or (nb % 250 == 0):
                now = time.perf_counter()
                elapsed_usd = H100_USD_PER_HR * (now - t_wall0) / 3600.0
                win_cnt = 20 if nb == 20 else 250
                ms_per_b = 1000.0 * (now - win_t0) / float(win_cnt)
                win_t0 = now
                recent_l = float(np.mean(losses[-min(len(losses), 250):])) if losses else 0.0
                print(f'[SSL v14 ep {ep} b {nb}/{len(loader)}] loss={recent_l:.4f} ms/b={ms_per_b:.1f} usd={elapsed_usd:.2f}', flush=True)

            if nb % 1500 == 0:
                _save_ckpt(ep, batch_done=nb)

            if nb % 100 == 0:
                elapsed_usd = H100_USD_PER_HR * (time.perf_counter() - t_wall0) / 3600.0
                if elapsed_usd >= max_budget_usd - 1.2:
                    mean_cur = float(np.mean(losses)) if losses else 0.0
                    history.append({'epoch': ep, 'partial_batches': nb, 'loss': round(mean_cur, 4), 'total_usd': round(elapsed_usd, 3)})
                    _save_ckpt(ep, batch_done=nb)
                    print(f'[SSL v14] Reached budget ceiling (${elapsed_usd:.2f}); atomic ckpt saved.', flush=True)
                    budget_stop = True
                    break

        if budget_stop:
            break

        mean_l = float(np.mean(losses)) if losses else 0.0
        ep_s = time.perf_counter() - ep_t0
        tot_usd = H100_USD_PER_HR * (time.perf_counter() - t_wall0) / 3600.0
        history.append({'epoch': ep, 'loss': round(mean_l, 4), 'ep_sec': round(ep_s, 1), 'total_usd': round(tot_usd, 3)})
        print(f'[SSL v14] Epoch {ep}/{max_epochs} loss={mean_l:.4f} ({ep_s:.1f}s, total=${tot_usd:.2f})', flush=True)
        _save_ckpt(ep, batch_done=len(loader))

    hf_pushed = False
    hf_tok = os.environ.get('HF_TOKEN', '')
    if hf_tok and ckpt_p.exists():
        try:
            os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
            from huggingface_hub import HfApi
            HfApi(token=hf_tok).upload_file(
                path_or_fileobj=str(ckpt_p),
                path_in_repo='ckpts/sylva_omni_ssl_encoder_v14.pt',
                repo_id=HF_REPO_ID,
                repo_type='dataset',
                commit_message='Upload SylvaOmni-v2 v0=0.05m SSL encoder checkpoint',
            )
            hf_pushed = True
        except Exception as e:
            print(f'[SSL v14] Warning HF upload skipped: {e}', flush=True)

    tot_usd_f = H100_USD_PER_HR * (time.perf_counter() - t_wall0) / 3600.0
    return {
        'ckpt_path': str(ckpt_p),
        'n_ssl_tiles': len(ssl_items),
        'mit_transfer': t_rep,
        'grad_ckpt_enabled': bool(student.use_grad_ckpt),
        'history': history,
        'hf_pushed': hf_pushed,
        'gpu_usd': round(tot_usd_f, 4),
    }


@app.function(image=gpu_image, gpu='H100', cpu=8.0, memory=49152, volumes={'/vol_v14': vol_v14}, timeout=3600)
def run_stage1_gates_v14_remote() -> dict:
    """Gate 1A (Frozen Encoders): MIT PTv3 Init vs SylvaOmni-v2 SSL on 4-class Forestry & 9-class Unified Structures."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from stemtrace.models.sylva_omni_v14 import (
        UNSPLIT_TREE_SEM_V14,
        SylvaOmniEncoderV14,
        build_phys_7ch_from_npz_v14,
        build_phys_7ch_np,
        transfer_mit_ptv3_weights_v14,
    )
    from stemtrace.physics.synthetic_structures_v14 import inject_synthetic_structures_v14

    t_wall0 = time.perf_counter()
    vol_v14.reload()
    device = torch.device('cuda')

    class _ResMLPProbe(nn.Module):
        def __init__(self, in_dim: int, hid_dim: int, n_cls: int):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.LayerNorm(hid_dim), nn.GELU())
            self.res = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hid_dim, hid_dim))
            self.out = nn.Linear(hid_dim, n_cls)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            return self.out(h + self.res(h))

    def _eval_frozen_probe(
        enc: SylvaOmniEncoderV14,
        n_classes: int,
        tr_items: list,
        va_items: list,
        *,
        is_struct_probe: bool = False,
        class_names: list[str] | None = None,
        synth_aug_count: int = 0,
    ) -> dict:
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        ap_z = torch.zeros(3, device=device)

        def _remap_sem(sem_raw: 'np.ndarray') -> 'np.ndarray':
            if not is_struct_probe:
                return np.where((sem_raw >= 0) & (sem_raw <= 3), sem_raw, -1)
            # Unified 9-class Struct probe: 0:Ground, 1:Tree(1|2|10), 2:LowVeg(3), 3:Building(4), 4:Tower(5), 5:Powerline(6), 6:Pole(7), 7:Car(8), 8:TruckBridge(9)
            out_s = np.full(len(sem_raw), -1, dtype=np.int64)
            out_s[sem_raw == 0] = 0
            out_s[np.isin(sem_raw, (1, 2, UNSPLIT_TREE_SEM_V14))] = 1
            out_s[sem_raw == 3] = 2
            out_s[sem_raw == 4] = 3
            out_s[sem_raw == 5] = 4
            out_s[sem_raw == 6] = 5
            out_s[sem_raw == 7] = 6
            out_s[sem_raw == 8] = 7
            out_s[sem_raw == 9] = 8
            return out_s

        def _extract(items_sub, n_synth_inject: int, seed_base: int):
            feats, ys = [], []
            zc = {}
            rng_s = np.random.default_rng(seed_base)
            for idx_i, (zp, nm) in enumerate(items_sub):
                zf = zc.setdefault(zp, zipfile.ZipFile(zp, 'r'))
                with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                    xyz, ph, fl = build_phys_7ch_from_npz_v14(d)
                    sem_raw = np.asarray(d['sem'], dtype=np.int64)
                    if n_synth_inject > 0 and idx_i < n_synth_inject:
                        inj = inject_synthetic_structures_v14(
                            xyz, sem=sem_raw, inst=np.full(len(xyz), -1, dtype=np.int32),
                            rn=np.ones(len(xyz), dtype=np.float32), nr=np.ones(len(xyz), dtype=np.float32), inten=ph[:, 3],
                            min_height_m=22.0, max_height_m=64.0, density_scale=0.35, rng=rng_s,
                        )
                        xyz = (inj['xyz'] - inj['xyz'].min(axis=0, keepdims=True)).astype(np.float32)
                        ph, _ = build_phys_7ch_np(len(xyz), ret_num=inj['ret_num'], num_ret=inj['num_ret'], inten_pct=inj['inten_pct'])
                        sem_raw = np.asarray(inj['sem'], dtype=np.int64)
                    sem = _remap_sem(sem_raw)
                    if int((sem >= 0).sum()) < 64:
                        continue
                    if len(xyz) > 36000:
                        sel = np.sort(np.random.default_rng(14 + idx_i).choice(len(xyz), size=36000, replace=False))
                        xyz, ph, sem = xyz[sel], ph[sel], sem[sel]
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    out = enc.forward_hierarchy(
                        [torch.from_numpy(xyz).to(device)], [torch.from_numpy(ph).to(device)], [torch.from_numpy(fl).to(device)],
                        [ap_z], [0.0], fixed_zero_origin=True,
                    )
                    ip0 = out['inv_pt_v0']
                    ip1 = out['s1'][4][ip0]
                    ip2 = out['s2'][4][ip1]
                    ip3 = out['s3'][4][ip2]
                    ft = torch.cat((out['s0'][0][ip0], out['s1'][0][ip1], out['s2'][0][ip2], out['s3'][0][ip3], out['geo_ms0'][ip0]), dim=-1).float().cpu()
                ok = sem >= 0
                feats.append(ft[torch.from_numpy(ok)])
                ys.append(torch.from_numpy(sem[ok]))
            return torch.cat(feats, dim=0), torch.cat(ys, dim=0)

        xf_tr, y_tr = _extract(tr_items, synth_aug_count, 7714)
        xf_va, y_va = _extract(va_items, max(0, synth_aug_count // 2), 8814)
        xf_tr = torch.nan_to_num(xf_tr, nan=0.0, posinf=0.0, neginf=0.0)
        xf_va = torch.nan_to_num(xf_va, nan=0.0, posinf=0.0, neginf=0.0)
        mu = xf_tr.mean(dim=0, keepdim=True)
        sd = xf_tr.std(dim=0, keepdim=True).clamp_min(1e-4)
        xf_tr = ((xf_tr - mu) / sd).clamp(-8.0, 8.0)
        xf_va = ((xf_va - mu) / sd).clamp(-8.0, 8.0)

        head = _ResMLPProbe(xf_tr.shape[1], 256, n_classes).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22, eta_min=1e-4)
        cnts = torch.bincount(y_tr, minlength=n_classes).float().clamp_min(1.0)
        cw = (cnts.max() / cnts).pow(0.30).clamp_max(6.0).to(device) if is_struct_probe else None
        n_tr = len(xf_tr)
        for _ in range(22):
            perm = torch.randperm(n_tr)
            for s0 in range(0, n_tr, 16384):
                idx = perm[s0:s0 + 16384]
                loss = F.cross_entropy(head(xf_tr[idx].to(device)), y_tr[idx].to(device), weight=cw)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

        head.eval()
        with torch.no_grad():
            pr = torch.cat([head(xf_va[s0:s0 + 32768].to(device)).argmax(dim=-1).cpu() for s0 in range(0, len(xf_va), 32768)])
        ious, per_c = [], {}
        for c in range(n_classes):
            gt_c = y_va == c
            if int(gt_c.sum()) < 50:
                continue
            pr_c = pr == c
            val_iou = int((gt_c & pr_c).sum()) / max(int((gt_c | pr_c).sum()), 1)
            ious.append(val_iou)
            cname = class_names[c] if class_names and c < len(class_names) else str(c)
            per_c[cname] = round(val_iou, 4)
        oa = float((pr == y_va).float().mean().item())
        del xf_tr, xf_va, y_tr, y_va
        return {'oa': round(oa, 4), 'miou': round(float(np.mean(ious)), 4), 'per_class': per_c}

    wl_prefixes = ('forinst_v1', 'segforests', 'fsm_uls_syn')
    rng_f = random.Random(14)
    tr_f = [x for x in _stage_zips_to_nvme('labeled_omni_v14', 'nvme_v14_lbl', pattern='*_train.zip') if any(Path(x[0]).name.startswith(p) for p in wl_prefixes)]
    va_f = [x for x in _stage_zips_to_nvme('labeled_omni_v14', 'nvme_v14_lbl', pattern='*_val.zip') if any(Path(x[0]).name.startswith(p) for p in wl_prefixes)]
    rng_f.shuffle(tr_f); rng_f.shuffle(va_f)
    tr_f_probe, va_f_probe = tr_f[:180], va_f[:36]

    st_tr_real = [x for x in _stage_zips_to_nvme('labeled_struct_v14', 'nvme_v14_st') if '_val' not in Path(x[0]).name]
    st_va_real = _stage_zips_to_nvme('labeled_struct_v14', 'nvme_v14_st', pattern='*_val*.zip')
    rng_f.shuffle(st_tr_real); rng_f.shuffle(st_va_real)
    tr_f_tail = tr_f[-40:]
    st_tr = tr_f_tail + st_tr_real[:120]
    st_va = va_f[:20] + st_va_real[:60]

    for_names = ['Ground', 'TreeWood', 'TreeLeaf', 'LowVeg']
    struct_names = ['Ground', 'Tree', 'LowVeg', 'Building', 'Tower', 'Powerline', 'Pole', 'Car', 'TruckBridge']

    mit_enc = SylvaOmniEncoderV14(v0=0.05, use_spconv=True, patch_size=1024).to(device)
    ck_m = torch.load('/vol_v14/mit_pretrained/nuscenes_ptv3_base.pth', map_location='cpu', weights_only=False)
    transfer_mit_ptv3_weights_v14(mit_enc, ck_m.get('state_dict', ck_m.get('model', ck_m)))
    res_mit = _eval_frozen_probe(mit_enc, 4, tr_f_probe, va_f_probe, is_struct_probe=False, class_names=for_names)
    del mit_enc

    ssl_enc = SylvaOmniEncoderV14(v0=0.05, use_spconv=True, patch_size=1024).to(device)
    ck_s = torch.load('/vol_v14/ckpts/sylva_omni_ssl_encoder_v14.pt', map_location='cpu', weights_only=False)
    ssl_enc.load_state_dict(ck_s['encoder'], strict=True)
    res_ssl_for = _eval_frozen_probe(ssl_enc, 4, tr_f_probe, va_f_probe, is_struct_probe=False, class_names=for_names)
    res_ssl_str = _eval_frozen_probe(ssl_enc, 9, st_tr, st_va, is_struct_probe=True, class_names=struct_names, synth_aug_count=min(40, len(tr_f_tail)))

    dt = time.perf_counter() - t_wall0
    usd = H100_USD_PER_HR * dt / 3600.0
    gain = round(res_ssl_for['miou'] - res_mit['miou'], 4)
    print(f'[Gate 1A v14] MIT={res_mit["miou"]:.4f} -> SSL={res_ssl_for["miou"]:.4f} (gain={gain:+.4f}), Struct9={res_ssl_str["miou"]:.4f}', flush=True)
    return {
        'mit_forestry_probe': res_mit,
        'ssl_forestry_probe': res_ssl_for,
        'forestry_gain_miou': gain,
        'ssl_struct9_probe': res_ssl_str,
        'elapsed_sec': round(dt, 1),
        'gpu_usd': round(usd, 4),
    }


@app.function(image=gpu_image, gpu='H100', cpu=8.0, memory=49152, volumes={}, timeout=2400)
def run_ephemeral_dales_probe_v14_remote(ckpt_bytes: bytes, *, epochs: int = 30) -> dict:
    """Gate 1B Ephemeral 0-volume frozen-encoder probe on DALES-2 (downloads to /tmp, wipes immediately, logs ONLY metrics)."""
    import laspy
    import numpy as np
    import requests
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from stemtrace.models.sylva_omni_v14 import SylvaOmniEncoderV14, build_phys_7ch_np

    class _DalesResMLP(nn.Module):
        def __init__(self, in_dim: int, n_cls: int = 8):
            super().__init__()
            self.l1 = nn.Sequential(nn.Linear(in_dim, 384), nn.LayerNorm(384), nn.GELU())
            self.l2 = nn.Sequential(nn.Linear(384, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.1), nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU())
            self.head = nn.Linear(256, n_cls)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.l2(self.l1(x)))

    t0 = time.perf_counter()
    device = torch.device('cuda')
    enc = SylvaOmniEncoderV14(v0=0.05, use_spconv=True, patch_size=1024).to(device).eval()
    ck = torch.load(io.BytesIO(ckpt_bytes), map_location='cpu', weights_only=False)
    sd = ck.get('encoder', ck.get('model', ck))
    if any(k.startswith('encoder.') for k in sd):
        sd = {k[len('encoder.'):]: v for k, v in sd.items() if k.startswith('encoder.')}
    enc.load_state_dict(sd, strict=True)
    for p in enc.parameters():
        p.requires_grad_(False)

    work = Path('/tmp/dales2_ephem_v14')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        api = requests.get('https://huggingface.co/api/datasets/mbendjilali/DALES-2/tree/main', timeout=30).json()
        files, queue = [], (['data'] if any(x['path'] == 'data' for x in api) else [''])
        for sub in queue:
            u = f'https://huggingface.co/api/datasets/mbendjilali/DALES-2/tree/main/{sub}' if sub else 'https://huggingface.co/api/datasets/mbendjilali/DALES-2/tree/main'
            for ent in requests.get(u, timeout=30).json():
                if ent['type'] == 'directory':
                    queue.append(ent['path'])
                elif ent['path'].lower().endswith(('.laz', '.las')):
                    files.append(ent['path'])

        tr_files = [f for f in files if 'train' in f.lower()][:24] or files[:18]
        te_files = [f for f in files if 'test' in f.lower()][:12] or files[18:28]

        d2_map = {0: 0, 1: 1, 5: 1, 2: 2, 6: 2, 7: 3, 8: 3, 3: 4, 4: 5, 9: 6, 10: 6, 11: 6, 12: 7, 13: 7, 14: 7}
        names_8 = ['Ground', 'Vegetation', 'Cars', 'Trucks', 'Powerlines', 'Fences', 'Poles', 'Buildings']
        ap_z = torch.zeros(3, device=device)

        sess_dl = requests.Session()

        def _extract_dales(file_list, max_tiles_per_file: int):
            feats, ys = [], []
            for fi, rpath in enumerate(file_list):
                lp = work / f'dl_{fi}.laz'
                las = None
                for att in range(6):
                    try:
                        with sess_dl.get(
                            f'https://huggingface.co/datasets/mbendjilali/DALES-2/resolve/main/{rpath}',
                            stream=True, timeout=(20, 120),
                        ) as r:
                            r.raise_for_status()
                            with open(lp, 'wb') as fw:
                                for ch in r.iter_content(2 * 1024 * 1024):
                                    if ch:
                                        fw.write(ch)
                        las = laspy.read(str(lp))
                        break
                    except Exception:
                        lp.unlink(missing_ok=True)
                        time.sleep(min(8.0, 1.5 * (att + 1)))
                lp.unlink(missing_ok=True)
                if las is None:
                    continue
                xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
                raw_c = np.asarray(las.classification, dtype=np.int32)
                dims = set(las.point_format.dimension_names)
                rn = np.asarray(las.return_number, dtype=np.float32) if 'return_number' in dims else None
                nr = np.asarray(las.number_of_returns, dtype=np.float32) if 'number_of_returns' in dims else None
                iraw = np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None

                x0, y0 = float(xyz[:, 0].min()), float(xyz[:, 1].min())
                cands = [(tx, ty) for tx in np.arange(x0, max(x0 + 1.0, float(xyz[:, 0].max()) - 10.0), 60.0)
                         for ty in np.arange(y0, max(y0 + 1.0, float(xyz[:, 1].max()) - 10.0), 60.0)]
                random.Random(914 + fi).shuffle(cands)
                tile_cnt = 0
                for tx, ty in cands:
                    if tile_cnt >= max_tiles_per_file:
                        break
                    m = (xyz[:, 0] >= tx) & (xyz[:, 0] < tx + 60.0) & (xyz[:, 1] >= ty) & (xyz[:, 1] < ty + 60.0)
                    if int(m.sum()) < 2500:
                        continue
                    idx = np.flatnonzero(m)
                    if len(idx) > 48000:
                        idx = np.sort(np.random.default_rng(fi * 100 + tile_cnt).choice(idx, size=48000, replace=False))
                    txyz = (xyz[idx] - xyz[idx].min(axis=0, keepdims=True)).astype(np.float32)
                    ph, fl = build_phys_7ch_np(
                        len(idx),
                        ret_num=(rn[idx] if rn is not None else None),
                        num_ret=(nr[idx] if nr is not None else None),
                        inten_raw=(iraw[idx] if iraw is not None else None),
                    )
                    yc = np.full(len(idx), -1, dtype=np.int64)
                    for rk, tk in d2_map.items():
                        yc[raw_c[idx] == rk] = tk
                    if int((yc >= 0).sum()) < 500:
                        continue
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        out = enc.forward_hierarchy(
                            [torch.from_numpy(txyz).to(device)], [torch.from_numpy(ph).to(device)], [torch.from_numpy(fl).to(device)],
                            [ap_z], [0.0], fixed_zero_origin=True,
                        )
                        ip0 = out['inv_pt_v0']
                        ip1 = out['s1'][4][ip0]
                        ip2 = out['s2'][4][ip1]
                        ip3 = out['s3'][4][ip2]
                        ft = torch.cat((out['s0'][0][ip0], out['s1'][0][ip1], out['s2'][0][ip2], out['s3'][0][ip3], out['geo_ms0'][ip0]), dim=-1).float().cpu()
                    ok = yc >= 0
                    feats.append(ft[torch.from_numpy(ok)])
                    ys.append(torch.from_numpy(yc[ok]))
                    tile_cnt += 1
            return torch.cat(feats, dim=0), torch.cat(ys, dim=0)

        xf_tr, y_tr = _extract_dales(tr_files, max_tiles_per_file=6)
        xf_va, y_va = _extract_dales(te_files, max_tiles_per_file=6)
        xf_tr = torch.nan_to_num(xf_tr, nan=0.0, posinf=0.0, neginf=0.0)
        xf_va = torch.nan_to_num(xf_va, nan=0.0, posinf=0.0, neginf=0.0)
        mu = xf_tr.mean(dim=0, keepdim=True)
        sd = xf_tr.std(dim=0, keepdim=True).clamp_min(1e-4)
        xf_tr = ((xf_tr - mu) / sd).clamp(-8.0, 8.0)
        xf_va = ((xf_va - mu) / sd).clamp(-8.0, 8.0)

        probe = _DalesResMLP(xf_tr.shape[1], 8).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        cnts = torch.bincount(y_tr, minlength=8).float().clamp_min(1.0)
        cw = (cnts.max() / cnts).pow(0.35).clamp_max(8.0).to(device)
        n_tr = len(xf_tr)
        for _ in range(epochs):
            perm = torch.randperm(n_tr)
            for s0 in range(0, n_tr, 16384):
                idx = perm[s0:s0 + 16384]
                loss = F.cross_entropy(probe(xf_tr[idx].to(device)), y_tr[idx].to(device), weight=cw)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

        probe.eval()
        with torch.no_grad():
            pr = torch.cat([probe(xf_va[s0:s0 + 32768].to(device)).argmax(dim=-1).cpu() for s0 in range(0, len(xf_va), 32768)])
        per_c = {
            nm: round(int(((pr == ci) & (y_va == ci)).sum()) / max(int(((pr == ci) | (y_va == ci)).sum()), 1), 4)
            for ci, nm in enumerate(names_8)
        }
        oa = float((pr == y_va).float().mean().item())
        miou = float(np.mean(list(per_c.values())))
        del xf_tr, xf_va
    finally:
        shutil.rmtree(work, ignore_errors=True)

    dt = time.perf_counter() - t0
    usd = H100_USD_PER_HR * dt / 3600.0
    print(f'[Gate 1B Ephemeral DALES-2 v14] OA={oa:.4f}, mIoU={miou:.4f}, per_class={per_c}, USD={usd:.4f}', flush=True)
    return {
        'dataset': 'mbendjilali/DALES-2 (ephemeral 0-volume frozen-encoder probe)',
        'encoder_frozen': True, 'volumes_mounted': 0, 'raw_files_wiped_immediately': True, 'probe_weights_discarded': True,
        'overall_accuracy': round(oa, 4), 'mIoU': round(miou, 4), 'per_class_IoU': per_c,
        'elapsed_sec': round(dt, 1), 'gpu_usd': round(usd, 4),
    }


@app.local_entrypoint()
def main(mode: str = 'all', epochs: int = 6, budget: float = 21.0):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w_dir = OUT_DIR / 'weights'
    w_dir.mkdir(parents=True, exist_ok=True)
    ckpt_local = w_dir / 'sylva_omni_ssl_encoder_v14.pt'

    if mode in ('ssl', 'all'):
        modal_spent = float(get_provider_totals().get('modal', 0.0))
        safe_ssl_cap = min(float(budget), max(2.0, 23.60 - modal_spent))
        assert_budget_available('modal', safe_ssl_cap)
        res = run_ssl_v14_remote.remote(max_epochs=epochs, max_budget_usd=safe_ssl_cap, resume=True)
        (OUT_DIR / 'ssl_train_log_v14.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
        record_cost_event(
            provider='modal', stage='stage1_ssl', job_name='run_ssl_v14_remote',
            usd=float(res['gpu_usd']), details=f"epochs={len(res['history'])} n_ssl={res['n_ssl_tiles']}",
        )
        ckpt_local.unlink(missing_ok=True)
        subprocess_cmd = ['modal', 'volume', 'get', 'als-v14-vol', '/ckpts/sylva_omni_ssl_encoder_v14.pt', str(ckpt_local)]
        import subprocess
        subprocess.run(subprocess_cmd, check=True)
        print(f'[SSL v14 Saved] {ckpt_local} ({ckpt_local.stat().st_size / 1e6:.1f} MB)', flush=True)

    if mode in ('gate1a', 'all'):
        assert_budget_available('modal', 1.20)
        g1 = run_stage1_gates_v14_remote.remote()
        (OUT_DIR / 'ssl_gate1_v14.json').write_text(json.dumps(g1, indent=2), encoding='utf-8')
        record_cost_event(
            provider='modal', stage='stage1_gate1a', job_name='run_stage1_gates_v14_remote',
            usd=float(g1['gpu_usd']), details=f"gain={g1['forestry_gain_miou']} struct9={g1['ssl_struct9_probe']['miou']}",
        )
        print('[Gate 1A v14]', json.dumps(g1, indent=2), flush=True)

    if mode in ('gate1b', 'all'):
        assert ckpt_local.exists(), f'Missing {ckpt_local}'
        assert_budget_available('modal', 1.50)
        dres = run_ephemeral_dales_probe_v14_remote.remote(ckpt_local.read_bytes())
        (OUT_DIR / 'dales_ssl_gate1_v14.json').write_text(json.dumps(dres, indent=2), encoding='utf-8')
        record_cost_event(
            provider='modal', stage='stage1_gate1b_dales', job_name='run_ephemeral_dales_probe_v14_remote',
            usd=float(dres['gpu_usd']), details=f"dales_miou={dres['mIoU']} oa={dres['overall_accuracy']}",
        )
        print('[Gate 1B Ephemeral DALES-2 v14]', json.dumps(dres, indent=2), flush=True)
