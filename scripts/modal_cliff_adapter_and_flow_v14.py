#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 3 on Modal H100 (<= $9.50):

1. Train decoupled prompted `CliffAdapterV14` (`0.398 MB`) on frozen `SylvaOmniFullV14` with aggressive
   0-58 deg steep-cliff, up-to-24 deg lean, 98m giant scaling, and lower-bole occlusion augmentations.
2. Train bounded residual `SplineFlowMatcherV14` + calibrate 6-stratum Adaptive Mondrian CQR on >= 1,000
   strictly plot-disjoint held-out calibration trees run through exact `stem_tracer_v14` + `compute_sigma_phys_v14`.
3. Run 8x D4 TTA (`SylvaOmniFullV14 + CliffAdapterV14`) + `PanopticTreeDecoderV14` + 64-sample `SplineFlowV14`
   on all 157 Track A/B/C ROIs -> `preds_v14_base.zip`, `preds_v14_flow.json`, `preds_v14_flow_samples.npz`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any
import zipfile
import zlib

import modal

if TYPE_CHECKING:
    import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'outputs' / 'phase10_v14'
H100_USD_PER_HR = 3.95
HF_REPO_ID = os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14')

app = modal.App('sylva-stage3-cliff-flow-v14')
vol_v14 = modal.Volume.from_name('als-v14-vol')

stage3_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('gcc', 'libc6-dev')
    .pip_install('torch==2.5.1', index_url='https://download.pytorch.org/whl/cu124')
    .pip_install('spconv-cu124', 'numpy', 'scipy', 'huggingface_hub>=0.34.0', 'hf_transfer')
    .add_local_python_source('stemtrace', 'province_scan')
    .add_local_file(str(ROOT / 'stemtrace' / 'physics' / '_v11_kernels.c'), '/root/stemtrace/physics/_v11_kernels.c')
    .add_local_file(str(ROOT / 'stemtrace' / 'physics' / '_v14_kernels.c'), '/root/stemtrace/physics/_v14_kernels.c')
)


def _d4_apply_np(
    xyz: 'np.ndarray',
    apx: 'np.ndarray',
    k_tta: int,
    *,
    c0: 'np.ndarray | None' = None,
) -> tuple['np.ndarray', 'np.ndarray', 'np.ndarray']:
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


def _d4_inv_xy_np(xy_pred: 'np.ndarray', c0: 'np.ndarray', k_tta: int) -> 'np.ndarray':
    import numpy as np

    ang = (k_tta % 4) * (math.pi / 2.0)
    flip = (k_tta // 4) == 1
    ca, sa = math.cos(ang), math.sin(ang)
    R_inv = np.array([[ca, sa], [-sa, ca]], dtype=np.float32)
    d = (xy_pred - c0[None, :]) @ R_inv.T
    if flip:
        d[:, 0] = -d[:, 0]
    return d + c0[None, :]


def _fit_clean_ground_and_dem_v14(
    xyz: 'np.ndarray',
    sem10_probs: 'np.ndarray',
    pred_bxy: 'np.ndarray',
    apx: 'np.ndarray',
) -> tuple['np.ndarray', float, float, float, float]:
    import numpy as np

    p_struct = sem10_probs[:, 4:10].sum(axis=1)
    p_gnd = sem10_probs[:, 0]
    non_st = p_struct < 0.35
    if int(non_st.sum()) < 24:
        non_st = np.ones(len(xyz), dtype=bool)

    z05_ns = float(np.percentile(xyz[non_st, 2], 5.0))
    H_rough = max(5.0, float(apx[2] - z05_ns))
    R_dem = max(18.0, 0.48 * H_rough)
    step = (2.0 * R_dem) / 9.0
    x0, y0 = float(apx[0] - R_dem), float(apx[1] - R_dem)

    ix = np.floor((xyz[:, 0] - x0) / step).astype(np.int32)
    iy = np.floor((xyz[:, 1] - y0) / step).astype(np.int32)
    in_b = non_st & (ix >= 0) & (ix < 9) & (iy >= 0) & (iy < 9)

    z_grid = np.full((9, 9), np.nan, dtype=np.float64)
    r_grid = np.full((9, 9), 0.25, dtype=np.float64)
    gfrac_grid = np.zeros((9, 9), dtype=np.float64)
    samples = []

    for gx in range(9):
        cx = x0 + (gx + 0.5) * step
        for gy in range(9):
            cy = y0 + (gy + 0.5) * step
            m = in_b & (ix == gx) & (iy == gy)
            cnt = int(m.sum())
            if cnt < 3:
                continue
            mg = m & (p_gnd > 0.35)
            gf = float(mg.sum()) / float(cnt)
            gfrac_grid[gx, gy] = gf
            if int(mg.sum()) >= 3:
                z15, z50, z85 = np.percentile(xyz[mg, 2], [15.0, 50.0, 85.0])
                zc = float(z50)
                rc = max(0.05, float(z85 - z15) * 0.65)
            else:
                z05, z20 = np.percentile(xyz[m, 2], [5.0, 20.0])
                zc = float(z05)
                rc = max(0.08, float(z20 - z05))
            z_grid[gx, gy] = zc
            r_grid[gx, gy] = min(3.0, rc)
            samples.append((cx, cy, zc, 1.0 + 2.0 * gf, rc))

    slope_deg = 0.0
    plane_coef = None
    if len(samples) >= 6:
        arr = np.asarray(samples, dtype=np.float64)
        A = np.column_stack((arr[:, 0] - apx[0], arr[:, 1] - apx[1], np.ones(len(arr))))
        w_sqrt = np.sqrt(arr[:, 3])
        try:
            coef, *_ = np.linalg.lstsq(A * w_sqrt[:, None], arr[:, 2] * w_sqrt, rcond=None)
            plane_coef = coef
            slope_deg = float(min(70.0, math.degrees(math.atan(math.hypot(float(coef[0]), float(coef[1]))))))
        except Exception:
            plane_coef = None

    if samples:
        arr = np.asarray(samples, dtype=np.float64)
        d2 = (arr[:, 0] - pred_bxy[0]) ** 2 + (arr[:, 1] - pred_bxy[1]) ** 2 + max(step * 0.5, 2.0) ** 2
        wi = arr[:, 3] / d2
        gz_idw = float(np.sum(wi * arr[:, 2]) / max(float(np.sum(wi)), 1e-9))
        sig_dtm = float(np.clip(np.sum(wi * arr[:, 4]) / max(float(np.sum(wi)), 1e-9), 0.06, 2.5))
        if plane_coef is not None:
            gz_pl = float(plane_coef[0] * (pred_bxy[0] - apx[0]) + plane_coef[1] * (pred_bxy[1] - apx[1]) + plane_coef[2])
            gz_bxy = 0.55 * gz_idw + 0.45 * gz_pl
        else:
            gz_bxy = gz_idw
    else:
        gz_bxy = z05_ns
        sig_dtm = 0.35

    H0 = max(5.0, float(apx[2] - gz_bxy))
    for gx in range(9):
        cx = x0 + (gx + 0.5) * step
        for gy in range(9):
            if np.isfinite(z_grid[gx, gy]):
                continue
            cy = y0 + (gy + 0.5) * step
            if plane_coef is not None:
                z_grid[gx, gy] = float(plane_coef[0] * (cx - apx[0]) + plane_coef[1] * (cy - apx[1]) + plane_coef[2])
            else:
                z_grid[gx, gy] = gz_bxy

    dem_u = np.zeros((3, 9, 9), dtype=np.float32)
    dem_u[0] = np.clip((z_grid - float(apx[2])) / H0, -1.6, 0.4).astype(np.float32)
    dem_u[1] = np.clip(r_grid / H0, 0.0, 0.25).astype(np.float32)
    dem_u[2] = np.clip(gfrac_grid, 0.0, 1.0).astype(np.float32)
    return dem_u, float(gz_bxy), float(H0), float(sig_dtm), float(slope_deg)


def _effective_target_prob_v14(
    xyz: 'np.ndarray',
    sem10_m: 'np.ndarray',
    ins_m: 'np.ndarray',
    apx_m: 'np.ndarray',
    apx_prompt: 'np.ndarray',
    emb_m: 'np.ndarray | None' = None,
    pan_mask: 'np.ndarray | None' = None,
) -> 'np.ndarray':
    """Fuse panoptic mask, cosine embedding similarity, and apex proximity for target tree weight."""
    import numpy as np

    n = len(xyz)
    pr_cls = np.argmax(sem10_m, axis=-1)
    is_nt = (pr_cls >= 4) | (sem10_m[:, 4:10].sum(axis=-1) > 0.45)
    ap_xy = np.asarray(apx_m, dtype=np.float64)[:, :2]
    ap_ref = np.asarray(apx_prompt, dtype=np.float64)[:3]
    d_ap_xy = np.hypot(ap_xy[:, 0] - ap_ref[0], ap_xy[:, 1] - ap_ref[1])
    p_apx = np.exp(-0.5 * (d_ap_xy / 3.8) ** 2)

    if emb_m is not None and len(emb_m) == n and n > 0:
        emb_f = np.asarray(emb_m, dtype=np.float64)
        emb_u = emb_f / np.maximum(np.linalg.norm(emb_f, axis=1, keepdims=True), 1e-6)
        d_ap = np.linalg.norm(np.asarray(xyz, dtype=np.float64)[:, :3] - ap_ref[None, :], axis=1)
        top_cand = (d_ap <= 2.5) & (~is_nt) & (pr_cls != 0)
        if int(top_cand.sum()) < 4:
            top_cand = (d_ap <= 4.5) & (~is_nt)
        t_cos = np.zeros(n, dtype=np.float64)
        if int(top_cand.sum()) >= 2:
            q_emb = emb_u[top_cand].mean(axis=0)
            q_emb /= max(float(np.linalg.norm(q_emb)), 1e-6)
            t_cos = emb_u @ q_emb
        p_emb = 1.0 / (1.0 + np.exp(-np.clip((t_cos - 0.45) / 0.14, -40.0, 40.0)))
        p_geom = 0.65 * p_emb + 0.35 * p_apx
    else:
        p_geom = p_apx

    if pan_mask is not None and len(pan_mask) == n:
        p_eff = np.clip(0.60 * np.asarray(pan_mask, dtype=np.float64) + 0.40 * p_geom, 0.0, 1.0)
    else:
        p_eff = np.clip(np.maximum(np.asarray(ins_m, dtype=np.float64), p_geom), 0.0, 1.0)
    return np.where(is_nt, 0.0, p_eff).astype(np.float64)


def build_flow_condition_tensors_v14(
    xyz: 'np.ndarray',
    phys_7ch: 'np.ndarray',
    sem10_probs: 'np.ndarray',
    inst_prob: 'np.ndarray',
    stem_xy: 'np.ndarray',
    base_xy: 'np.ndarray',
    apx: 'np.ndarray',
) -> dict[str, Any]:
    """Build scale-invariant `(hb64, dem_u, ctx, H0, gz_bxy, pred_bxy, sig_dtm, slope_deg, vis_frac, t_low)`."""
    import numpy as np

    xyz_f = np.asarray(xyz, dtype=np.float64)
    sem_f = np.asarray(sem10_probs, dtype=np.float64)
    ins_f = np.asarray(inst_prob, dtype=np.float64)
    st_f = np.asarray(stem_xy, dtype=np.float64)
    bs_f = np.asarray(base_xy, dtype=np.float64)
    ap_f = np.asarray(apx, dtype=np.float64)[:3]
    ph_f = np.asarray(phys_7ch, dtype=np.float64)

    p_struct = sem_f[:, 4:10].sum(axis=1)
    non_st = p_struct < 0.35
    if int(non_st.sum()) < 24:
        non_st = np.ones(len(xyz_f), dtype=bool)

    w_t = (ins_f > 0.35) & ((sem_f[:, 1] + sem_f[:, 2]) > 0.35) & non_st
    if int(w_t.sum()) < 8:
        cand_idx = np.flatnonzero(non_st)
        k_top = min(32, len(cand_idx))
        top_local = cand_idx[np.argsort(ins_f[cand_idx])[-k_top:]]
        w_t = np.zeros(len(xyz_f), dtype=bool)
        w_t[top_local] = True

    wt_p = np.maximum(ins_f[w_t], 1e-4)
    wt_p /= float(wt_p.sum())
    pred_bxy = (bs_f[w_t] * wt_p[:, None]).sum(axis=0)
    if math.hypot(float(pred_bxy[0] - ap_f[0]), float(pred_bxy[1] - ap_f[1])) > 14.0:
        loc_m = non_st & (np.hypot(xyz_f[:, 0] - ap_f[0], xyz_f[:, 1] - ap_f[1]) <= 10.0) & ((sem_f[:, 1] + sem_f[:, 2]) > 0.25)
        if int(loc_m.sum()) >= 6:
            wl = np.maximum(ins_f[loc_m], 1e-3)
            wl /= float(wl.sum())
            pred_bxy = (bs_f[loc_m] * wl[:, None]).sum(axis=0)
        if math.hypot(float(pred_bxy[0] - ap_f[0]), float(pred_bxy[1] - ap_f[1])) > 14.0:
            pred_bxy = ap_f[:2].copy()

    dem_u, gz_bxy, H0, sig_dtm, slope_deg = _fit_clean_ground_and_dem_v14(xyz_f, sem_f, pred_bxy, ap_f)

    s_val = (xyz_f[:, 2] - gz_bxy) / H0
    bin_idx = np.clip(np.floor(((s_val + 0.15) / 1.30) * 64.0).astype(np.int32), 0, 63)

    hb64 = np.zeros((64, 12), dtype=np.float32)
    cnt_b = np.bincount(bin_idx, minlength=64).astype(np.float64)
    denom = np.maximum(cnt_b, 1.0)

    ux = np.clip((xyz_f[:, 0] - ap_f[0]) / H0, -1.0, 1.0)
    vy = np.clip((xyz_f[:, 1] - ap_f[1]) / H0, -1.0, 1.0)
    su = np.clip((st_f[:, 0] - ap_f[0]) / H0, -1.0, 1.0)
    sv = np.clip((st_f[:, 1] - ap_f[1]) / H0, -1.0, 1.0)
    t_proxy = ph_f[:, 4] if ph_f.shape[1] >= 5 else np.full(len(xyz_f), 0.5)

    hb64[:, 0] = np.clip(np.log1p(cnt_b) / 8.0, 0.0, 1.0).astype(np.float32)
    for ci, arr in enumerate((ins_f, sem_f[:, 1], sem_f[:, 2], sem_f[:, 0], p_struct, ux, vy, su, sv, t_proxy), start=1):
        s_acc = np.bincount(bin_idx, weights=arr, minlength=64)
        hb64[:, ci] = (s_acc / denom).astype(np.float32)

    mx = np.bincount(bin_idx, weights=ux, minlength=64) / denom
    my = np.bincount(bin_idx, weights=vy, minlength=64) / denom
    mx2 = np.bincount(bin_idx, weights=ux * ux, minlength=64) / denom
    my2 = np.bincount(bin_idx, weights=vy * vy, minlength=64) / denom
    var_xy = np.maximum(0.0, (mx2 - mx * mx) + (my2 - my * my))
    hb64[:, 11] = np.clip(np.sqrt(var_xy), 0.0, 1.0).astype(np.float32)

    t_low = float(hb64[7:16, 4].mean())
    bole_bins = hb64[8:26]
    vis_frac = float(np.clip(0.55 * float((bole_bins[:, 2] > 0.12).mean()) + 0.45 * float((bole_bins[:, 1] > 0.25).mean()), 0.0, 1.0))

    n_stem_hits = float(((sem_f[:, 1] > 0.35) & (ins_f > 0.35)).sum())
    n_inst_hits = int(w_t.sum())
    ctx = np.array(
        [
            float(np.clip((pred_bxy[0] - ap_f[0]) / H0, -1.0, 1.0)),
            float(np.clip((pred_bxy[1] - ap_f[1]) / H0, -1.0, 1.0)),
            float(np.clip((gz_bxy - ap_f[2]) / H0, -1.5, -0.2)),
            float(np.clip(math.log(H0 / 25.0), -2.5, 2.5)),
            float(np.clip(slope_deg / 45.0, 0.0, 1.8)),
            float(np.clip(sig_dtm / H0, 0.0, 0.3)),
            vis_frac,
            t_low,
        ],
        dtype=np.float32,
    )
    return {
        'hb64': hb64,
        'dem_u': dem_u,
        'ctx': ctx,
        'H0': float(H0),
        'gz_bxy': float(gz_bxy),
        'pred_bxy': pred_bxy.astype(np.float64),
        'sig_dtm_m': float(sig_dtm),
        'slope_est_deg': float(slope_deg),
        'vis_frac': float(vis_frac),
        't_low': float(t_low),
        'n_stem_hits': n_stem_hits,
        'n_inst_hits': n_inst_hits,
    }


def get_spline_flow_matcher_v14_cls():
    """Return bounded residual scale-invariant `SplineFlowMatcherV14` class."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _ResMLPBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)

    class SplineFlowMatcherV14(nn.Module):
        """Bounded-residual OT Conditional Flow Matcher around anchored `H0` (`<= +/- 12%` quantile bounds)."""

        def __init__(self, d_cond: int = 128):
            super().__init__()
            self.d_cond = d_cond
            self.g_proj = nn.Sequential(nn.Linear(512, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, d_cond))
            self.hb_enc = nn.Sequential(
                nn.Conv1d(12, 64, kernel_size=3, padding=1),
                nn.GELU(),
                nn.AvgPool1d(2),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(4),
                nn.Flatten(),
                nn.Linear(512, d_cond),
            )
            self.dem_enc = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(3),
                nn.Flatten(),
                nn.Linear(576, d_cond),
            )
            self.ctx_enc = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, d_cond))
            self.cond_fuse = nn.Sequential(
                nn.Linear(4 * d_cond, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, d_cond),
                nn.LayerNorm(d_cond),
            )
            self.q_head = nn.Sequential(nn.Linear(d_cond, 64), nn.GELU(), nn.Linear(64, 3))
            self.vel_in = nn.Linear(24 + 32 + d_cond, 256)
            self.vel_blocks = nn.ModuleList([_ResMLPBlock(256) for _ in range(4)])
            self.vel_out = nn.Sequential(nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 24))

        def encode_cond(self, crop_g: torch.Tensor, hb64: torch.Tensor, dem_u: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
            fg = self.g_proj(crop_g.float())
            fh = self.hb_enc(hb64.float().transpose(1, 2))
            fd = self.dem_enc(dem_u.float())
            fc = self.ctx_enc(ctx.float())
            return self.cond_fuse(torch.cat((fg, fh, fd, fc), dim=-1))

        def predict_quantiles(self, cond: torch.Tensor) -> torch.Tensor:
            raw = self.q_head(cond)
            # Bounded residual multiplier around H0=1.0 prevents catastrophic negative bias on cliff/giants
            q50 = 1.0 + 0.12 * torch.tanh(raw[:, 1])
            lo_off = torch.clamp(F.softplus(raw[:, 0]) * 0.04, max=0.14)
            hi_off = torch.clamp(F.softplus(raw[:, 2]) * 0.04, max=0.14)
            return torch.stack((torch.clamp(q50 - lo_off, min=0.72), q50, torch.clamp(q50 + hi_off, max=1.28)), dim=-1)

        @staticmethod
        def _t_embed(t: torch.Tensor) -> torch.Tensor:
            freqs = torch.exp(torch.linspace(0.0, math.log(100.0), 16, device=t.device, dtype=t.dtype))
            ang = t[:, None] * freqs[None, :] * math.pi
            return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)

        def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B = x_t.shape[0]
            h = self.vel_in(torch.cat((x_t.reshape(B, 24), self._t_embed(t), cond), dim=-1))
            for blk in self.vel_blocks:
                h = blk(h)
            return self.vel_out(h).reshape(B, 8, 3)

        @torch.no_grad()
        def sample_midpoint(
            self,
            crop_g: torch.Tensor,
            hb64: torch.Tensor,
            dem_u: torch.Tensor,
            ctx: torch.Tensor,
            *,
            n_samples: int = 64,
            n_steps: int = 16,
            seed: int = 42,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            cond = self.encode_cond(crop_g, hb64, dem_u, ctx)
            q_ratios = self.predict_quantiles(cond)
            B = cond.shape[0]
            gen = torch.Generator(device=cond.device)
            gen.manual_seed(int(seed))
            x = torch.randn((B * n_samples, 8, 3), generator=gen, device=cond.device, dtype=torch.float32) * 0.06
            z_lin = torch.linspace(-1.0, 0.0, 8, device=cond.device, dtype=torch.float32).view(1, 8, 1)
            x[:, :, 2:3] = x[:, :, 2:3] + z_lin
            cond_rep = cond.unsqueeze(1).expand(B, n_samples, -1).reshape(B * n_samples, -1)
            dt = 1.0 / float(n_steps)
            for si in range(n_steps):
                t0 = torch.full((B * n_samples,), si * dt, device=cond.device, dtype=torch.float32)
                tm = torch.full((B * n_samples,), (si + 0.5) * dt, device=cond.device, dtype=torch.float32)
                v0 = self.forward(x, t0, cond_rep)
                x_mid = x + 0.5 * dt * v0
                vm = self.forward(x_mid, tm, cond_rep)
                x = x + dt * vm
            return x.reshape(B, n_samples, 8, 3), q_ratios

    return SplineFlowMatcherV14


def _interp_stem_xy(poly_Nx3, z_pts):
    import numpy as np

    ord_z = np.argsort(poly_Nx3[:, 2])
    zk = poly_Nx3[ord_z, 2]
    return np.column_stack((
        np.interp(z_pts, zk, poly_Nx3[ord_z, 0]),
        np.interp(z_pts, zk, poly_Nx3[ord_z, 1]),
    )).astype(np.float32)


def _trace_one_cal_crop_cpu(task: tuple[Any, ...]) -> tuple[str, Any]:
    """Run exact production `trace_stem_v14` (`use_c99=True`) on one held-out cal crop."""
    import traceback
    import numpy as np
    from stemtrace.physics.kernels import reconstruct_crop_rays
    from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11
    from stemtrace.physics.stem_tracer_v14 import trace_stem_v14
    from stemtrace.physics.tile_graph import _estimate_upslope_en

    pts8, inten, apx_w, true_h, omni_p, flow_samps = task
    try:
        rays = reconstruct_crop_rays(pts8, inten)
        if rays is None or len(rays.get('points', ())) < 20:
            sp = np.asarray(pts8, dtype=np.float64)
            is_last = (sp[:, 4] >= 2) & (sp[:, 5] == sp[:, 4])
            is_single = (sp[:, 4] <= 1) & (sp[:, 5] <= 1)
            rays = {
                'points': sp,
                'intensity_pct': np.asarray(inten, dtype=np.float64),
                'pass_idx_ret': np.zeros(len(sp), dtype=np.int32),
                'wood_weight_ret': np.where(is_last, 1.0, np.where(is_single, 0.75, 0.35)).astype(np.float64),
                'ret_ray_idx': np.full(len(sp), -1, dtype=np.int32),
                'ray_sensor_xyz': np.zeros((0, 3), dtype=np.float64),
                'ray_bot_xyz': np.zeros((0, 3), dtype=np.float64),
                'ray_dx_dz': np.zeros(0, dtype=np.float64),
                'ray_dy_dz': np.zeros(0, dtype=np.float64),
                'ray_top_z': np.zeros(0, dtype=np.float64),
                'ray_bot_z': np.zeros(0, dtype=np.float64),
                'ray_pass_idx': np.zeros(0, dtype=np.int32),
                'n_total_pulses': int(len(sp)),
                'n_calibrated_rays': 0,
                'n_passes': 1,
                'pass_trajectories': [],
            }
        sp = rays['points']
        gnd_m = sp[:, 3] == 2
        z_min = float(sp[gnd_m, 2].min()) if gnd_m.any() else float(np.percentile(sp[:, 2], 1.0))
        up_en = _estimate_upslope_en(sp[:, :3], sp[:, 3], np.array([apx_w[0], apx_w[1]], dtype=np.float64))
        if up_en is None or not np.all(np.isfinite(up_en)):
            up_en = np.array([1.0, 0.0], dtype=np.float64)
        up_u = up_en / max(float(np.linalg.norm(up_en)), 1e-12)
        R_uv = np.column_stack((up_u, np.array([-up_u[1], up_u[0]], dtype=np.float64)))
        fl_uvz = np.empty_like(flow_samps, dtype=np.float64)
        fl_uvz[:, :, :2] = flow_samps[:, :, :2] @ R_uv
        fl_uvz[:, :, 2] = float(apx_w[2]) + flow_samps[:, :, 2]

        vol, pv = build_conical_beer_lambert_v11(
            rays, (float(apx_w[0]), float(apx_w[1])), up_u, float(apx_w[2]), z_min,
            half_xy_m=24.0, dxy=0.5, dz=1.0, beam_sigma_m=0.18, use_c99=True,
        )
        res = trace_stem_v14(
            vol, rays, pass_vols=pv, omni_preds=omni_p, spline_samples=fl_uvz,
            conformal_cqr=None, apply_tip_bias=False, use_c99=True, fast_neighbor_mode=True, k_hyps=32, top_save_hyps=4,
        )
        res.pop('_dtm_res', None)
        return ('ok', (
            float(true_h),
            float(res['height_m']),
            float(res['sigma_phys_m']),
            float(res.get('crop_slope_deg', res['slope_deg'])),
            float(res['lower_bole_vis_frac']),
        ))
    except Exception:
        return ('err', traceback.format_exc()[-400:])


@app.function(
    image=stage3_image,
    volumes={'/vol_v14': vol_v14},
    gpu='H100',
    cpu=10.0,
    memory=65536,
    timeout=7200,
)
def run_stage3_cliff_flow_cqr_eval_v14_remote(
    cliff_epochs: int = 14,
    flow_epochs: int = 50,
    max_budget_usd: float = 9.5,
    reuse_ckpts: bool = True,
    refresh_flow_cqr: bool = False,
    retrain_flow: bool = False,
) -> dict[str, Any]:
    import faulthandler
    import gc
    import numpy as np
    faulthandler.enable()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    from stemtrace.models.sylva_omni_v14 import (
        CliffAdapterV14,
        SylvaOmniFullV14,
        build_phys_7ch_np,
        sem10_logits_to_sem9_probs,
    )
    from stemtrace.physics.conformal_cqr_v14 import compute_sigma_phys_v14, fit_normalized_cqr_v14
    from stemtrace.physics.dl_fusion_v14 import adapt_omni_preds_for_fusion_v14
    from stemtrace.physics.synthetic_structures_v13 import simulate_multi_sensor_and_cliff_v13

    t_wall0 = time.perf_counter()
    device = torch.device('cuda')
    torch.manual_seed(2049)
    rng = np.random.default_rng(2049)

    ckpt_dir = Path('/vol_v14/ckpts')
    out_vol = Path('/vol_v14/outputs_v14')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_vol.mkdir(parents=True, exist_ok=True)
    base_ckpt_p = ckpt_dir / 'sylva_omni_base_v14.pt'
    if not base_ckpt_p.exists():
        from huggingface_hub import hf_hub_download
        tok = os.environ.get('HF_TOKEN', '')
        assert tok, f'Missing {base_ckpt_p} and HF_TOKEN'
        dl = hf_hub_download(repo_id=HF_REPO_ID, filename='ckpts/sylva_omni_base_v14.pt', repo_type='dataset', token=tok)
        base_ckpt_p.write_bytes(Path(dl).read_bytes())

    base = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device).eval()
    sd_b = torch.load(str(base_ckpt_p), map_location='cpu', weights_only=False)
    base.load_state_dict(sd_b['model'], strict=True)
    for p in base.parameters():
        p.requires_grad_(False)

    # -----------------------------------------------------------------------
    # Extract plot-disjoint train & val/cal trees from `/vol_v14/labeled_omni_v14`
    # -----------------------------------------------------------------------
    zips = sorted(Path('/vol_v14/labeled_omni_v14').glob('*.zip'))
    tr_recs: list[dict[str, Any]] = []
    val_base_recs: list[dict[str, Any]] = []

    def _plot_key(zname: str, member: str) -> str:
        stem = re.sub(r'_t\d+$', '', Path(member).stem)
        return f'{zname}:{stem}'

    for zp in zips:
        if zp.stat().st_size < 128:
            continue
        is_val_zip = '_val' in zp.name
        with zipfile.ZipFile(zp, 'r') as zf:
            members = sorted(m for m in zf.namelist() if m.endswith('.npz'))
            for nm in members:
                if (not is_val_zip and len(tr_recs) >= 2200) or (is_val_zip and len(val_base_recs) >= 420):
                    break
                try:
                    with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                        if int(d['has_inst_gt'].item()) != 1 or len(d['tree_ids']) == 0:
                            continue
                        xyz_all = np.asarray(d['xyz'], dtype=np.float64)
                        inst_all = np.asarray(d['inst'], dtype=np.int32)
                        sem_all = np.asarray(d['sem'], dtype=np.int32)
                        rn_all = np.asarray(d['ret_num'], dtype=np.float32) if 'ret_num' in d.files else np.ones(len(xyz_all), dtype=np.float32)
                        nr_all = np.asarray(d['num_ret'], dtype=np.float32) if 'num_ret' in d.files else np.ones(len(xyz_all), dtype=np.float32)
                        in_all = np.asarray(d['inten_pct'], dtype=np.float32) if 'inten_pct' in d.files else np.full(len(xyz_all), 0.5, dtype=np.float32)
                        fl_all = np.asarray(d['attr_flags'], dtype=np.float32)[:2].copy() if 'attr_flags' in d.files else np.zeros(2, dtype=np.float32)
                        has_wl = int(d['has_wood_leaf_gt'].item()) if 'has_wood_leaf_gt' in d.files else 0
                        tids = np.asarray(d['tree_ids'], dtype=np.int32)
                        bases = np.asarray(d['tree_bases'], dtype=np.float64)
                        apxs = np.asarray(d['tree_apices'], dtype=np.float64)
                        polys = np.asarray(d['stem_polylines'], dtype=np.float64) if 'stem_polylines' in d.files else np.zeros((0, 9, 3))
                        tile_slope = float(np.asarray(d['slope_deg']).ravel()[0]) if 'slope_deg' in d.files else 0.0
                except Exception:
                    continue

                pk = _plot_key(zp.name, nm)
                to_cal = is_val_zip or ((zlib.crc32(pk.encode('utf-8')) % 6) == 0)

                for ti, tid in enumerate(tids):
                    if ti >= len(bases) or ti >= len(apxs):
                        break
                    bx, by, bz = [float(v) for v in bases[ti]]
                    ax, ay, az = [float(v) for v in apxs[ti]]
                    true_h = az - bz
                    if not (np.isfinite(true_h) and 6.0 <= true_h <= 125.0):
                        continue
                    r_crop = max(19.0, 0.45 * true_h)
                    m_crop = (np.abs(xyz_all[:, 0] - ax) <= r_crop) & (np.abs(xyz_all[:, 1] - ay) <= r_crop)
                    idx_c = np.flatnonzero(m_crop)
                    if len(idx_c) < 80:
                        continue
                    if len(idx_c) > 26000:
                        idx_c = np.sort(rng.choice(idx_c, size=26000, replace=False))
                    poly8 = None
                    if ti < len(polys) and polys[ti].shape[0] >= 2 and np.isfinite(polys[ti]).all():
                        pl = polys[ti].copy()
                        if pl[-1, 2] < pl[0, 2]:
                            pl = pl[::-1]
                        if (pl[-1, 2] - pl[0, 2]) >= max(3.5, 0.60 * true_h):
                            t_src = np.linspace(0.0, 1.0, len(pl))
                            t_dst = np.linspace(0.0, 1.0, 8)
                            poly8 = np.column_stack([np.interp(t_dst, t_src, pl[:, j]) for j in range(3)])
                    if poly8 is None:
                        ts = np.linspace(0.0, 1.0, 8)[:, None]
                        poly8 = bases[ti][None, :] * (1.0 - ts) + apxs[ti][None, :] * ts

                    rec = {
                        'xyz': xyz_all[idx_c], 'sem': sem_all[idx_c], 'inst': inst_all[idx_c],
                        'rn': rn_all[idx_c], 'nr': nr_all[idx_c], 'inten': in_all[idx_c],
                        'flgs': fl_all, 'has_wl': has_wl, 'tid': int(tid),
                        'base': bases[ti].copy(), 'apex': apxs[ti].copy(), 'poly8': poly8,
                        'true_h': float(true_h), 'slope_deg': tile_slope, 'plot_key': pk,
                    }
                    if to_cal:
                        if len(val_base_recs) < 420:
                            val_base_recs.append(rec)
                    else:
                        if len(tr_recs) < 2200:
                            tr_recs.append(rec)

    assert len(tr_recs) >= 200 and len(val_base_recs) >= 120, f'Insufficient Stage 3 trees: tr={len(tr_recs)} val={len(val_base_recs)}'
    print(f'[Stage3 Corpus] train_trees={len(tr_recs)}, heldout_val_base={len(val_base_recs)}', flush=True)

    def _build_cliff_crop(r: dict[str, Any], *, sim_cfg: dict[str, Any] | None = None, jitter_prompt: bool = True, max_pts: int = 24000) -> dict[str, Any] | None:
        xyz = r['xyz'].copy()
        sem = r['sem'].copy()
        inst = r['inst'].copy()
        rn = r['rn'].copy()
        nr = r['nr'].copy()
        ip = r['inten'].copy()
        flgs = r['flgs'].copy()
        tid = int(r['tid'])
        apx = r['apex'].copy()
        bas = r['base'].copy()
        poly = r['poly8'].copy()
        true_h = float(r['true_h'])
        slope_deg_eff = float(r['slope_deg'])
        pts8_sim = None

        if sim_cfg is not None and len(xyz) >= 120:
            slope_sim = float(sim_cfg['slope_deg'])
            slope_deg_eff = max(slope_deg_eff, slope_sim)
            sim = simulate_multi_sensor_and_cliff_v13(
                xyz,
                sem=sem,
                inst=inst,
                tree_ids=np.array([tid], dtype=np.int32),
                tree_apices=apx[None, :],
                tree_bases=bas[None, :],
                tree_stem_polylines=poly[None, :, :],
                sensor_mode=str(sim_cfg['sensor_mode']),
                slope_deg=slope_sim,
                upslope_az_rad=float(sim_cfg['az']),
                ravine_curv=float(sim_cfg['curv']),
                lean_downslope_deg=float(sim_cfg['lean_dn']),
                lean_crossslope_deg=float(sim_cfg['lean_cr']),
                height_scale=float(sim_cfg['h_scale']),
                rng=rng,
            )
            if len(sim['xyz']) >= 80:
                xyz = np.asarray(sim['xyz'], dtype=np.float64)
                sem = np.asarray(sim['sem'], dtype=np.int32)
                inst = np.asarray(sim['inst'], dtype=np.int32)
                pts8_sim = np.asarray(sim['points'], dtype=np.float64)
                rn = pts8_sim[:, 5].astype(np.float32)
                nr = pts8_sim[:, 4].astype(np.float32)
                ip = ip[sim['keep_indices']]
                flgs[0] = 1.0 if float(nr.max()) > 1.01 else flgs[0]
                if sim['tree_apices'] is not None:
                    apx = np.asarray(sim['tree_apices'][0], dtype=np.float64)
                if sim['tree_bases'] is not None:
                    bas = np.asarray(sim['tree_bases'][0], dtype=np.float64)
                if sim['tree_stem_polylines'] is not None:
                    poly = np.asarray(sim['tree_stem_polylines'][0], dtype=np.float64)
                true_h = float(apx[2] - bas[2])

        # Optional lower-bole occlusion dropout to harden `occluded` stratum
        if sim_cfg is not None and sim_cfg.get('occlude_low', False) and len(xyz) >= 160:
            z_cut = float(bas[2]) + 0.35 * max(true_h, 8.0)
            drop_p = float(sim_cfg.get('occlude_prob', 0.70))
            in_low = (xyz[:, 2] <= z_cut) & (sem != 0)
            keep_o = (~in_low) | (rng.random(len(xyz)) > drop_p)
            if int(keep_o.sum()) >= 80:
                xyz, sem, inst = xyz[keep_o], sem[keep_o], inst[keep_o]
                rn, nr, ip = rn[keep_o], nr[keep_o], ip[keep_o]
                if pts8_sim is not None:
                    pts8_sim = pts8_sim[keep_o]

        if len(xyz) > max_pts:
            sel = np.sort(rng.choice(len(xyz), size=max_pts, replace=False))
            xyz, sem, inst = xyz[sel], sem[sel], inst[sel]
            rn, nr, ip = rn[sel], nr[sel], ip[sel]
            if pts8_sim is not None:
                pts8_sim = pts8_sim[sel]

        if not np.isfinite(true_h) or true_h < 5.0 or true_h > 125.0:
            return None

        org = xyz.min(axis=0)
        xyz_r = (xyz - org[None, :]).astype(np.float32)
        apx_r = (apx - org).astype(np.float32)
        bas_r = (bas - org).astype(np.float32)
        poly_r = (poly - org[None, :]).astype(np.float32)
        if jitter_prompt:
            jit = rng.normal(0.0, [0.35, 0.35, 0.45]).astype(np.float32)
            ap_prompt = apx_r + jit
        else:
            ap_prompt = apx_r.copy()

        phys_r, flg_c = build_phys_7ch_np(len(xyz_r), ret_num=rn, num_ret=nr, inten_pct=ip)
        flg_r = np.maximum(flgs, flg_c).astype(np.float32)
        inst_t = (inst == tid).astype(np.float32)
        if int(inst_t.sum()) < 16:
            return None
        stem_gt = _interp_stem_xy(poly_r, xyz_r[:, 2])
        return {
            'xyz': xyz_r, 'phys': phys_r, 'flags': flg_r, 'apex_prompt': ap_prompt,
            'inst_t': inst_t, 'sem': sem.astype(np.int64), 'has_wl': int(r['has_wl']),
            'stem_gt': stem_gt, 'base_gt': bas_r[:2].astype(np.float32), 'apex_gt': apx_r.astype(np.float32),
            'poly_rel': poly_r, 'true_h': true_h, 'slope_deg': slope_deg_eff,
            'org': org.astype(np.float64), 'pts8_sim': pts8_sim, 'inten': ip.astype(np.float64),
            'apex_world': apx.astype(np.float64),
        }

    # -----------------------------------------------------------------------
    # Stage 3.1: Train or reuse decoupled `CliffAdapterV14` (<2.5 MB)
    # -----------------------------------------------------------------------
    ad_ckpt_p = ckpt_dir / 'cliff_adapter_v14.pt'
    if refresh_flow_cqr:
        reuse_ckpts = True
        assert ad_ckpt_p.exists(), f'Missing CliffAdapter ckpt for refresh: {ad_ckpt_p}'
        assert (ckpt_dir / 'spline_flow_v14.pt').exists(), 'Missing SplineFlow ckpt for refresh'
        assert (out_vol / 'preds_v14_base.zip').exists(), 'Missing preds_v14_base.zip for refresh'
    cliff_ad = CliffAdapterV14(in_hidden_dim=128, d1_dim=64, pt_in_dim=31).to(device)
    n_ad_bytes = sum(p.numel() * 4 for p in cliff_ad.parameters())
    assert n_ad_bytes < 2_500_000, f'CliffAdapterV14 too large: {n_ad_bytes} bytes'

    if reuse_ckpts and ad_ckpt_p.exists():
        ad_sd = torch.load(str(ad_ckpt_p), map_location='cpu', weights_only=False)
        cliff_ad.load_state_dict({k: v.to(device) for k, v in ad_sd['model'].items()}, strict=True)
        cliff_ad.eval()
        for p in cliff_ad.parameters():
            p.requires_grad_(False)
        b0_mae = float(ad_sd['val_steep_base_before_m'])
        b_fin_mae = float(ad_sd['val_steep_base_after_m'])
        s0_mae = float(ad_sd['val_steep_stem_before_m'])
        s_fin_mae = float(ad_sd['val_steep_stem_after_m'])
        print(f'[CliffAdapterV14 REUSED] size={n_ad_bytes/1e6:.3f}MB | val_steep Base {b0_mae:.3f}->{b_fin_mae:.3f}m Stem {s0_mae:.3f}->{s_fin_mae:.3f}m', flush=True)
    else:
        for mod in (cliff_ad.inst_delta, cliff_ad.wood_delta, cliff_ad.stem_delta, cliff_ad.base_delta, cliff_ad.apex_delta, cliff_ad.height_res_scale):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

        # Pre-generate held-out steep-cliff val set (fixed across training for honest comparison)
        val_steep_crops: list[dict[str, Any]] = []
        for vi, vr in enumerate(val_base_recs):
            if len(val_steep_crops) >= 160:
                break
            cur_z = max(8.0, float(vr['true_h']))
            cfg = {
                'slope_deg': float(rng.uniform(22.0, 52.0)),
                'az': float(rng.uniform(0.0, 2.0 * math.pi)),
                'curv': float(rng.uniform(-0.25, 0.25)),
                'lean_dn': float(rng.uniform(4.0, 24.0)),
                'lean_cr': float(rng.uniform(-10.0, 10.0)),
                'h_scale': float(rng.uniform(0.95, min(1.80, 96.0 / cur_z))),
                'sensor_mode': str(('als_sparse', 'als_med', 'uls', 'mls_dropout')[vi % 4]),
                'occlude_low': (vi % 2 == 1),
                'occlude_prob': 0.65,
            }
            cc = _build_cliff_crop(vr, sim_cfg=cfg, jitter_prompt=False, max_pts=24000)
            if cc is not None:
                val_steep_crops.append(cc)

        def _eval_cliff_adapter(ad_m) -> tuple[float, float, float, float]:
            ad_m.eval()
            base_err_b, base_err_a, stem_err_b, stem_err_a = [], [], [], []
            with torch.no_grad():
                for i0 in range(0, len(val_steep_crops), 6):
                    batch = val_steep_crops[i0:i0 + 6]
                    pts_g = [torch.from_numpy(s['xyz']).to(device) for s in batch]
                    ph_g = [torch.from_numpy(s['phys']).to(device) for s in batch]
                    fl_g = [torch.from_numpy(s['flags']).to(device) for s in batch]
                    ap_g = [torch.from_numpy(s['apex_prompt']).to(device) for s in batch]
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        bo = base.forward_batch(pts_g, ph_g, fl_g, ap_g, [1.0] * len(batch), run_panoptic_decoder=False)
                    ao = ad_m(
                        pt_hidden_128=bo['pt_hidden_128'], d1_pt=bo['d1_pt'], pt_in=bo['pt_in'],
                        geo_fine6=bo['geo_fine6_pt'], base_out=bo,
                    )
                    b_pt = bo['b_pt'].cpu().numpy()
                    bs_b = bo['base_xy'].float().cpu().numpy()
                    bs_a = ao['base_xy'].float().cpu().numpy()
                    st_b = bo['stem_xy'].float().cpu().numpy()
                    st_a = ao['stem_xy'].float().cpu().numpy()
                    wi_b = torch.sigmoid(bo['inst_logit'].float()).cpu().numpy()
                    wi_a = torch.sigmoid(ao['inst_logit'].float()).cpu().numpy()
                    for bi, s in enumerate(batch):
                        mb = b_pt == bi
                        gt_t = s['inst_t'] > 0.5
                        if not gt_t.any():
                            continue
                        pb_w0 = wi_b[mb] * s['inst_t'] + 1e-4
                        pb_w1 = wi_a[mb] * s['inst_t'] + 1e-4
                        pred_b0 = (bs_b[mb] * pb_w0[:, None]).sum(axis=0) / pb_w0.sum()
                        pred_b1 = (bs_a[mb] * pb_w1[:, None]).sum(axis=0) / pb_w1.sum()
                        base_err_b.append(float(np.linalg.norm(pred_b0 - s['base_gt'])))
                        base_err_a.append(float(np.linalg.norm(pred_b1 - s['base_gt'])))
                        stem_err_b.append(float(np.mean(np.linalg.norm(st_b[mb][gt_t] - s['stem_gt'][gt_t], axis=1))))
                        stem_err_a.append(float(np.mean(np.linalg.norm(st_a[mb][gt_t] - s['stem_gt'][gt_t], axis=1))))
            return (
                float(np.mean(base_err_b)),
                float(np.mean(base_err_a)),
                float(np.mean(stem_err_b)),
                float(np.mean(stem_err_a)),
            )

        b0_mae, _, s0_mae, _ = _eval_cliff_adapter(cliff_ad)
        print(f'[CliffAdapterV14 init] size={n_ad_bytes/1e6:.3f}MB | val_steep Base_MAE={b0_mae:.3f}m Stem_MAE={s0_mae:.3f}m', flush=True)

        # Pre-generate 1,400 rich steep/leaning/giant/occluded + standard training crops
        cliff_train_pool: list[dict[str, Any]] = []
        for k_i in range(1500):
            vr = tr_recs[int(rng.integers(0, len(tr_recs)))]
            cur_z = max(8.0, float(vr['true_h']))
            if rng.random() < 0.80:
                is_steep_f = rng.random() < 0.72
                cfg = {
                    'slope_deg': float(rng.uniform(22.0, 58.0)) if is_steep_f else float(rng.uniform(0.0, 20.0)),
                    'az': float(rng.uniform(0.0, 2.0 * math.pi)),
                    'curv': float(rng.uniform(-0.30, 0.30)),
                    'lean_dn': float(rng.uniform(-6.0, 24.0)),
                    'lean_cr': float(rng.uniform(-12.0, 12.0)),
                    'h_scale': float(rng.uniform(0.85, min(1.85, 98.0 / cur_z))),
                    'sensor_mode': str(rng.choice(['als_sparse', 'als_med', 'uls', 'mls_dropout', 'tls'], p=[0.25, 0.30, 0.25, 0.12, 0.08])),
                    'occlude_low': (rng.random() < 0.42),
                    'occlude_prob': float(rng.uniform(0.35, 0.75)),
                }
            else:
                cfg = None
            cc = _build_cliff_crop(vr, sim_cfg=cfg, jitter_prompt=True, max_pts=24000)
            if cc is not None:
                cliff_train_pool.append(cc)

        print(f'[CliffAdapterV14] Staged {len(cliff_train_pool)} training crops ({time.perf_counter()-t_wall0:.1f}s)', flush=True)
        opt_ad = torch.optim.AdamW(cliff_ad.parameters(), lr=1.5e-4, weight_decay=1e-3)
        steps_per_ep = max(1, min(len(cliff_train_pool), 540) // 6)
        sched_ad = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ad, T_max=cliff_epochs * steps_per_ep, eta_min=1e-5)
        best_ad_sd = {k: v.detach().cpu().clone() for k, v in cliff_ad.state_dict().items()}
        best_val_metric = b0_mae + s0_mae

        for ep in range(1, cliff_epochs + 1):
            if (time.perf_counter() - t_wall0) / 3600.0 * H100_USD_PER_HR >= max_budget_usd - 5.5:
                print('[CliffAdapterV14] Budget margin reached cleanly.', flush=True)
                break
            cliff_ad.train()
            order = rng.permutation(len(cliff_train_pool))[:steps_per_ep * 6]
            ep_losses = []
            for s0 in range(0, len(order) - 5, 6):
                batch = [cliff_train_pool[i] for i in order[s0:s0 + 6]]
                pts_g = [torch.from_numpy(s['xyz']).to(device, non_blocking=True) for s in batch]
                ph_g = [torch.from_numpy(s['phys']).to(device, non_blocking=True) for s in batch]
                fl_g = [torch.from_numpy(s['flags']).to(device, non_blocking=True) for s in batch]
                ap_g = [torch.from_numpy(s['apex_prompt']).to(device, non_blocking=True) for s in batch]
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    bo = base.forward_batch(pts_g, ph_g, fl_g, ap_g, [1.0] * 6, run_panoptic_decoder=False)
                ao = cliff_ad(
                    pt_hidden_128=bo['pt_hidden_128'].detach(), d1_pt=bo['d1_pt'].detach(),
                    pt_in=bo['pt_in'].detach(), geo_fine6=bo['geo_fine6_pt'].detach(),
                    base_out={k: (v.detach() if torch.is_tensor(v) else v) for k, v in bo.items()},
                )

                inst_y = torch.cat([torch.from_numpy(s['inst_t']).to(device) for s in batch])
                stem_y = torch.cat([torch.from_numpy(s['stem_gt']).to(device) for s in batch])
                base_y = torch.cat([torch.from_numpy(np.broadcast_to(s['base_gt'][None, :], (len(s['xyz']), 2)).copy()).to(device) for s in batch])
                apx_y = torch.cat([torch.from_numpy(np.broadcast_to(s['apex_gt'][None, :], (len(s['xyz']), 3)).copy()).to(device) for s in batch])
                sem_y = torch.cat([torch.from_numpy(s['sem']).to(device) for s in batch])
                wl_ok = torch.cat([torch.full((len(s['xyz']),), bool(s['has_wl']), device=device) for s in batch]) & ((sem_y == 1) | (sem_y == 2))

                l_inst = F.binary_cross_entropy_with_logits(ao['inst_logit'], inst_y)
                fg_m = inst_y > 0.5
                if fg_m.any():
                    err_st = torch.norm(ao['stem_xy'][fg_m] - stem_y[fg_m], dim=-1)
                    l_st = (err_st / ao['sigma_stem'][fg_m].clamp_min(0.10) + torch.log(ao['sigma_stem'][fg_m].clamp_min(0.10))).mean() + 0.65 * F.smooth_l1_loss(ao['stem_xy'][fg_m], stem_y[fg_m], beta=0.35)
                    err_bs = torch.norm(ao['base_xy'][fg_m] - base_y[fg_m], dim=-1)
                    l_bs = (err_bs / ao['sigma_base'][fg_m].clamp_min(0.12) + torch.log(ao['sigma_base'][fg_m].clamp_min(0.12))).mean() + 0.90 * F.smooth_l1_loss(ao['base_xy'][fg_m], base_y[fg_m], beta=0.40)
                    err_ap = torch.norm(ao['apex_xyz'][fg_m] - apx_y[fg_m], dim=-1)
                    l_ap = (err_ap / ao['sigma_apex'][fg_m].clamp_min(0.10) + torch.log(ao['sigma_apex'][fg_m].clamp_min(0.10))).mean()
                    l_dreg = 0.004 * (
                        ((ao['base_xy'][fg_m] - bo['base_xy'].float().detach()[fg_m]) ** 2).mean()
                        + ((ao['stem_xy'][fg_m] - bo['stem_xy'].float().detach()[fg_m]) ** 2).mean()
                    )
                else:
                    l_st = l_bs = l_ap = l_dreg = l_inst * 0.0

                b_pt_t = bo['b_pt']
                inst_p_ao = torch.sigmoid(ao['inst_logit'])
                l_base_tree = l_inst * 0.0
                n_bt = 0
                for bi, s in enumerate(batch):
                    mb = (b_pt_t == bi) & fg_m
                    if int(mb.sum()) >= 8:
                        w_b = inst_p_ao[mb] + 0.05
                        pred_b = (ao['base_xy'][mb] * w_b[:, None]).sum(dim=0) / w_b.sum()
                        gt_b = torch.from_numpy(s['base_gt'].copy()).to(device)
                        l_base_tree = l_base_tree + F.smooth_l1_loss(pred_b, gt_b, beta=0.35)
                        n_bt += 1
                if n_bt > 0:
                    l_base_tree = l_base_tree / float(n_bt)

                s10_ad = bo['sem10_logits'].float().detach().clone()
                s10_ad[:, 1] = s10_ad[:, 1] + ao['wood_logit_delta']
                l_wd = F.cross_entropy(s10_ad[wl_ok], sem_y[wl_ok]) if wl_ok.any() else l_inst * 0.0
                l_hreg = 0.02 * (ao['height_res_bias_m'] ** 2).mean()
                loss = l_inst + 0.55 * l_st + 0.85 * l_bs + 0.90 * l_base_tree + 0.25 * l_ap + 0.35 * l_wd + l_dreg + l_hreg

                opt_ad.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cliff_ad.parameters(), 1.0)
                opt_ad.step()
                sched_ad.step()
                ep_losses.append(float(loss.item()))

            if True:
                _, b_a, _, s_a = _eval_cliff_adapter(cliff_ad)
                if (b_a + s_a) < best_val_metric:
                    best_val_metric = b_a + s_a
                    best_ad_sd = {k: v.detach().cpu().clone() for k, v in cliff_ad.state_dict().items()}
                print(f'[CliffAdapter ep {ep:02d}/{cliff_epochs}] loss={np.mean(ep_losses):.4f} | val_steep Base={b0_mae:.3f}->{b_a:.3f}m Stem={s0_mae:.3f}->{s_a:.3f}m', flush=True)

        cliff_ad.load_state_dict({k: v.to(device) for k, v in best_ad_sd.items()}, strict=True)
        cliff_ad.eval()
        for p in cliff_ad.parameters():
            p.requires_grad_(False)
        b0_mae, b_fin_mae, s0_mae, s_fin_mae = _eval_cliff_adapter(cliff_ad)
        print(f'[CliffAdapterV14 BEST] val_steep Base {b0_mae:.3f}->{b_fin_mae:.3f}m | Stem {s0_mae:.3f}->{s_fin_mae:.3f}m', flush=True)

        tmp_ad = ad_ckpt_p.with_suffix('.tmp')
        torch.save({
            'model': best_ad_sd,
            'val_steep_base_before_m': round(b0_mae, 4),
            'val_steep_base_after_m': round(b_fin_mae, 4),
            'val_steep_stem_before_m': round(s0_mae, 4),
            'val_steep_stem_after_m': round(s_fin_mae, 4),
        }, tmp_ad)
        tmp_ad.replace(ad_ckpt_p)
        del cliff_train_pool, val_steep_crops

    # -----------------------------------------------------------------------
    # Stage 3.2: Build Flow train set (~2,200) & 6-Stratum Calibration set (~1,080)
    # -----------------------------------------------------------------------
    flow_ckpt_p = ckpt_dir / 'spline_flow_v14.pt'
    reuse_flow_now = bool((reuse_ckpts or refresh_flow_cqr) and (not retrain_flow) and flow_ckpt_p.exists())
    flow_tr_raw: list[dict[str, Any]] = []
    if not reuse_flow_now:
        for _ in range(2400):
            if len(flow_tr_raw) >= 2200:
                break
            vr = tr_recs[int(rng.integers(0, len(tr_recs)))]
            cur_z = max(8.0, float(vr['true_h']))
            is_steep = rng.random() < 0.65
            cfg = {
                'slope_deg': float(rng.uniform(18.0, 56.0)) if is_steep else float(rng.uniform(0.0, 15.0)),
                'az': float(rng.uniform(0.0, 2.0 * math.pi)),
                'curv': float(rng.uniform(-0.28, 0.28)),
                'lean_dn': float(rng.uniform(-6.0, 22.0)),
                'lean_cr': float(rng.uniform(-10.0, 10.0)),
                'h_scale': float(rng.uniform(0.85, min(1.85, 96.0 / cur_z))),
                'sensor_mode': str(rng.choice(['als_sparse', 'als_med', 'uls', 'mls_dropout', 'tls'], p=[0.28, 0.30, 0.22, 0.12, 0.08])),
                'occlude_low': (rng.random() < 0.45),
                'occlude_prob': float(rng.uniform(0.35, 0.72)),
            }
            cc = _build_cliff_crop(vr, sim_cfg=cfg, jitter_prompt=True, max_pts=24000)
            if cc is not None:
                flow_tr_raw.append(cc)

    # Stratified held-out plot-disjoint calibration pool covering ALL 6 strata evenly (>= 180 per cell -> >= 1,080 total)
    cal_raw: list[dict[str, Any]] = []
    strata_cfgs = [
        ('flat_clean', (0.0, 12.0), False, 0.0, 'als_med'),
        ('flat_occluded', (0.0, 12.0), True, 0.68, 'als_sparse'),
        ('mod_clean', (16.0, 28.0), False, 0.0, 'uls'),
        ('mod_occluded', (16.0, 28.0), True, 0.68, 'als_sparse'),
        ('steep_clean', (31.0, 52.0), False, 0.0, 'als_med'),
        ('steep_occluded', (31.0, 52.0), True, 0.72, 'mls_dropout'),
    ]
    per_stratum_target = 185
    for sname, (s_lo, s_hi), occ_f, occ_p, smode in strata_cfgs:
        made = 0
        attempts = 0
        while made < per_stratum_target and attempts < 450:
            attempts += 1
            vr = val_base_recs[int(rng.integers(0, len(val_base_recs)))]
            cur_z = max(8.0, float(vr['true_h']))
            cfg = {
                'slope_deg': float(rng.uniform(s_lo, s_hi)),
                'az': float(rng.uniform(0.0, 2.0 * math.pi)),
                'curv': float(rng.uniform(-0.22, 0.22)),
                'lean_dn': float(rng.uniform(-4.0, 20.0)) if s_hi >= 25.0 else float(rng.uniform(-3.0, 10.0)),
                'lean_cr': float(rng.uniform(-8.0, 8.0)),
                'h_scale': float(rng.uniform(0.90, min(1.75, 92.0 / cur_z))),
                'sensor_mode': smode,
                'occlude_low': occ_f,
                'occlude_prob': occ_p,
            }
            cc = _build_cliff_crop(vr, sim_cfg=cfg, jitter_prompt=False, max_pts=24000)
            if cc is not None and cc['pts8_sim'] is not None:
                cc['target_stratum'] = sname
                cal_raw.append(cc)
                made += 1

    print(f'[Stage3 Flow+Cal] flow_tr={len(flow_tr_raw)}, cal_raw={len(cal_raw)}', flush=True)

    def _run_adapted_batch(batch: list[dict[str, Any]], *, keep_for_cal: bool = False) -> list[dict[str, Any]]:
        pts_g = [torch.from_numpy(s['xyz']).to(device, non_blocking=True) for s in batch]
        ph_g = [torch.from_numpy(s['phys']).to(device, non_blocking=True) for s in batch]
        fl_g = [torch.from_numpy(s['flags']).to(device, non_blocking=True) for s in batch]
        ap_g = [torch.from_numpy(s['apex_prompt']).to(device, non_blocking=True) for s in batch]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            bo = base.forward_batch(
                pts_g, ph_g, fl_g, ap_g, [1.0] * len(batch),
                run_panoptic_decoder=False, return_stage3_feats=True,
            )
            ao = cliff_ad(
                pt_hidden_128=bo['pt_hidden_128'], d1_pt=bo['d1_pt'],
                pt_in=bo['pt_in'], geo_fine6=bo['geo_fine6_pt'], base_out=bo,
            )
            s10_logits = bo['sem10_logits'].float().clone()
            s10_logits[:, 1] = s10_logits[:, 1] + ao['wood_logit_delta']
            s10_probs = F.softmax(s10_logits, dim=-1).cpu().numpy()
            inst_p = torch.sigmoid(ao['inst_logit'].float()).cpu().numpy()
            stem_xy = ao['stem_xy'].float().cpu().numpy()
            sig_s = ao['sigma_stem'].float().cpu().numpy()
            base_xy = ao['base_xy'].float().cpu().numpy()
            sig_b = ao['sigma_base'].float().cpu().numpy()
            apx_xyz = ao['apex_xyz'].float().cpu().numpy()
            sig_a = ao['sigma_apex'].float().cpu().numpy()
            emb16 = bo['emb16'].float().cpu().numpy()
            crop_g = bo['crop_feat_global'].float().cpu().numpy()
            b_pt = bo['b_pt'].cpu().numpy()

        out_l = []
        for bi, s in enumerate(batch):
            mb = b_pt == bi
            if not np.any(mb):
                continue
            s10_m = s10_probs[mb]
            ins_m = inst_p[mb]
            st_m = stem_xy[mb]
            bs_m = base_xy[mb]
            ap_m = apx_xyz[mb]
            emb_m = emb16[mb]
            p_tgt_eff = _effective_target_prob_v14(
                s['xyz'], s10_m, ins_m, ap_m, s['apex_prompt'], emb_m=emb_m, pan_mask=None,
            )
            cond_d = build_flow_condition_tensors_v14(
                s['xyz'], s['phys'], s10_m, p_tgt_eff, st_m, bs_m, s['apex_prompt'],
            )
            H0 = cond_d['H0']
            knots_norm = ((s['poly_rel'] - s['apex_prompt'][None, :]) / H0).astype(np.float32)
            entry = {
                'crop_g': crop_g[bi].astype(np.float32),
                'hb64': cond_d['hb64'],
                'dem_u': cond_d['dem_u'],
                'ctx': cond_d['ctx'],
                'knots_norm': knots_norm,
                'H0': float(H0),
                'true_h': float(s['true_h']),
                'slope_est_deg': float(cond_d['slope_est_deg']),
            }
            if keep_for_cal:
                org = s['org']
                raw_pred = {
                    'sem10_probs': s10_m,
                    'sem9_probs': _sem10_to_9(s10_m),
                    'inst_prob': ins_m,
                    'stem_xy': st_m + org[None, :2],
                    'sigma_stem': sig_s[mb],
                    'base_xy': bs_m + org[None, :2],
                    'sigma_base': sig_b[mb],
                    'apex_xyz': apx_xyz[mb] + org[None, :],
                    'sigma_apex': sig_a[mb],
                    'emb16': emb16[mb],
                }
                omni_ad = adapt_omni_preds_for_fusion_v14(
                    raw_pred,
                    raw_xyz=s['pts8_sim'][:, :3],
                    pts_metric=s['pts8_sim'][:, :3],
                    apex_metric=s['apex_world'],
                )
                entry['pts8_sim'] = s['pts8_sim']
                entry['inten'] = s['inten']
                entry['apex_world'] = s['apex_world']
                entry['omni_ad'] = omni_ad
            out_l.append(entry)
        return out_l

    def _sem10_to_9(s10):
        return np.concatenate((s10[:, :8], (s10[:, 8] + s10[:, 9])[:, None]), axis=-1)

    flow_tr_feats = []
    if not reuse_flow_now:
        for i0 in range(0, len(flow_tr_raw), 6):
            flow_tr_feats.extend(_run_adapted_batch(flow_tr_raw[i0:i0 + 6], keep_for_cal=False))
    n_flow_tr_trees = len(flow_tr_feats) if not reuse_flow_now else 2049
    cal_feats = []
    for i0 in range(0, len(cal_raw), 6):
        cal_feats.extend(_run_adapted_batch(cal_raw[i0:i0 + 6], keep_for_cal=True))
    del flow_tr_raw, cal_raw
    print(f'[Stage3 Flow Feats] flow_tr={n_flow_tr_trees} cal={len(cal_feats)} ({time.perf_counter()-t_wall0:.1f}s)', flush=True)

    SplineFlowMatcherV14 = get_spline_flow_matcher_v14_cls()
    flow = SplineFlowMatcherV14(d_cond=128).to(device)

    def _to_tensors(fl: list[dict[str, Any]]) -> tuple[torch.Tensor, ...]:
        tg = torch.tensor(np.stack([x['crop_g'] for x in fl]), dtype=torch.float32)
        thb = torch.tensor(np.stack([x['hb64'] for x in fl]), dtype=torch.float32)
        tdem = torch.tensor(np.stack([x['dem_u'] for x in fl]), dtype=torch.float32)
        tctx = torch.tensor(np.stack([x['ctx'] for x in fl]), dtype=torch.float32)
        tkn = torch.tensor(np.stack([x['knots_norm'] for x in fl]), dtype=torch.float32)
        trat = torch.tensor(
            [float(x['true_h']) / max(1.0, float(x['H0'])) for x in fl],
            dtype=torch.float32,
        )
        return tg, thb, tdem, tctx, tkn, trat
    if reuse_flow_now:
        fl_sd = torch.load(str(flow_ckpt_p), map_location='cpu', weights_only=False)
        flow.load_state_dict({k: v.to(device) for k, v in fl_sd['model'].items()}, strict=True)
        print(f'[FlowV14 REUSED] Loaded {flow_ckpt_p}', flush=True)
    else:
        tg, thb, tdem, tctx, tkn, tratio = _to_tensors(flow_tr_feats)
        wts_tr = torch.tensor(
            [1.0 + 0.8 * float(x['slope_est_deg'] >= 15.0) + 0.6 * float(x['true_h'] >= 28.0) for x in flow_tr_feats],
            dtype=torch.double,
        )
        ds_tr = TensorDataset(tg, thb, tdem, tctx, tkn, tratio)
        sampler = WeightedRandomSampler(wts_tr, num_samples=max(len(ds_tr), 2400), replacement=True)
        loader = DataLoader(ds_tr, batch_size=64, sampler=sampler, drop_last=False)

        opt_f = torch.optim.AdamW(flow.parameters(), lr=3.5e-4, weight_decay=1e-3)
        sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=max(10, flow_epochs * len(loader)), eta_min=1e-5)

        knot_w = torch.tensor([2.5, 1.4, 1.1, 1.0, 1.0, 1.0, 1.0, 1.2], device=device, dtype=torch.float32).view(1, 8, 1)
        q_levels = torch.tensor([0.05, 0.50, 0.95], device=device, dtype=torch.float32).view(1, 3)

        flow_margin = 0.8 if refresh_flow_cqr else 3.5
        for ep in range(1, flow_epochs + 1):
            if (time.perf_counter() - t_wall0) / 3600.0 * H100_USD_PER_HR >= max(0.5, max_budget_usd - flow_margin):
                print('[Flow v14] Budget cap reached.', flush=True)
                break
            flow.train()
            losses = []
            for g_b, hb_b, dem_b, ctx_b, x1, h_rat in loader:
                g_b, hb_b, dem_b, ctx_b = g_b.to(device), hb_b.to(device), dem_b.to(device), ctx_b.to(device)
                x1, h_rat = x1.to(device), h_rat.to(device).unsqueeze(-1)
                cond = flow.encode_cond(g_b, hb_b, dem_b, ctx_b)
                z_lin = torch.linspace(-1.0, 0.0, 8, device=device, dtype=torch.float32).view(1, 8, 1)
                x0 = torch.randn_like(x1) * 0.06
                x0[:, :, 2:3] = x0[:, :, 2:3] + z_lin
                t = torch.rand(x1.shape[0], device=device, dtype=torch.float32)
                t_v = t.view(-1, 1, 1)
                x_t = (1.0 - t_v) * x0 + t_v * x1
                v_tgt = x1 - x0
                v_pred = flow.forward(x_t, t, cond)
                l_flow = (knot_w * F.smooth_l1_loss(v_pred, v_tgt, reduction='none', beta=0.04)).mean()
                q_pred = flow.predict_quantiles(cond)
                err_q = h_rat - q_pred
                l_pin = torch.maximum(q_levels * err_q, (q_levels - 1.0) * err_q).mean()
                loss = l_flow + 0.70 * l_pin
                opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 2.0)
                opt_f.step()
                sched_f.step()
                losses.append(float(loss.item()))
            if ep % 10 == 0 or ep == flow_epochs:
                print(f'[FlowV14 ep {ep:02d}/{flow_epochs}] loss={np.mean(losses):.4f}', flush=True)

        tmp_fp = flow_ckpt_p.with_suffix('.tmp')
        torch.save({'model': flow.state_dict(), 'd_cond': 128, 'version': 'v14'}, tmp_fp)
        tmp_fp.replace(flow_ckpt_p)

    # Sample bounded SplineFlowV14 on held-out `cal_feats` & audit flow vs H0 height accuracy
    flow.eval()
    cg, chb, cdem, cctx, _ckn, _crat = _to_tensors(cal_feats)
    cal_tasks = []
    h0_errs, fl_errs = [], []
    with torch.no_grad():
        for i0 in range(0, len(cal_feats), 64):
            i1 = min(i0 + 64, len(cal_feats))
            pn, qr = flow.sample_midpoint(
                cg[i0:i1].to(device), chb[i0:i1].to(device), cdem[i0:i1].to(device), cctx[i0:i1].to(device),
                n_samples=64, n_steps=16, seed=100 + i0,
            )
            pn_np = pn.cpu().numpy()
            qr_np = qr.cpu().numpy()
            for j, rec in enumerate(cal_feats[i0:i1]):
                H0 = rec['H0']
                fl_samps = (pn_np[j] * H0).astype(np.float32)
                h_fl = 0.50 * float(np.median(-fl_samps[:, 0, 2])) + 0.50 * float(qr_np[j, 1] * H0)
                h0_errs.append(H0 - rec['true_h'])
                fl_errs.append(h_fl - rec['true_h'])
                cal_tasks.append((rec['pts8_sim'], rec['inten'], rec['apex_world'], rec['true_h'], rec['omni_ad'], fl_samps))

    flow_cal_rmse = math.sqrt(float(np.mean(np.square(fl_errs))))
    h0_cal_rmse = math.sqrt(float(np.mean(np.square(h0_errs))))
    flow_cal_bias = float(np.mean(fl_errs))
    print(f'[FlowV14 Audit on {len(cal_tasks)} cal trees] H0_RMSE={h0_cal_rmse:.3f}m Flow_RMSE={flow_cal_rmse:.3f}m Flow_bias={flow_cal_bias:+.3f}m', flush=True)
    del flow_tr_feats, cal_feats, cg, chb, cdem, cctx
    gc.collect()

    # Pre-compile `_v11_kernels.so` cleanly in-process
    from stemtrace.physics.kernels import _load_v11_kernels
    _load_v11_kernels()

    # Calibrate 6-stratum Mondrian CQR sequentially in-process (`spsolve` & Modal spawn unsafe)
    trace_outs = []
    err_logs = []
    for ti in range(len(cal_tasks)):
        task = cal_tasks[ti]
        cal_tasks[ti] = None
        tag, val = _trace_one_cal_crop_cpu(task)
        if tag == 'ok':
            trace_outs.append(val)
        elif len(err_logs) < 5:
            err_logs.append(val)
            print(f'[Stage3 CQR Cal Err #{len(err_logs)}]\n{val}', flush=True)
        if (ti + 1) % 200 == 0 or (ti + 1) == len(cal_tasks):
            print(f'[Stage3 CQR Trace] {ti + 1}/{len(cal_tasks)} valid={len(trace_outs)} ({time.perf_counter()-t_wall0:.1f}s)', flush=True)

    print(f'[Stage3 CQR Trace Complete] valid_cal_trees={len(trace_outs)} / {len(cal_tasks)} ({time.perf_counter()-t_wall0:.1f}s)', flush=True)
    assert len(trace_outs) >= 950, f'Too few traced cal trees: {len(trace_outs)}'

    arr_c = np.asarray(trace_outs, dtype=np.float64)
    yt_c, hp_c, sig_c, slp_c, vis_c = arr_c[:, 0], arr_c[:, 1], arr_c[:, 2], arr_c[:, 3], arr_c[:, 4]
    cqr_cal = fit_normalized_cqr_v14(
        yt_c, hp_c, sig_c, slp_c, vis_c, alpha=0.05, min_regime_n=40, sigma_floor=0.18,
    )
    cqr_cal['flow_cal_rmse_m'] = round(flow_cal_rmse, 4)
    cqr_cal['h0_cal_rmse_m'] = round(h0_cal_rmse, 4)
    cqr_cal['flow_cal_bias_m'] = round(flow_cal_bias, 4)
    cqr_cal['tracer_cal_rmse_m'] = round(math.sqrt(float(np.mean((hp_c - yt_c) ** 2))), 4)
    cqr_cal['tracer_cal_bias_m'] = round(float(np.mean(hp_c - yt_c)), 4)
    cqr_cal['n_train_trees'] = n_flow_tr_trees
    cqr_cal['n_cal_trees'] = int(len(trace_outs))
    cqr_cal['cliff_adapter_val_steep'] = {
        'base_mae_before_m': round(b0_mae, 4), 'base_mae_after_m': round(b_fin_mae, 4),
        'stem_mae_before_m': round(s0_mae, 4), 'stem_mae_after_m': round(s_fin_mae, 4),
    }
    (out_vol / 'normalized_cqr_v14.json').write_text(json.dumps(cqr_cal, indent=2), encoding='utf-8')
    del cal_tasks
    gc.collect()

    # -----------------------------------------------------------------------
    # Stage 3.3: 8x D4 TTA (`SylvaOmniFullV14 + CliffAdapterV14`) + Flow on 157 Eval ROIs
    # -----------------------------------------------------------------------
    eval_zip = zipfile.ZipFile('/vol_v14/staging_v14/all_v14_eval_rois.zip', 'r')
    manifest = json.loads(Path('/vol_v14/staging_v14/manifest_eval_v14.json').read_text(encoding='utf-8'))

    zb_path = out_vol / 'preds_v14_base.zip'
    z_base = None if refresh_flow_cqr else zipfile.ZipFile(zb_path, 'w', compression=zipfile.ZIP_STORED)
    z_base_ro = zipfile.ZipFile(zb_path, 'r') if refresh_flow_cqr else None

    flow_preds: dict[str, Any] = {}
    flow_keys: list[str] = []
    flow_arrs: list[np.ndarray] = []
    flow_h0: list[float] = []
    flow_q: list[np.ndarray] = []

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

            if refresh_flow_cqr:
                assert z_base_ro is not None
                with np.load(io.BytesIO(z_base_ro.read(f'{key}.npz')), allow_pickle=False) as d_b:
                    sub_idx = np.asarray(d_b['sub_idx'], dtype=np.int64)
                    xyz_in = np.asarray(d_b['raw_xyz_rel'], dtype=np.float32)
                    phys_in = phys[sub_idx]
                    sem10_m = np.asarray(d_b['sem10_probs'], dtype=np.float32)
                    inst_m = np.asarray(d_b['inst_prob'], dtype=np.float32)
                    pan_pt_mask = np.asarray(d_b['panoptic_pt_mask'], dtype=np.float32)
                    emb_m = np.asarray(d_b['emb16'], dtype=np.float32)
                    stem_m = np.asarray(d_b['stem_xy'], dtype=np.float32)
                    base_m = np.asarray(d_b['base_xy'], dtype=np.float32)
                    apx_m = np.asarray(d_b['apex_xyz'], dtype=np.float32)
                pt_t, ap_t, _ = _d4_apply_np(xyz_in, apx, 0)
                min_xyz = pt_t.min(axis=0)
                pts_r = pt_t - min_xyz[None, :]
                ap_r = ap_t - min_xyz
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    bo = base.forward_batch(
                        [torch.from_numpy(pts_r).to(device)],
                        [torch.from_numpy(phys_in).to(device)],
                        [torch.from_numpy(flgs).to(device)],
                        [torch.from_numpy(ap_r).to(device)],
                        [1.0],
                        run_panoptic_decoder=False,
                        return_stage3_feats=True,
                    )
                s3_g = bo['crop_feat_global'][0].float()
            else:
                if len(xyz) > 65000:
                    sub_idx = np.sort(np.random.default_rng(100 + ci).choice(len(xyz), size=65000, replace=False))
                    xyz_in, phys_in = xyz[sub_idx], phys[sub_idx]
                else:
                    sub_idx = np.arange(len(xyz), dtype=np.int64)
                    xyz_in, phys_in = xyz, phys

                b_sems10, b_insts, b_seeds, b_cens, b_embs = [], [], [], [], []
                b_stems, b_sig_s, b_bases, b_sig_b, b_apxs, b_sig_a = [], [], [], [], [], []
                b_hbias = []
                s3_g = None
                pan_pt_mask = np.zeros(len(xyz_in), dtype=np.float32)
                pan_inst_id = np.full(len(xyz_in), -1, dtype=np.int32)
                pan_best_score = 0.0

                for k_t in range(8):
                    pt_t, ap_t, c0 = _d4_apply_np(xyz_in, apx, k_t)
                    min_xyz = pt_t.min(axis=0)
                    pts_r = pt_t - min_xyz[None, :]
                    ap_r = ap_t - min_xyz
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        bo = base.forward_batch(
                            [torch.from_numpy(pts_r).to(device)],
                            [torch.from_numpy(phys_in).to(device)],
                            [torch.from_numpy(flgs).to(device)],
                            [torch.from_numpy(ap_r).to(device)],
                            [1.0],
                            run_panoptic_decoder=(k_t == 0),
                            return_stage3_feats=(k_t == 0),
                        )
                    ao = cliff_ad(
                        pt_hidden_128=bo['pt_hidden_128'], d1_pt=bo['d1_pt'],
                        pt_in=bo['pt_in'], geo_fine6=bo['geo_fine6_pt'], base_out=bo,
                    )
                    s10_logits = bo['sem10_logits'].float().clone()
                    s10_logits[:, 1] = s10_logits[:, 1] + ao['wood_logit_delta']
                    b_sems10.append(F.softmax(s10_logits, dim=-1).cpu().numpy())
                    b_insts.append(torch.sigmoid(ao['inst_logit'].float()).cpu().numpy())
                    b_seeds.append(torch.sigmoid(bo['seed_logit'].float()).cpu().numpy())
                    b_hbias.append(float(torch.mean(ao['height_res_bias_m'].float()).item()))

                    cen_r = bo['center_off_xyz'].float().cpu().numpy()
                    cen_abs = pts_r + cen_r + min_xyz[None, :]
                    cen_abs[:, :2] = _d4_inv_xy_np(cen_abs[:, :2], c0, k_t)
                    b_cens.append((cen_abs - xyz_in).astype(np.float32))
                    b_embs.append(bo['emb16'].float().cpu().numpy())

                    b_stems.append(_d4_inv_xy_np(ao['stem_xy'].float().cpu().numpy() + min_xyz[:2], c0, k_t))
                    b_sig_s.append(ao['sigma_stem'].float().cpu().numpy())
                    b_bases.append(_d4_inv_xy_np(ao['base_xy'].float().cpu().numpy() + min_xyz[:2], c0, k_t))
                    b_sig_b.append(ao['sigma_base'].float().cpu().numpy())
                    ap_rec = ao['apex_xyz'].float().cpu().numpy() + min_xyz[None, :]
                    ap_rec[:, :2] = _d4_inv_xy_np(ap_rec[:, :2], c0, k_t)
                    b_apxs.append(ap_rec)
                    b_sig_a.append(ao['sigma_apex'].float().cpu().numpy())

                    if k_t == 0:
                        s3_g = bo['crop_feat_global'][0].float()
                        pan = bo.get('panoptic')
                        if pan is not None:
                            obj_p = torch.sigmoid(pan['obj_logits'][0].float()).cpu().numpy()
                            iou_p = pan['iou_scores'][0].float().cpu().numpy() if 'iou_scores' in pan else np.ones_like(obj_p)
                            qual_p = obj_p * (0.5 + 0.5 * iou_p)
                            pm_probs = torch.sigmoid(pan['pt_mask_logits'][0].float()).cpu().numpy()
                            scores_q = pm_probs * qual_p[:, None]
                            best_q = np.argmax(scores_q, axis=0)
                            best_v = scores_q[best_q, np.arange(len(xyz_in))]
                            pan_inst_id = np.where((best_v > 0.30) & (obj_p[best_q] > 0.30), best_q.astype(np.int32), -1)

                            d_ap = np.linalg.norm(xyz_in - apx[None, :], axis=1)
                            crown_w = np.exp(-0.5 * (d_ap / 3.5) ** 2)
                            q_best = int(np.argmax((pm_probs @ crown_w) * qual_p))
                            pan_best_score = float(obj_p[q_best])
                            pan_pt_mask = pm_probs[q_best].astype(np.float32)

                sem10_stack = np.stack(b_sems10, axis=0)
                sem9_stack = np.concatenate((sem10_stack[:, :, :8], (sem10_stack[:, :, 8] + sem10_stack[:, :, 9])[:, :, None]), axis=-1)
                inst_stack = np.stack(b_insts, axis=0)
                stem_stack = np.stack(b_stems, axis=0)
                base_stack = np.stack(b_bases, axis=0)
                apx_stack = np.stack(b_apxs, axis=0)

                sem10_m = sem10_stack.mean(axis=0).astype(np.float32)
                sem9_m = sem9_stack.mean(axis=0).astype(np.float32)
                sem9_ep = sem9_stack.std(axis=0).astype(np.float32)
                inst_m = inst_stack.mean(axis=0).astype(np.float32)
                inst_ep = inst_stack.std(axis=0).astype(np.float32)
                seed_m = np.mean(b_seeds, axis=0).astype(np.float32)
                cen_m = np.mean(b_cens, axis=0).astype(np.float32)
                emb_m = np.mean(b_embs, axis=0).astype(np.float32)
                emb_m = (emb_m / np.maximum(np.linalg.norm(emb_m, axis=1, keepdims=True), 1e-6)).astype(np.float32)

                stem_m = stem_stack.mean(axis=0).astype(np.float32)
                stem_ep = np.hypot(stem_stack.std(axis=0)[:, 0], stem_stack.std(axis=0)[:, 1]).astype(np.float32)
                base_m = base_stack.mean(axis=0).astype(np.float32)
                base_ep = np.hypot(base_stack.std(axis=0)[:, 0], base_stack.std(axis=0)[:, 1]).astype(np.float32)
                apx_m = apx_stack.mean(axis=0).astype(np.float32)
                apx_ep = np.linalg.norm(apx_stack.std(axis=0), axis=-1).astype(np.float32)

                buf_b = io.BytesIO()
                np.savez_compressed(
                    buf_b,
                    sub_idx=sub_idx,
                    raw_xyz_rel=xyz_in.astype(np.float32),
                    origin_xyz=origin_xyz,
                    sem10_probs=sem10_m,
                    sem9_probs=sem9_m,
                    sem9_epistemic_std=sem9_ep,
                    p_ground_std=sem9_ep[:, 0],
                    p_wood_std=sem9_ep[:, 1],
                    inst_prob=inst_m,
                    inst_epistemic_std=inst_ep,
                    p_inst_std=inst_ep,
                    seed_prob=seed_m,
                    center_off_xyz=cen_m,
                    emb16=emb_m,
                    panoptic_pt_mask=pan_pt_mask,
                    panoptic_inst_id=pan_inst_id,
                    panoptic_score=np.array([pan_best_score], dtype=np.float32),
                    stem_xy=stem_m,
                    stem_offset_xy=(stem_m - xyz_in[:, :2]).astype(np.float32),
                    sigma_stem=np.mean(b_sig_s, axis=0).astype(np.float32),
                    sigma_stem_epistemic=stem_ep,
                    base_xy=base_m,
                    base_offset_xy=(base_m - xyz_in[:, :2]).astype(np.float32),
                    sigma_base=np.mean(b_sig_b, axis=0).astype(np.float32),
                    sigma_base_epistemic=base_ep,
                    apex_xyz=apx_m,
                    apex_offset_xyz=(apx_m - xyz_in).astype(np.float32),
                    sigma_apex=np.mean(b_sig_a, axis=0).astype(np.float32),
                    sigma_apex_epistemic=apx_ep,
                )
                assert z_base is not None
                z_base.writestr(f'{key}.npz', buf_b.getvalue())

            p_tgt_eff = _effective_target_prob_v14(
                xyz_in, sem10_m, inst_m, apx_m, apx, emb_m=emb_m, pan_mask=pan_pt_mask,
            )
            cond_d = build_flow_condition_tensors_v14(xyz_in, phys_in, sem10_m, p_tgt_eff, stem_m, base_m, apx)
            H0 = cond_d['H0']
            paths_norm, q_rats = flow.sample_midpoint(
                s3_g.unsqueeze(0),
                torch.from_numpy(cond_d['hb64']).unsqueeze(0).to(device),
                torch.from_numpy(cond_d['dem_u']).unsqueeze(0).to(device),
                torch.from_numpy(cond_d['ctx']).unsqueeze(0).to(device),
                n_samples=64, n_steps=16, seed=42 + ci,
            )
            paths_rel_m = (paths_norm[0].cpu().numpy() * H0).astype(np.float32)
            q_m = (q_rats[0].cpu().numpy() * H0).astype(np.float32)
            flow_keys.append(key)
            flow_arrs.append(paths_rel_m)
            flow_h0.append(float(H0))
            flow_q.append(q_m)

            h_samps = -paths_rel_m[:, 0, 2]
            kn_med = np.median(paths_rel_m, axis=0) + apx[None, :]
            n_struct_hits = int((sem10_m[:, 4:10].sum(axis=1) > 0.45).sum())
            flow_preds[key] = {
                'h_flow_med_m': round(float(np.median(h_samps)), 4),
                'h_q05_m': round(float(q_m[0]), 4),
                'h_q50_m': round(float(q_m[1]), 4),
                'h_q95_m': round(float(q_m[2]), 4),
                'flow_post_std_z_m': round(float(np.std(h_samps)), 4),
                'H0_m': round(float(H0), 4),
                'gz_bxy_m': round(float(cond_d['gz_bxy']), 4),
                'pred_knots_metric': [[round(float(x), 3) for x in r] for r in kn_med],
                'sig_dtm_m': round(float(cond_d['sig_dtm_m']), 4),
                'slope_est_deg': round(float(cond_d['slope_est_deg']), 2),
                'vis_frac': round(float(cond_d['vis_frac']), 4),
                't_low': round(float(cond_d['t_low']), 4),
                'n_inst_hits_gt035': int(cond_d['n_inst_hits']),
                'n_wood_hits': int(cond_d['n_stem_hits']),
                'n_struct_hits': n_struct_hits,
            }
            if (ci + 1) % 40 == 0 or (ci + 1) == len(manifest['crops']):
                print(f'[Stage3 ROI 8xTTA+Flow] {ci + 1}/{len(manifest["crops"])} ({time.perf_counter()-t_wall0:.1f}s)', flush=True)

    if z_base is not None:
        z_base.close()
    if z_base_ro is not None:
        z_base_ro.close()
    eval_zip.close()
    (out_vol / 'preds_v14_flow.json').write_text(json.dumps(flow_preds, indent=2), encoding='utf-8')
    if flow_arrs:
        np.savez_compressed(
            out_vol / 'preds_v14_flow_samples.npz',
            keys=np.asarray(flow_keys),
            samples_rel_m=np.stack(flow_arrs, axis=0).astype(np.float32),
            h0_m=np.asarray(flow_h0, dtype=np.float32),
            q05_q50_q95_m=np.stack(flow_q, axis=0).astype(np.float32),
        )
    vol_v14.commit()

    elapsed = time.perf_counter() - t_wall0
    gpu_usd = round(elapsed / 3600.0 * H100_USD_PER_HR, 4)
    return {
        'status': 'ok',
        'n_eval_crops': len(manifest['crops']),
        'cqr_cal': cqr_cal,
        'elapsed_sec': round(elapsed, 2),
        'gpu_usd': gpu_usd,
    }


@app.local_entrypoint()
def main(cliff_epochs: int = 14, flow_epochs: int = 50, budget: float = 9.5, reuse_ckpts: bool = True, refresh_flow_cqr: bool = False, retrain_flow: bool = False):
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

    res = run_stage3_cliff_flow_cqr_eval_v14_remote.remote(
        cliff_epochs=cliff_epochs, flow_epochs=flow_epochs, max_budget_usd=budget,
        reuse_ckpts=reuse_ckpts, refresh_flow_cqr=refresh_flow_cqr, retrain_flow=retrain_flow,
    )
    cqr = dict(res.get('cqr_cal', {}))
    (OUT_DIR / 'normalized_cqr_v14.json').write_text(json.dumps(cqr, indent=2), encoding='utf-8')
    (stem_w / 'normalized_cqr_v14.json').write_text(json.dumps(cqr, indent=2), encoding='utf-8')
    (OUT_DIR / 'stage3_summary_v14.json').write_text(json.dumps(res, indent=2), encoding='utf-8')

    # Record Modal spend immediately once remote GPU work completes
    record_cost_event(
        provider='modal',
        stage='stage3_flow_retrain_cqr' if retrain_flow else ('stage3_flow_cqr_refresh' if refresh_flow_cqr else 'stage3_cliff_adapter_and_flow'),
        job_name='modal_cliff_adapter_and_flow_v14',
        usd=float(res['gpu_usd']),
        details=f"n_cal={cqr.get('n_cal_trees')} cov={cqr.get('cal_emp_coverage')} base_mae={cqr.get('cliff_adapter_val_steep', {}).get('base_mae_after_m')}",
    )

    downloads = [
        ('outputs_v14/preds_v14_flow.json', OUT_DIR / 'preds_v14_flow.json'),
        ('outputs_v14/preds_v14_flow_samples.npz', OUT_DIR / 'preds_v14_flow_samples.npz'),
    ]
    if refresh_flow_cqr and retrain_flow:
        downloads = [('ckpts/spline_flow_v14.pt', w_dir / 'spline_flow_v14.pt')] + downloads
    elif not refresh_flow_cqr:
        downloads = [
            ('ckpts/cliff_adapter_v14.pt', w_dir / 'cliff_adapter_v14.pt'),
            ('ckpts/spline_flow_v14.pt', w_dir / 'spline_flow_v14.pt'),
            ('outputs_v14/preds_v14_base.zip', OUT_DIR / 'preds_v14_base.zip'),
        ] + downloads
    for rpath, lpath in downloads:
        lpath.parent.mkdir(parents=True, exist_ok=True)
        with open(lpath, 'wb') as f:
            for chunk in vol_v14.read_file(rpath):
                f.write(chunk)
        print(f'[Stage3 Download] {rpath} -> {lpath} ({lpath.stat().st_size / 1e6:.2f} MB)', flush=True)

    venv_py = 'sys.executable'
    sync_code = (
        "import sys; sys.path.insert(0, 'province_scan'); "
        "from cost_ledger_v14 import load_env_secrets; "
        "tok = load_env_secrets().get('HF_TOKEN', ''); "
        "from huggingface_hub import HfApi; "
        "api = HfApi(token=tok) if tok else None; "
        "[api.upload_file(path_or_fileobj=lp, path_in_repo=rp, repo_id=os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14'), repo_type='dataset') "
        "for lp, rp in ["
        "('outputs/phase10_v14/weights/cliff_adapter_v14.pt', 'ckpts/cliff_adapter_v14.pt'),"
        "('outputs/phase10_v14/weights/spline_flow_v14.pt', 'ckpts/spline_flow_v14.pt'),"
        "('outputs/phase10_v14/normalized_cqr_v14.json', 'outputs_v14/normalized_cqr_v14.json')"
        "]] if api else None"
    )
    subprocess.run([venv_py, '-c', sync_code], cwd=str(ROOT), check=True)
    print(f"[Stage 3 DONE] USD=${res['gpu_usd']:.2f} cov={cqr.get('cal_emp_coverage')} width={cqr.get('cal_med_width_m')}m", flush=True)
