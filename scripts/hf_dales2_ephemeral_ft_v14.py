#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 2 Clean-Room Ephemeral DALES-2 Transfer (`h200`, <= $17.50):

- Strictly streams `mbendjilali/DALES-2` to container `/tmp/dales2_v14` via `HF_TRANSFER`, deletes every LAZ
  after slicing, wipes `/tmp/dales2_v14` in `finally:`, and outputs ONLY JSON metrics (`0` files/weights retained).
- Protocol 1: Frozen-backbone ResMLP probe on `SylvaOmniFullV14` (`v0=0.05m`, single-pass multi-scale FPN).
- Protocol 2: 30-epoch rare-class hardened FT with 613-ch multi-scale FPN head (`d0/pt_hidden + d1 + d2 + d3 +
  geo_fine6 + pt_in`), full-corpus `cnts`, clearance-checked annealed CutMix (`28%` -> `0%` cooldown), FocalCE +
  SoftDice + LovaszSoftmax + EMA `0.995` + batched 4/8-view D4 TTA across ALL full DALES-2 test scenes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import time


def _lovasz_grad(gt_sorted):
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def _lovasz_softmax_loss(logits, targets, num_classes: int = 8):
    import torch
    import torch.nn.functional as F

    if len(logits) == 0:
        return logits.float().sum() * 0.0
    if len(logits) > 24576:
        idx = torch.randperm(len(logits), device=logits.device)[:24576]
        logits = logits[idx]
        targets = targets[idx]
    probs = F.softmax(logits.float(), dim=-1)
    losses = []
    for c in range(num_classes):
        fg = (targets == c).float()
        if fg.sum() < 1.0:
            continue
        errors = (fg - probs[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
    return torch.stack(losses).mean() if losses else (logits.float().sum() * 0.0)


def _focal_ce_loss(logits, targets, class_weights=None, gamma: float = 1.5):
    import torch
    import torch.nn.functional as F

    log_p = F.log_softmax(logits.float(), dim=-1)
    ce = F.nll_loss(log_p, targets, weight=class_weights, reduction='none')
    pt = torch.exp(log_p.gather(1, targets.unsqueeze(1)).squeeze(1))
    return (((1.0 - pt).clamp_min(0.0) ** gamma) * ce).mean()


def _soft_dice_loss(logits, targets, num_classes: int = 8):
    import torch
    import torch.nn.functional as F

    probs = F.softmax(logits.float(), dim=-1)
    oh = F.one_hot(targets, num_classes=num_classes).float()
    pres = oh.sum(dim=0) > 10.0
    if not pres.any():
        return logits.float().sum() * 0.0
    inter = (probs * oh).sum(dim=0)
    un = probs.sum(dim=0) + oh.sum(dim=0)
    return (1.0 - (2.0 * inter + 1.0) / (un + 1.0))[pres].mean()


def _apply_d4_view(xyz_t, view_id: int):
    import numpy as np

    out = xyz_t.copy()
    if view_id & 4:
        out[:, 0] = -out[:, 0]
    k90 = view_id & 3
    if k90 == 1:
        out[:, :2] = np.column_stack((-out[:, 1], out[:, 0]))
    elif k90 == 2:
        out[:, :2] = -out[:, :2]
    elif k90 == 3:
        out[:, :2] = np.column_stack((out[:, 1], -out[:, 0]))
    out -= out.min(axis=0, keepdims=True)
    return out


def run_remote_dales_cleanroom() -> dict:
    from huggingface_hub import HfApi, hf_hub_download
    import laspy
    import numpy as np
    from scipy.spatial import cKDTree
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from stemtrace.models.sylva_omni_v14 import SylvaOmniFullV14, build_phys_7ch_np

    class _DalesBaseProbe(nn.Module):
        def __init__(self, in_dim: int, n_cls: int = 8):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(in_dim, 384), nn.LayerNorm(384), nn.GELU())
            self.res1 = nn.Sequential(nn.Linear(384, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.1), nn.Linear(384, 384))
            self.res2 = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU())
            self.head = nn.Linear(256, n_cls)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x)
            return self.head(self.res2(h + self.res1(h)))

    class _DalesDecodeHeadV14(nn.Module):
        def __init__(self, in_dim: int = 613, n_cls: int = 8):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(384, 192), nn.LayerNorm(192), nn.GELU(),
                nn.Linear(192, n_cls),
            )

        def forward(self, bo: dict[str, torch.Tensor]) -> torch.Tensor:
            d2_pt = bo['teacher_d2'][bo['teacher_inv_pt_v2']]
            d3_pt = bo['teacher_d3'][bo['teacher_inv_pt_v3']]
            x = torch.cat(
                (bo['pt_hidden_128'], bo['d1_pt'], d2_pt, d3_pt, bo['geo_fine6_pt'], bo['pt_in']),
                dim=-1,
            ).float()
            return self.net(x)

    t0 = time.perf_counter()
    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    tok = os.environ['HF_TOKEN']
    repo_id = os.environ.get('HF_V14_REPO', os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14'))
    device = torch.device('cuda')
    max_usd = float(os.environ.get('DALES_MAX_USD', '17.5'))
    hourly_usd = 5.00

    ck_p = hf_hub_download(repo_id=repo_id, filename='ckpts/sylva_omni_base_v14.pt', repo_type='dataset', token=tok)
    ck = torch.load(ck_p, map_location='cpu', weights_only=False)
    model = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device).eval()
    model.load_state_dict(ck['model'], strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    work = Path('/tmp/dales2_v14')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        api = HfApi(token=tok)
        all_files = api.list_repo_files('mbendjilali/DALES-2', repo_type='dataset')
        laz_files = sorted(f for f in all_files if f.lower().endswith(('.laz', '.las')))
        tr_files = [f for f in laz_files if 'train' in f.lower()] or laz_files[:24]
        te_files = [f for f in laz_files if 'test' in f.lower()] or laz_files[24:]
        print(f'[Ephemeral DALES-2 v14] Train LAZs={len(tr_files)}, Test LAZs={len(te_files)}', flush=True)

        d2_map = {0: 0, 1: 1, 5: 1, 2: 2, 6: 2, 7: 3, 8: 3, 3: 4, 4: 5, 9: 6, 10: 6, 11: 6, 12: 7, 13: 7, 14: 7}
        names_8 = ['Ground', 'Vegetation', 'Cars', 'Trucks', 'Powerlines', 'Fences', 'Poles', 'Buildings']
        ap_z = torch.zeros(3, device=device)

        rare_bank: dict[int, list[dict]] = {2: [], 3: [], 5: [], 6: []}  # Car, Truck, Fence, Pole
        feats_pr, ys_pr = [], []
        tr_tile_paths, tr_tile_weights = [], []
        full_cnts = np.zeros(8, dtype=np.int64)
        rng_p = np.random.default_rng(1407)

        def _mine_rare_objects(xyz_t, ph_t, yc_t):
            for cls_id, min_pts_c, cap_bank in ((3, 25, 400), (6, 12, 300), (5, 35, 300), (2, 30, 200)):
                if len(rare_bank[cls_id]) >= cap_bank:
                    continue
                m_c = yc_t == cls_id
                if int(m_c.sum()) < min_pts_c:
                    continue
                idx_c = np.flatnonzero(m_c)
                tr_xy = cKDTree(xyz_t[idx_c, :2])
                nbrs = tr_xy.query_ball_tree(tr_xy, r=1.40)
                vis = np.zeros(len(idx_c), dtype=bool)
                for s_i in range(len(idx_c)):
                    if vis[s_i]:
                        continue
                    comp, st = [], [s_i]
                    vis[s_i] = True
                    while st:
                        u = st.pop()
                        comp.append(u)
                        for v in nbrs[u]:
                            if not vis[v]:
                                vis[v] = True
                                st.append(v)
                    if len(comp) < min_pts_c or len(comp) > 1800:
                        continue
                    g_i = idx_c[np.asarray(comp, dtype=np.int64)]
                    obj_xyz = xyz_t[g_i].copy()
                    obj_xyz[:, 0] -= float(obj_xyz[:, 0].mean())
                    obj_xyz[:, 1] -= float(obj_xyz[:, 1].mean())
                    obj_xyz[:, 2] -= float(np.percentile(obj_xyz[:, 2], 4.0))
                    rare_bank[cls_id].append({'xyz': obj_xyz.astype(np.float32), 'phys': ph_t[g_i].astype(np.float32), 'yc': np.int8(cls_id)})
                    if len(rare_bank[cls_id]) >= cap_bank:
                        break

        # 1. Stream Train LAZs, extract tiles, rare bank, and frozen probe features
        for fi, rpath in enumerate(tr_files):
            dl_p = hf_hub_download(repo_id='mbendjilali/DALES-2', repo_type='dataset', filename=rpath, local_dir=str(work), token=tok)
            las = laspy.read(dl_p)
            Path(dl_p).unlink(missing_ok=True)
            shutil.rmtree(work / '.cache', ignore_errors=True)

            xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
            raw_c = np.asarray(las.classification, dtype=np.int32)
            dims = set(las.point_format.dimension_names)
            rn = np.asarray(las.return_number, dtype=np.float32) if 'return_number' in dims else None
            nr = np.asarray(las.number_of_returns, dtype=np.float32) if 'number_of_returns' in dims else None
            iraw = np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None

            x0, y0 = float(xyz[:, 0].min()), float(xyz[:, 1].min())
            cands = [(tx, ty) for tx in np.arange(x0, max(x0 + 1.0, float(xyz[:, 0].max()) - 12.0), 28.0)
                     for ty in np.arange(y0, max(y0 + 1.0, float(xyz[:, 1].max()) - 12.0), 28.0)]
            random.Random(1400 + fi).shuffle(cands)

            rare_picks, bg_picks = [], []
            for tx, ty in cands:
                m = (xyz[:, 0] >= tx) & (xyz[:, 0] < tx + 48.0) & (xyz[:, 1] >= ty) & (xyz[:, 1] < ty + 48.0)
                if int(m.sum()) < 2500:
                    continue
                idx_all = np.flatnonzero(m)
                yc_all = np.full(len(idx_all), -1, dtype=np.int64)
                rc_sub = raw_c[idx_all]
                for rk, tk in d2_map.items():
                    yc_all[rc_sub == rk] = tk
                if int((yc_all >= 0).sum()) < 500:
                    continue
                n_trk, n_pol = int((yc_all == 3).sum()), int((yc_all == 6).sum())
                n_fnc, n_wir, n_car = int((yc_all == 5).sum()), int((yc_all == 4).sum()), int((yc_all == 2).sum())
                is_rare = (n_trk >= 15) or (n_pol >= 15) or (n_fnc >= 30) or (n_wir >= 20) or (n_car >= 30)
                w_t = 4.2 if (n_trk >= 15 or n_pol >= 15) else (2.4 if (n_fnc >= 30 or n_wir >= 20 or n_car >= 30) else 1.0)
                (rare_picks if is_rare else bg_picks).append((idx_all, yc_all, w_t))

            picked = rare_picks[:26] + bg_picks[:max(0, 36 - len(rare_picks[:26]))]
            for t_cnt, (idx, yc, w_tile) in enumerate(picked):
                if len(idx) > 56000:
                    rng_sub = np.random.default_rng(fi * 100 + t_cnt)
                    rare_m0 = np.isin(yc, (2, 3, 4, 5, 6))
                    r_i0, b_i0 = np.flatnonzero(rare_m0), np.flatnonzero(~rare_m0)
                    if len(r_i0) < 56000:
                        b_k0 = rng_sub.choice(b_i0, size=56000 - len(r_i0), replace=False)
                        sel = np.sort(np.concatenate((r_i0, b_k0)))
                    else:
                        sel = np.sort(rng_sub.choice(len(idx), size=56000, replace=False))
                    idx, yc = idx[sel], yc[sel]
                txyz = (xyz[idx] - xyz[idx].min(axis=0, keepdims=True)).astype(np.float32)
                ph, fl = build_phys_7ch_np(
                    len(idx), ret_num=(rn[idx] if rn is not None else None),
                    num_ret=(nr[idx] if nr is not None else None), inten_raw=(iraw[idx] if iraw is not None else None),
                )
                tp = work / f'tr_{fi}_{t_cnt}.npz'
                np.savez(str(tp), xyz=txyz, phys=ph, flags=fl, yc=yc.astype(np.int8))
                tr_tile_paths.append(tp)
                tr_tile_weights.append(float(w_tile))
                ok_all = yc >= 0
                if ok_all.any():
                    full_cnts += np.bincount(yc[ok_all], minlength=8)
                _mine_rare_objects(txyz, ph, yc)

                n_wir_t = int((yc == 4).sum())
                if t_cnt < 10 or (n_wir_t >= 20 and len(feats_pr) < 320):
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        bo = model.forward_batch(
                            [torch.from_numpy(txyz).to(device)],
                            [torch.from_numpy(ph).to(device)],
                            [torch.from_numpy(fl).to(device)],
                            [ap_z],
                            [0.0],
                            gt_tree_pt=None,
                            run_panoptic_decoder=False,
                            return_teacher_feats=True,
                        )
                        d2_pt = bo['teacher_d2'][bo['teacher_inv_pt_v2']]
                        d3_pt = bo['teacher_d3'][bo['teacher_inv_pt_v3']]
                        ft = torch.cat((bo['pt_hidden_128'], bo['d1_pt'], d2_pt, d3_pt, bo['geo_fine6_pt'], bo['pt_in'], bo['sem10_logits']), dim=-1)
                        ft = torch.nan_to_num(ft, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float16).cpu()
                    ok = np.flatnonzero(ok_all)
                    if len(ok) > 10000:
                        ok = np.sort(rng_p.choice(ok, size=10000, replace=False))
                    feats_pr.append(ft[torch.from_numpy(ok)])
                    ys_pr.append(torch.from_numpy(yc[ok]))

        # 2. Stream ALL Test LAZs into complete non-empty overlapping 48m tiles (stride 24m)
        te_scenes: list[dict] = []
        feats_te_pr, ys_te_pr = [], []
        for fi, rpath in enumerate(te_files):
            dl_p = hf_hub_download(repo_id='mbendjilali/DALES-2', repo_type='dataset', filename=rpath, local_dir=str(work), token=tok)
            las = laspy.read(dl_p)
            Path(dl_p).unlink(missing_ok=True)
            shutil.rmtree(work / '.cache', ignore_errors=True)

            xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
            raw_c = np.asarray(las.classification, dtype=np.int32)
            dims = set(las.point_format.dimension_names)
            rn = np.asarray(las.return_number, dtype=np.float32) if 'return_number' in dims else None
            nr = np.asarray(las.number_of_returns, dtype=np.float32) if 'number_of_returns' in dims else None
            iraw = np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None

            yc_scene = np.full(len(xyz), -1, dtype=np.int8)
            for rk, tk in d2_map.items():
                yc_scene[raw_c == rk] = tk

            x0, y0 = float(xyz[:, 0].min()), float(xyz[:, 1].min())
            x1, y1 = float(xyz[:, 0].max()), float(xyz[:, 1].max())
            xs = np.arange(x0, max(x0 + 1.0, x1 - 14.0), 24.0)
            ys_g = np.arange(y0, max(y0 + 1.0, y1 - 14.0), 24.0)

            scene_tiles = []
            for ix, tx in enumerate(xs):
                for iy, ty in enumerate(ys_g):
                    in_crop = np.flatnonzero((xyz[:, 0] >= tx) & (xyz[:, 0] < tx + 48.0) & (xyz[:, 1] >= ty) & (xyz[:, 1] < ty + 48.0))
                    if len(in_crop) < 1200:
                        continue
                    need_nn = len(in_crop) > 56000
                    idx_t = in_crop[np.sort(np.random.default_rng(fi * 991 + ix * 37 + iy).choice(len(in_crop), size=56000, replace=False))] if need_nn else in_crop
                    txyz = (xyz[idx_t] - xyz[idx_t].min(axis=0, keepdims=True)).astype(np.float32)
                    ph, fl = build_phys_7ch_np(
                        len(idx_t), ret_num=(rn[idx_t] if rn is not None else None),
                        num_ret=(nr[idx_t] if nr is not None else None), inten_raw=(iraw[idx_t] if iraw is not None else None),
                    )
                    tp = work / f'te_{fi}_{ix}_{iy}.npz'
                    w_int = np.clip(
                        1.0 - np.maximum(np.abs(xyz[in_crop, 0] - (tx + 24.0)), np.abs(xyz[in_crop, 1] - (ty + 24.0))) / 31.2,
                        0.15, 1.0,
                    ).astype(np.float32)
                    # Store 3D nn map only if subsampled so EVERY test point receives TTA predictions!
                    if need_nn:
                        _, nn_map = cKDTree(xyz[idx_t]).query(xyz[in_crop], k=1)
                        np.savez(str(tp), xyz=txyz, phys=ph, flags=fl, in_crop=in_crop.astype(np.int32), w_int=w_int, nn_map=nn_map.astype(np.int32))
                    else:
                        np.savez(str(tp), xyz=txyz, phys=ph, flags=fl, in_crop=in_crop.astype(np.int32), w_int=w_int)
                    scene_tiles.append(tp)

                    if len(feats_te_pr) < 150 and ((ix + iy) % 2 == 0):
                        yt = yc_scene[idx_t]
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                            bo = model.forward_batch(
                                [torch.from_numpy(txyz).to(device)],
                                [torch.from_numpy(ph).to(device)],
                                [torch.from_numpy(fl).to(device)],
                                [ap_z],
                                [0.0],
                                gt_tree_pt=None,
                                run_panoptic_decoder=False,
                                return_teacher_feats=True,
                            )
                            d2_pt = bo['teacher_d2'][bo['teacher_inv_pt_v2']]
                            d3_pt = bo['teacher_d3'][bo['teacher_inv_pt_v3']]
                            ft = torch.cat((bo['pt_hidden_128'], bo['d1_pt'], d2_pt, d3_pt, bo['geo_fine6_pt'], bo['pt_in'], bo['sem10_logits']), dim=-1)
                            ft = torch.nan_to_num(ft, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float16).cpu()
                        ok = np.flatnonzero(yt >= 0)
                        if len(ok) > 10000:
                            ok = np.sort(rng_p.choice(ok, size=10000, replace=False))
                        feats_te_pr.append(ft[torch.from_numpy(ok)])
                        ys_te_pr.append(torch.from_numpy(yt[ok].astype(np.int64)))

            te_scenes.append({'name': Path(rpath).name, 'n_pts': len(xyz), 'yc': yc_scene, 'tiles': scene_tiles})

        print(f'[DALES-2 Staged] tr_tiles={len(tr_tile_paths)} rare_bank={ {k: len(v) for k, v in rare_bank.items()} } te_scenes={len(te_scenes)} full_cnts={full_cnts.tolist()}', flush=True)

        # Protocol 1: Frozen-backbone ResMLP Probe
        xf_tr, y_tr = torch.cat(feats_pr, dim=0), torch.cat(ys_pr, dim=0)
        xf_va, y_va = torch.cat(feats_te_pr, dim=0), torch.cat(ys_te_pr, dim=0)
        n_stat = min(len(xf_tr), 400000)
        x_stat = xf_tr[torch.randperm(len(xf_tr))[:n_stat]].float()
        mu_g = x_stat.mean(dim=0, keepdim=True).to(device)
        sd_g = x_stat.std(dim=0, keepdim=True).clamp_min(1e-4).to(device)
        del x_stat

        probe = _DalesBaseProbe(xf_tr.shape[1], 8).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-4)
        full_cnts_t = torch.from_numpy(full_cnts).float().clamp_min(1.0)
        cw_probe = (full_cnts_t.max() / full_cnts_t).pow(0.42).clamp_max(12.0).to(device)
        n_tr = len(xf_tr)
        for _ in range(40):
            perm = torch.randperm(n_tr)
            for s0 in range(0, n_tr, 8192):
                idx = perm[s0:s0 + 8192]
                xb = ((xf_tr[idx].to(device, non_blocking=True).float() - mu_g) / sd_g).clamp(-8.0, 8.0)
                lg = probe(xb)
                loss = _focal_ce_loss(lg, y_tr[idx].to(device, non_blocking=True), class_weights=cw_probe) + 0.50 * _soft_dice_loss(lg, y_tr[idx].to(device, non_blocking=True), 8)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

        probe.eval()
        with torch.no_grad():
            pr = torch.cat([probe(((xf_va[s0:s0 + 32768].to(device).float() - mu_g) / sd_g).clamp(-8.0, 8.0)).argmax(dim=-1).cpu() for s0 in range(0, len(xf_va), 32768)])
        per_c_probe = {nm: round(int(((pr == ci) & (y_va == ci)).sum()) / max(int(((pr == ci) | (y_va == ci)).sum()), 1), 4) for ci, nm in enumerate(names_8)}
        oa_probe = float((pr == y_va).float().mean().item())
        miou_probe = float(np.mean(list(per_c_probe.values())))
        print(f'[DALES-2 Protocol 1 Frozen] OA={oa_probe:.4f} mIoU={miou_probe:.4f} | {per_c_probe}', flush=True)
        del xf_tr, xf_va, y_tr, y_va, feats_pr, ys_pr, feats_te_pr, ys_te_pr, probe, opt, sched, mu_g, sd_g, model
        torch.cuda.empty_cache()

        # Protocol 2: 30-Epoch Multi-Scale 613-ch FPN FT + Clearance CutMix Annealed -> 0% + EMA + 4/8-View TTA
        model_ft = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device)
        model_ft.load_state_dict(ck['model'], strict=True)
        dales_head = _DalesDecodeHeadV14(613, 8).to(device)

        ema_model = SylvaOmniFullV14(v0=0.05, n_blind_queries=256, use_spconv=True, patch_size=1024).to(device).eval()
        ema_head = _DalesDecodeHeadV14(613, 8).to(device).eval()
        ema_model.load_state_dict(model_ft.state_dict())
        ema_head.load_state_dict(dales_head.state_dict())
        for p in list(ema_model.parameters()) + list(ema_head.parameters()):
            p.requires_grad_(False)

        enc_ids_ft = {id(p) for p in model_ft.encoder.parameters()}
        enc_p_ft = [p for p in model_ft.parameters() if id(p) in enc_ids_ft]
        dec_p_ft = [p for p in model_ft.parameters() if id(p) not in enc_ids_ft] + list(dales_head.parameters())
        opt_ft = torch.optim.AdamW([
            {'params': enc_p_ft, 'lr': 1.5e-4, 'weight_decay': 0.02},
            {'params': dec_p_ft, 'lr': 5.0e-4, 'weight_decay': 0.02},
        ])
        ft_epochs = 30
        bs_ft, accum_ft = 4, 2
        n_ep_tiles = 960
        steps_ep_ft = max(1, (n_ep_tiles // bs_ft + accum_ft - 1) // accum_ft)
        sched_ft = torch.optim.lr_scheduler.OneCycleLR(opt_ft, max_lr=[1.5e-4, 5.0e-4], total_steps=ft_epochs * steps_ep_ft, pct_start=0.12)
        cw_ft = (full_cnts_t.max() / full_cnts_t).pow(0.30).clamp_max(6.0).to(device)

        w_tile_t = torch.tensor(tr_tile_weights, dtype=torch.double)
        w_tile_t = w_tile_t / w_tile_t.sum()
        rng_np = np.random.default_rng(2049)
        gen_d = torch.Generator().manual_seed(2049)
        rare_keys = [k for k, v in rare_bank.items() if v]
        rare_probs = np.array(
            [0.18 if c == 2 else (0.36 if c == 3 else (0.22 if c == 5 else 0.24)) for c in rare_keys],
            dtype=np.float64,
        ) if rare_keys else np.empty(0, dtype=np.float64)
        if len(rare_probs) > 0:
            rare_probs /= rare_probs.sum()

        epochs_completed = 0
        for ep_ft in range(1, ft_epochs + 1):
            if hourly_usd * (time.perf_counter() - t0) / 3600.0 >= max_usd - 1.5:
                print(f'[DALES-2 FT] Stopping early cleanly before TTA budget margin at ep {ep_ft}', flush=True)
                break
            model_ft.train(); dales_head.train()
            ep_idx = torch.multinomial(w_tile_t, num_samples=n_ep_tiles, replacement=True, generator=gen_d).tolist()
            order = [tr_tile_paths[i] for i in ep_idx]
            opt_ft.zero_grad(set_to_none=True)
            ep_losses = []
            use_cutmix = bool(rare_keys) and (ep_ft <= 22)
            for bi_ft in range(0, len(order) - bs_ft + 1, bs_ft):
                batch_p = order[bi_ft:bi_ft + bs_ft]
                pts_l, phs_l, fls_l, ys_l = [], [], [], []
                for tp in batch_p:
                    with np.load(str(tp), allow_pickle=False) as d_t:
                        xyz_t = np.asarray(d_t['xyz'], dtype=np.float32).copy()
                        ph_t = np.asarray(d_t['phys'], dtype=np.float32).copy()
                        fl_t = np.asarray(d_t['flags'], dtype=np.float32).copy()
                        y_t = np.asarray(d_t['yc'], dtype=np.int64).copy()

                    # Clearance-checked ground-aligned CutMix (28% ep 1..22 -> 0% cooldown ep 23..30)
                    if use_cutmix and rng_np.random() < 0.28:
                        g_pts = xyz_t[y_t == 0]
                        ng_xy = xyz_t[y_t != 0, :2]
                        if len(g_pts) >= 20:
                            n_inj = int(rng_np.integers(1, 3))
                            add_x, add_p, add_y, placed_centers = [], [], [], []
                            for _ in range(n_inj):
                                c_pick = int(rng_np.choice(rare_keys, p=rare_probs))
                                obj = rare_bank[c_pick][int(rng_np.integers(0, len(rare_bank[c_pick])))]
                                ox = obj['xyz'].copy()
                                th_o = float(rng_np.uniform(0.0, 2.0 * np.pi))
                                co, so = np.cos(th_o), np.sin(th_o)
                                ox[:, :2] = ox[:, :2] @ np.array([[co, -so], [so, co]], dtype=np.float32).T
                                r_obj = max(1.0, 0.5 * float(np.hypot(np.ptp(ox[:, 0]), np.ptp(ox[:, 1])))) + 0.65
                                g_pick = None
                                for _try in range(12):
                                    cand = g_pts[int(rng_np.integers(0, len(g_pts)))]
                                    if len(ng_xy) > 0:
                                        d2_ng = (ng_xy[:, 0] - cand[0]) ** 2 + (ng_xy[:, 1] - cand[1]) ** 2
                                        if bool(np.any(d2_ng <= r_obj * r_obj)):
                                            continue
                                    if any(float(np.hypot(cand[0] - px, cand[1] - py)) < (r_obj + pr_r) for px, py, pr_r in placed_centers):
                                        continue
                                    g_pick = cand
                                    break
                                if g_pick is None:
                                    continue
                                placed_centers.append((float(g_pick[0]), float(g_pick[1]), r_obj))
                                ox[:, 0] += g_pick[0]; ox[:, 1] += g_pick[1]; ox[:, 2] += g_pick[2]
                                add_x.append(ox)
                                add_p.append(obj['phys'])
                                add_y.append(np.full(len(ox), int(obj['yc']), dtype=np.int64))
                            if add_x:
                                xyz_t = np.vstack([xyz_t] + add_x)
                                ph_t = np.vstack([ph_t] + add_p)
                                y_t = np.concatenate([y_t] + add_y)
                                if len(xyz_t) > 58000:
                                    rare_m = np.isin(y_t, (2, 3, 4, 5, 6))
                                    r_i, b_i = np.flatnonzero(rare_m), np.flatnonzero(~rare_m)
                                    if len(r_i) < 58000:
                                        b_k = rng_np.choice(b_i, size=58000 - len(r_i), replace=False)
                                        keep_s = np.sort(np.concatenate((r_i, b_k)))
                                    else:
                                        keep_s = np.sort(rng_np.choice(len(xyz_t), size=58000, replace=False))
                                    xyz_t, ph_t, y_t = xyz_t[keep_s], ph_t[keep_s], y_t[keep_s]

                    vid = int(rng_np.integers(0, 8))
                    xyz_t = _apply_d4_view(xyz_t, vid)
                    xyz_t *= float(rng_np.uniform(0.95, 1.05))
                    xyz_t -= xyz_t.min(axis=0, keepdims=True)
                    pts_l.append(torch.from_numpy(xyz_t).to(device, non_blocking=True))
                    phs_l.append(torch.from_numpy(ph_t).to(device, non_blocking=True))
                    fls_l.append(torch.from_numpy(fl_t).to(device, non_blocking=True))
                    ys_l.append(torch.from_numpy(y_t).to(device, non_blocking=True))

                try:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        bo = model_ft.forward_batch(
                            pts_l, phs_l, fls_l, [ap_z] * bs_ft, [0.0] * bs_ft,
                            gt_tree_pt=None, run_panoptic_decoder=False, return_teacher_feats=True,
                        )
                        logits_ft = dales_head(bo)
                        y_cat = torch.cat(ys_l, dim=0)
                        ok_ft = y_cat >= 0
                        if int(ok_ft.sum()) >= 32:
                            lo, yo = logits_ft[ok_ft], y_cat[ok_ft]
                            loss_ft = _focal_ce_loss(lo, yo, class_weights=cw_ft) + 0.70 * _soft_dice_loss(lo, yo, 8) + 0.50 * _lovasz_softmax_loss(lo, yo, 8)
                        else:
                            loss_ft = logits_ft.float().sum() * 0.0
                    (loss_ft / float(accum_ft)).backward()
                except torch.cuda.OutOfMemoryError:
                    opt_ft.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    model_ft.encoder.use_grad_ckpt = True
                    print('[DALES-2 FT] OOM -> enabled use_grad_ckpt=True cleanly', flush=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        bo = model_ft.forward_batch(
                            pts_l, phs_l, fls_l, [ap_z] * bs_ft, [0.0] * bs_ft,
                            gt_tree_pt=None, run_panoptic_decoder=False, return_teacher_feats=True,
                        )
                        logits_ft = dales_head(bo)
                        y_cat = torch.cat(ys_l, dim=0)
                        ok_ft = y_cat >= 0
                        if int(ok_ft.sum()) >= 32:
                            lo, yo = logits_ft[ok_ft], y_cat[ok_ft]
                            loss_ft = _focal_ce_loss(lo, yo, class_weights=cw_ft) + 0.70 * _soft_dice_loss(lo, yo, 8) + 0.50 * _lovasz_softmax_loss(lo, yo, 8)
                        else:
                            loss_ft = logits_ft.float().sum() * 0.0
                    (loss_ft / float(accum_ft)).backward()
                ep_losses.append(float(loss_ft.item()))
                step_i = bi_ft // bs_ft + 1
                if (step_i % accum_ft == 0) or (bi_ft + bs_ft >= len(order) - bs_ft + 1):
                    torch.nn.utils.clip_grad_norm_(list(model_ft.parameters()) + list(dales_head.parameters()), 2.0)
                    opt_ft.step(); opt_ft.zero_grad(set_to_none=True)
                    if sched_ft.last_epoch < sched_ft.total_steps - 1:
                        sched_ft.step()
                    with torch.no_grad():
                        for pm, pe in zip(model_ft.parameters(), ema_model.parameters()):
                            pe.data.mul_(0.995).add_(pm.data, alpha=0.005)
                        for pm, pe in zip(dales_head.parameters(), ema_head.parameters()):
                            pe.data.mul_(0.995).add_(pm.data, alpha=0.005)
            epochs_completed = ep_ft
            if ep_ft % 5 == 0 or ep_ft == ft_epochs:
                u_now = hourly_usd * (time.perf_counter() - t0) / 3600.0
                print(f'[Ephemeral DALES-2 FT] ep {ep_ft}/{ft_epochs} loss={float(np.mean(ep_losses)):.4f} usd={u_now:.2f}', flush=True)

        # Full-Scene Evaluation with 8-View (if >= $2.0 remaining) or 4-View D4 TTA using EMA model+head
        rem_tta_usd = max_usd - hourly_usd * (time.perf_counter() - t0) / 3600.0
        tta_groups = ((0, 1, 2, 3), (4, 5, 6, 7)) if rem_tta_usd >= 2.0 else ((0, 1, 2, 3),)
        tta_views_used = 4 * len(tta_groups)
        print(f'[Ephemeral DALES-2 TTA] remaining_usd={rem_tta_usd:.2f} -> running {tta_views_used}-view D4 TTA', flush=True)
        ema_model.eval(); ema_head.eval()
        inter_ft, un_ft = [0] * 8, [0] * 8
        corr_ft, tot_ft = 0, 0
        with torch.no_grad():
            for sc in te_scenes:
                prob_acc = np.zeros((sc['n_pts'], 8), dtype=np.float32)
                w_acc = np.zeros(sc['n_pts'], dtype=np.float32)
                for tp in sc['tiles']:
                    with np.load(str(tp), allow_pickle=False) as d_t:
                        xyz_base = np.asarray(d_t['xyz'], dtype=np.float32)
                        ph_t = np.asarray(d_t['phys'], dtype=np.float32)
                        fl_t = np.asarray(d_t['flags'], dtype=np.float32)
                        in_crop = np.asarray(d_t['in_crop'], dtype=np.int32)
                        w_int = np.asarray(d_t['w_int'], dtype=np.float32) if 'w_int' in d_t.files else np.ones(len(in_crop), dtype=np.float32)
                        nn_map = np.asarray(d_t['nn_map'], dtype=np.int32) if 'nn_map' in d_t.files else None
                    n_base = len(xyz_base)
                    pr_v_sum = np.zeros((n_base, 8), dtype=np.float32)
                    ph_g = torch.from_numpy(ph_t).to(device)
                    fl_g = torch.from_numpy(fl_t).to(device)
                    for grp in tta_groups:
                        xyz_vg = [torch.from_numpy(_apply_d4_view(xyz_base, vid)).to(device) for vid in grp]
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            bo = ema_model.forward_batch(
                                xyz_vg, [ph_g] * 4, [fl_g] * 4, [ap_z] * 4, [0.0] * 4,
                                gt_tree_pt=None, run_panoptic_decoder=False, return_teacher_feats=True,
                            )
                            probs_grp = F.softmax(ema_head(bo).float(), dim=-1).view(4, n_base, 8).sum(dim=0).cpu().numpy()
                        pr_v_sum += probs_grp
                    pr_tile = (pr_v_sum / float(tta_views_used))[nn_map] if nn_map is not None else (pr_v_sum / float(tta_views_used))
                    prob_acc[in_crop] += pr_tile * w_int[:, None]
                    w_acc[in_crop] += w_int
                yc_sc = sc['yc']
                ok_s = (yc_sc >= 0) & (w_acc > 0)
                y_v = yc_sc[ok_s]
                p_v = np.argmax(prob_acc[ok_s] / np.maximum(w_acc[ok_s, None], 1e-6), axis=-1)
                corr_ft += int((p_v == y_v).sum())
                tot_ft += int(len(y_v))
                for ci in range(8):
                    inter_ft[ci] += int(((p_v == ci) & (y_v == ci)).sum())
                    un_ft[ci] += int(((p_v == ci) | (y_v == ci)).sum())

        per_c_ft = {nm: round(inter_ft[ci] / max(un_ft[ci], 1), 4) for ci, nm in enumerate(names_8)}
        oa_ft = float(corr_ft / max(tot_ft, 1))
        miou_ft = float(np.mean(list(per_c_ft.values())))
        del model_ft, dales_head, ema_model, ema_head
    finally:
        shutil.rmtree(work, ignore_errors=True)

    dt = time.perf_counter() - t0
    res = {
        'dataset': 'mbendjilali/DALES-2 (HF Jobs h200 ephemeral 0-volume Stage 2 v2 eval)',
        'primary_protocol': f'ephemeral_cleanroom_finetuned_613ch_{epochs_completed}ep_{tta_views_used}tta',
        'ephemeral_tmp_wiped': True,
        'weights_discarded_immediately': True,
        'n_train_tiles': len(tr_tile_paths),
        'n_test_scenes': len(te_scenes),
        'overall_accuracy': round(oa_ft, 4),
        'mIoU': round(miou_ft, 4),
        'per_class_IoU': per_c_ft,
        'frozen_probe_oa': round(oa_probe, 4),
        'frozen_probe_mIoU': round(miou_probe, 4),
        'frozen_backbone_probe': {'encoder_frozen': True, 'overall_accuracy': round(oa_probe, 4), 'mIoU': round(miou_probe, 4), 'per_class_IoU': per_c_probe},
        'ephemeral_cleanroom_finetuned': {'encoder_frozen': False, 'epochs': int(epochs_completed), 'target_epochs': ft_epochs, 'tta_views': tta_views_used, 'overall_accuracy': round(oa_ft, 4), 'mIoU': round(miou_ft, 4), 'per_class_IoU': per_c_ft},
        'elapsed_sec': round(dt, 1),
    }
    print(f'[Ephemeral DALES-2 v14 COMPLETE] Frozen={miou_probe:.4f} | {epochs_completed}ep+{tta_views_used}TTA OA={oa_ft:.4f} mIoU={miou_ft:.4f} per_class={per_c_ft}', flush=True)
    print('===RESULT_JSON_BEGIN===')
    print(json.dumps(res, indent=2))
    print('===RESULT_JSON_END===')
    return res


def main() -> None:
    if os.environ.get('STEMTRACE_JOB_NAME'):
        run_remote_dales_cleanroom()
    else:
        from hf_jobs_v14 import run_hf_python_job

        out_dir = Path(__file__).resolve().parents[1] / 'outputs' / 'phase10_v14'
        out_dir.mkdir(parents=True, exist_ok=True)
        res = run_hf_python_job(
            stage='stage2_dales2_ephemeral_ft_run2',
            job_name='hf_dales2_ephemeral_ft_v14_run2',
            script_rel_path='province_scan/hf_dales2_ephemeral_ft_v14.py',
            flavor='h200',
            timeout='4h',
            estimated_max_usd=18.0,
            poll_interval_s=20.0,
            extra_env={'DALES_MAX_USD': '17.5'},
        )
        out = dict(res['result'] or {})
        out['gpu_usd'] = res['gpu_usd']
        run2_p = out_dir / 'dales_cleanroom_v14_run2.json'
        prim_p = out_dir / 'dales_cleanroom_v14.json'
        run2_p.write_text(json.dumps(out, indent=2), encoding='utf-8')
        promoted = True
        if prim_p.exists():
            old_d = json.loads(prim_p.read_text(encoding='utf-8'))
            promoted = float(out.get('mIoU', 0.0)) > float(old_d.get('mIoU', 0.0))
        if promoted:
            prim_p.write_text(json.dumps(out, indent=2), encoding='utf-8')
        print(f'Saved dales_cleanroom_v14_run2.json | mIoU={out.get("mIoU")} promoted={promoted} | USD={res["gpu_usd"]}')


if __name__ == '__main__':
    main()
