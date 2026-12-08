#!/usr/bin/env python3
"""Phase 10 (`v14`) Gate 1B on HF Jobs (`a100-large`): Ephemeral Clean-Room DALES-2 Frozen-Encoder Probe.

Downloads `mbendjilali/DALES-2` strictly into container `/tmp/dales_g1b` via `HF_TRANSFER`, extracts frozen
`SylvaOmniEncoderV14(v0=0.05)` representations, deletes every LAZ immediately after reading, wipes `/tmp`
in `finally:`, and outputs ONLY JSON metrics (`0` DALES files or weights retained anywhere).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import time


def run_remote_gate1b() -> dict:
    from huggingface_hub import HfApi, hf_hub_download
    import laspy
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from stemtrace.models.sylva_omni_v14 import SylvaOmniEncoderV14, build_phys_7ch_np

    class _DalesResMLP(nn.Module):
        def __init__(self, in_dim: int, n_cls: int = 8):
            super().__init__()
            self.l1 = nn.Sequential(nn.Linear(in_dim, 384), nn.LayerNorm(384), nn.GELU())
            self.l2 = nn.Sequential(
                nn.Linear(384, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(),
            )
            self.head = nn.Linear(256, n_cls)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.l2(self.l1(x)))

    t0 = time.perf_counter()
    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    tok = os.environ['HF_TOKEN']
    repo_id = os.environ.get('HF_V14_REPO', os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14'))
    device = torch.device('cuda')

    ck_p = hf_hub_download(
        repo_id=repo_id,
        filename='ckpts/sylva_omni_ssl_encoder_v14.pt',
        repo_type='dataset',
        token=tok,
    )
    enc = SylvaOmniEncoderV14(v0=0.05, use_spconv=True, patch_size=1024).to(device).eval()
    ck = torch.load(ck_p, map_location='cpu', weights_only=False)
    sd = ck.get('encoder', ck.get('model', ck))
    if any(k.startswith('encoder.') for k in sd):
        sd = {k[len('encoder.'):]: v for k, v in sd.items() if k.startswith('encoder.')}
    enc.load_state_dict(sd, strict=True)
    for p in enc.parameters():
        p.requires_grad_(False)

    work = Path('/tmp/dales_g1b')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        api = HfApi(token=tok)
        all_files = api.list_repo_files('mbendjilali/DALES-2', repo_type='dataset')
        laz_files = sorted(f for f in all_files if f.lower().endswith(('.laz', '.las')))
        tr_files = [f for f in laz_files if 'train' in f.lower()][:24] or laz_files[:18]
        te_files = [f for f in laz_files if 'test' in f.lower()][:12] or laz_files[18:28]
        print(f'[Gate 1B DALES-2] Streaming {len(tr_files)} train + {len(te_files)} test LAZs to ephemeral /tmp...', flush=True)

        d2_map = {0: 0, 1: 1, 5: 1, 2: 2, 6: 2, 7: 3, 8: 3, 3: 4, 4: 5, 9: 6, 10: 6, 11: 6, 12: 7, 13: 7, 14: 7}
        names_8 = ['Ground', 'Vegetation', 'Cars', 'Trucks', 'Powerlines', 'Fences', 'Poles', 'Buildings']
        ap_z = torch.zeros(3, device=device)

        def _extract_split(file_list: list[str], max_tiles_per_file: int):
            feats, ys = [], []
            for fi, rpath in enumerate(file_list):
                dl_p = hf_hub_download(
                    repo_id='mbendjilali/DALES-2',
                    repo_type='dataset',
                    filename=rpath,
                    local_dir=str(work),
                    token=tok,
                )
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
                cands = [
                    (tx, ty)
                    for tx in np.arange(x0, max(x0 + 1.0, float(xyz[:, 0].max()) - 10.0), 60.0)
                    for ty in np.arange(y0, max(y0 + 1.0, float(xyz[:, 1].max()) - 10.0), 60.0)
                ]
                random.Random(914 + fi).shuffle(cands)
                t_cnt = 0
                for tx, ty in cands:
                    if t_cnt >= max_tiles_per_file:
                        break
                    m = (xyz[:, 0] >= tx) & (xyz[:, 0] < tx + 60.0) & (xyz[:, 1] >= ty) & (xyz[:, 1] < ty + 60.0)
                    if int(m.sum()) < 2500:
                        continue
                    idx = np.flatnonzero(m)
                    if len(idx) > 48000:
                        idx = np.sort(np.random.default_rng(fi * 100 + t_cnt).choice(idx, size=48000, replace=False))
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
                            [torch.from_numpy(txyz).to(device)],
                            [torch.from_numpy(ph).to(device)],
                            [torch.from_numpy(fl).to(device)],
                            [ap_z], [0.0], fixed_zero_origin=True,
                        )
                        ip0 = out['inv_pt_v0']
                        ip1 = out['s1'][4][ip0]
                        ip2 = out['s2'][4][ip1]
                        ip3 = out['s3'][4][ip2]
                        ft = torch.cat((
                            out['s0'][0][ip0], out['s1'][0][ip1], out['s2'][0][ip2], out['s3'][0][ip3], out['geo_ms0'][ip0],
                        ), dim=-1).float().cpu()
                    ok = yc >= 0
                    feats.append(ft[torch.from_numpy(ok)])
                    ys.append(torch.from_numpy(yc[ok]))
                    t_cnt += 1
            return torch.cat(feats, dim=0), torch.cat(ys, dim=0)

        xf_tr, y_tr = _extract_split(tr_files, max_tiles_per_file=6)
        xf_va, y_va = _extract_split(te_files, max_tiles_per_file=6)
        xf_tr = torch.nan_to_num(xf_tr, nan=0.0, posinf=0.0, neginf=0.0)
        xf_va = torch.nan_to_num(xf_va, nan=0.0, posinf=0.0, neginf=0.0)
        mu = xf_tr.mean(dim=0, keepdim=True)
        sd = xf_tr.std(dim=0, keepdim=True).clamp_min(1e-4)
        xf_tr = ((xf_tr - mu) / sd).clamp(-8.0, 8.0)
        xf_va = ((xf_va - mu) / sd).clamp(-8.0, 8.0)

        epochs = 30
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
        in_dim = int(xf_tr.shape[1])
        del xf_tr, xf_va, y_tr, y_va, probe
    finally:
        shutil.rmtree(work, ignore_errors=True)

    dt = time.perf_counter() - t0
    res = {
        'dataset': 'mbendjilali/DALES-2 (HF Jobs a100-large ephemeral 0-volume frozen-encoder probe)',
        'encoder_frozen': True,
        'ephemeral_tmp_wiped': True,
        'probe_weights_discarded': True,
        'feature_dim': in_dim,
        'overall_accuracy': round(oa, 4),
        'mIoU': round(miou, 4),
        'per_class_IoU': per_c,
        'elapsed_sec': round(dt, 1),
    }
    print(f'[Gate 1B Ephemeral DALES-2 HF] OA={oa:.4f}, mIoU={miou:.4f}, per_class={per_c}', flush=True)
    print('===RESULT_JSON_BEGIN===')
    print(json.dumps(res, indent=2))
    print('===RESULT_JSON_END===')
    return res


def main() -> None:
    if os.environ.get('STEMTRACE_JOB_NAME'):
        run_remote_gate1b()
    else:
        from hf_jobs_v14 import run_hf_python_job

        out_dir = Path(__file__).resolve().parents[1] / 'outputs' / 'phase10_v14'
        out_dir.mkdir(parents=True, exist_ok=True)
        res = run_hf_python_job(
            stage='stage1_gate1b_dales',
            job_name='hf_gate1b_dales_v14',
            script_rel_path='province_scan/hf_gate1b_dales_v14.py',
            flavor='a100-large',
            timeout='45m',
            estimated_max_usd=1.50,
            poll_interval_s=12.0,
        )
        out = dict(res['result'] or {})
        out['gpu_usd'] = res['gpu_usd']
        (out_dir / 'dales_ssl_gate1_v14.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
        print('Saved outputs/phase10_v14/dales_ssl_gate1_v14.json | USD=', res['gpu_usd'])


if __name__ == '__main__':
    main()
