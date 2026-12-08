#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 0: Modal CPU Clean-Room Corpus Builder (`als-v14-vol`, <= $2.50 cap).

Builds clean-room `v14` shards (9 permissive Zenodo datasets incl. LAUTx, >= 600 dense multi-layered stands,
>= 35,000 multi-domain SSL tiles >= 5.0 km from Track B/C, 200 Fake-Tree Torture scenes, 3-panel thumbnails
for Nebius VLM curation, and direct HF_TRANSFER sync of permissive shards to `<your-hf-username>/sylva-omni-v14`).
Strictly uses sentinel `UNSPLIT_TREE_SEM_V14 = 10` so unsplit trees never collide with `9: TruckBridge`.
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import zipfile

import modal

PROVINCE_DIR = Path(__file__).resolve().parent
ROOT = PROVINCE_DIR.parent
OUT_DIR = ROOT / 'outputs' / 'phase10_v14'
STAGING_DIR = OUT_DIR / 'staging_v14'

if str(PROVINCE_DIR) not in sys.path:
    sys.path.insert(0, str(PROVINCE_DIR))

try:
    from cost_ledger_v14 import (  # noqa: E402
        assert_budget_available,
        load_env_secrets,
        record_cost_event,
    )
    _LOCAL_ENV_SECRETS = load_env_secrets()
except ImportError:  # Inside remote Modal worker container where only `stemtrace` is mounted
    def assert_budget_available(*_a, **_kw):
        return 0.0

    def load_env_secrets():
        return {'HF_TOKEN': os.environ.get('HF_TOKEN', '')}

    def record_cost_event(*_a, **_kw):
        return {}

    _LOCAL_ENV_SECRETS = load_env_secrets()

UNSPLIT_TREE_SEM_V14 = 10  # 0..9 = 10 classes (`9=TruckBridge`), 10 = UnsplitTree sentinel

# Modal CPU rate estimator ($0.0472/core-hr + $0.0080/GiB-hr)
CPU_CORE_USD_HR = 0.0472
MEM_GB_USD_HR = 0.0080


def _est_cpu_usd(elapsed_s: float, cpu: float, mem_mb: int) -> float:
    return float(elapsed_s) / 3600.0 * (float(cpu) * CPU_CORE_USD_HR + (float(mem_mb) / 1024.0) * MEM_GB_USD_HR)


app = modal.App('als-v14-app')
vol_v14 = modal.Volume.from_name('als-v14-vol', create_if_missing=True)

prep_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('p7zip-full')
    .pip_install(
        'numpy',
        'scipy',
        'laspy',
        'lazrs',
        'plyfile',
        'requests',
        'pyproj',
        'pillow',
        'huggingface_hub>=0.34.0',
        'hf_transfer',
    )
    .add_local_python_source('stemtrace')
)


def _make_range_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=['GET', 'HEAD'])
    adp = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount('https://', adp)
    s.mount('http://', adp)
    s.headers.update({'User-Agent': 'stemtrace-v14-prep/2.0'})
    return s


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _download_sequential(url: str, dst: Path, checksum_md5: str | None = None, max_attempts: int = 6) -> Path:
    exp = checksum_md5.split(':', 1)[-1].lower() if checksum_md5 else None
    if dst.exists() and dst.stat().st_size > 0:
        if exp is None or _file_md5(dst) == exp:
            return dst
        dst.unlink(missing_ok=True)

    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + '.part')
    sess = _make_range_session()
    for att in range(max_attempts):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {'Range': f'bytes={have}-'} if have > 0 else {}
            with sess.get(url, headers=headers, stream=True, timeout=(20, 120)) as r:
                if r.status_code == 416:
                    have = 0
                    part.unlink(missing_ok=True)
                    continue
                if r.status_code == 200 and have > 0:
                    have = 0
                r.raise_for_status()
                mode = 'ab' if (have > 0 and r.status_code == 206) else 'wb'
                with open(part, mode) as fw:
                    for ch in r.iter_content(4 * 1024 * 1024):
                        if ch:
                            fw.write(ch)
            if exp is not None and _file_md5(part) != exp:
                part.unlink(missing_ok=True)
                continue
            os.replace(part, dst)
            return dst
        except Exception:
            time.sleep(min(8.0, 1.5 * (att + 1)))
    raise RuntimeError(f'Failed downloading {url} -> {dst}')


def _robust_inten_pct(inten: 'np.ndarray | None', *, use_log: bool = False) -> tuple['np.ndarray', float]:
    import numpy as np

    if inten is None or len(inten) == 0:
        n = 0 if inten is None else len(inten)
        return np.full(n, 0.5, dtype=np.float32), 0.0
    v = np.asarray(inten, dtype=np.float64)
    v = np.where(np.isfinite(v), v, 0.0)
    if use_log:
        v = np.log1p(np.maximum(v, 0.0))
    if float(v.max() - v.min()) <= 1e-6:
        return np.full(len(v), 0.5, dtype=np.float32), 0.0
    p2, p98 = np.percentile(v, [2.0, 98.0])
    if p98 <= p2 + 1e-6:
        return np.full(len(v), 0.5, dtype=np.float32), 0.0
    out = np.clip((v - p2) / (p98 - p2), 0.0, 1.0).astype(np.float32)
    return out, 1.0


def _fit_ground_slope_deg(g_xyz: 'np.ndarray') -> float:
    import numpy as np

    if len(g_xyz) < 12:
        return 0.0
    if len(g_xyz) > 4000:
        g_xyz = g_xyz[:: max(1, len(g_xyz) // 4000)]
    mu = g_xyz.mean(axis=0, keepdims=True)
    cov = np.cov((g_xyz - mu).T)
    if cov.shape != (3, 3):
        return 0.0
    w, v = np.linalg.eigh(cov)
    nz = abs(float(v[2, 0]))
    return round(float(math.degrees(math.acos(min(1.0, max(0.0, nz))))), 2)


def _extract_prethin_tree_geom(
    xyz_loc: 'np.ndarray',
    sem: 'np.ndarray',
    inst: 'np.ndarray',
    *,
    has_wood_leaf_gt: bool,
) -> tuple['np.ndarray', 'np.ndarray', 'np.ndarray', 'np.ndarray']:
    import numpy as np

    valid_t = np.unique(inst[inst > 0])
    if len(valid_t) == 0:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 9, 3), dtype=np.float32),
        )
    knots = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    gnd_pts = xyz_loc[sem == 0]
    out_ids, out_bas, out_apx, out_pol = [], [], [], []

    for tid in valid_t:
        tm = inst == tid
        if int(tm.sum()) < 24:
            continue
        pts_t = xyz_loc[tm]
        sem_t = sem[tm]
        z = pts_t[:, 2]
        z_hi = float(np.max(z))
        z_lo = float(np.min(z))
        # Estimate ground below tree base if ground points exist nearby
        c_xy = np.median(pts_t[:, :2], axis=0)
        if len(gnd_pts) >= 8:
            d2 = np.sum((gnd_pts[:, :2] - c_xy[None, :]) ** 2, axis=1)
            near = d2 <= 9.0
            if int(near.sum()) >= 3:
                z_lo = min(z_lo, float(np.median(gnd_pts[near, 2])))
        h = z_hi - z_lo
        if h < 1.5:
            continue

        top_m = z >= (z_hi - max(0.35, 0.04 * h))
        apex = np.array([float(np.median(pts_t[top_m, 0])), float(np.median(pts_t[top_m, 1])), z_hi], dtype=np.float32)

        low_wood = (sem_t == 1) & (z <= z_lo + 0.25 * h) if has_wood_leaf_gt else np.zeros(len(z), dtype=bool)
        low_pts = pts_t[low_wood] if int(low_wood.sum()) >= 5 else pts_t[z <= z_lo + max(1.2, 0.20 * h)]
        if len(low_pts) < 3:
            low_pts = pts_t
        base = np.array([float(np.median(low_pts[:, 0])), float(np.median(low_pts[:, 1])), z_lo], dtype=np.float32)

        poly = np.zeros((9, 3), dtype=np.float32)
        valid_k = np.zeros(9, dtype=bool)
        half_win = max(0.45, 0.11 * h)
        for k_i, kf in enumerate(knots):
            zk = z_lo + kf * h
            poly[k_i, 2] = zk
            win = np.abs(z - zk) <= half_win
            if not win.any():
                continue
            ww = win & (sem_t == 1) if has_wood_leaf_gt else np.zeros(len(z), dtype=bool)
            cand = pts_t[ww] if int(ww.sum()) >= 4 else pts_t[win]
            poly[k_i, 0] = float(np.median(cand[:, 0]))
            poly[k_i, 1] = float(np.median(cand[:, 1]))
            valid_k[k_i] = True
        if not valid_k.all():
            if not valid_k.any():
                poly[:, 0] = np.interp(knots, [0.0, 1.0], [float(base[0]), float(apex[0])])
                poly[:, 1] = np.interp(knots, [0.0, 1.0], [float(base[1]), float(apex[1])])
            else:
                kk = knots[valid_k]
                poly[:, 0] = np.interp(knots, kk, poly[valid_k, 0])
                poly[:, 1] = np.interp(knots, kk, poly[valid_k, 1])

        out_ids.append(int(tid))
        out_bas.append(base)
        out_apx.append(apex)
        out_pol.append(poly)

    if not out_ids:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 9, 3), dtype=np.float32),
        )
    return (
        np.asarray(out_ids, dtype=np.int32),
        np.asarray(out_bas, dtype=np.float32),
        np.asarray(out_apx, dtype=np.float32),
        np.asarray(out_pol, dtype=np.float32),
    )


def _voxel_thin_unbiased_v14(
    xyz_local: 'np.ndarray',
    sem: 'np.ndarray',
    inst: 'np.ndarray',
    ret_num: 'np.ndarray',
    num_ret: 'np.ndarray',
    inten_pct: 'np.ndarray',
    *,
    grid_m: float = 0.05,
    max_pts: int = 140000,
    seed: int = 42,
) -> tuple['np.ndarray', ...]:
    import numpy as np

    n = len(xyz_local)
    rng = np.random.default_rng(seed)
    if grid_m > 0.0 and n > 24000:
        perm = rng.permutation(n)
        q = np.floor(xyz_local[perm] / grid_m).astype(np.int64)
        keys = ((q[:, 0] + 1_000_000) << 42) | ((q[:, 1] + 1_000_000) << 21) | (q[:, 2] + 1_000_000)
        _, uniq_pos = np.unique(keys, return_index=True)
        keep = np.sort(perm[uniq_pos])
        xyz_local, sem, inst = xyz_local[keep], sem[keep], inst[keep]
        ret_num, num_ret, inten_pct = ret_num[keep], num_ret[keep], inten_pct[keep]

    m = len(xyz_local)
    if m > max_pts:
        sel = np.sort(rng.choice(m, size=max_pts, replace=False))
        xyz_local, sem, inst = xyz_local[sel], sem[sel], inst[sel]
        ret_num, num_ret, inten_pct = ret_num[sel], num_ret[sel], inten_pct[sel]
    return xyz_local, sem, inst, ret_num, num_ret, inten_pct


def _pack_labeled_tile_v14(
    xyz_raw: 'np.ndarray',
    sem: 'np.ndarray',
    inst: 'np.ndarray',
    ret_num: 'np.ndarray',
    num_ret: 'np.ndarray',
    inten_pct: 'np.ndarray',
    *,
    has_ground_gt: int,
    has_wood_leaf_gt: int,
    has_inst_gt: int,
    has_struct_gt: int,
    has_ret_flag: float,
    has_inten_flag: float,
    seed: int = 42,
    max_pts: int = 140000,
    grid_m: float = 0.05,
) -> tuple[bytes, dict] | None:
    import numpy as np

    if len(xyz_raw) < 500 or not (sem >= 0).any():
        return None
    origin = np.min(xyz_raw, axis=0)
    xyz_loc = (xyz_raw - origin[None, :]).astype(np.float64)

    if has_inst_gt:
        tree_ids, tree_bases, tree_apices, stem_polys = _extract_prethin_tree_geom(
            xyz_loc, sem, inst, has_wood_leaf_gt=bool(has_wood_leaf_gt),
        )
    else:
        tree_ids = np.zeros((0,), dtype=np.int32)
        tree_bases = np.zeros((0, 3), dtype=np.float32)
        tree_apices = np.zeros((0, 3), dtype=np.float32)
        stem_polys = np.zeros((0, 9, 3), dtype=np.float32)

    xyz_t, sem_t, inst_t, rn_t, nr_t, ip_t = _voxel_thin_unbiased_v14(
        xyz_loc, sem, inst, ret_num, num_ret, inten_pct, grid_m=grid_m, max_pts=max_pts, seed=seed,
    )
    if len(xyz_t) < 400:
        return None

    gnd_m = sem_t == 0
    slope_deg = _fit_ground_slope_deg(xyz_t[gnd_m]) if int(gnd_m.sum()) >= 12 else 0.0

    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        xyz=xyz_t.astype(np.float32),
        sem=sem_t.astype(np.int8),
        inst=inst_t.astype(np.int32),
        has_ground_gt=np.uint8(has_ground_gt),
        has_wood_leaf_gt=np.uint8(has_wood_leaf_gt),
        has_inst_gt=np.uint8(has_inst_gt),
        has_struct_gt=np.uint8(has_struct_gt),
        ret_num=rn_t.astype(np.float32),
        num_ret=nr_t.astype(np.float32),
        inten_pct=ip_t.astype(np.float32),
        attr_flags=np.array([float(has_ret_flag), float(has_inten_flag)], dtype=np.float32),
        slope_deg=np.array([float(slope_deg)], dtype=np.float32),
        tree_ids=tree_ids,
        tree_bases=tree_bases,
        tree_apices=tree_apices,
        stem_polylines=stem_polys,
    )
    return buf.getvalue(), {
        'n_pts': int(len(xyz_t)),
        'n_trees': int(len(tree_ids)),
        'slope_deg': round(float(slope_deg), 1),
    }


def _slice_xy_tiles_indices(
    xy: 'np.ndarray',
    *,
    tile_m: float = 32.0,
    stride_m: float = 16.0,
    buffered_split_ratio: float | None = None,
    buffer_gap_m: float = 8.0,
    min_pts: int = 1200,
) -> list[tuple[str, 'np.ndarray']]:
    import numpy as np

    if len(xy) < min_pts:
        return []
    x0, y0 = float(xy[:, 0].min()), float(xy[:, 1].min())
    x1, y1 = float(xy[:, 0].max()), float(xy[:, 1].max())
    span_x, span_y = x1 - x0, y1 - y0
    if span_x <= tile_m * 1.12 and span_y <= tile_m * 1.12:
        return [('all', np.arange(len(xy), dtype=np.int64))]

    split_axis = 0 if span_x >= span_y else 1
    split_cut = None
    if buffered_split_ratio is not None:
        lo_ax = x0 if split_axis == 0 else y0
        hi_ax = x1 if split_axis == 0 else y1
        split_cut = lo_ax + buffered_split_ratio * (hi_ax - lo_ax)

    out = []
    xs = np.arange(x0, max(x0 + 1.0, x1 - 0.35 * tile_m), stride_m)
    ys = np.arange(y0, max(y0 + 1.0, y1 - 0.35 * tile_m), stride_m)
    for tx in xs:
        for ty in ys:
            if split_cut is not None:
                c_min = tx if split_axis == 0 else ty
                c_max = c_min + tile_m
                if c_max <= split_cut - 0.5 * buffer_gap_m:
                    sp_tag = 'train'
                elif c_min >= split_cut + 0.5 * buffer_gap_m:
                    sp_tag = 'val'
                else:
                    continue
            else:
                sp_tag = 'all'
            m = (xy[:, 0] >= tx) & (xy[:, 0] < tx + tile_m) & (xy[:, 1] >= ty) & (xy[:, 1] < ty + tile_m)
            idx = np.flatnonzero(m)
            if len(idx) >= min_pts:
                out.append((sp_tag, idx))
    return out


def _export_single_trees_to_zip(
    zf_lib: zipfile.ZipFile,
    prefix: str,
    xyz_loc: 'np.ndarray',
    sem: 'np.ndarray',
    inst: 'np.ndarray',
    *,
    has_wood_leaf_gt: bool,
    max_add: int,
    already: int,
    seed: int = 14,
) -> int:
    """Export normalized single trees (`sem in {1, 2, 10}`) for `compose_dense_multilayer_stand_v14`."""
    import numpy as np

    if already >= max_add:
        return 0
    rng = np.random.default_rng(seed)
    t_ids, t_bas, t_apx, t_spl = _extract_prethin_tree_geom(xyz_loc, sem, inst, has_wood_leaf_gt=has_wood_leaf_gt)
    added = 0
    for tid, bas, apx, spl in zip(t_ids, t_bas, t_apx, t_spl):
        if already + added >= max_add:
            break
        h = float(apx[2] - bas[2])
        if h < 4.5 or h > 52.0:
            continue
        tm = inst == int(tid)
        if int(tm.sum()) < 80:
            continue
        txyz = (xyz_loc[tm] - bas[None, :]).astype(np.float32)
        tsem = sem[tm].astype(np.int8)
        if not has_wood_leaf_gt:
            tsem = np.full(len(txyz), UNSPLIT_TREE_SEM_V14, dtype=np.int8)
        else:
            tsem = np.where(np.isin(tsem, (1, 2)), tsem, 2).astype(np.int8)
        if len(txyz) > 2800:
            if has_wood_leaf_gt:
                wi = np.flatnonzero(tsem == 1)
                li = np.flatnonzero(tsem == 2)
                nw = min(len(wi), max(1100, 2800 - len(li)))
                nl = max(0, 2800 - nw)
                sw = rng.choice(wi, size=nw, replace=False) if len(wi) > nw else wi
                sl = rng.choice(li, size=min(nl, len(li)), replace=False) if nl > 0 and len(li) > 0 else np.empty(0, dtype=np.int64)
                sel = np.sort(np.concatenate((sw, sl)))
            else:
                sel = np.sort(rng.choice(len(txyz), size=2800, replace=False))
            txyz, tsem = txyz[sel], tsem[sel]
        tapx_n = (apx - bas).astype(np.float32)
        tspl_n = (spl - bas[None, :]).astype(np.float32)
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            xyz=txyz, sem=tsem,
            base=np.zeros(3, dtype=np.float32), apex=tapx_n, stem_poly=tspl_n,
            height_m=np.float32(h),
        )
        zf_lib.writestr(f'{prefix}_{added + already:04d}.npz', buf.getvalue())
        added += 1
    return added


def _render_thumb_3panel_jpg(xyz: 'np.ndarray', inten: 'np.ndarray', agl: 'np.ndarray', title_tag: str = '') -> bytes:
    """Render a crisp 384x144 3-panel (Left=XY Top-Down, Mid=XZ Side, Right=YZ Side) JPEG thumbnail."""
    import numpy as np
    from PIL import Image, ImageDraw

    if len(xyz) > 28000:
        idx = np.linspace(0, len(xyz) - 1, 28000, dtype=np.int64)
        xyz, inten, agl = xyz[idx], inten[idx], agl[idx]

    W_p, H_p = 128, 144
    canvas = np.full((H_p, W_p * 3, 3), 18, dtype=np.uint8)
    canvas[:, :, 1] = 20
    canvas[:, :, 2] = 25

    h = np.clip(agl, 0.0, 36.0)
    # Color palette separating ground (muted gray-green), low-mid 1..5m cars/trucks/buildings (bright amber/orange), 5..15m (cyan/emerald), >15m (magenta/white)
    rgb = np.zeros((len(xyz), 3), dtype=np.float32)
    m_g = h < 0.45
    m_v = (h >= 0.45) & (h < 5.0)
    m_m = (h >= 5.0) & (h < 15.0)
    m_h = h >= 15.0

    it_b = 0.55 + 0.45 * np.clip(inten, 0.0, 1.0)
    rgb[m_g] = np.column_stack((68 * it_b[m_g], 82 * it_b[m_g], 76 * it_b[m_g]))
    rgb[m_v] = np.column_stack((255 * it_b[m_v], 185 * it_b[m_v], 45 * it_b[m_v]))
    rgb[m_m] = np.column_stack((55 * it_b[m_m], 220 * it_b[m_m], 185 * it_b[m_m]))
    rgb[m_h] = np.column_stack((250 * it_b[m_h], 115 * it_b[m_h], 245 * it_b[m_h]))
    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)

    x0, x1 = float(xyz[:, 0].min()), float(xyz[:, 0].max())
    y0, y1 = float(xyz[:, 1].min()), float(xyz[:, 1].max())
    z0, z1 = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    span_xy = max(x1 - x0, y1 - y0, 1.0)
    span_z = max(z1 - z0, 4.0)

    def _paint(panel_idx: int, u: 'np.ndarray', v: 'np.ndarray', depth: 'np.ndarray', big_hi: bool = False):
        ord_d = np.argsort(depth)
        px = np.clip((u[ord_d] * (W_p - 8) + 4).astype(np.int32), 1, W_p - 2) + panel_idx * W_p
        py = np.clip(((1.0 - v[ord_d]) * (H_p - 20) + 16).astype(np.int32), 14, H_p - 2)
        c_ord = rgb_u8[ord_d]
        canvas[py, px] = c_ord
        # 2-px splat for elevated objects (>0.8m AGL) so thin vehicles/towers/wires remain bright
        hi_m = h[ord_d] >= 0.8
        if hi_m.any():
            canvas[py[hi_m], np.minimum(px[hi_m] + 1, (panel_idx + 1) * W_p - 1)] = c_ord[hi_m]
            if big_hi:
                canvas[np.maximum(py[hi_m] - 1, 14), px[hi_m]] = c_ord[hi_m]

    _paint(0, (xyz[:, 0] - x0) / span_xy, (xyz[:, 1] - y0) / span_xy, xyz[:, 2], big_hi=False)
    _paint(1, (xyz[:, 0] - x0) / max(x1 - x0, 1.0), (xyz[:, 2] - z0) / span_z, xyz[:, 1], big_hi=True)
    _paint(2, (xyz[:, 1] - y0) / max(y1 - y0, 1.0), (xyz[:, 2] - z0) / span_z, xyz[:, 0], big_hi=True)

    # Panel dividers
    canvas[:, W_p - 1:W_p + 1] = 75
    canvas[:, 2 * W_p - 1:2 * W_p + 1] = 75

    im = Image.fromarray(canvas, mode='RGB')
    draw = ImageDraw.Draw(im)
    draw.text((6, 2), 'XY Top', fill=(215, 220, 230))
    draw.text((W_p + 6, 2), f'XZ H={span_z:.0f}m', fill=(215, 220, 230))
    draw.text((2 * W_p + 6, 2), f'YZ {title_tag[:10]}', fill=(215, 220, 230))

    jb = io.BytesIO()
    im.save(jb, format='JPEG', quality=88)
    return jb.getvalue()


@app.function(image=prep_image, cpu=4.0, memory=12288, volumes={'/vol_v14': vol_v14}, timeout=1800)
def prep_mit_and_eval_forinstv2_v14(audit_json_str: str) -> dict:
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    vol_v14.reload()
    audit = json.loads(audit_json_str)

    mit_dir = Path('/vol_v14/mit_pretrained')
    mit_dir.mkdir(parents=True, exist_ok=True)
    for mw in audit['mit_pretrained_weights']:
        if 'nuscenes' not in mw['file']:
            continue
        dst = mit_dir / 'nuscenes_ptv3_base.pth'
        if not (dst.exists() and dst.stat().st_size > 100_000_000):
            lp = hf_hub_download(repo_id=mw['repo'], filename=mw['file'], local_dir='/tmp/hf_mit')
            shutil.copy2(lp, dst)
            print(f'[MIT v14] Saved {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)', flush=True)

    eval_dir = Path('/vol_v14/eval_only_forinstv2_test')
    eval_dir.mkdir(parents=True, exist_ok=True)
    existing_plys = sorted(eval_dir.rglob('*.ply'))
    if len(existing_plys) < 29:
        v2_fm = audit['eval_only_sources'][0]['files'][0]
        zp = _download_sequential(v2_fm['url'], Path('/tmp/forinstv2_test_only.zip'), v2_fm.get('checksum'))
        with zipfile.ZipFile(zp, 'r') as zf:
            zf.extractall(eval_dir)
        zp.unlink(missing_ok=True)
        existing_plys = sorted(eval_dir.rglob('*.ply'))

    vol_v14.commit()
    return {'mit_ready': True, 'n_v2_test_plys': len(existing_plys), 'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 4.0, 12288)}


@app.function(image=prep_image, cpu=6.0, memory=24576, volumes={'/vol_v14': vol_v14}, timeout=3600)
def prep_forinstance_v1_v14(audit_json_str: str) -> dict:
    import laspy
    import numpy as np

    t0 = time.perf_counter()
    vol_v14.reload()
    audit = json.loads(audit_json_str)
    ds = {d['name']: d['files'] for d in audit['zenodo_training_datasets']}
    f1_fm = ds['FOR_instance_v1'][0]

    eval_dir = Path('/vol_v14/eval_only_forinstv2_test')
    v2_stems = sorted(p.stem for p in eval_dir.rglob('*.ply'))
    assert len(v2_stems) == 29, f'Stage eval_only_forinstv2_test first, got {len(v2_stems)}'

    def _norm(s: str) -> str:
        s = s.lower().replace('_annotated', '').replace('_test', '').replace('_train', '')
        return ''.join(ch if ch.isalnum() else '_' for ch in s).strip('_')

    v2_norm = {_norm(s) for s in v2_stems}
    work = Path('/tmp/for1_v14_work')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    zp = _download_sequential(f1_fm['url'], work / 'forinst_v1.zip', f1_fm.get('checksum'))
    ext = work / 'ext'
    with zipfile.ZipFile(zp, 'r') as zf:
        zf.extractall(ext)
    zp.unlink(missing_ok=True)

    las_list = sorted(ext.rglob('*.las*'))
    kept_plots, dropped_plots = [], []
    for lp in las_list:
        rel = str(lp.relative_to(ext))
        stem_combo = f'{lp.parent.name}_{lp.stem}'
        n_a, n_b = _norm(lp.stem), _norm(stem_combo)
        if 'test' in lp.stem.lower() and ('rmit' in rel.lower() or 'tuwien' in rel.lower()):
            is_v2_ov = True
        else:
            is_v2_ov = (n_a in v2_norm) or (n_b in v2_norm) or any((n_b in vn or vn in n_b) and len(n_b) >= 6 for vn in v2_norm)
        (dropped_plots if is_v2_ov else kept_plots).append({'path': rel, 'norm': n_b})

    overlap_count = sum(1 for kp in kept_plots if kp['norm'] in v2_norm)
    assert overlap_count == 0 and len(kept_plots) >= 18

    val_picks = {'CULS/plot_3_annotated.las', 'NIBIO/plot_21_annotated.las', 'SCION/plot_87_annotated.las', 'NIBIO/plot_16_annotated.las'}
    out_dir = Path('/vol_v14/labeled_omni_v14')
    lib_dir = Path('/vol_v14/tree_lib_v14')
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    z_tr = zipfile.ZipFile(out_dir / 'forinst_v1_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_va = zipfile.ZipFile(out_dir / 'forinst_v1_val.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lt = zipfile.ZipFile(lib_dir / 'for1_trees_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lv = zipfile.ZipFile(lib_dir / 'for1_trees_val.zip', 'w', compression=zipfile.ZIP_STORED)
    counts = {'train': 0, 'val': 0}
    lib_cnt = {'train': 0, 'val': 0}

    try:
        for pi, kp in enumerate(kept_plots):
            split = 'val' if kp['path'] in val_picks else 'train'
            las = laspy.read(str(ext / kp['path']))
            xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
            cls = np.asarray(las.classification, dtype=np.int32)
            dims = set(las.point_format.dimension_names)
            tid_raw = np.asarray(las['treeID'], dtype=np.int32) if 'treeID' in dims else np.zeros(len(xyz), dtype=np.int32)
            rn = np.asarray(las.return_number, dtype=np.float32) if 'return_number' in dims else np.ones(len(xyz), dtype=np.float32)
            nr = np.asarray(las.number_of_returns, dtype=np.float32) if 'number_of_returns' in dims else np.ones(len(xyz), dtype=np.float32)
            has_ret = 1.0 if float(nr.max()) > 1.0 else 0.0
            rn, nr = np.clip(rn, 1.0, np.maximum(nr, 1.0)), np.maximum(nr, rn)
            ip, has_i = _robust_inten_pct(np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None)

            sem = np.full(len(cls), -1, dtype=np.int8)
            sem[cls == 2] = 0
            sem[np.isin(cls, (4, 6))] = 1
            sem[cls == 5] = 2
            sem[cls == 1] = 3
            inst = np.where((tid_raw > 0) & np.isin(cls, (4, 5, 6)), tid_raw, -1).astype(np.int32)

            xyz_loc_p = xyz - xyz.min(axis=0, keepdims=True)
            add_n = _export_single_trees_to_zip(
                z_lv if split == 'val' else z_lt,
                f'for1_{split}', xyz_loc_p, sem, inst,
                has_wood_leaf_gt=True, max_add=(50 if split == 'val' else 260),
                already=lib_cnt[split], seed=200 + pi,
            )
            lib_cnt[split] += add_n

            tiles = _slice_xy_tiles_indices(xyz[:, :2], tile_m=32.0, stride_m=15.0, min_pts=1000)
            zf_dst = z_va if split == 'val' else z_tr
            for ti, (_, idx) in enumerate(tiles):
                packed = _pack_labeled_tile_v14(
                    xyz[idx], sem[idx], inst[idx], rn[idx], nr[idx], ip[idx],
                    has_ground_gt=1, has_wood_leaf_gt=1, has_inst_gt=1, has_struct_gt=0,
                    has_ret_flag=has_ret, has_inten_flag=has_i, seed=100 + pi * 37 + ti,
                )
                if packed is not None:
                    zf_dst.writestr(f'forinst_{kp["norm"]}_t{ti:02d}.npz', packed[0])
                    counts[split] += 1
    finally:
        z_tr.close(); z_va.close(); z_lt.close(); z_lv.close()
        shutil.rmtree(work, ignore_errors=True)

    vol_v14.commit()
    return {
        'v2_test_plots_count': len(v2_stems),
        'v1_kept_count': len(kept_plots),
        'v1_dropped_count': len(dropped_plots),
        'overlap_count': overlap_count,
        'tiles_written': counts,
        'tree_lib_added': lib_cnt,
        'dropped_plots': dropped_plots,
        'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576),
    }


@app.function(image=prep_image, cpu=6.0, memory=24576, volumes={'/vol_v14': vol_v14}, timeout=3600)
def prep_segmented_forests_v14(audit_json_str: str) -> dict:
    import laspy
    import numpy as np

    t0 = time.perf_counter()
    vol_v14.reload()
    audit = json.loads(audit_json_str)
    fmeta = next(d for d in audit['zenodo_training_datasets'] if d['name'] == 'SegmentedForests')['files'][0]

    work = Path('/tmp/segf_v14_work')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    zp = _download_sequential(fmeta['url'], work / 'SegmentedForests.zip', fmeta.get('checksum'))
    ext = work / 'ext'
    with zipfile.ZipFile(zp, 'r') as zf:
        zf.extractall(ext)
    zp.unlink(missing_ok=True)

    laz_files = sorted(ext.rglob('*.laz'))
    out_dir = Path('/vol_v14/labeled_omni_v14')
    out_dir.mkdir(parents=True, exist_ok=True)
    z_tr = zipfile.ZipFile(out_dir / 'segforests_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_va = zipfile.ZipFile(out_dir / 'segforests_val.zip', 'w', compression=zipfile.ZIP_STORED)
    val_stems = {'plot_04', 'plot_11'}
    counts = {'train': 0, 'val': 0}

    try:
        for pi, pf in enumerate(laz_files):
            split = 'val' if pf.stem in val_stems else 'train'
            las = laspy.read(str(pf))
            dims = set(las.point_format.dimension_names)
            xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
            cls_col = 'Class' if 'Class' in dims else 'classification'
            cls_raw = np.asarray(las[cls_col], dtype=np.int32)
            sem = np.full(len(cls_raw), -1, dtype=np.int8)
            sem[cls_raw == 1] = 0
            sem[cls_raw == 3] = 1
            sem[cls_raw == 2] = 2
            sem[cls_raw == 0] = 3

            tid_col = next((c for c in dims if 'treeid' in c.lower() or 'tree_id' in c.lower() or 'instance' in c.lower()), None)
            if tid_col is not None:
                tid_raw = np.asarray(las[tid_col], dtype=np.int32)
                inst = np.where((tid_raw > 0) & np.isin(sem, (1, 2)), tid_raw, -1).astype(np.int32)
                has_i = 1
            else:
                inst = np.full(len(xyz), -1, dtype=np.int32)
                has_i = 0

            rn = np.asarray(las.return_number, dtype=np.float32) if 'return_number' in dims else np.ones(len(xyz), dtype=np.float32)
            nr = np.asarray(las.number_of_returns, dtype=np.float32) if 'number_of_returns' in dims else np.ones(len(xyz), dtype=np.float32)
            has_ret = 1.0 if float(nr.max()) > 1.0 else 0.0
            rn, nr = np.clip(rn, 1.0, np.maximum(nr, 1.0)), np.maximum(nr, rn)
            ip, has_in = _robust_inten_pct(np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None)

            tiles = _slice_xy_tiles_indices(xyz[:, :2], tile_m=32.0, stride_m=18.0, min_pts=1500)
            zf_dst = z_va if split == 'val' else z_tr
            for ti, (_, idx) in enumerate(tiles):
                packed = _pack_labeled_tile_v14(
                    xyz[idx], sem[idx], inst[idx], rn[idx], nr[idx], ip[idx],
                    has_ground_gt=1, has_wood_leaf_gt=1, has_inst_gt=has_i, has_struct_gt=0,
                    has_ret_flag=has_ret, has_inten_flag=has_in, seed=400 + pi * 53 + ti,
                )
                if packed is not None:
                    zf_dst.writestr(f'segf_{pf.stem}_t{ti:03d}.npz', packed[0])
                    counts[split] += 1
    finally:
        z_tr.close(); z_va.close()
        shutil.rmtree(work, ignore_errors=True)

    vol_v14.commit()
    return {'tiles_written': counts, 'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576)}


@app.function(image=prep_image, cpu=6.0, memory=24576, volumes={'/vol_v14': vol_v14}, timeout=3600)
def prep_cherlet_tls_one_v14(item_json_str: str) -> dict:
    import numpy as np
    from plyfile import PlyData

    t0 = time.perf_counter()
    vol_v14.reload()
    fmeta = json.loads(item_json_str)
    plot_key = Path(fmeta['filename']).stem.lower()
    work = Path(f'/tmp/ch_v14_{plot_key}')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    zp = _download_sequential(fmeta['url'], work / fmeta['filename'], fmeta.get('checksum'))
    ext = work / 'extracted'
    ext.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(['7z', 'x', '-y', f'-o{ext}', str(zp), '-xr!*.pth', '-xr!*.pt', '-xr!*.ckpt'], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f'7z fail {plot_key}: {proc.stderr[-500:]}'
    zp.unlink(missing_ok=True)

    ply_files = sorted(p for p in ext.rglob('*.ply') if '__macosx' not in str(p).lower())
    area_plys = [p for p in ply_files if '/trees/' not in str(p).lower() and 'individual' not in str(p).lower()] or ply_files

    out_dir = Path('/vol_v14/labeled_omni_v14')
    lib_dir = Path('/vol_v14/tree_lib_v14')
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    z_tr = zipfile.ZipFile(out_dir / f'cherlet_{plot_key}_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_va = zipfile.ZipFile(out_dir / f'cherlet_{plot_key}_val.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lt = zipfile.ZipFile(lib_dir / f'cherlet_{plot_key}_trees_tr.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lv = zipfile.ZipFile(lib_dir / f'cherlet_{plot_key}_trees_va.zip', 'w', compression=zipfile.ZIP_STORED)
    counts = {'train': 0, 'val': 0}
    lib_cnt = {'train': 0, 'val': 0}

    try:
        for pi, pp in enumerate(area_plys):
            ply = PlyData.read(str(pp))
            v = ply['vertex'].data
            names = list(v.dtype.names)
            xyz = np.column_stack((v['x'], v['y'], v['z'])).astype(np.float64)
            sem_col = next((c for c in names if 'semantic' in c.lower() or c.lower() in ('class', 'label')), None)
            inst_col = next((c for c in names if 'instance' in c.lower() or 'tree' in c.lower()), None)
            if sem_col is None or inst_col is None:
                continue
            raw_sem = np.asarray(v[sem_col], dtype=np.int32)
            raw_inst = np.asarray(v[inst_col], dtype=np.int32)
            sem = np.full(len(raw_sem), -1, dtype=np.int8)
            sem[raw_sem == 0] = 0
            sem[raw_sem == 1] = UNSPLIT_TREE_SEM_V14
            inst = np.where((raw_inst >= 1) & (raw_sem == 1), raw_inst, -1).astype(np.int32)
            rn = np.ones(len(xyz), dtype=np.float32)
            nr = np.ones(len(xyz), dtype=np.float32)
            ip = np.full(len(xyz), 0.5, dtype=np.float32)

            p_low = str(pp).lower()
            if any(tok in p_low for tok in ('_val', '/val', 'validation', '_test', '/test')):
                tiles = [('val', idx) for _, idx in _slice_xy_tiles_indices(xyz[:, :2], tile_m=32.0, stride_m=14.0, min_pts=1500)]
            elif any(tok in p_low for tok in ('_train', '/train')):
                tiles = [('train', idx) for _, idx in _slice_xy_tiles_indices(xyz[:, :2], tile_m=32.0, stride_m=12.0, min_pts=1500)]
            else:
                tiles = _slice_xy_tiles_indices(xyz[:, :2], tile_m=32.0, stride_m=12.0, buffered_split_ratio=0.72, buffer_gap_m=8.0, min_pts=1500)

            for ti, (sp_tag, idx) in enumerate(tiles):
                split = 'val' if sp_tag == 'val' else 'train'
                packed = _pack_labeled_tile_v14(
                    xyz[idx], sem[idx], inst[idx], rn[idx], nr[idx], ip[idx],
                    has_ground_gt=1, has_wood_leaf_gt=0, has_inst_gt=1, has_struct_gt=0,
                    has_ret_flag=0.0, has_inten_flag=0.0, seed=700 + pi * 97 + ti,
                )
                if packed is not None:
                    (z_va if split == 'val' else z_tr).writestr(f'ch_{plot_key}_{pp.stem}_t{ti:03d}.npz', packed[0])
                    counts[split] += 1
                if ti < 3:
                    add_n = _export_single_trees_to_zip(
                        z_lv if split == 'val' else z_lt, f'ch_{plot_key}_{split}',
                        xyz[idx] - xyz[idx].min(axis=0, keepdims=True), sem[idx], inst[idx],
                        has_wood_leaf_gt=False, max_add=(15 if split == 'val' else 75),
                        already=lib_cnt[split], seed=900 + pi * 17 + ti,
                    )
                    lib_cnt[split] += add_n
    finally:
        z_tr.close(); z_va.close(); z_lt.close(); z_lv.close()
        shutil.rmtree(work, ignore_errors=True)

    vol_v14.commit()
    return {'plot': plot_key, 'tiles_written': counts, 'tree_lib_added': lib_cnt, 'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576)}


@app.function(image=prep_image, cpu=6.0, memory=24576, volumes={'/vol_v14': vol_v14}, timeout=5400)
def prep_treescanpl10k_v14(audit_json_str: str) -> dict:
    import laspy
    import numpy as np

    t0 = time.perf_counter()
    vol_v14.reload()
    audit = json.loads(audit_json_str)
    ts_files = next(d for d in audit['zenodo_training_datasets'] if d['name'] == 'TreeScanPL10K')['files']
    fm_2cm = next(f for f in ts_files if f['filename'] == 'TreeScanPL_2cm.zip')

    work = Path('/tmp/treescan_v14_work')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    zp = _download_sequential(fm_2cm['url'], work / 'TreeScanPL_2cm.zip', fm_2cm.get('checksum'))
    out_dir = Path('/vol_v14/labeled_omni_v14')
    lib_dir = Path('/vol_v14/tree_lib_v14')
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    z_tr = zipfile.ZipFile(out_dir / 'treescan10k_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_va = zipfile.ZipFile(out_dir / 'treescan10k_val.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lt = zipfile.ZipFile(lib_dir / 'ts10k_trees_tr.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lv = zipfile.ZipFile(lib_dir / 'ts10k_trees_va.zip', 'w', compression=zipfile.ZIP_STORED)
    counts = {'train': 0, 'val': 0}
    lib_cnt = {'train': 0, 'val': 0}
    tot_trees = 0

    def _worker(args_t):
        zp_str, members_slice = args_t
        out_items = []
        lib_items = []
        with zipfile.ZipFile(zp_str, 'r') as z_s:
            for mi, mname in members_slice:
                split = 'val' if (mi % 9 == 8) else 'train'
                las = laspy.read(io.BytesIO(z_s.read(mname)))
                dims = set(las.point_format.dimension_names)
                xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
                tid_col = next((c for c in dims if c.lower() == 'treeid' or 'tree_id' in c.lower()), None)
                if tid_col is None:
                    continue
                tid = np.asarray(las[tid_col], dtype=np.int32)
                cls = np.asarray(las.classification, dtype=np.int32) if 'classification' in dims else np.zeros(len(xyz), dtype=np.int32)

                sem = np.full(len(xyz), -1, dtype=np.int8)
                has_cls2 = int((cls == 2).sum()) >= 32
                if has_cls2:
                    sem[cls == 2] = 0
                sem[tid > 0] = UNSPLIT_TREE_SEM_V14
                inst = np.where(tid > 0, tid, -1).astype(np.int32)
                n_u = int(len(np.unique(inst[inst > 0])))
                if n_u < 2:
                    continue
                rn = np.ones(len(xyz), dtype=np.float32)
                nr = np.ones(len(xyz), dtype=np.float32)
                ip, has_in = _robust_inten_pct(np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None)

                tiles = _slice_xy_tiles_indices(xyz[:, :2], tile_m=32.0, stride_m=24.0, min_pts=1500)
                stem = Path(mname).stem
                for ti, (_, idx) in enumerate(tiles[:8]):
                    packed = _pack_labeled_tile_v14(
                        xyz[idx], sem[idx], inst[idx], rn[idx], nr[idx], ip[idx],
                        has_ground_gt=1 if has_cls2 else 0,
                        has_wood_leaf_gt=0, has_inst_gt=1, has_struct_gt=0,
                        has_ret_flag=0.0, has_inten_flag=has_in, seed=1800 + mi * 31 + ti,
                    )
                    if packed is not None:
                        out_items.append((split, f'ts10k_{stem}_t{ti:02d}.npz', packed[0], n_u if ti == 0 else 0))
                if mi % 4 == 0:
                    t_ids, t_bas, t_apx, t_spl = _extract_prethin_tree_geom(xyz - xyz.min(axis=0, keepdims=True), sem, inst, has_wood_leaf_gt=False)
                    if len(t_ids) > 0:
                        k_sel = min(len(t_ids), 3)
                        for kk in range(k_sel):
                            tid_k = int(t_ids[kk])
                            bas, apx, spl = t_bas[kk], t_apx[kk], t_spl[kk]
                            h = float(apx[2] - bas[2])
                            if h < 4.5:
                                continue
                            tm = inst == tid_k
                            txyz = (xyz[tm] - xyz.min(axis=0, keepdims=True)[0] - bas[None, :]).astype(np.float32)
                            if len(txyz) < 80:
                                continue
                            if len(txyz) > 2500:
                                s_k = np.sort(np.random.default_rng(mi + kk).choice(len(txyz), size=2500, replace=False))
                                txyz = txyz[s_k]
                            b2 = io.BytesIO()
                            np.savez_compressed(
                                b2, xyz=txyz, sem=np.full(len(txyz), UNSPLIT_TREE_SEM_V14, dtype=np.int8),
                                base=np.zeros(3, dtype=np.float32), apex=(apx - bas).astype(np.float32),
                                stem_poly=(spl - bas[None, :]).astype(np.float32), height_m=np.float32(h),
                            )
                            lib_items.append((split, f'ts10k_{stem}_{kk}.npz', b2.getvalue()))
        return out_items, lib_items

    try:
        with zipfile.ZipFile(zp, 'r') as z_src:
            laz_members = list(enumerate(sorted(m for m in z_src.namelist() if m.lower().endswith(('.laz', '.las')))))
        chunks = [(str(zp), laz_members[w::6]) for w in range(6) if laz_members[w::6]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for out_l, lib_l in ex.map(_worker, chunks):
                for split, key_name, blob, u_add in out_l:
                    tot_trees += u_add
                    (z_va if split == 'val' else z_tr).writestr(key_name, blob)
                    counts[split] += 1
                for split, lname, lblob in lib_l:
                    cap = 45 if split == 'val' else 240
                    if lib_cnt[split] < cap:
                        (z_lv if split == 'val' else z_lt).writestr(lname, lblob)
                        lib_cnt[split] += 1
    finally:
        z_tr.close(); z_va.close(); z_lt.close(); z_lv.close()
        zp.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)

    vol_v14.commit()
    return {'unique_trees_sum': tot_trees, 'tiles_written': counts, 'tree_lib_added': lib_cnt, 'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576)}


@app.function(image=prep_image, cpu=6.0, memory=24576, volumes={'/vol_v14': vol_v14}, timeout=3600)
def prep_fsm_uls_syn_v14(audit_json_str: str) -> dict:
    import laspy
    import numpy as np

    t0 = time.perf_counter()
    vol_v14.reload()
    audit = json.loads(audit_json_str)
    ds = {d['name']: d['files'] for d in audit['zenodo_training_datasets']}
    work = Path('/tmp/fsm_syn_v14')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    out_dir = Path('/vol_v14/labeled_omni_v14')
    lib_dir = Path('/vol_v14/tree_lib_v14')
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    z_tr = zipfile.ZipFile(out_dir / 'fsm_uls_syn_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_va = zipfile.ZipFile(out_dir / 'fsm_uls_syn_val.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lt = zipfile.ZipFile(lib_dir / 'synf_trees_tr.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lv = zipfile.ZipFile(lib_dir / 'synf_trees_va.zip', 'w', compression=zipfile.ZIP_STORED)
    counts = {'train': 0, 'val': 0}
    lib_cnt = {'train': 0, 'val': 0}

    try:
        for fi, fm in enumerate(ds['ForestSemantic_MS']):
            lp = _download_sequential(fm['url'], work / fm['filename'], fm.get('checksum'))
            las = laspy.read(str(lp))
            xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
            dims = set(las.point_format.dimension_names)
            lbl = np.asarray(las['semantic_GT'] if 'semantic_GT' in dims else las.classification, dtype=np.int32)
            sem = np.full(len(lbl), -1, dtype=np.int8)
            sem[lbl == 0] = 0
            sem[lbl == 2] = 1
            sem[np.isin(lbl, (1, 3, 4, 5))] = 2
            rn = np.asarray(las.return_number, dtype=np.float32) if 'return_number' in dims else np.ones(len(xyz), dtype=np.float32)
            nr = np.asarray(las.number_of_returns, dtype=np.float32) if 'number_of_returns' in dims else np.ones(len(xyz), dtype=np.float32)
            has_ret = 1.0 if float(nr.max()) > 1.0 else 0.0
            rn, nr = np.clip(rn, 1.0, np.maximum(nr, 1.0)), np.maximum(nr, rn)
            ip, has_i = _robust_inten_pct(np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None)
            split = 'val' if fm['filename'].startswith('test') else 'train'
            for ti, (_, idx) in enumerate(_slice_xy_tiles_indices(xyz[:, :2], tile_m=34.0, stride_m=22.0, min_pts=1000)):
                pk = _pack_labeled_tile_v14(
                    xyz[idx], sem[idx], np.full(len(idx), -1, dtype=np.int32), rn[idx], nr[idx], ip[idx],
                    has_ground_gt=1, has_wood_leaf_gt=1, has_inst_gt=0, has_struct_gt=0,
                    has_ret_flag=has_ret, has_inten_flag=has_i, seed=900 + fi * 41 + ti,
                )
                if pk:
                    (z_va if split == 'val' else z_tr).writestr(f'fsm_{Path(fm["filename"]).stem}_t{ti:02d}.npz', pk[0])
                    counts[split] += 1
            lp.unlink(missing_ok=True)

        uls_fm = ds['NeurIPS_2023_ULS_Leaf_Wood'][0]
        upath = _download_sequential(uls_fm['url'], work / 'uls.zip', uls_fm.get('checksum'))
        uext = work / 'uls_ext'
        with zipfile.ZipFile(upath, 'r') as zf:
            zf.extractall(uext)
        upath.unlink(missing_ok=True)
        for ui, up in enumerate(sorted(p for p in uext.rglob('*.las*') if not any(b in p.name.lower() for b in ('soul', 'pred', '__macosx')))):
            las = laspy.read(str(up))
            dims = set(las.point_format.dimension_names)
            c_col = next((c for c in ('classification', 'label', 'wood', 'Wood', 'WL') if c in dims), None)
            if c_col is None:
                continue
            vals = np.asarray(las[c_col], dtype=np.int32)
            uq = sorted(np.unique(vals).tolist())
            if len(uq) != 2:
                continue
            xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
            z_rel = (xyz[:, 2] - xyz[:, 2].min()) / max(float(xyz[:, 2].max() - xyz[:, 2].min()), 1.0)
            c0, c1 = uq[0], uq[1]
            m0, m1 = vals == c0, vals == c1
            wood_c = c1 if (z_rel[m1].mean() < z_rel[m0].mean() or (m1.mean() < 0.40 and m0.mean() > 0.55)) else c0
            sem = np.where(vals == wood_c, 1, 2).astype(np.int8)
            rn = np.asarray(las.return_number, dtype=np.float32) if 'return_number' in dims else np.ones(len(xyz), dtype=np.float32)
            nr = np.asarray(las.number_of_returns, dtype=np.float32) if 'number_of_returns' in dims else np.ones(len(xyz), dtype=np.float32)
            has_ret = 1.0 if float(nr.max()) > 1.0 else 0.0
            rn, nr = np.clip(rn, 1.0, np.maximum(nr, 1.0)), np.maximum(nr, rn)
            ip, has_i = _robust_inten_pct(np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None)
            split = 'val' if (ui % 5 == 4) else 'train'
            for ti, (_, idx) in enumerate(_slice_xy_tiles_indices(xyz[:, :2], tile_m=34.0, stride_m=22.0, min_pts=1000)):
                pk = _pack_labeled_tile_v14(
                    xyz[idx], sem[idx], np.full(len(idx), -1, dtype=np.int32), rn[idx], nr[idx], ip[idx],
                    has_ground_gt=0, has_wood_leaf_gt=1, has_inst_gt=0, has_struct_gt=0,
                    has_ret_flag=has_ret, has_inten_flag=has_i, seed=1100 + ui * 47 + ti,
                )
                if pk:
                    (z_va if split == 'val' else z_tr).writestr(f'uls_{up.stem}_t{ti:02d}.npz', pk[0])
                    counts[split] += 1

        for si, fmeta in enumerate(ds['Synthetic_Forest_ULS']):
            skey = Path(fmeta['filename']).stem.lower()
            pcd_p = _download_sequential(fmeta['url'], work / fmeta['filename'], fmeta.get('checksum'))
            xyz_c, tid_c, cls_c, inst_c, int_c = [], [], [], [], []
            with open(pcd_p, 'rb') as f:
                while True:
                    ln = f.readline()
                    if not ln or ln.decode('ascii', 'replace').strip().upper().startswith('DATA '):
                        break
                while True:
                    lines = f.readlines(32 * 1024 * 1024)
                    if not lines:
                        break
                    arr = np.fromstring(b''.join(lines), dtype=np.float64, sep=' ').reshape(-1, 10)
                    xyz_c.append(arr[:, 1:4].astype(np.float32))
                    tid_c.append(arr[:, 0].astype(np.int16))
                    cls_c.append(arr[:, 4].astype(np.int8))
                    inst_c.append(arr[:, 5].astype(np.int32))
                    int_c.append(arr[:, 9].astype(np.float32))
            pcd_p.unlink(missing_ok=True)
            xyz = np.concatenate(xyz_c)
            tid, cls_r, inst_r, inten_r = np.concatenate(tid_c), np.concatenate(cls_c), np.concatenate(inst_c), np.concatenate(int_c)
            del xyz_c, tid_c, cls_c, inst_c, int_c

            sem = np.full(len(cls_r), -1, dtype=np.int8)
            sem[cls_r == 1] = 0
            sem[cls_r == 2] = 1
            sem[cls_r == 3] = 2
            sem[cls_r == 7] = 3
            inst = np.where(np.isin(cls_r, (2, 3)) & (tid >= 1) & (tid <= 10) & (inst_r > 0), inst_r, -1).astype(np.int32)
            rn, nr = np.ones(len(xyz), dtype=np.float32), np.ones(len(xyz), dtype=np.float32)
            ip, has_i = _robust_inten_pct(inten_r, use_log=True)

            tiles = _slice_xy_tiles_indices(xyz[:, :2], tile_m=32.0, stride_m=15.0, buffered_split_ratio=0.65, buffer_gap_m=8.0, min_pts=2000)
            for ti, (sp_tag, idx) in enumerate(tiles):
                split = 'val' if sp_tag == 'val' else 'train'
                pk = _pack_labeled_tile_v14(
                    xyz[idx], sem[idx], inst[idx], rn[idx], nr[idx], ip[idx],
                    has_ground_gt=1, has_wood_leaf_gt=1, has_inst_gt=1, has_struct_gt=0,
                    has_ret_flag=0.0, has_inten_flag=has_i, seed=1300 + si * 200 + ti,
                )
                if pk:
                    (z_va if split == 'val' else z_tr).writestr(f'syn_{skey}_t{ti:03d}.npz', pk[0])
                    counts[split] += 1
                if ti < 5:
                    add_n = _export_single_trees_to_zip(
                        z_lv if split == 'val' else z_lt, f'syn_{skey}_{split}',
                        xyz[idx] - xyz[idx].min(axis=0, keepdims=True), sem[idx], inst[idx],
                        has_wood_leaf_gt=True, max_add=(50 if split == 'val' else 260),
                        already=lib_cnt[split], seed=1500 + si * 50 + ti,
                    )
                    lib_cnt[split] += add_n
    finally:
        z_tr.close(); z_va.close(); z_lt.close(); z_lv.close()
        shutil.rmtree(work, ignore_errors=True)

    vol_v14.commit()
    return {'tiles_written': counts, 'tree_lib_added': lib_cnt, 'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576)}


@app.function(image=prep_image, cpu=6.0, memory=24576, volumes={'/vol_v14': vol_v14}, timeout=3600)
def prep_lautx_v14(audit_json_str: str) -> dict:
    """Download Zenodo `6560112` LAUTx (CC-BY-4.0 Austrian PLS plots), audit zero overlap vs FOR-v2 & Weiser, pack plots + tree_lib."""
    import laspy
    import numpy as np
    from plyfile import PlyData

    t0 = time.perf_counter()
    vol_v14.reload()
    audit = json.loads(audit_json_str)
    lfiles = next(d for d in audit['zenodo_training_datasets'] if d['name'] == 'LAUTx_Austrian_PLS_TLS')['files']
    fm_csv = next(f for f in lfiles if f['filename'] == 'segmented_trees.csv')
    fm_man = next(f for f in lfiles if f['filename'] == 'PLS_manual_segmentation.zip')

    eval_dir = Path('/vol_v14/eval_only_forinstv2_test')
    v2_stems = sorted(p.stem.lower() for p in eval_dir.rglob('*.ply'))
    blocked_tokens = {'br04', 'br06', 'br07', 'br08', 'sp02', 'weiser'} | set(v2_stems)

    work = Path('/tmp/lautx_v14_work')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    csv_p = _download_sequential(fm_csv['url'], work / 'segmented_trees.csv', fm_csv.get('checksum'))
    man_zp = _download_sequential(fm_man['url'], work / 'PLS_manual_segmentation.zip', fm_man.get('checksum'))
    ext = work / 'ext'
    with zipfile.ZipFile(man_zp, 'r') as zf:
        zf.extractall(ext)
    man_zp.unlink(missing_ok=True)

    csv_rows = []
    with open(csv_p, 'r', encoding='utf-8', errors='replace') as cf:
        for ri, row in enumerate(csv.DictReader(cf, delimiter=';')):
            csv_rows.append(row)
            if ri >= 25:
                break

    all_pc = sorted(
        p for p in ext.rglob('*')
        if p.is_file() and p.suffix.lower() in ('.las', '.laz', '.ply', '.txt', '.xyz') and '__macosx' not in str(p).lower()
    )

    def _read_pc(p: Path):
        suf = p.suffix.lower()
        if suf in ('.las', '.laz'):
            las = laspy.read(str(p))
            dims = set(las.point_format.dimension_names)
            xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
            cls = np.asarray(las.classification, dtype=np.int32) if 'classification' in dims else np.full(len(xyz), -1, dtype=np.int32)
            tc = next((c for c in dims if c.lower() in ('treeid', 'tree_id', 'instance', 'id')), None)
            tid = np.asarray(las[tc], dtype=np.int32) if tc else np.zeros(len(xyz), dtype=np.int32)
            inten, hi = _robust_inten_pct(np.asarray(las.intensity, dtype=np.float64) if 'intensity' in dims else None)
            return xyz, cls, tid, inten, hi
        if suf == '.ply':
            v = PlyData.read(str(p))['vertex'].data
            names = list(v.dtype.names)
            xyz = np.column_stack((v['x'], v['y'], v['z'])).astype(np.float64)
            sc = next((c for c in names if 'sem' in c.lower() or c.lower() in ('class', 'label')), None)
            tc = next((c for c in names if 'tree' in c.lower() or 'inst' in c.lower()), None)
            cls = np.asarray(v[sc], dtype=np.int32) if sc else np.full(len(xyz), -1, dtype=np.int32)
            tid = np.asarray(v[tc], dtype=np.int32) if tc else np.zeros(len(xyz), dtype=np.int32)
            return xyz, cls, tid, np.full(len(xyz), 0.5, dtype=np.float32), 0.0
        arr = np.loadtxt(str(p), dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        xyz = arr[:, :3]
        cls = np.full(len(xyz), -1, dtype=np.int32)
        tid = np.zeros(len(xyz), dtype=np.int32)
        return xyz, cls, tid, np.full(len(xyz), 0.5, dtype=np.float32), 0.0

    # Check whether files are plot-level (multiple treeIDs or >=120k pts) OR per-tree files grouped by folder/plot prefix
    overlap_hits = []
    grouped: dict[str, list[Path]] = {}
    for p in all_pc:
        low = str(p.relative_to(ext)).lower()
        for bt in blocked_tokens:
            if bt in low:
                overlap_hits.append(low)
        # LAUTx files are named e.g. `PLS_manual_segmentation/p10_0016.laz` -> group strictly by plot prefix (`p10`, `p1`, ...)
        rel_parts = p.relative_to(ext).parts
        st = p.stem
        if '_' in st:
            pkey = st.split('_', 1)[0]
        elif len(rel_parts) >= 2 and rel_parts[-2].lower() not in ('ext', 'pls', 'pls_manual_segmentation', 'pls_automatic_segmentation', 'manual', 'trees', 'data'):
            pkey = rel_parts[-2]
        else:
            pkey = st
        grouped.setdefault(pkey, []).append(p)

    assert len(overlap_hits) == 0, f'LAUTx overlap detected: {overlap_hits[:5]}'

    plot_keys = sorted(grouped.keys())
    rng = np.random.default_rng(65601)
    out_dir = Path('/vol_v14/labeled_omni_v14')
    lib_dir = Path('/vol_v14/tree_lib_v14')
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    z_tr = zipfile.ZipFile(out_dir / 'lautx_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_va = zipfile.ZipFile(out_dir / 'lautx_val.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lt = zipfile.ZipFile(lib_dir / 'lautx_trees_tr.zip', 'w', compression=zipfile.ZIP_STORED)
    z_lv = zipfile.ZipFile(lib_dir / 'lautx_trees_va.zip', 'w', compression=zipfile.ZIP_STORED)
    counts = {'train': 0, 'val': 0}
    lib_cnt = {'train': 0, 'val': 0}

    try:
        for pi, pkey in enumerate(plot_keys):
            split = 'val' if (pi % 7 == 6) else 'train'
            files_p = grouped[pkey]
            if len(files_p) == 1:
                xyz, cls, tid, ip, has_i = _read_pc(files_p[0])
                if len(np.unique(tid[tid > 0])) < 2:
                    continue
                sem = np.full(len(xyz), -1, dtype=np.int8)
                has_g = int((cls == 2).sum()) >= 32
                if has_g:
                    sem[cls == 2] = 0
                sem[tid > 0] = UNSPLIT_TREE_SEM_V14
                inst = np.where(tid > 0, tid, -1).astype(np.int32)
            else:
                # Merge per-tree files into common plot coordinate cloud if spread > 8m, else normalize individually into tree_lib
                xyz_l, sem_l, inst_l, ip_l = [], [], [], []
                has_i = 0.0
                for ti_f, fp in enumerate(files_p, start=1):
                    px, pc, ptid, pip, phi = _read_pc(fp)
                    if len(px) < 40:
                        continue
                    has_i = max(has_i, phi)
                    xyz_l.append(px)
                    is_g = pc == 2
                    psem = np.where(is_g, 0, UNSPLIT_TREE_SEM_V14).astype(np.int8)
                    sem_l.append(psem)
                    inst_l.append(np.where(is_g, -1, ti_f).astype(np.int32))
                    ip_l.append(pip)
                if not xyz_l:
                    continue
                xyz = np.vstack(xyz_l)
                sem = np.concatenate(sem_l)
                inst = np.concatenate(inst_l)
                ip = np.concatenate(ip_l)
                # Synthesize sparse terrain ground underneath trees if plot archive only had tree crowns/stems
                if int((sem == 0).sum()) < 32:
                    t_ids_g, t_bas_g, _, _ = _extract_prethin_tree_geom(xyz, sem, inst, has_wood_leaf_gt=False)
                    if len(t_bas_g) >= 2:
                        gx = rng.uniform(float(xyz[:, 0].min()) - 2.0, float(xyz[:, 0].max()) + 2.0, 2400)
                        gy = rng.uniform(float(xyz[:, 1].min()) - 2.0, float(xyz[:, 1].max()) + 2.0, 2400)
                        d2 = ((gx[:, None] - t_bas_g[None, :, 0]) ** 2 + (gy[:, None] - t_bas_g[None, :, 1]) ** 2)
                        gz = t_bas_g[np.argmin(d2, axis=1), 2] + rng.normal(0.0, 0.05, 2400)
                        xyz = np.vstack((xyz, np.column_stack((gx, gy, gz))))
                        sem = np.concatenate((sem, np.zeros(2400, dtype=np.int8)))
                        inst = np.concatenate((inst, np.full(2400, -1, dtype=np.int32)))
                        ip = np.concatenate((ip, np.full(2400, 0.4, dtype=np.float32)))
                has_g = 1

            xyz_loc = xyz - xyz.min(axis=0, keepdims=True)
            add_n = _export_single_trees_to_zip(
                z_lv if split == 'val' else z_lt, f'lautx_{split}',
                xyz_loc, sem, inst, has_wood_leaf_gt=False,
                max_add=(50 if split == 'val' else 260), already=lib_cnt[split], seed=6500 + pi,
            )
            lib_cnt[split] += add_n

            rn = np.ones(len(xyz), dtype=np.float32)
            nr = np.ones(len(xyz), dtype=np.float32)
            tiles = _slice_xy_tiles_indices(xyz[:, :2], tile_m=32.0, stride_m=18.0, min_pts=1200)
            for ti, (_, idx) in enumerate(tiles[:12]):
                pk = _pack_labeled_tile_v14(
                    xyz[idx], sem[idx], inst[idx], rn[idx], nr[idx], ip[idx],
                    has_ground_gt=has_g, has_wood_leaf_gt=0, has_inst_gt=1, has_struct_gt=0,
                    has_ret_flag=0.0, has_inten_flag=has_i, seed=6560 + pi * 29 + ti,
                )
                if pk:
                    (z_va if split == 'val' else z_tr).writestr(f'lautx_{pkey}_t{ti:02d}.npz', pk[0])
                    counts[split] += 1
    finally:
        z_tr.close(); z_va.close(); z_lt.close(); z_lv.close()
        shutil.rmtree(work, ignore_errors=True)

    vol_v14.commit()
    return {
        'n_pc_files': len(all_pc),
        'n_plots': len(plot_keys),
        'overlap_count': len(overlap_hits),
        'csv_sample_cols': list(csv_rows[0].keys()) if csv_rows else [],
        'tiles_written': counts,
        'tree_lib_added': lib_cnt,
        'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576),
    }


def _compute_approx_agl(xyz: 'np.ndarray', g_mask: 'np.ndarray') -> 'np.ndarray':
    import numpy as np
    from scipy.spatial import cKDTree

    if int(g_mask.sum()) >= 20:
        g_pts = xyz[g_mask]
        if len(g_pts) > 4000:
            g_pts = g_pts[:: max(1, len(g_pts) // 4000)]
        tree = cKDTree(g_pts[:, :2])
        _, nn = tree.query(xyz[:, :2], k=1)
        return np.maximum(0.0, xyz[:, 2] - g_pts[nn, 2]).astype(np.float32)
    z02 = float(np.percentile(xyz[:, 2], 2.0))
    return np.maximum(0.0, xyz[:, 2] - z02).astype(np.float32)


@app.function(image=prep_image, cpu=3.0, memory=10240, volumes={'/vol_v14': vol_v14}, timeout=3600)
def prep_ign_lidar_hd_worker_v14(task_json_str: str) -> dict:
    import laspy
    import numpy as np

    t0 = time.perf_counter()
    vol_v14.reload()
    task = json.loads(task_json_str)
    wid = int(task['worker_id'])
    items = task['items']

    ssl_dir = Path('/vol_v14/ssl_omni_v14')
    st_dir = Path('/vol_v14/labeled_struct_v14')
    th_dir = Path('/vol_v14/thumbs_v14')
    vc_dir = Path('/vol_v14/vlm_cand_v14')
    for d in (ssl_dir, st_dir, th_dir, vc_dir):
        d.mkdir(parents=True, exist_ok=True)

    z_ssl = zipfile.ZipFile(ssl_dir / f'ign_ssl_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    z_st = zipfile.ZipFile(st_dir / f'ign_struct_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    z_sv = zipfile.ZipFile(st_dir / f'ign_struct_val_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    z_th = zipfile.ZipFile(th_dir / f'thumbs_ign_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    z_vc = zipfile.ZipFile(vc_dir / f'cand_ign_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    n_ssl, n_st, n_stv, n_th = 0, 0, 0, 0

    try:
        for ii, it in enumerate(items):
            tmp_f = Path(f'/tmp/ign14_{wid}_{ii}.copc.laz')
            try:
                _download_sequential(it['url'], tmp_f)
                las = laspy.read(str(tmp_f))
            except Exception:
                tmp_f.unlink(missing_ok=True)
                continue
            tmp_f.unlink(missing_ok=True)

            cls = np.asarray(las.classification, dtype=np.int32)
            x, y, z = np.asarray(las.x, dtype=np.float64), np.asarray(las.y, dtype=np.float64), np.asarray(las.z, dtype=np.float64)
            ok = (~np.isin(cls, (7, 9, 18))) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if int(ok.sum()) < 8000:
                continue
            x, y, z, cls = x[ok], y[ok], z[ok], cls[ok]
            dims = set(las.point_format.dimension_names)
            rn = np.asarray(las.return_number, dtype=np.float32)[ok] if 'return_number' in dims else np.ones(len(x), dtype=np.float32)
            nr = np.asarray(las.number_of_returns, dtype=np.float32)[ok] if 'number_of_returns' in dims else np.ones(len(x), dtype=np.float32)
            rn, nr = np.clip(rn, 1.0, np.maximum(nr, 1.0)), np.maximum(nr, rn)
            has_ret = 1.0 if float(nr.max()) > 1.0 else 0.0
            ip, has_i = _robust_inten_pct(np.asarray(las.intensity, dtype=np.float64)[ok] if 'intensity' in dims else None)

            sem_all = np.full(len(cls), -1, dtype=np.int8)
            sem_all[cls == 2] = 0
            sem_all[cls == 3] = 3
            sem_all[np.isin(cls, (4, 5))] = UNSPLIT_TREE_SEM_V14
            sem_all[cls == 6] = 4
            sem_all[cls == 17] = 9

            xy = np.column_stack((x, y))
            tiles = _slice_xy_tiles_indices(xy, tile_m=48.0, stride_m=48.0, min_pts=2500)
            random.Random(2000 * wid + ii).shuffle(tiles)
            rng = np.random.default_rng(2000 * wid + ii)
            for ti, (_, idx) in enumerate(tiles[:44]):
                txyz = np.column_stack((x[idx], y[idx], z[idx]))
                txyz_loc = (txyz - txyz.min(axis=0, keepdims=True)).astype(np.float32)
                tr, tnr, tip, tsem, tcls = rn[idx], nr[idx], ip[idx], sem_all[idx], cls[idx]
                if len(txyz_loc) > 90000:
                    s_i = np.sort(rng.choice(len(txyz_loc), size=90000, replace=False))
                    txyz_loc, tr, tnr, tip, tsem, tcls = txyz_loc[s_i], tr[s_i], tnr[s_i], tip[s_i], tsem[s_i], tcls[s_i]

                slp = _fit_ground_slope_deg(txyz_loc[tsem == 0])
                buf = io.BytesIO()
                np.savez_compressed(
                    buf, xyz=txyz_loc, ret_num=tr.astype(np.float32), num_ret=tnr.astype(np.float32),
                    inten_pct=tip.astype(np.float32), attr_flags=np.array([has_ret, has_i], dtype=np.float32),
                    slope_deg=np.array([slp], dtype=np.float32),
                )
                z_ssl.writestr(f'ign_ssl_{wid:02d}_{ii:02d}_{ti:02d}.npz', buf.getvalue())
                n_ssl += 1

                g_m = tcls == 2
                has_bldg = int(np.isin(tcls, (6, 17)).sum()) >= 60
                if has_bldg and int(g_m.sum()) >= 40 and (n_st + n_stv) < 160:
                    pk = _pack_labeled_tile_v14(
                        txyz_loc, tsem, np.full(len(tsem), -1, dtype=np.int32), tr, tnr, tip,
                        has_ground_gt=1, has_wood_leaf_gt=0, has_inst_gt=0, has_struct_gt=1,
                        has_ret_flag=has_ret, has_inten_flag=has_i, seed=3000 + wid * 100 + ti,
                    )
                    if pk:
                        is_val = (ii % 6 == 5)
                        (z_sv if is_val else z_st).writestr(f'ign_st_{wid:02d}_{ii:02d}_{ti:02d}.npz', pk[0])
                        if is_val:
                            n_stv += 1
                        else:
                            n_st += 1

                # Render thumbnail for Nebius VLM curation on roadside / bridge / building / tower candidates
                if n_th < 45 and int(g_m.sum()) >= 80:
                    agl = _compute_approx_agl(txyz_loc, g_m)
                    veh_band = int(((agl >= 1.1) & (agl <= 4.6) & (~np.isin(tcls, (3, 4, 5)))).sum())
                    has_hi_struct = int(np.isin(tcls, (6, 17)).sum()) >= 40
                    if has_hi_struct or (slp < 14.0 and veh_band >= 120):
                        tid_s = f'ign_{wid:02d}_{ii:02d}_{ti:02d}'
                        jpg_b = _render_thumb_3panel_jpg(txyz_loc, tip, agl, f'IGN {wid}')
                        z_th.writestr(f'{tid_s}.jpg', jpg_b)
                        cb = io.BytesIO()
                        np.savez_compressed(
                            cb, xyz=txyz_loc, sem=tsem, ret_num=tr, num_ret=tnr, inten_pct=tip,
                            agl=agl, attr_flags=np.array([has_ret, has_i], dtype=np.float32),
                        )
                        z_vc.writestr(f'{tid_s}.npz', cb.getvalue())
                        n_th += 1
    finally:
        z_ssl.close(); z_st.close(); z_sv.close(); z_th.close(); z_vc.close()

    vol_v14.commit()
    return {
        'worker_id': wid, 'n_ssl': n_ssl, 'n_struct_tr': n_st, 'n_struct_val': n_stv, 'n_thumbs': n_th,
        'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 3.0, 10240),
    }


@app.function(image=prep_image, cpu=3.0, memory=10240, volumes={'/vol_v14': vol_v14}, timeout=3600)
def stream_usgs_omni_worker_v14(task_json_str: str) -> dict:
    import laspy
    import numpy as np
    from pyproj import CRS, Transformer

    t0 = time.perf_counter()
    vol_v14.reload()
    task = json.loads(task_json_str)
    wid = int(task['worker_id'])
    projects = task['projects']
    protected_pts = task['protected_pts']
    lookouts = task.get('lookouts', [])
    target_ssl = int(task.get('target_ssl', 620))
    target_struct = int(task.get('target_struct', 60))
    target_thumbs = int(task.get('target_thumbs', 38))

    sess = _make_range_session()
    rng = random.Random(20490 + wid)

    def _haversine_m(lat1, lon1, lat2, lon2):
        r = 6371000.0
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * r * math.asin(min(1.0, math.sqrt(a)))

    def _min_dist_km(lat, lon):
        return min(_haversine_m(lat, lon, float(p['lat']), float(p['lon'])) for p in protected_pts) / 1000.0

    def _get_json(u: str):
        for att in range(3):
            try:
                r = sess.get(u, timeout=16)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                time.sleep(0.6 * (att + 1))
        return None

    def _node_bbox(b0, key_str: str):
        d, ix, iy, _ = [int(x) for x in key_str.split('-')]
        n = 1 << d
        wx, wy = (b0[3] - b0[0]) / n, (b0[4] - b0[1]) / n
        return (b0[0] + ix * wx, b0[1] + iy * wy, b0[0] + (ix + 1) * wx, b0[1] + (iy + 1) * wy)

    def _collect_leaf_keys(base_url: str, bounds: list[float], tf_to_wgs, tf_from_wgs) -> list[tuple[str, str]]:
        root_h = _get_json(f'{base_url}/ept-hierarchy/0-0-0-0.json')
        if not root_h:
            return []
        cands: list[tuple[str, str]] = []
        try:
            lo_x, lo_y = tf_to_wgs.transform(bounds[0], bounds[1])
            hi_x, hi_y = tf_to_wgs.transform(bounds[3], bounds[4])
            lk_proj = [(*tf_from_wgs.transform(lk['lon'], lk['lat']), lk['name']) for lk in lookouts if lo_x <= lk['lon'] <= hi_x and lo_y <= lk['lat'] <= hi_y]
        except Exception:
            lk_proj = []

        sub_queues = [('0-0-0-0', root_h)]
        visited = set()
        while sub_queues and len(visited) < 75 and len(cands) < 420:
            hk, hdict = sub_queues.pop(0)
            if hk in visited:
                continue
            visited.add(hk)
            subs = []
            for k, v in hdict.items():
                d, iv = int(k.split('-', 1)[0]), int(v)
                bx0, by0, bx1, by1 = _node_bbox(bounds, k)
                hits_lk = any(bx0 - 60 <= lx <= bx1 + 60 and by0 - 60 <= ly <= by1 + 60 for lx, ly, _ in lk_proj)
                if iv == -1 and d <= 11:
                    (subs.insert(0, k) if hits_lk else subs.append(k))
                elif 7 <= d <= 11 and 10000 <= iv <= 1_800_000:
                    cands.append((k, 'lookout_near' if hits_lk else 'general'))
            lk_subs = [s for s in subs if any(_node_bbox(bounds, s)[0] - 60 <= lx <= _node_bbox(bounds, s)[2] + 60 and _node_bbox(bounds, s)[1] - 60 <= ly <= _node_bbox(bounds, s)[3] + 60 for lx, ly, _ in lk_proj)]
            non_lk = [s for s in subs if s not in lk_subs]
            rng.shuffle(non_lk)
            for sk in lk_subs + non_lk[:8]:
                sh = _get_json(f'{base_url}/ept-hierarchy/{sk}.json')
                if sh:
                    sub_queues.append((sk, sh))
        lk_c = [c for c in cands if c[1] == 'lookout_near']
        gen_c = [c for c in cands if c[1] != 'lookout_near']
        rng.shuffle(gen_c)
        return lk_c + gen_c[:220]

    ssl_dir = Path('/vol_v14/ssl_omni_v14')
    st_dir = Path('/vol_v14/labeled_struct_v14')
    th_dir = Path('/vol_v14/thumbs_v14')
    vc_dir = Path('/vol_v14/vlm_cand_v14')
    for d in (ssl_dir, st_dir, th_dir, vc_dir):
        d.mkdir(parents=True, exist_ok=True)
    z_ssl = zipfile.ZipFile(ssl_dir / f'usgs_ssl_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    z_st = zipfile.ZipFile(st_dir / f'usgs_struct_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    z_sv = zipfile.ZipFile(st_dir / f'usgs_struct_val_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    z_th = zipfile.ZipFile(th_dir / f'thumbs_usgs_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    z_vc = zipfile.ZipFile(vc_dir / f'cand_usgs_{wid:02d}.zip', 'w', compression=zipfile.ZIP_STORED)
    audits, struct_meta = [], []
    n_th = 0
    slope_bins = {'flat': 0, 'mod': 0, 'steep': 0}

    try:
        for proj in projects:
            if len(audits) >= target_ssl and len(struct_meta) >= target_struct and n_th >= target_thumbs:
                break
            pname = proj['name']
            base_url = (proj.get('url') or f'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{pname}/ept.json').rsplit('/ept.json', 1)[0]
            ej = _get_json(f'{base_url}/ept.json')
            if not ej or 'bounds' not in ej or 'srs' not in ej:
                continue
            bounds = [float(v) for v in ej['bounds']]
            srs_str = ej['srs'].get('wkt') or f"EPSG:{ej['srs'].get('horizontal', '3857')}"
            try:
                ept_raw = CRS.from_user_input(srs_str)
                ept_crs = ept_raw.sub_crs_list[0] if getattr(ept_raw, 'is_compound', False) else ept_raw
                tf_wgs = Transformer.from_crs(ept_crs, 'EPSG:4326', always_xy=True)
                tf_from_wgs = Transformer.from_crs('EPSG:4326', ept_crs, always_xy=True)
            except Exception:
                continue

            keys = _collect_leaf_keys(base_url, bounds, tf_wgs, tf_from_wgs)
            per_proj = 0
            for lk, tag in keys:
                if (len(audits) >= target_ssl and tag != 'lookout_near' and n_th >= target_thumbs) or per_proj >= 145:
                    break
                bx0, by0, bx1, by1 = _node_bbox(bounds, lk)
                lon_c, lat_c = tf_wgs.transform(0.5 * (bx0 + bx1), 0.5 * (by0 + by1))
                if not (-170.0 <= lon_c <= -65.0 and 24.0 <= lat_c <= 72.0):
                    continue
                if _min_dist_km(lat_c, lon_c) < 12.0:
                    continue
                try:
                    rlaz = sess.get(f'{base_url}/ept-data/{lk}.laz', timeout=22)
                    if rlaz.status_code != 200 or len(rlaz.content) < 40_000:
                        continue
                    las = laspy.read(io.BytesIO(rlaz.content))
                except Exception:
                    continue

                cls = np.asarray(las.classification, dtype=np.int32)
                x, y, z = np.asarray(las.x, dtype=np.float64), np.asarray(las.y, dtype=np.float64), np.asarray(las.z, dtype=np.float64)
                ok = (~np.isin(cls, (7, 9, 18))) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                if int(ok.sum()) < 4000:
                    continue
                x, y, z, cls = x[ok], y[ok], z[ok], cls[ok]
                dims = set(las.point_format.dimension_names)
                rn = np.asarray(las.return_number, dtype=np.float32)[ok] if 'return_number' in dims else np.ones(len(x), dtype=np.float32)
                nr = np.asarray(las.number_of_returns, dtype=np.float32)[ok] if 'number_of_returns' in dims else np.ones(len(x), dtype=np.float32)
                rn, nr = np.clip(rn, 1.0, np.maximum(nr, 1.0)), np.maximum(nr, rn)
                has_ret = 1.0 if float(nr.max()) > 1.0 else 0.0
                ip_all, has_i = _robust_inten_pct(np.asarray(las.intensity, dtype=np.float64)[ok] if 'intensity' in dims else None)

                utm_zone = int((lon_c + 180.0) // 6.0) + 1
                utm_epsg = (32600 + utm_zone) if lat_c >= 0 else (32700 + utm_zone)
                tf_utm = Transformer.from_crs(ept_crs, f'EPSG:{utm_epsg}', always_xy=True)
                tf_utm_wgs = Transformer.from_crs(f'EPSG:{utm_epsg}', 'EPSG:4326', always_xy=True)
                ux, uy = tf_utm.transform(x, y)
                xy_utm = np.column_stack((ux, uy))

                sem_all = np.full(len(cls), -1, dtype=np.int8)
                sem_all[cls == 2] = 0
                sem_all[cls == 3] = 3
                sem_all[np.isin(cls, (4, 5))] = UNSPLIT_TREE_SEM_V14
                sem_all[cls == 6] = 4
                sem_all[cls == 14] = 6
                sem_all[cls == 15] = 5
                sem_all[cls == 17] = 9

                tiles = _slice_xy_tiles_indices(xy_utm, tile_m=48.0, stride_m=48.0, min_pts=2500)
                rng.shuffle(tiles)
                for ti, (_, idx) in enumerate(tiles[:12]):
                    tx, ty, tz, tcls, tsem = ux[idx], uy[idx], z[idx], cls[idx], sem_all[idx]
                    g_m = tcls == 2
                    has_struct_pts = int(np.isin(tcls, (6, 14, 15, 17)).sum()) >= 45
                    if int(g_m.sum()) < 40 or (int((~g_m).sum()) < 1500 and not has_struct_pts):
                        continue
                    z02, z99 = np.percentile(tz, [2.0, 99.0])
                    h_span = float(z99 - z02)
                    if h_span < 3.0 and not has_struct_pts:
                        continue

                    t_lon, t_lat = tf_utm_wgs.transform(float(tx.mean()), float(ty.mean()))
                    d_km = _min_dist_km(t_lat, t_lon)
                    if d_km < 5.0:
                        continue

                    slope_deg = _fit_ground_slope_deg(np.column_stack((tx[g_m], ty[g_m], tz[g_m])))
                    sbin = 'flat' if slope_deg < 15.0 else ('mod' if slope_deg < 30.0 else 'steep')
                    tr, tnr, tip = rn[idx], nr[idx], ip_all[idx]
                    if len(tx) > 90000:
                        sel = np.sort(np.random.default_rng(5000 + len(audits)).choice(len(tx), size=90000, replace=False))
                        tx, ty, tz, tcls, tsem = tx[sel], ty[sel], tz[sel], tcls[sel], tsem[sel]
                        tr, tnr, tip = tr[sel], tnr[sel], tip[sel]

                    xyz_t = np.column_stack((tx - tx.min(), ty - ty.min(), tz - tz.min())).astype(np.float32)

                    if len(audits) < target_ssl and (h_span >= 6.5 or has_struct_pts):
                        buf = io.BytesIO()
                        np.savez_compressed(
                            buf, xyz=xyz_t, ret_num=tr.astype(np.float32), num_ret=tnr.astype(np.float32),
                            inten_pct=tip.astype(np.float32), attr_flags=np.array([has_ret, has_i], dtype=np.float32),
                            slope_deg=np.array([slope_deg], dtype=np.float32),
                        )
                        sid = f'usgs_{wid:02d}_{len(audits):04d}_{pname[:14]}'
                        z_ssl.writestr(f'{sid}.npz', buf.getvalue())
                        audits.append({
                            'ssl_id': sid, 'source': 'USGS_3DEP_Public_EPT', 'project': pname,
                            'lat': round(float(t_lat), 5), 'lon': round(float(t_lon), 5),
                            'min_dist_to_trackBC_km': round(float(d_km), 2), 'slope_bin': sbin,
                        })
                        slope_bins[sbin] += 1
                        per_proj += 1

                    if has_struct_pts and len(struct_meta) < target_struct and int((tsem == 0).sum()) >= 30:
                        pk = _pack_labeled_tile_v14(
                            np.column_stack((tx, ty, tz)), tsem, np.full(len(tx), -1, dtype=np.int32),
                            tr, tnr, tip,
                            has_ground_gt=1, has_wood_leaf_gt=0, has_inst_gt=0, has_struct_gt=1,
                            has_ret_flag=has_ret, has_inten_flag=has_i, seed=7000 + wid * 100 + len(struct_meta),
                        )
                        if pk:
                            is_v = (len(struct_meta) % 6 == 5)
                            st_id = f'usgs_st_{wid:02d}_{len(struct_meta):03d}_{tag[:6]}'
                            (z_sv if is_v else z_st).writestr(f'{st_id}.npz', pk[0])
                            struct_meta.append({'id': st_id, 'val': is_v, 'tag': tag, 'project': pname, 'min_dist_km': round(float(d_km), 2)})

                    # Render thumbnail for Nebius VLM curation (lookout, ASPRS structs, OR flat highway/vehicle candidates)
                    if n_th < target_thumbs and int((tcls == 2).sum()) >= 80:
                        agl = _compute_approx_agl(xyz_t, tcls == 2)
                        veh_band = int(((agl >= 1.1) & (agl <= 4.6) & (~np.isin(tcls, (3, 4, 5)))).sum())
                        is_cand = (tag == 'lookout_near') or has_struct_pts or (slope_deg < 10.0 and veh_band >= 120 and h_span <= 24.0)
                        if is_cand:
                            cid = f'usgs_{wid:02d}_{n_th:03d}_{tag[:4]}'
                            z_th.writestr(f'{cid}.jpg', _render_thumb_3panel_jpg(xyz_t, tip, agl, pname[:10]))
                            cb = io.BytesIO()
                            np.savez_compressed(
                                cb, xyz=xyz_t, sem=tsem, ret_num=tr, num_ret=tnr, inten_pct=tip,
                                agl=agl, attr_flags=np.array([has_ret, has_i], dtype=np.float32),
                            )
                            z_vc.writestr(f'{cid}.npz', cb.getvalue())
                            n_th += 1
    finally:
        z_ssl.close(); z_st.close(); z_sv.close(); z_th.close(); z_vc.close()

    vol_v14.commit()
    return {
        'worker_id': wid, 'n_tiles': len(audits), 'slope_bins': slope_bins,
        'tiles': audits, 'n_struct': len(struct_meta), 'struct_meta': struct_meta, 'n_thumbs': n_th,
        'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 3.0, 10240),
    }


@app.function(image=prep_image, cpu=6.0, memory=24576, volumes={'/vol_v14': vol_v14}, timeout=1800)
def build_dense_multilayer_v14() -> dict:
    """Compose 640 dense interlocking overstory+understory stands (560 train / 80 val) from `tree_lib_v14/`."""
    import numpy as np
    from stemtrace.physics.synthetic_structures_v14 import compose_dense_multilayer_stand_v14

    t0 = time.perf_counter()
    vol_v14.reload()
    lib_dir = Path('/vol_v14/tree_lib_v14')
    tr_trees, va_trees = [], []

    for zp in sorted(lib_dir.glob('*.zip')):
        is_val = '_va' in zp.stem or '_val' in zp.stem
        dst_l = va_trees if is_val else tr_trees
        with zipfile.ZipFile(zp, 'r') as zf:
            for nm in zf.namelist():
                if not nm.endswith('.npz'):
                    continue
                with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                    dst_l.append({
                        'xyz': np.asarray(d['xyz'], dtype=np.float32),
                        'sem': np.asarray(d['sem'], dtype=np.int8),
                        'base': np.asarray(d['base'], dtype=np.float32),
                        'apex': np.asarray(d['apex'], dtype=np.float32),
                        'stem_poly': np.asarray(d['stem_poly'], dtype=np.float32),
                        'height_m': float(d['height_m']),
                    })
    assert len(tr_trees) >= 40, f'Too few train trees in tree_lib_v14: {len(tr_trees)}'
    if len(va_trees) < 15:
        va_trees = tr_trees[-40:]

    out_dir = Path('/vol_v14/labeled_omni_v14')
    z_tr = zipfile.ZipFile(out_dir / 'dense_multilayer_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_va = zipfile.ZipFile(out_dir / 'dense_multilayer_val.zip', 'w', compression=zipfile.ZIP_STORED)
    counts = {'train': 0, 'val': 0}

    try:
        for split, n_target, pool, zf_dst in (('train', 560, tr_trees, z_tr), ('val', 80, va_trees, z_va)):
            for idx in range(n_target):
                rng = np.random.default_rng((90000 if split == 'val' else 10000) + idx * 13)
                n_over = int(rng.integers(16, 46))
                n_under = int(rng.integers(24, 110))
                slope_d = float(rng.uniform(0.0, 42.0))
                stand = compose_dense_multilayer_stand_v14(
                    pool, span_m=28.0, n_overstory=n_over, n_understory=n_under,
                    slope_deg=slope_d, target_pts=44000, rng=rng,
                )
                xyz_loc = stand['xyz'] - stand['xyz'].min(axis=0, keepdims=True)
                org = stand['xyz'].min(axis=0)
                tbas = stand['tree_bases'] - org[None, :]
                tapx = stand['tree_apices'] - org[None, :]
                tspl = stand['stem_polylines'] - org[None, None, :]
                buf = io.BytesIO()
                np.savez_compressed(
                    buf,
                    xyz=xyz_loc.astype(np.float32),
                    sem=stand['sem'],
                    inst=stand['inst'],
                    has_ground_gt=np.uint8(stand['has_ground_gt']),
                    has_wood_leaf_gt=np.uint8(stand['has_wood_leaf_gt']),
                    has_inst_gt=np.uint8(stand['has_inst_gt']),
                    has_struct_gt=np.uint8(stand['has_struct_gt']),
                    ret_num=stand['ret_num'],
                    num_ret=stand['num_ret'],
                    inten_pct=stand['inten_pct'],
                    attr_flags=stand['attr_flags'],
                    slope_deg=np.array([slope_d], dtype=np.float32),
                    tree_ids=stand['tree_ids'],
                    tree_bases=tbas.astype(np.float32),
                    tree_apices=tapx.astype(np.float32),
                    stem_polylines=tspl.astype(np.float32),
                )
                zf_dst.writestr(f'dm_{split}_{idx:04d}.npz', buf.getvalue())
                counts[split] += 1
    finally:
        z_tr.close(); z_va.close()

    vol_v14.commit()
    return {
        'train_lib_trees': len(tr_trees),
        'val_lib_trees': len(va_trees),
        'dense_multilayer_tiles': counts,
        'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576),
    }


@app.function(image=prep_image, cpu=6.0, memory=24576, volumes={'/vol_v14': vol_v14}, timeout=1800)
def build_fake_tree_and_thumbs_v14() -> dict:
    """Build 200 held-out Fake-Tree Torture v14 scenes & consolidate candidate thumbnails into `all_thumbs_v14.zip`."""
    import numpy as np
    from stemtrace.physics.synthetic_structures_v13 import simulate_multi_sensor_and_cliff_v13
    from stemtrace.physics.synthetic_structures_v14 import inject_synthetic_structures_v14

    t0 = time.perf_counter()
    vol_v14.reload()
    rng = np.random.default_rng(14099)
    val_zips = [
        p for p in sorted(Path('/vol_v14/labeled_omni_v14').glob('*_val.zip'))
        if 'dense_multilayer' not in p.name
    ]
    st_val_zips = sorted(Path('/vol_v14/labeled_struct_v14').glob('*_val*.zip'))

    forest_tiles = []
    for zp in val_zips:
        with zipfile.ZipFile(zp, 'r') as zf:
            for nm in zf.namelist():
                if nm.endswith('.npz'):
                    forest_tiles.append((str(zp), nm))
    rng.shuffle(forest_tiles)

    out_dir = Path('/vol_v14/eval_fake_tree_v14')
    out_dir.mkdir(parents=True, exist_ok=True)
    zf_out = zipfile.ZipFile(out_dir / 'fake_tree_torture_v14.zip', 'w', compression=zipfile.ZIP_STORED)
    manifest = []
    classic_cycle = ('fire_lookout_tower', 'guyed_radio_mast', 'hv_pylon_powerline', 'building')
    hard_cycle = ('wind_turbine', 'tower_crane', 'ski_lift_cable', 'highway_viaduct_bridge', 'semi_truck', 'car')
    zcache = {}
    idx_out = 0

    try:
        # 84 classic traps + 80 v14 hard traps = 164 synthetic + up to 36 real = 200 scenes
        all_specs = [('classic', classic_cycle[k % len(classic_cycle)]) for k in range(84)] + [
            ('hard14', hard_cycle[k % len(hard_cycle)]) for k in range(80)
        ]
        for k, (tier, ftype) in enumerate(all_specs):
            zp, nm = forest_tiles[k % len(forest_tiles)]
            zf = zcache.setdefault(zp, zipfile.ZipFile(zp, 'r'))
            with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                xyz = np.asarray(d['xyz'], dtype=np.float64)
                sem = np.asarray(d['sem'], dtype=np.int8)
                inst = np.asarray(d['inst'], dtype=np.int32)
                tids = np.asarray(d['tree_ids'], dtype=np.int32) if 'tree_ids' in d.files else np.zeros(0, dtype=np.int32)
                tbas = np.asarray(d['tree_bases'], dtype=np.float64) if 'tree_bases' in d.files else np.zeros((0, 3), dtype=np.float64)
                tapx = np.asarray(d['tree_apices'], dtype=np.float64) if 'tree_apices' in d.files else np.zeros((0, 3), dtype=np.float64)
                tspl = np.asarray(d['stem_polylines'], dtype=np.float64) if 'stem_polylines' in d.files else np.zeros((0, 9, 3), dtype=np.float64)

            if len(xyz) > 55000:
                sub = np.sort(rng.choice(len(xyz), size=55000, replace=False))
                xyz, sem, inst = xyz[sub], sem[sub], inst[sub]

            slope_d = float(rng.uniform(3.0, 42.0))
            sim = simulate_multi_sensor_and_cliff_v13(
                xyz, sem=sem, inst=inst,
                tree_ids=tids if len(tids) > 0 else None,
                tree_bases=tbas if len(tbas) > 0 else None,
                tree_apices=tapx if len(tapx) > 0 else None,
                tree_stem_polylines=tspl if len(tspl) > 0 else None,
                sensor_mode=str(rng.choice(['als_sparse', 'als_med', 'uls'])),
                slope_deg=slope_d, lean_downslope_deg=float(rng.uniform(-6.0, 10.0)),
                height_scale=float(rng.uniform(0.95, 1.40)), rng=rng,
            )
            s_xyz = np.asarray(sim['xyz'], dtype=np.float64)
            s_sem = np.asarray(sim['sem'], dtype=np.int8)
            s_inst = np.asarray(sim['inst'], dtype=np.int32)
            rn = np.asarray(sim['points'][:, 5], dtype=np.float32)
            nr = np.asarray(sim['points'][:, 4], dtype=np.float32)
            ip = np.clip(rng.normal(0.45, 0.14, size=len(s_xyz)), 0.05, 0.98).astype(np.float32)

            force_t = (ftype, 'car') if (tier == 'hard14' and ftype == 'highway_viaduct_bridge') else (
                (ftype, 'building') if k % 4 == 0 else (ftype,)
            )
            inj = inject_synthetic_structures_v14(
                s_xyz, sem=s_sem, inst=s_inst, rn=rn, nr=nr, inten=ip,
                tree_ids=tids if len(tids) > 0 else None,
                tree_bases=sim['tree_bases'], tree_apices=sim['tree_apices'], tree_stem_polylines=sim['tree_stem_polylines'],
                force_types=force_t, min_height_m=24.0, max_height_m=72.0,
                density_scale=float(rng.uniform(0.24, 0.58)), rng=rng,
            )
            org = inj['xyz'].min(axis=0)
            xyz_out = (inj['xyz'] - org[None, :]).astype(np.float32)
            t_apx_out = (inj['tree_apices'] - org[None, :]).astype(np.float32) if inj['tree_apices'] is not None else np.zeros((0, 3), dtype=np.float32)
            t_bas_out = (inj['tree_bases'] - org[None, :]).astype(np.float32) if inj['tree_bases'] is not None else np.zeros((0, 3), dtype=np.float32)
            gt_max_tree_h = float(np.max(t_apx_out[:, 2] - t_bas_out[:, 2])) if len(t_apx_out) > 0 else 0.0

            sid = f'ft_{tier}_{idx_out:03d}_{ftype[:10]}'
            buf = io.BytesIO()
            np.savez_compressed(
                buf, xyz=xyz_out, sem=inj['sem'], inst=inj['inst'],
                ret_num=inj['ret_num'], num_ret=inj['num_ret'], inten_pct=inj['inten_pct'],
                attr_flags=np.array([1.0, 1.0], dtype=np.float32),
                tree_apices=t_apx_out, tree_bases=t_bas_out,
            )
            zf_out.writestr(f'{sid}.npz', buf.getvalue())
            manifest.append({
                'id': sid, 'kind': f'syn_{tier}',
                'struct_types': [s['type'] for s in inj['injected_structures']],
                'max_struct_h_m': round(max(s['height_m'] for s in inj['injected_structures']), 2),
                'gt_max_tree_h_m': round(gt_max_tree_h, 2),
            })
            idx_out += 1

        for zp in st_val_zips:
            with zipfile.ZipFile(zp, 'r') as zf:
                for nm in zf.namelist():
                    if not nm.endswith('.npz') or idx_out >= 200:
                        continue
                    sid = f'ft_real_{idx_out:03d}_{Path(nm).stem[:24]}'
                    zf_out.writestr(f'{sid}.npz', zf.read(nm))
                    manifest.append({'id': sid, 'kind': 'real_asprs_struct'})
                    idx_out += 1
    finally:
        zf_out.close()

    # Merge thumbnails cleanly into all_thumbs_v14.zip (cap at 2400 balanced across USGS & IGN)
    th_dir = Path('/vol_v14/thumbs_v14')
    usgs_items, ign_items = [], []
    for tzp in sorted(th_dir.glob('thumbs_*.zip')):
        if tzp.name == 'all_thumbs_v14.zip':
            continue
        with zipfile.ZipFile(tzp, 'r') as zf:
            for nm in zf.namelist():
                if nm.lower().endswith('.jpg'):
                    (ign_items if 'ign' in tzp.name else usgs_items).append((str(tzp), nm))
    rng.shuffle(usgs_items)
    rng.shuffle(ign_items)
    picked_th = ign_items[:600] + usgs_items[:1800]
    if len(picked_th) < 2400:
        extra = [x for x in (ign_items[600:] + usgs_items[1800:])]
        picked_th.extend(extra[: 2400 - len(picked_th)])

    all_th_p = th_dir / 'all_thumbs_v14.zip'
    z_all = zipfile.ZipFile(all_th_p, 'w', compression=zipfile.ZIP_STORED)
    tc_cache = {}
    try:
        for szp, nm in picked_th:
            zf = tc_cache.setdefault(szp, zipfile.ZipFile(szp, 'r'))
            z_all.writestr(nm, zf.read(nm))
    finally:
        z_all.close()

    vol_v14.commit()
    return {
        'n_scenes': len(manifest), 'scenes': manifest, 'n_merged_thumbs': len(picked_th),
        'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576),
    }


def _refine_vlm_candidate_labels(xyz: 'np.ndarray', sem: 'np.ndarray', agl: 'np.ndarray', vlm_tag: dict) -> 'np.ndarray':
    """Refine unclassified non-ground points on VLM-confirmed public tiles into 10-class pseudo-labels."""
    import numpy as np
    from scipy.spatial import cKDTree

    out_s = sem.copy()
    has_trk = bool(vlm_tag.get('has_truck', False))
    has_car = bool(vlm_tag.get('has_car', False))
    has_twr = bool(vlm_tag.get('has_tower_or_mast', False))
    has_wir = bool(vlm_tag.get('has_powerline', False))

    un_m = out_s < 0
    if not un_m.any():
        return out_s

    # Simple XY spatial connected-component clustering over elevated unclassified objects (1.0m <= AGL <= 35m)
    cand_m = un_m & (agl >= 1.0)
    cand_idx = np.flatnonzero(cand_m)
    if len(cand_idx) < 25:
        return out_s

    c_xy = xyz[cand_idx, :2]
    tree = cKDTree(c_xy)
    nbrs = tree.query_ball_tree(tree, r=1.25)
    visited = np.zeros(len(cand_idx), dtype=bool)

    for i0 in range(len(cand_idx)):
        if visited[i0]:
            continue
        comp, stack = [], [i0]
        visited[i0] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in nbrs[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        if len(comp) < 18:
            continue
        g_idx = cand_idx[np.asarray(comp, dtype=np.int64)]
        cxyz = xyz[g_idx]
        cagl = agl[g_idx]
        h_max = float(np.percentile(cagl, 96.0))
        dx = float(cxyz[:, 0].max() - cxyz[:, 0].min())
        dy = float(cxyz[:, 1].max() - cxyz[:, 1].min())
        L_maj = max(dx, dy)
        W_min = min(dx, dy)

        if has_twr and h_max >= 12.0 and L_maj <= 8.5:
            out_s[g_idx] = 5
        elif has_wir and float(cagl.min()) >= 4.0 and L_maj >= 12.0 and float(np.std(cxyz[:, 2])) <= 2.5:
            out_s[g_idx] = 6
        elif has_trk and 2.5 <= h_max <= 5.0 and 6.5 <= L_maj <= 24.0 and 1.8 <= W_min <= 4.5:
            out_s[g_idx] = 9  # TruckBridge
        elif has_car and 1.0 <= h_max <= 2.3 and 2.6 <= L_maj <= 6.2 and 1.2 <= W_min <= 2.6:
            out_s[g_idx] = 8  # Car
    return out_s


@app.function(
    image=prep_image,
    cpu=6.0,
    memory=24576,
    volumes={'/vol_v14': vol_v14},
    secrets=[modal.Secret.from_dict({'HF_TOKEN': _LOCAL_ENV_SECRETS.get('HF_TOKEN', '')})],
    timeout=3600,
)
def merge_vlm_and_sync_hf_v14(vlm_json_str: str, hf_repo_id: str) -> dict:
    """Merge VLM tags into `labeled_struct_v14/vlm_curated_struct_*.zip` and push permissive shards via HF_TRANSFER."""
    from huggingface_hub import HfApi
    import numpy as np

    hf_token = os.environ['HF_TOKEN']
    if not hf_token:
        raise RuntimeError('Missing HF_TOKEN secret inside Modal container!')

    t0 = time.perf_counter()
    vol_v14.reload()
    vlm = json.loads(vlm_json_str)
    tags = vlm.get('tags', {})

    st_dir = Path('/vol_v14/labeled_struct_v14')
    vc_dir = Path('/vol_v14/vlm_cand_v14')
    st_dir.mkdir(parents=True, exist_ok=True)
    z_tr = zipfile.ZipFile(st_dir / 'vlm_curated_struct_train.zip', 'w', compression=zipfile.ZIP_STORED)
    z_va = zipfile.ZipFile(st_dir / 'vlm_curated_struct_val.zip', 'w', compression=zipfile.ZIP_STORED)
    counts = {'train': 0, 'val': 0}

    try:
        idx_c = 0
        for czp in sorted(vc_dir.glob('cand_*.zip')):
            with zipfile.ZipFile(czp, 'r') as zf:
                for nm in zf.namelist():
                    if not nm.endswith('.npz'):
                        continue
                    stem = Path(nm).stem
                    tg = tags.get(stem)
                    if tg is None:
                        continue
                    pos = any(tg.get(k) for k in ('has_truck', 'has_car', 'has_tower_or_mast', 'has_powerline', 'has_wind_turbine', 'has_crane', 'has_building'))
                    if not pos or float(tg.get('confidence', 0.0)) < 0.55:
                        continue
                    with np.load(io.BytesIO(zf.read(nm)), allow_pickle=False) as d:
                        xyz = np.asarray(d['xyz'], dtype=np.float64)
                        sem = np.asarray(d['sem'], dtype=np.int8)
                        rn = np.asarray(d['ret_num'], dtype=np.float32)
                        nr = np.asarray(d['num_ret'], dtype=np.float32)
                        ip = np.asarray(d['inten_pct'], dtype=np.float32)
                        agl = np.asarray(d['agl'], dtype=np.float32)
                        fl = np.asarray(d['attr_flags'], dtype=np.float32)
                    sem_ref = _refine_vlm_candidate_labels(xyz, sem, agl, tg)
                    pk = _pack_labeled_tile_v14(
                        xyz, sem_ref, np.full(len(xyz), -1, dtype=np.int32), rn, nr, ip,
                        has_ground_gt=1, has_wood_leaf_gt=0, has_inst_gt=0, has_struct_gt=1,
                        has_ret_flag=float(fl[0]), has_inten_flag=float(fl[1]), seed=8800 + idx_c,
                    )
                    if pk:
                        is_v = (idx_c % 7 == 6)
                        (z_va if is_v else z_tr).writestr(f'vlm_{stem}.npz', pk[0])
                        counts['val' if is_v else 'train'] += 1
                        idx_c += 1
    finally:
        z_tr.close(); z_va.close()

    vol_v14.commit()

    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    api = HfApi(token=hf_token)
    synced_dirs = []
    # Sync ONLY clean-room permissive directories (ZERO DALES-2, ZERO GPL/NC training files)
    for folder in ('labeled_omni_v14', 'labeled_struct_v14', 'eval_only_forinstv2_test', 'eval_fake_tree_v14', 'mit_pretrained'):
        fp = Path(f'/vol_v14/{folder}')
        if fp.exists():
            api.upload_folder(
                folder_path=str(fp),
                path_in_repo=folder,
                repo_id=hf_repo_id,
                repo_type='dataset',
                commit_message=f'Sync clean-room v14 {folder}',
            )
            synced_dirs.append(folder)
    for sf in ('all_v14_eval_rois.zip', 'manifest_eval_v14.json'):
        sp = Path(f'/vol_v14/staging_v14/{sf}')
        if sp.exists():
            api.upload_file(
                path_or_fileobj=str(sp),
                path_in_repo=f'staging_v14/{sf}',
                repo_id=hf_repo_id,
                repo_type='dataset',
                commit_message=f'Sync v14 staging {sf}',
            )
            synced_dirs.append(f'staging_v14/{sf}')

    return {'vlm_curated_tiles': counts, 'synced_to_hf': synced_dirs, 'cpu_usd': _est_cpu_usd(time.perf_counter() - t0, 6.0, 24576)}


def upload_staging_v14():
    with vol_v14.batch_upload(force=True) as batch:
        for fn in (
            'all_v14_eval_rois.zip', 'manifest_eval_v14.json', 'ca_ssl_v14.zip',
            'ca_ssl_audit_v14.json', 'protected_trackbc_wgs84.json', 'public_domain_discovery_v14.json',
        ):
            p = STAGING_DIR / fn
            assert p.exists(), f'Missing staged file: {p}'
            dst = '/ssl_omni_v14/ca_ssl_v14.zip' if fn == 'ca_ssl_v14.zip' else f'/staging_v14/{fn}'
            batch.put_file(str(p), dst)
            print(f'Uploaded {p.name} ({p.stat().st_size / 1e6:.2f} MB) -> als-v14-vol:{dst}', flush=True)


@app.local_entrypoint()
def main(mode: str = 'build_all'):
    import urllib.request

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lic_p = OUT_DIR / 'commercial_license_audit_v14.json'
    disc_p = STAGING_DIR / 'public_domain_discovery_v14.json'
    assert lic_p.exists() and disc_p.exists(), 'Run prepare_omni_v14_corpus.py first!'
    lic_str = lic_p.read_text(encoding='utf-8')
    disc_str = disc_p.read_text(encoding='utf-8')

    if mode in ('upload_staging', 'build_all'):
        upload_staging_v14()

    if mode == 'build_all':
        assert_budget_available('modal', 2.50)
        audit = json.loads(lic_str)
        ds = {d['name']: d['files'] for d in audit['zenodo_training_datasets']}
        protected_pts = json.loads((STAGING_DIR / 'protected_trackbc_wgs84.json').read_text(encoding='utf-8'))
        disc = json.loads(disc_str)
        lookouts = disc['usfs_fire_lookouts']
        ign_tiles = disc['ign_lidar_hd_tiles']

        mit_v2 = prep_mit_and_eval_forinstv2_v14.remote(lic_str)
        print('[PrepStep] MIT + V2_test isolated:', mit_v2, flush=True)

        req = urllib.request.Request('https://raw.githubusercontent.com/hobu/usgs-lidar/master/boundaries/resources.geojson', headers={'User-Agent': 'stemtrace-v14/2.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            feats = json.loads(resp.read().decode('utf-8')).get('features', [])
        prefs = (
            'WA_', 'OR_', 'ID_', 'MT_', 'CA_', 'CO_', 'WY_', 'UT_', 'AK_', 'ME_', 'NH_', 'VT_',
            'NC_', 'VA_', 'WV_', 'MI_', 'MN_', 'NY_', 'PA_', 'TX_', 'FL_', 'OH_', 'IL_', 'GA_',
            'MA_', 'NJ_', 'MD_', 'CT_', 'WI_', 'MO_', 'IN_', 'TN_',
        )
        cands = []
        for ft in feats:
            pr = ft.get('properties', {})
            nm = str(pr.get('name', ''))
            cnt = int(pr.get('count', 0) or 0)
            if any(nm.startswith(p) for p in prefs) and cnt >= 150_000_000:
                cands.append({'name': nm, 'count': cnt, 'url': pr.get('url', '')})
        cands.sort(key=lambda x: x['count'], reverse=True)
        picked = cands[:420]
        n_usgs = 48
        usgs_tasks = [
            json.dumps({
                'worker_id': wid,
                'projects': picked[wid::n_usgs],
                'protected_pts': protected_pts,
                'lookouts': lookouts,
                'target_ssl': 640,
                'target_struct': 60,
                'target_thumbs': 40,
            })
            for wid in range(n_usgs)
        ]
        n_ign = 12
        ign_tasks = [
            json.dumps({'worker_id': wid, 'items': ign_tiles[wid::n_ign]})
            for wid in range(n_ign)
            if ign_tiles[wid::n_ign]
        ]

        print(f'Launching Stage 0 parallel build ($0 GPU): FOR1 + SegF + TS10K + LAUTx + 4 Cherlet + FSM/ULS/SynF + {n_usgs} USGS + {len(ign_tasks)} IGN...', flush=True)
        h_for1 = prep_forinstance_v1_v14.spawn(lic_str)
        h_segf = prep_segmented_forests_v14.spawn(lic_str)
        h_ts10 = prep_treescanpl10k_v14.spawn(lic_str)
        h_fus = prep_fsm_uls_syn_v14.spawn(lic_str)
        h_lau = prep_lautx_v14.spawn(lic_str)
        h_cher = [prep_cherlet_tls_one_v14.spawn(json.dumps(f)) for f in ds['Cherlet_TLS_Benchmark']]
        h_usgs = [stream_usgs_omni_worker_v14.spawn(t) for t in usgs_tasks]
        h_ign = [prep_ign_lidar_hd_worker_v14.spawn(t) for t in ign_tasks]

        for1_res = h_for1.get()
        segf_res = h_segf.get()
        ts10_res = h_ts10.get()
        fus_res = h_fus.get()
        lau_res = h_lau.get()
        cher_res = [h.get() for h in h_cher]
        usgs_res = [h.get() for h in h_usgs]
        ign_res = [h.get() for h in h_ign]

        dedup = {'for_instance_v1': for1_res, 'lautx_austrian_pls': lau_res}
        (OUT_DIR / 'dedup_audit_v14.json').write_text(json.dumps(dedup, indent=2), encoding='utf-8')
        assert for1_res['overlap_count'] == 0 and lau_res['overlap_count'] == 0, f'Dedup failure: {dedup}'

        ca_audit = json.loads((STAGING_DIR / 'ca_ssl_audit_v14.json').read_text(encoding='utf-8'))
        ca_tiles = ca_audit['selected']
        usgs_tiles = [t for wr in usgs_res for t in wr['tiles']]
        all_na_ssl = ca_tiles + usgs_tiles
        min_d = min(float(t['min_dist_to_trackBC_km']) for t in all_na_ssl)
        n_under_5km = sum(1 for t in all_na_ssl if float(t['min_dist_to_trackBC_km']) < 5.0)
        assert min_d >= 5.0 and n_under_5km == 0, f'SSL buffer breach! min_d={min_d}'

        n_ign_ssl = sum(int(r['n_ssl']) for r in ign_res)
        ssl_audit = {
            'total_ssl_tiles': len(all_na_ssl) + n_ign_ssl,
            'ca_ssl_tiles': len(ca_tiles),
            'usgs_ssl_tiles': len(usgs_tiles),
            'ign_ssl_tiles': n_ign_ssl,
            'min_selected_dist_km': round(min_d, 2),
            'n_within_5km': n_under_5km,
            'protected_trackBC_trees_checked': len(protected_pts),
            'tiles': all_na_ssl,
        }
        (OUT_DIR / 'ssl_exclusion_audit_v14.json').write_text(json.dumps(ssl_audit, indent=2), encoding='utf-8')

        dm_res = build_dense_multilayer_v14.remote()
        ft_res = build_fake_tree_and_thumbs_v14.remote()
        (OUT_DIR / 'fake_tree_benchmark_manifest_v14.json').write_text(json.dumps(ft_res, indent=2), encoding='utf-8')

        all_cpu_usd = (
            float(mit_v2['cpu_usd']) + float(for1_res['cpu_usd']) + float(segf_res['cpu_usd'])
            + float(ts10_res['cpu_usd']) + float(fus_res['cpu_usd']) + float(lau_res['cpu_usd'])
            + sum(float(r['cpu_usd']) for r in cher_res)
            + sum(float(r['cpu_usd']) for r in usgs_res)
            + sum(float(r['cpu_usd']) for r in ign_res)
            + float(dm_res['cpu_usd']) + float(ft_res['cpu_usd'])
        )
        record_cost_event(
            provider='modal', stage='stage0_cpu_prep', job_name='modal_prep_v14_build_all',
            usd=all_cpu_usd,
            details=f"SSL={ssl_audit['total_ssl_tiles']} dm={dm_res['dense_multilayer_tiles']} ft={ft_res['n_scenes']} thumbs={ft_res['n_merged_thumbs']}",
        )

        summary = {
            'for_instance_v1': for1_res['tiles_written'],
            'lautx_austrian_pls': lau_res['tiles_written'],
            'segmented_forests': segf_res['tiles_written'],
            'treescanpl10k': ts10_res['tiles_written'],
            'cherlet_tls': [{'plot': r['plot'], 'tiles': r['tiles_written']} for r in cher_res],
            'fsm_uls_synf': fus_res['tiles_written'],
            'dense_multilayer': dm_res,
            'usgs_struct_tiles': sum(int(r['n_struct']) for r in usgs_res),
            'ign_struct_tiles': sum(int(r['n_struct_tr']) + int(r['n_struct_val']) for r in ign_res),
            'merged_thumbnails': ft_res['n_merged_thumbs'],
            'fake_tree_eval_scenes': ft_res['n_scenes'],
            'ssl_summary': {
                'total_ssl_tiles': ssl_audit['total_ssl_tiles'],
                'ca': len(ca_tiles), 'usgs': len(usgs_tiles), 'ign': n_ign_ssl,
                'min_dist_km': round(min_d, 2), 'n_within_5km': n_under_5km,
            },
            'modal_cpu_usd': round(all_cpu_usd, 4),
        }
        (OUT_DIR / 'stage0_corpus_summary_v14.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('[Stage 0 COMPLETE ($0 GPU)]', json.dumps(summary, indent=2), flush=True)

    elif mode == 'merge_vlm_and_sync_hf':
        vlm_p = OUT_DIR / 'nebius_vlm_curation_v14.json'
        assert vlm_p.exists(), f'Missing {vlm_p}'
        res = merge_vlm_and_sync_hf_v14.remote(vlm_p.read_text(encoding='utf-8'), os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14'))
        record_cost_event(
            provider='modal', stage='stage0_vlm_merge_sync', job_name='merge_vlm_and_sync_hf_v14',
            usd=float(res['cpu_usd']), details=f"vlm={res['vlm_curated_tiles']} synced={res['synced_to_hf']}",
        )
        print('[Stage 0 Merge+HF Sync COMPLETE]', json.dumps(res, indent=2), flush=True)
