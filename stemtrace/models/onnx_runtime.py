"""Pure-NumPy/SciPy preprocessing & ONNX Runtime CPU/CUDA runner for commercial-safe `SylvaPTv3-Lite` (`v12`).

Requires zero PyTorch dependency at CLI inference time (`numpy`, `scipy`, `onnxruntime` only) and reproduces
the PyTorch `SylvaPTv3Lite` 38-ch voxel encoder, 2x2x2 octant pooling, 27-neighbor offsets & Morton patches.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import convolve, minimum_filter

_OFFSETS_27_NP = np.array(
    [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.int64,
)
_AXIAL_7_NP = np.array([13, 4, 22, 10, 16, 12, 14], dtype=np.int64)


def default_lite_onnx_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'sylva_ptv3_lite_v12.onnx'


def default_cqr_json_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'normalized_cqr_v12.json'


def _morton_3d_np(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, order_id: int = 0) -> np.ndarray:
    c = (
        np.clip(ix, 0, 1023).astype(np.int64),
        np.clip(iy, 0, 1023).astype(np.int64),
        np.clip(iz, 0, 1023).astype(np.int64),
    )
    perms = ((0, 1, 2), (1, 0, 2), (2, 0, 1), (1, 2, 0))
    px, py, pz = perms[order_id % 4]
    x, y, z = c[px], c[py], c[pz]

    def _split(v: np.ndarray) -> np.ndarray:
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    return _split(x) | (_split(y) << 1) | (_split(z) << 2)


def _eigh_3x3_symmetric_np(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 5-sweep Jacobi eigensolver for (M, 3, 3) fp32 matrices matching PyTorch."""
    m = mat.shape[0]
    if m == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3, 3), dtype=np.float32)
    mf = mat.astype(np.float32)
    a = np.float32(0.5) * (mf + np.swapaxes(mf, -1, -2))
    v = np.broadcast_to(np.eye(3, dtype=np.float32), (m, 3, 3)).copy()
    for _ in range(5):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[:, p, q].copy()
            app = a[:, p, p].copy()
            aqq = a[:, q, q].copy()
            active = np.abs(apq) > np.float32(1e-12)
            safe_apq = np.where(active, apq, np.float32(1.0))
            tau = (aqq - app) / (np.float32(2.0) * safe_apq)
            sgn = np.where(tau >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
            t = np.where(
                active,
                sgn / (np.abs(tau) + np.sqrt(np.float32(1.0) + tau * tau)),
                np.float32(0.0),
            ).astype(np.float32)
            c = (np.float32(1.0) / np.sqrt(np.float32(1.0) + t * t)).astype(np.float32)
            s = (t * c).astype(np.float32)
            r = 3 - p - q
            apr = a[:, p, r].copy()
            aqr = a[:, q, r].copy()
            a[:, p, p] = app - t * apq
            a[:, q, q] = aqq + t * apq
            a[:, p, q] = np.float32(0.0)
            a[:, q, p] = np.float32(0.0)
            new_pr = (c * apr - s * aqr).astype(np.float32)
            new_qr = (s * apr + c * aqr).astype(np.float32)
            a[:, p, r] = new_pr
            a[:, r, p] = new_pr
            a[:, q, r] = new_qr
            a[:, r, q] = new_qr
            vp = v[:, :, p].copy()
            vq = v[:, :, q].copy()
            v[:, :, p] = (c[:, None] * vp - s[:, None] * vq).astype(np.float32)
            v[:, :, q] = (s[:, None] * vp + c[:, None] * vq).astype(np.float32)
    evals = np.diagonal(a, axis1=-2, axis2=-1).copy()
    order = np.argsort(evals, axis=-1, kind='stable')
    evals_s = np.take_along_axis(evals, order, axis=-1)
    evecs_s = np.take_along_axis(v, order[:, None, :], axis=2)
    return evals_s.astype(np.float32), evecs_s.astype(np.float32)


def _compute_multiscale_agl_and_slope_np(pts: np.ndarray, cell: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(pts)
    if n == 0:
        z = np.zeros((0, 1), dtype=np.float32)
        return z, z, np.zeros((0, 2), dtype=np.float32)

    cell_f = np.float32(cell)
    xy = pts[:, :2].astype(np.float32)
    z = pts[:, 2].astype(np.float32)
    xy0 = xy.min(axis=0)
    gx = np.clip(np.floor((xy[:, 0] - xy0[0]) / cell_f).astype(np.int64), 0, 94)
    gy = np.clip(np.floor((xy[:, 1] - xy0[1]) / cell_f).astype(np.int64), 0, 94)
    nx = max(int(gx.max()) + 2, 4)
    ny = max(int(gy.max()) + 2, 4)
    lin = gx * ny + gy
    n_cells = nx * ny

    z_fill = np.float32(float(z.max()) + 10.0)
    gmin = np.full(n_cells, z_fill, dtype=np.float32)
    np.minimum.at(gmin, lin, z)
    cnt = np.bincount(lin, minlength=n_cells)
    has = (cnt > 0).reshape(nx, ny).astype(np.float32)
    g2d = np.where(cnt > 0, gmin, np.float32(0.0)).reshape(nx, ny).astype(np.float32)
    valid_min = np.where(cnt > 0, gmin, np.float32(1e6)).reshape(nx, ny).astype(np.float32)

    min_3x3 = minimum_filter(valid_min, size=3, mode='constant', cval=1e6).astype(np.float32)
    k3 = np.ones((3, 3), dtype=np.float32)
    sum_3x3 = convolve(g2d, k3, mode='constant', cval=0.0).astype(np.float32)
    cnt_3x3 = convolve(has, k3, mode='constant', cval=0.0).astype(np.float32)
    z_min_g = np.float32(float(z.min()))
    mean_3x3 = np.where(cnt_3x3 > np.float32(0.5), sum_3x3 / np.maximum(cnt_3x3, np.float32(1.0)), z_min_g).astype(np.float32)
    z_g2d = np.where(
        min_3x3 < np.float32(1e5),
        np.float32(0.70) * np.where(valid_min < np.float32(1e5), np.minimum(valid_min, mean_3x3), min_3x3) + np.float32(0.30) * mean_3x3,
        mean_3x3,
    ).astype(np.float32)

    pad = np.pad(z_g2d, ((1, 1), (1, 1)), mode='edge').astype(np.float32)
    denom = np.float32(2.0) * cell_f
    dz_dx = np.clip((pad[2:, 1:-1] - pad[:-2, 1:-1]) / denom, np.float32(-1.8), np.float32(1.8))
    dz_dy = np.clip((pad[1:-1, 2:] - pad[1:-1, :-2]) / denom, np.float32(-1.8), np.float32(1.8))

    z_g_pt = z_g2d.reshape(-1)[lin]
    xc = xy0[0] + (gx.astype(np.float32) + np.float32(0.5)) * cell_f
    yc = xy0[1] + (gy.astype(np.float32) + np.float32(0.5)) * cell_f
    dx_pt = np.clip(xy[:, 0] - xc, -cell_f, cell_f)
    dy_pt = np.clip(xy[:, 1] - yc, -cell_f, cell_f)
    dz_dx_pt = dz_dx.reshape(-1)[lin]
    dz_dy_pt = dz_dy.reshape(-1)[lin]
    z_surf_pt = z_g_pt + dz_dx_pt * dx_pt + dz_dy_pt * dy_pt

    agl = (z - z_surf_pt)[:, None]
    z_agl = np.clip(agl / np.float32(50.0), np.float32(0.0), np.float32(2.5)).astype(np.float32)
    z_agl_low = np.clip(agl / np.float32(6.0), np.float32(0.0), np.float32(1.0)).astype(np.float32)
    grad_xy = np.stack((dz_dx_pt, dz_dy_pt), axis=-1).astype(np.float32)
    return z_agl, z_agl_low, grad_xy


def build_point_features_v12_np(
    pts: np.ndarray,
    phys: np.ndarray,
    flags: np.ndarray,
    apex: np.ndarray,
    has_prompt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact `(pts_raw [N,3], xyz_pos [N,3], pt_in [N,29])` matching `build_point_features_v12`."""
    pts_f = np.asarray(pts, dtype=np.float32)[:, :3]
    n = len(pts_f)
    ph = np.asarray(phys, dtype=np.float32)
    if ph.shape[1] < 7:
        ph = np.hstack((ph, np.zeros((n, 7 - ph.shape[1]), dtype=np.float32)))
    elif ph.shape[1] > 7:
        ph = ph[:, :7]
    flg = np.broadcast_to(np.asarray(flags, dtype=np.float32)[:2][None, :], (n, 2))
    apx = np.asarray(apex, dtype=np.float32)[:3]
    hp = float(has_prompt)

    xyz_c = (pts_f - pts_f.mean(axis=0, keepdims=True)) / 20.0
    z_min = float(pts_f[:, 2].min())
    z_span = max(float(pts_f[:, 2].max()) - z_min, 2.0)
    z_rel = np.clip((pts_f[:, 2:3] - z_min) / z_span, 0.0, 1.0)
    z_norm = np.clip((pts_f[:, 2:3] - z_min) / 50.0, 0.0, 2.5)
    agl_3m, z_agl_low, grad_3m = _compute_multiscale_agl_and_slope_np(pts_f, cell=3.0)
    agl_10m, _, grad_10m = _compute_multiscale_agl_and_slope_np(pts_f, cell=10.0)

    dx = pts_f[:, 0:1] - apx[0]
    dy = pts_f[:, 1:2] - apx[1]
    dz_down = apx[2] - pts_f[:, 2:3]
    r_xy = np.hypot(dx, dy)
    sig_g1 = 3.0 + 0.14 * np.maximum(dz_down, 0.0)
    sig_g2 = 1.8 + 0.08 * np.maximum(dz_down, 0.0)
    cone1 = np.exp(-0.5 * (r_xy / sig_g1) ** 2)
    cone2 = np.exp(-0.5 * (r_xy / sig_g2) ** 2)
    above_apx = 1.0 / (1.0 + np.exp(-np.clip((pts_f[:, 2:3] - apx[2]) * 2.0, -30.0, 30.0)))
    prompt_feats = np.concatenate((
        dx / 20.0, dy / 20.0, dz_down / 50.0, np.minimum(r_xy / 20.0, 2.5),
        cone1, cone2, above_apx,
    ), axis=-1).astype(np.float32) * hp
    hp_col = np.full((n, 1), hp, dtype=np.float32)

    pt_in = np.concatenate((
        xyz_c, z_rel, z_norm, agl_3m, z_agl_low, grad_3m, agl_10m, grad_10m,
        ph, flg, prompt_feats, hp_col,
    ), axis=-1).astype(np.float32)
    xyz_pos = np.maximum(pts_f, 0.0).astype(np.float32)
    return pts_f, xyz_pos, pt_in


def _voxel_pool_np(
    xyz: np.ndarray,
    feat: np.ndarray | None,
    q_coords: np.ndarray,
    *,
    v_size_for_geo: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    q = np.clip(q_coords, 0, 1020).astype(np.int64)
    keys = (q[:, 0] << 24) | (q[:, 1] << 12) | q[:, 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    m = len(uniq)
    q_out = np.stack(((uniq >> 24) & 0xFFF, (uniq >> 12) & 0xFFF, uniq & 0xFFF), axis=1).astype(np.int64)
    cnt = np.maximum(np.bincount(inv, minlength=m).astype(np.float32), 1.0)

    xyz_f = xyz.astype(np.float32)
    xyz_out = np.zeros((m, 3), dtype=np.float32)
    for d in range(3):
        np.add.at(xyz_out[:, d], inv, xyz_f[:, d])
    xyz_out = (xyz_out / cnt[:, None]).astype(np.float32)

    feat_out = None
    if feat is not None:
        feat_f = feat.astype(np.float32)
        feat_out = np.zeros((m, feat.shape[1]), dtype=np.float32)
        for c in range(feat.shape[1]):
            np.add.at(feat_out[:, c], inv, feat_f[:, c])
        feat_out = (feat_out / cnt[:, None]).astype(np.float32)

    geo_stats = None
    if v_size_for_geo is not None:
        d_xyz = (xyz_f - xyz_out[inv]).astype(np.float32)
        outer = d_xyz[:, :, None] * d_xyz[:, None, :]
        cov = np.zeros((m, 3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                np.add.at(cov[:, i, j], inv, outer[:, i, j])
        cov = (cov / cnt[:, None, None]).astype(np.float32)
        std_xyz = np.sqrt(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1), np.float32(0.0)) + np.float32(1e-6))
        std_norm = np.clip(std_xyz / np.float32(v_size_for_geo), np.float32(0.0), np.float32(1.5)).astype(np.float32)

        linearity = np.zeros((m, 1), dtype=np.float32)
        planarity = np.zeros((m, 1), dtype=np.float32)
        sphericity = np.ones((m, 1), dtype=np.float32)
        vert_e1z = np.zeros((m, 1), dtype=np.float32)
        norm_e3z = np.zeros((m, 1), dtype=np.float32)

        idx_multi = np.flatnonzero(cnt >= 2.0)
        if len(idx_multi) > 0:
            reg3 = np.diag(np.array([1.00e-5, 1.25e-5, 1.75e-5], dtype=np.float32))[None, :, :]
            cov_m = (cov[idx_multi] + reg3).astype(np.float32)
            evals, evecs = _eigh_3x3_symmetric_np(cov_m)
            evals = np.maximum(evals, np.float32(1e-6))
            l3, l2, l1 = evals[:, 0:1], evals[:, 1:2], np.maximum(evals[:, 2:3], np.float32(1e-5))
            linearity[idx_multi] = np.clip((l1 - l2) / l1, np.float32(0.0), np.float32(1.0))
            planarity[idx_multi] = np.clip((l2 - l3) / l1, np.float32(0.0), np.float32(1.0))
            sphericity[idx_multi] = np.clip(l3 / l1, np.float32(0.0), np.float32(1.0))
            vert_e1z[idx_multi] = np.abs(evecs[:, 2, 2:3])
            norm_e3z[idx_multi] = np.abs(evecs[:, 2, 0:1])
        geo_stats = np.concatenate((std_norm, linearity, planarity, sphericity, vert_e1z, norm_e3z), axis=-1).astype(np.float32)

    return xyz_out, feat_out, q_out, inv.astype(np.int64), cnt.astype(np.float32), uniq, geo_stats


def _build_3x3x3_neighbors_np(uniq_keys: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = len(uniq_keys)
    if m == 0:
        return np.empty((0, 27), dtype=np.int64), np.empty((0, 7), dtype=np.int64)
    qn = q[:, None, :] + _OFFSETS_27_NP[None, :, :]
    in_b = np.all((qn >= 0) & (qn <= 1020), axis=-1)
    qc = np.clip(qn, 0, 1020)
    q_keys = (qc[:, :, 0] << 24) | (qc[:, :, 1] << 12) | qc[:, :, 2]
    pos = np.clip(np.searchsorted(uniq_keys, q_keys.reshape(-1)), 0, m - 1).reshape(m, 27)
    valid = in_b & (uniq_keys[pos] == q_keys)
    nbr27 = np.where(valid, pos, m).astype(np.int64)
    nbr7 = np.ascontiguousarray(nbr27[:, _AXIAL_7_NP])
    return nbr27, nbr7


def _build_oct_children_np(q_src: np.ndarray, inv_to_dst: np.ndarray, m_src: int, m_dst: int) -> np.ndarray:
    oct_id = ((q_src[:, 0] & 1) << 2) | ((q_src[:, 1] & 1) << 1) | (q_src[:, 2] & 1)
    tbl = np.full((m_dst, 8), m_src, dtype=np.int64)
    tbl[inv_to_dst, oct_id] = np.arange(m_src, dtype=np.int64)
    return tbl


def _blk_geom_np(xyz_s: np.ndarray, q_s: np.ndarray, order_id: int, P: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = len(q_s)
    perm = np.argsort(_morton_3d_np(q_s[:, 0], q_s[:, 1], q_s[:, 2], order_id), kind='stable').astype(np.int64)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(m, dtype=np.int64)
    xs = xyz_s[perm]
    n_pad = (-m) % P
    np_cnt = (m + n_pad) // P
    xs_pad = np.concatenate((xs, np.zeros((n_pad, 3), dtype=xs.dtype)), axis=0) if n_pad > 0 else xs
    px = xs_pad.reshape(np_cnt, P, 3)
    pm = np.ones((np_cnt * P,), dtype=bool)
    if n_pad > 0:
        pm[m:] = False
    pm2 = pm.reshape(np_cnt, P)
    px_mean = (px * pm2[:, :, None].astype(np.float32)).sum(axis=1, keepdims=True) / np.maximum(pm2.sum(axis=1, keepdims=True)[:, :, None], 1.0)
    px_rel = ((px - px_mean) * pm2[:, :, None].astype(np.float32)).astype(np.float32)
    bias = np.where(pm2, 0.0, -1e4).astype(np.float32).reshape(np_cnt, 1, 1, P)
    vflat = np.where(pm, np.arange(np_cnt * P, dtype=np.int64), np.int64(m))
    return perm, inv, px_rel, bias, vflat


def pack_onnx_feed_dict(
    pts: np.ndarray,
    phys: np.ndarray,
    flags: np.ndarray,
    apex_xyz: np.ndarray,
    has_prompt: float = 1.0,
    v0: float = 0.12,
) -> dict[str, np.ndarray]:
    """Pack pure-NumPy static tensor feed dict matching `SylvaPTv3LiteOnnxWrapper`."""
    pts_raw, xyz_pos, pt_in = build_point_features_v12_np(pts, phys, flags, apex_xyz, has_prompt)
    q_pt = np.floor(xyz_pos / np.float32(v0)).astype(np.int64)
    v_xyz0, v_in0, q0, inv_pt_v0, cnt0, uniq0, geo0 = _voxel_pool_np(pts_raw, pt_in, q_pt, v_size_for_geo=v0)
    nbr27_0, nbr7_0 = _build_3x3x3_neighbors_np(uniq0, q0)
    log_cnt0 = np.clip(np.log1p(cnt0)[:, None] / 4.0, 0.0, 2.0).astype(np.float32)

    v_xyz1, _, q1, inv_0to1, cnt1, uniq1, _ = _voxel_pool_np(v_xyz0, None, q0 // 2)
    oct_0to1 = _build_oct_children_np(q0, inv_0to1, len(v_xyz0), len(v_xyz1))
    nbr27_1, nbr7_1 = _build_3x3x3_neighbors_np(uniq1, q1)

    v_xyz2, _, q2, inv_1to2, cnt2, uniq2, _ = _voxel_pool_np(v_xyz1, None, q1 // 2)
    oct_1to2 = _build_oct_children_np(q1, inv_1to2, len(v_xyz1), len(v_xyz2))
    nbr27_2, nbr7_2 = _build_3x3x3_neighbors_np(uniq2, q2)

    v_xyz3, _, q3, inv_2to3, cnt3, uniq3, _ = _voxel_pool_np(v_xyz2, None, q2 // 2)
    oct_2to3 = _build_oct_children_np(q2, inv_2to3, len(v_xyz2), len(v_xyz3))
    nbr27_3, nbr7_3 = _build_3x3x3_neighbors_np(uniq3, q3)

    def _st(xyz_s, q_s, deps, P):
        lst = [_blk_geom_np(xyz_s, q_s, o, P) for o in range(deps)]
        return tuple(np.stack([x[i] for x in lst], axis=0) for i in range(5))

    e0 = _st(v_xyz0, q0, 2, 256)
    e1 = _st(v_xyz1, q1, 2, 256)
    e2 = _st(v_xyz2, q2, 2, 192)
    e3 = _st(v_xyz3, q3, 4, 128)
    d2 = _blk_geom_np(v_xyz2, q2, 1, 192)
    d1 = _blk_geom_np(v_xyz1, q1, 2, 256)
    d0 = _blk_geom_np(v_xyz0, q0, 3, 256)

    names = [
        'pt_in', 'v_in0', 'pts_raw', 'apex_xyz', 'has_prompt',
        'geo0', 'log_cnt0', 'inv_pt_v0',
        'v_xyz0', 'v_xyz1', 'v_xyz2', 'v_xyz3',
        'inv_0to1', 'oct_0to1', 'cnt1', 'inv_1to2', 'oct_1to2', 'cnt2', 'inv_2to3', 'oct_2to3', 'cnt3',
        'nbr27_0', 'nbr7_0', 'nbr27_1', 'nbr7_1', 'nbr27_2', 'nbr7_2', 'nbr27_3', 'nbr7_3',
        'e0_perm', 'e0_inv', 'e0_px', 'e0_bias', 'e0_vflat',
        'e1_perm', 'e1_inv', 'e1_px', 'e1_bias', 'e1_vflat',
        'e2_perm', 'e2_inv', 'e2_px', 'e2_bias', 'e2_vflat',
        'e3_perm', 'e3_inv', 'e3_px', 'e3_bias', 'e3_vflat',
        'd_perm2', 'd_inv2', 'd_px2', 'd_bias2', 'd_vf2',
        'd_perm1', 'd_inv1', 'd_px1', 'd_bias1', 'd_vf1',
        'd_perm0', 'd_inv0', 'd_px0', 'd_bias0', 'd_vf0',
    ]
    vals = (
        pt_in, v_in0, pts_raw, np.asarray(apex_xyz, dtype=np.float32)[:3], np.array([float(has_prompt)], dtype=np.float32),
        geo0, log_cnt0, inv_pt_v0,
        v_xyz0, v_xyz1, v_xyz2, v_xyz3,
        inv_0to1, oct_0to1, cnt1, inv_1to2, oct_1to2, cnt2, inv_2to3, oct_2to3, cnt3,
        nbr27_0, nbr7_0, nbr27_1, nbr7_1, nbr27_2, nbr7_2, nbr27_3, nbr7_3,
        *e0, *e1, *e2, *e3, *d2, *d1, *d0,
    )
    return dict(zip(names, vals))


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -40.0, 40.0))
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class SylvaPTv3OnnxRunner:
    """Thread-safe ONNX Runtime CPU/CUDA runner for commercial-safe `SylvaPTv3-Lite`."""

    def __init__(self, onnx_path: str | Path | None = None, *, providers: list[str] | None = None):
        self.onnx_path = Path(onnx_path) if onnx_path is not None else default_lite_onnx_path()
        self.session = None
        if self.onnx_path.exists():
            import onnxruntime as ort

            avail = ort.get_available_providers()
            req = providers or (['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in avail else ['CPUExecutionProvider'])
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=req)

    @property
    def available(self) -> bool:
        return self.session is not None

    def predict_crop(
        self,
        pts_metric: np.ndarray,
        phys_7ch: np.ndarray,
        attr_flags: np.ndarray,
        apex_metric: np.ndarray,
        *,
        has_prompt: float = 1.0,
        tta_folds: int = 1,
        v0: float = 0.12,
    ) -> dict[str, np.ndarray]:
        if self.session is None:
            raise FileNotFoundError(f'SylvaPTv3 ONNX weights not found at {self.onnx_path}')

        pts_in = np.asarray(pts_metric, dtype=np.float32)[:, :3]
        apx_in = np.asarray(apex_metric, dtype=np.float32)[:3]
        folds = max(1, min(8, int(tta_folds)))
        c_xy = pts_in[:, :2].mean(axis=0)

        sems, insts, stems, sig_s, bases, sig_b, apxs, sig_a = [], [], [], [], [], [], [], []
        for k_t in range(folds):
            ang = (k_t % 4) * (math.pi / 2.0)
            flip = (k_t // 4) == 1
            ca, sa = math.cos(ang), math.sin(ang)
            R = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
            R_inv = np.array([[ca, sa], [-sa, ca]], dtype=np.float32)

            p_t = pts_in.copy()
            a_t = apx_in.copy()
            d_xy = p_t[:, :2] - c_xy[None, :]
            da_xy = a_t[:2] - c_xy
            if flip:
                d_xy[:, 0] = -d_xy[:, 0]
                da_xy[0] = -da_xy[0]
            p_t[:, :2] = d_xy @ R.T + c_xy[None, :]
            a_t[:2] = da_xy @ R.T + c_xy

            min_xyz = p_t.min(axis=0)
            feed = pack_onnx_feed_dict(p_t - min_xyz[None, :], phys_7ch, attr_flags, a_t - min_xyz, has_prompt=has_prompt, v0=v0)
            out = self.session.run(None, feed)

            def _inv_xy(arr: np.ndarray) -> np.ndarray:
                w = arr + min_xyz[:2][None, :]
                dw = (w - c_xy[None, :]) @ R_inv.T
                if flip:
                    dw[:, 0] = -dw[:, 0]
                return (dw + c_xy[None, :]).astype(np.float32)

            sems.append(_softmax_np(out[0], axis=-1).astype(np.float32))
            insts.append(_sigmoid_np(out[1]).astype(np.float32))
            stems.append(_inv_xy(out[2]))
            sig_s.append(out[3].astype(np.float32))
            bases.append(_inv_xy(out[4]))
            sig_b.append(out[5].astype(np.float32))
            ap_w = out[6].astype(np.float32) + min_xyz[None, :]
            ap_w[:, :2] = _inv_xy(out[6][:, :2])
            apxs.append(ap_w)
            sig_a.append(out[7].astype(np.float32))

        st_stack = np.stack(stems, axis=0)
        bs_stack = np.stack(bases, axis=0)
        ap_stack = np.stack(apxs, axis=0)
        return {
            'sem_probs': np.mean(sems, axis=0).astype(np.float32),
            'sem_epistemic_std': np.std(sems, axis=0).astype(np.float32) if folds > 1 else np.zeros((len(pts_in), 3), dtype=np.float32),
            'inst_prob': np.mean(insts, axis=0).astype(np.float32),
            'inst_epistemic_std': np.std(insts, axis=0).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32),
            'stem_xy': st_stack.mean(axis=0).astype(np.float32),
            'sigma_stem': np.mean(sig_s, axis=0).astype(np.float32),
            'sigma_stem_epistemic': np.hypot(st_stack.std(axis=0)[:, 0], st_stack.std(axis=0)[:, 1]).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32),
            'base_xy': bs_stack.mean(axis=0).astype(np.float32),
            'sigma_base': np.mean(sig_b, axis=0).astype(np.float32),
            'sigma_base_epistemic': np.hypot(bs_stack.std(axis=0)[:, 0], bs_stack.std(axis=0)[:, 1]).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32),
            'apex_xyz': ap_stack.mean(axis=0).astype(np.float32),
            'sigma_apex': np.mean(sig_a, axis=0).astype(np.float32),
        }


# ---------------------------------------------------------------------------
# Phase 9 (`v13`) 11-bit [0, 2040] (163.2 m @ 0.08 m) SylvaOmniLite Frontend
# ---------------------------------------------------------------------------


def default_lite_v13_onnx_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'sylva_omni_lite_v13.onnx'


def default_cqr_v13_json_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'normalized_cqr_v13.json'


def _morton_3d_np_v13(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, order_id: int = 0) -> np.ndarray:
    c = (
        np.clip(ix, 0, 2047).astype(np.uint64),
        np.clip(iy, 0, 2047).astype(np.uint64),
        np.clip(iz, 0, 2047).astype(np.uint64),
    )
    perms = ((0, 1, 2), (1, 0, 2), (2, 0, 1), (1, 2, 0))
    px, py, pz = perms[order_id % 4]
    x, y, z = c[px], c[py], c[pz]

    def _split(v: np.ndarray) -> np.ndarray:
        v = v & np.uint64(0x7FF)
        v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
        v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
        v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
        v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
        return v

    return (_split(x) | (_split(y) << np.uint64(1)) | (_split(z) << np.uint64(2))).astype(np.int64)


def _hilbert_3d_np_v13(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, *, transpose_xy: bool = False) -> np.ndarray:
    c0 = np.clip(iy if transpose_xy else ix, 0, 2047).astype(np.int64)
    c1 = np.clip(ix if transpose_xy else iy, 0, 2047).astype(np.int64)
    c2 = np.clip(iz, 0, 2047).astype(np.int64)
    x0, x1, x2 = c0.copy(), c1.copy(), c2.copy()

    bits = 11
    q = 1 << (bits - 1)
    while q > 1:
        p = q - 1
        for xs_idx in (0, 1, 2):
            cur = x0 if xs_idx == 0 else (x1 if xs_idx == 1 else x2)
            m = (cur & q) != 0
            x0 = np.where(m, x0 ^ p, x0)
            if xs_idx == 1:
                t = (x0 ^ x1) & p
                x0 = np.where(~m, x0 ^ t, x0)
                x1 = np.where(~m, x1 ^ t, x1)
            elif xs_idx == 2:
                t = (x0 ^ x2) & p
                x0 = np.where(~m, x0 ^ t, x0)
                x2 = np.where(~m, x2 ^ t, x2)
        q >>= 1

    x1 = x1 ^ x0
    x2 = x2 ^ x1
    t = np.zeros_like(x0)
    q = 1 << (bits - 1)
    while q > 1:
        t = np.where((x2 & q) != 0, t ^ (q - 1), t)
        q >>= 1
    x0 = x0 ^ t
    x1 = x1 ^ t
    x2 = x2 ^ t

    code = np.zeros_like(x0)
    for b in range(bits - 1, -1, -1):
        bit0 = (x0 >> b) & 1
        bit1 = (x1 >> b) & 1
        bit2 = (x2 >> b) & 1
        code = (code << 3) | (bit0 << 2) | (bit1 << 1) | bit2
    return code.astype(np.int64)


def _encode_curve_3d_np_v13(q: np.ndarray, order_id: int) -> np.ndarray:
    oid = order_id % 4
    if oid < 2:
        return _morton_3d_np_v13(q[:, 0], q[:, 1], q[:, 2], oid)
    return _hilbert_3d_np_v13(q[:, 0], q[:, 1], q[:, 2], transpose_xy=(oid == 3))


def _voxel_pool_np_v13(
    xyz: np.ndarray,
    feat: np.ndarray,
    q_coords: np.ndarray,
    *,
    v_size_for_geo: float | None = None,
):
    """11-bit NumPy voxel pooling supporting `[0, 2040]^3` matching `_voxel_pool_v13`."""
    q = np.clip(q_coords, 0, 2040).astype(np.int64)
    keys = (q[:, 0] << 24) | (q[:, 1] << 12) | q[:, 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    m = len(uniq)
    q_out = np.stack(((uniq >> 24) & 0xFFF, (uniq >> 12) & 0xFFF, uniq & 0xFFF), axis=1).astype(np.int64)

    cnt_f = np.maximum(np.bincount(inv, minlength=m).astype(np.float32), 1.0)
    xyz_f = np.asarray(xyz, dtype=np.float32)
    xyz_out = np.zeros((m, 3), dtype=np.float32)
    np.add.at(xyz_out, inv, xyz_f)
    xyz_out = xyz_out / cnt_f[:, None]

    feat_f = np.asarray(feat, dtype=np.float32)
    feat_out = np.zeros((m, feat_f.shape[1]), dtype=np.float32)
    np.add.at(feat_out, inv, feat_f)
    feat_out = feat_out / cnt_f[:, None]

    geo_stats = None
    if v_size_for_geo is not None:
        d_xyz = xyz_f.astype(np.float64) - xyz_out.astype(np.float64)[inv]
        outer = (d_xyz[:, :, None] * d_xyz[:, None, :]).reshape(-1, 9)
        cov_flat = np.zeros((m, 9), dtype=np.float64)
        np.add.at(cov_flat, inv, outer)
        cov = cov_flat.reshape(m, 3, 3) / cnt_f.astype(np.float64)[:, None, None]

        diag_var = np.maximum(np.diagonal(cov, axis1=1, axis2=2), 0.0)
        std_norm = np.clip(np.sqrt(diag_var + 1e-6) / float(v_size_for_geo), 0.0, 1.5).astype(np.float32)

        linearity = np.zeros((m, 1), dtype=np.float32)
        planarity = np.zeros((m, 1), dtype=np.float32)
        sphericity = np.ones((m, 1), dtype=np.float32)
        vert_e1z = np.zeros((m, 1), dtype=np.float32)
        norm_e3z = np.zeros((m, 1), dtype=np.float32)

        idx_multi = np.flatnonzero(cnt_f >= 2.0)
        if len(idx_multi) > 0:
            reg3 = np.diag([1.00e-5, 1.25e-5, 1.75e-5])[None, :, :]
            evals, evecs = np.linalg.eigh(cov[idx_multi] + reg3)
            evals = np.maximum(evals, 1e-6)
            l3 = evals[:, 0:1]
            l2 = evals[:, 1:2]
            l1 = np.maximum(evals[:, 2:3], 1e-5)
            linearity[idx_multi] = np.clip((l1 - l2) / l1, 0.0, 1.0).astype(np.float32)
            planarity[idx_multi] = np.clip((l2 - l3) / l1, 0.0, 1.0).astype(np.float32)
            sphericity[idx_multi] = np.clip(l3 / l1, 0.0, 1.0).astype(np.float32)
            vert_e1z[idx_multi] = np.abs(evecs[:, 2, 2:3]).astype(np.float32)
            norm_e3z[idx_multi] = np.abs(evecs[:, 2, 0:1]).astype(np.float32)
        geo_stats = np.concatenate((std_norm, linearity, planarity, sphericity, vert_e1z, norm_e3z), axis=-1)

    return xyz_out, feat_out, q_out, inv.astype(np.int64), cnt_f.astype(np.float32), uniq.astype(np.int64), geo_stats


def _build_3x3x3_neighbors_np_v13(uniq_keys: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = len(uniq_keys)
    if m == 0:
        return np.empty((0, 27), dtype=np.int64), np.empty((0, 7), dtype=np.int64)
    qn = q[:, None, :] + _OFFSETS_27_NP[None, :, :]
    in_b = (qn >= 0).all(axis=-1) & (qn <= 2040).all(axis=-1)
    qc = np.clip(qn, 0, 2040)
    q_keys = (qc[:, :, 0] << 24) | (qc[:, :, 1] << 12) | qc[:, :, 2]
    pos = np.clip(np.searchsorted(uniq_keys, q_keys.ravel()), 0, m - 1).reshape(m, 27)
    valid = in_b & (uniq_keys[pos] == q_keys)
    nbr27 = np.where(valid, pos, m).astype(np.int64)
    nbr7 = np.ascontiguousarray(nbr27[:, _AXIAL_7_NP])
    return nbr27, nbr7


def build_point_features_v13_np(
    pts: np.ndarray,
    phys: np.ndarray,
    flags: np.ndarray,
    apex: np.ndarray,
    has_prompt: float,
    *,
    fixed_zero_origin: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 31-ch metric point features matching `build_point_features_v13`."""
    p = np.asarray(pts, dtype=np.float32)
    ph = np.asarray(phys, dtype=np.float32)
    if ph.shape[1] < 7:
        ph = np.concatenate((ph, np.zeros((len(p), 7 - ph.shape[1]), dtype=np.float32)), axis=-1)
    elif ph.shape[1] > 7:
        ph = ph[:, :7]
    fl = np.broadcast_to(np.asarray(flags, dtype=np.float32).reshape(1, -1)[:, :2], (len(p), 2))
    ap = np.asarray(apex, dtype=np.float32).reshape(3)
    hp = float(has_prompt)

    xyz_c = (p - p.mean(axis=0, keepdims=True)) / 25.0
    z_min = float(p[:, 2].min())
    z_span = max(float(p[:, 2].max()) - z_min, 2.0)
    z_rel = np.clip((p[:, 2:3] - z_min) / z_span, 0.0, 1.0)
    z_norm = np.clip((p[:, 2:3] - z_min) / 50.0, 0.0, 2.5)
    agl_3m, z_agl_low, grad_3m = _compute_multiscale_agl_and_slope_np(p, cell=3.0)
    agl_10m, _, grad_10m = _compute_multiscale_agl_and_slope_np(p, cell=10.0)
    agl_24m, _, _ = _compute_multiscale_agl_and_slope_np(p, cell=24.0)
    slope_mag = np.clip(np.linalg.norm(grad_10m, axis=-1, keepdims=True), 0.0, 2.0)

    dx = p[:, 0:1] - ap[0]
    dy = p[:, 1:2] - ap[1]
    dz_down = ap[2] - p[:, 2:3]
    r_xy = np.hypot(dx, dy)
    sig_g1 = 3.0 + 0.14 * np.maximum(dz_down, 0.0)
    sig_g2 = 1.8 + 0.08 * np.maximum(dz_down, 0.0)
    cone1 = np.exp(-0.5 * (r_xy / sig_g1) ** 2)
    cone2 = np.exp(-0.5 * (r_xy / sig_g2) ** 2)
    above_apx = _sigmoid_np((p[:, 2:3] - ap[2]) * 2.0)
    prompt_feats = np.concatenate((
        dx / 25.0, dy / 25.0, dz_down / 50.0, np.minimum(r_xy / 25.0, 2.5),
        cone1, cone2, above_apx,
    ), axis=-1) * hp
    hp_col = np.full((len(p), 1), hp, dtype=np.float32)

    pt_in = np.concatenate((
        xyz_c, z_rel, z_norm, agl_3m, z_agl_low, grad_3m, agl_10m, grad_10m,
        agl_24m, slope_mag, ph, fl, prompt_feats, hp_col,
    ), axis=-1).astype(np.float32)
    xyz_pos = np.maximum(p, 0.0) if fixed_zero_origin else (p - p.min(axis=0, keepdims=True))
    return p, xyz_pos.astype(np.float32), pt_in


def pack_onnx_feed_dict_v13(
    pts: np.ndarray,
    phys: np.ndarray,
    flags: np.ndarray,
    apex: np.ndarray,
    has_prompt: float = 1.0,
    v0: float = 0.08,
) -> dict[str, np.ndarray]:
    """Pure-NumPy static graph packer for `SylvaOmniLiteOnnxWrapper` (65 inputs, 11-bit curves)."""
    pts_raw, xyz_pos, pt_in = build_point_features_v13_np(pts, phys, flags, apex, has_prompt, fixed_zero_origin=True)
    q_pt = np.floor(xyz_pos / float(v0)).astype(np.int64)
    v_xyz0, v_in0, q0, inv_pt_v0, cnt0, uniq0, geo0 = _voxel_pool_np_v13(pts_raw, pt_in, q_pt, v_size_for_geo=float(v0))
    nbr27_0, nbr7_0 = _build_3x3x3_neighbors_np_v13(uniq0, q0)
    log_cnt0 = np.clip(np.log1p(cnt0)[:, None] / 4.0, 0.0, 2.0).astype(np.float32)

    def _build_oct(q_src: np.ndarray, inv_dst: np.ndarray, m_src: int, m_dst: int) -> np.ndarray:
        oct_id = ((q_src[:, 0] & 1) << 2) | ((q_src[:, 1] & 1) << 1) | (q_src[:, 2] & 1)
        tbl = np.full((m_dst, 8), m_src, dtype=np.int64)
        tbl[inv_dst, oct_id] = np.arange(m_src, dtype=np.int64)
        return tbl

    dummy = np.zeros((len(v_xyz0), 1), dtype=np.float32)
    v_xyz1, _, q1, inv_0to1, cnt1, uniq1, _ = _voxel_pool_np_v13(v_xyz0, dummy, q0 // 2)
    oct_0to1 = _build_oct(q0, inv_0to1, len(v_xyz0), len(v_xyz1))
    nbr27_1, nbr7_1 = _build_3x3x3_neighbors_np_v13(uniq1, q1)

    v_xyz2, _, q2, inv_1to2, cnt2, uniq2, _ = _voxel_pool_np_v13(v_xyz1, dummy[:len(v_xyz1)], q1 // 2)
    oct_1to2 = _build_oct(q1, inv_1to2, len(v_xyz1), len(v_xyz2))
    nbr27_2, nbr7_2 = _build_3x3x3_neighbors_np_v13(uniq2, q2)

    v_xyz3, _, q3, inv_2to3, cnt3, uniq3, _ = _voxel_pool_np_v13(v_xyz2, dummy[:len(v_xyz2)], q2 // 2)
    oct_2to3 = _build_oct(q2, inv_2to3, len(v_xyz2), len(v_xyz3))
    nbr27_3, nbr7_3 = _build_3x3x3_neighbors_np_v13(uniq3, q3)

    def _blk_geom(xyz_s: np.ndarray, q_s: np.ndarray, oid: int, P: int):
        M = len(q_s)
        code = _encode_curve_3d_np_v13(q_s, oid)
        perm = np.argsort(code, kind='stable').astype(np.int64)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(M, dtype=np.int64)
        xs = xyz_s[perm]
        n_pad = (-M) % P
        Np = (M + n_pad) // P
        xs_pad = np.concatenate((xs, np.zeros((n_pad, 3), dtype=xs.dtype)), axis=0) if n_pad > 0 else xs
        px = xs_pad.reshape(Np, P, 3)
        pm = np.ones((Np * P,), dtype=bool)
        if n_pad > 0:
            pm[M:] = False
        pm2 = pm.reshape(Np, P)
        pm_cnt = np.maximum(pm2.sum(axis=1, keepdims=True).astype(np.float32), 1.0)[:, :, None]
        px_mean = (px * pm2[:, :, None].astype(np.float32)).sum(axis=1, keepdims=True) / pm_cnt
        px_rel = ((px - px_mean) * pm2[:, :, None].astype(np.float32)).astype(np.float32)
        bias = np.where(pm2, 0.0, -1e4).astype(np.float32).reshape(Np, 1, 1, P)
        vflat = np.where(pm, np.arange(Np * P, dtype=np.int64), M).astype(np.int64)
        return perm, inv, px_rel, bias, vflat

    def _stage(xyz_s: np.ndarray, q_s: np.ndarray, depths: int, P: int):
        ps, invs, pxs, bs, vfs = [], [], [], [], []
        for oid in range(depths):
            p, ip, px, b, vf = _blk_geom(xyz_s, q_s, oid, P)
            ps.append(p); invs.append(ip); pxs.append(px); bs.append(b); vfs.append(vf)
        return np.stack(ps), np.stack(invs), np.stack(pxs), np.stack(bs), np.stack(vfs)

    e0_p, e0_i, e0_px, e0_b, e0_vf = _stage(v_xyz0, q0, 2, 384)
    e1_p, e1_i, e1_px, e1_b, e1_vf = _stage(v_xyz1, q1, 2, 384)
    e2_p, e2_i, e2_px, e2_b, e2_vf = _stage(v_xyz2, q2, 2, 256)
    e3_p, e3_i, e3_px, e3_b, e3_vf = _stage(v_xyz3, q3, 4, 192)
    d_p2, d_i2, d_px2, d_b2, d_vf2 = _blk_geom(v_xyz2, q2, 1, 256)
    d_p1, d_i1, d_px1, d_b1, d_vf1 = _blk_geom(v_xyz1, q1, 2, 384)
    d_p0, d_i0, d_px0, d_b0, d_vf0 = _blk_geom(v_xyz0, q0, 3, 384)

    return {
        'pt_in': pt_in,
        'v_in0': v_in0,
        'pts_raw': pts_raw,
        'apex_xyz': np.asarray(apex, dtype=np.float32).reshape(3),
        'has_prompt': np.array([float(has_prompt)], dtype=np.float32),
        'geo0': geo0,
        'log_cnt0': log_cnt0,
        'inv_pt_v0': inv_pt_v0,
        'v_xyz0': v_xyz0, 'v_xyz1': v_xyz1, 'v_xyz2': v_xyz2, 'v_xyz3': v_xyz3,
        'inv_0to1': inv_0to1, 'oct_0to1': oct_0to1, 'cnt1': cnt1,
        'inv_1to2': inv_1to2, 'oct_1to2': oct_1to2, 'cnt2': cnt2,
        'inv_2to3': inv_2to3, 'oct_2to3': oct_2to3, 'cnt3': cnt3,
        'nbr27_0': nbr27_0, 'nbr7_0': nbr7_0,
        'nbr27_1': nbr27_1, 'nbr7_1': nbr7_1,
        'nbr27_2': nbr27_2, 'nbr7_2': nbr7_2,
        'nbr27_3': nbr27_3, 'nbr7_3': nbr7_3,
        'e0_perm': e0_p, 'e0_inv': e0_i, 'e0_px': e0_px, 'e0_bias': e0_b, 'e0_vflat': e0_vf,
        'e1_perm': e1_p, 'e1_inv': e1_i, 'e1_px': e1_px, 'e1_bias': e1_b, 'e1_vflat': e1_vf,
        'e2_perm': e2_p, 'e2_inv': e2_i, 'e2_px': e2_px, 'e2_bias': e2_b, 'e2_vflat': e2_vf,
        'e3_perm': e3_p, 'e3_inv': e3_i, 'e3_px': e3_px, 'e3_bias': e3_b, 'e3_vflat': e3_vf,
        'd_perm2': d_p2, 'd_inv2': d_i2, 'd_px2': d_px2, 'd_bias2': d_b2, 'd_vf2': d_vf2,
        'd_perm1': d_p1, 'd_inv1': d_i1, 'd_px1': d_px1, 'd_bias1': d_b1, 'd_vf1': d_vf1,
        'd_perm0': d_p0, 'd_inv0': d_i0, 'd_px0': d_px0, 'd_bias0': d_b0, 'd_vf0': d_vf0,
    }


class SylvaOmniLiteOnnxRunner:
    """Zero-PyTorch CPU/GPU inference wrapper for `SylvaOmniLite` static ONNX opset-17 (9 classes + panoptic offsets)."""

    def __init__(self, onnx_path: str | Path | None = None, providers: list[str] | None = None):
        import onnxruntime as ort

        p = Path(onnx_path) if onnx_path is not None else default_lite_v13_onnx_path()
        if not p.exists():
            raise FileNotFoundError(f'SylvaOmniLite ONNX model not found: {p}')
        self.onnx_path = p
        self.session = ort.InferenceSession(str(p), providers=providers or ['CPUExecutionProvider'])

    @property
    def available(self) -> bool:
        return self.session is not None

    def predict_crop(
        self,
        pts_xyz: np.ndarray,
        phys: np.ndarray,
        flags: np.ndarray,
        apex_xyz: np.ndarray | None = None,
        has_prompt: float = 1.0,
        *,
        v0: float = 0.08,
        tta_folds: int = 1,
    ) -> dict[str, np.ndarray]:
        pts_in = np.asarray(pts_xyz, dtype=np.float32)[:, :3]
        ap_in = (
            np.asarray(apex_xyz, dtype=np.float32).reshape(3)
            if apex_xyz is not None
            else pts_in.mean(axis=0).astype(np.float32)
        )
        c_xy = pts_in[:, :2].mean(axis=0).astype(np.float32)
        folds = max(1, min(8, int(tta_folds)))

        sems, insts, seeds, cens, embs = [], [], [], [], []
        stems, sig_s, bases, sig_b, apxs, sig_a = [], [], [], [], [], []
        for k_t in range(folds):
            ang = (k_t % 4) * (math.pi / 2.0)
            flip = (k_t // 4) == 1
            ca, sa = math.cos(ang), math.sin(ang)
            R = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
            R_inv = np.array([[ca, sa], [-sa, ca]], dtype=np.float32)

            pt_t = pts_in.copy()
            ap_t = ap_in.copy()
            if flip:
                pt_t[:, 0] = 2.0 * c_xy[0] - pt_t[:, 0]
                ap_t[0] = 2.0 * c_xy[0] - ap_t[0]
            pt_t[:, :2] = ((pt_t[:, :2] - c_xy[None, :]) @ R.T) + c_xy[None, :]
            ap_t[:2] = ((ap_t[:2] - c_xy) @ R.T) + c_xy
            min_xyz = pt_t.min(axis=0)
            pt_r = pt_t - min_xyz[None, :]

            feed = pack_onnx_feed_dict_v13(pt_r, phys, flags, ap_t - min_xyz, has_prompt=has_prompt, v0=v0)
            out = self.session.run(None, feed)

            def _inv_xy(arr: np.ndarray) -> np.ndarray:
                w = arr + min_xyz[:2][None, :]
                dw = (w - c_xy[None, :]) @ R_inv.T
                if flip:
                    dw[:, 0] = -dw[:, 0]
                return (dw + c_xy[None, :]).astype(np.float32)

            sems.append(_softmax_np(out[0], axis=-1).astype(np.float32))
            insts.append(_sigmoid_np(out[1]).astype(np.float32))
            seeds.append(_sigmoid_np(out[2]).astype(np.float32))

            cen_abs_r = pt_r + out[3].astype(np.float32)
            cen_abs_w = np.column_stack((_inv_xy(cen_abs_r[:, :2]), cen_abs_r[:, 2] + min_xyz[2]))
            cens.append((cen_abs_w - pts_in).astype(np.float32))
            embs.append(out[4].astype(np.float32))

            stems.append(_inv_xy(out[5].astype(np.float32)))
            sig_s.append(out[6].astype(np.float32))
            bases.append(_inv_xy(out[7].astype(np.float32)))
            sig_b.append(out[8].astype(np.float32))
            ap_w = out[9].astype(np.float32) + min_xyz[None, :]
            ap_w[:, :2] = _inv_xy(out[9][:, :2].astype(np.float32))
            apxs.append(ap_w)
            sig_a.append(out[10].astype(np.float32))

        sem_st = np.stack(sems, axis=0)
        inst_st = np.stack(insts, axis=0)
        st_stack = np.stack(stems, axis=0)
        bs_stack = np.stack(bases, axis=0)
        ap_stack = np.stack(apxs, axis=0)
        sem_ep = sem_st.std(axis=0).astype(np.float32) if folds > 1 else np.zeros((len(pts_in), 9), dtype=np.float32)
        inst_ep = inst_st.std(axis=0).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32)
        emb_m = np.mean(embs, axis=0).astype(np.float32)
        emb_m = (emb_m / np.maximum(np.linalg.norm(emb_m, axis=1, keepdims=True), 1e-6)).astype(np.float32)

        return {
            'sem9_probs': sem_st.mean(axis=0).astype(np.float32),
            'sem9_epistemic_std': sem_ep,
            'p_ground_std': sem_ep[:, 0],
            'p_wood_std': sem_ep[:, 1],
            'inst_prob': inst_st.mean(axis=0).astype(np.float32),
            'inst_epistemic_std': inst_ep,
            'p_inst_std': inst_ep,
            'seed_prob': np.mean(seeds, axis=0).astype(np.float32),
            'center_off_xyz': np.mean(cens, axis=0).astype(np.float32),
            'emb16': emb_m,
            'stem_xy': st_stack.mean(axis=0).astype(np.float32),
            'sigma_stem': np.mean(sig_s, axis=0).astype(np.float32),
            'sigma_stem_epistemic': np.hypot(st_stack.std(axis=0)[:, 0], st_stack.std(axis=0)[:, 1]).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32),
            'base_xy': bs_stack.mean(axis=0).astype(np.float32),
            'sigma_base': np.mean(sig_b, axis=0).astype(np.float32),
            'sigma_base_epistemic': np.hypot(bs_stack.std(axis=0)[:, 0], bs_stack.std(axis=0)[:, 1]).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32),
            'apex_xyz': ap_stack.mean(axis=0).astype(np.float32),
            'sigma_apex': np.mean(sig_a, axis=0).astype(np.float32),
        }


# ---------------------------------------------------------------------------
# Phase 10 (`v14`) 12-bit [0, 4090] (204.5 m @ 0.05 m) C99-Accelerated Frontend
# ---------------------------------------------------------------------------


def default_lite_v14_onnx_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'sylva_omni_lite_v14.onnx'


def default_lite_v14_int8_onnx_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'sylva_omni_lite_v14_int8.onnx'


def default_cqr_v14_json_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'normalized_cqr_v14.json'


def build_point_features_v14_np(
    pts: np.ndarray,
    phys: np.ndarray,
    flags: np.ndarray,
    apex: np.ndarray,
    has_prompt: float,
    *,
    fixed_zero_origin: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 31-ch metric point features matching `sylva_omni_v14.build_point_features_v14`."""
    return build_point_features_v13_np(
        pts, phys, flags, apex, has_prompt, fixed_zero_origin=fixed_zero_origin,
    )


def compute_multiscale_voxel_geo_np_v14(
    v_xyz0: np.ndarray,
    q0: np.ndarray,
    geo0: np.ndarray,
    *,
    v0: float = 0.05,
    macro_scales_m: tuple[float, float, float] = (0.25, 0.75, 2.0),
    use_c99: bool = True,
) -> np.ndarray:
    """Compute C99-accelerated 26-ch multi-scale voxel eigen-geometry (`8 fine + 3*6 macro`)."""
    from stemtrace.physics.kernels_v14 import voxel_pool_v14_fast

    chunks: list[np.ndarray] = [np.asarray(geo0, dtype=np.float32)]
    for r_m in macro_scales_m:
        stride = max(2, int(round(float(r_m) / float(v0))))
        _, _, _, inv_s, _, _, g_s = voxel_pool_v14_fast(
            v_xyz0, None, q0 // stride, v_size_for_geo=float(r_m), use_c99=use_c99,
        )
        assert g_s is not None
        g6 = np.concatenate((g_s[:, 3:8], g_s[:, 2:3]), axis=-1).astype(np.float32)
        chunks.append(g6[inv_s])
    return np.concatenate(chunks, axis=-1).astype(np.float32)


def pack_onnx_feed_dict_v14(
    pts: np.ndarray,
    phys: np.ndarray,
    flags: np.ndarray,
    apex: np.ndarray,
    has_prompt: float = 1.0,
    v0: float = 0.05,
    *,
    use_c99: bool = True,
) -> dict[str, np.ndarray]:
    """C99-accelerated pure-NumPy static graph packer for `SylvaOmniLiteOnnxWrapperV14` (65 inputs, 12-bit)."""
    from stemtrace.physics.kernels_v14 import (
        build_3x3x3_neighbors_v14_fast,
        pack_blk_geom_v14_fast,
        voxel_pool_v14_fast,
    )

    v0_f = float(v0)
    pts_raw, xyz_pos, pt_in = build_point_features_v14_np(pts, phys, flags, apex, has_prompt, fixed_zero_origin=True)
    q_pt = np.floor(xyz_pos / np.float32(v0_f)).astype(np.int64)
    v_xyz0, v_in0, q0, inv_pt_v0, cnt0, uniq0, geo0 = voxel_pool_v14_fast(
        pts_raw, pt_in, q_pt, v_size_for_geo=v0_f, use_c99=use_c99,
    )
    assert geo0 is not None and v_in0 is not None
    geo_ms0 = compute_multiscale_voxel_geo_np_v14(v_xyz0, q0, geo0, v0=v0_f, use_c99=use_c99)
    nbr27_0, nbr7_0 = build_3x3x3_neighbors_v14_fast(uniq0, q0, use_c99=use_c99)
    log_cnt0 = np.clip(np.log1p(cnt0)[:, None] / np.float32(4.0), np.float32(0.0), np.float32(2.0)).astype(np.float32)

    def _build_oct(q_src: np.ndarray, inv_dst: np.ndarray, m_src: int, m_dst: int) -> np.ndarray:
        oct_id = ((q_src[:, 0] & 1) << 2) | ((q_src[:, 1] & 1) << 1) | (q_src[:, 2] & 1)
        tbl = np.full((m_dst, 8), m_src, dtype=np.int64)
        tbl[inv_dst, oct_id] = np.arange(m_src, dtype=np.int64)
        return tbl

    v_xyz1, _, q1, inv_0to1, cnt1, uniq1, _ = voxel_pool_v14_fast(v_xyz0, None, q0 // 2, use_c99=use_c99)
    oct_0to1 = _build_oct(q0, inv_0to1, len(v_xyz0), len(v_xyz1))
    nbr27_1, nbr7_1 = build_3x3x3_neighbors_v14_fast(uniq1, q1, use_c99=use_c99)

    v_xyz2, _, q2, inv_1to2, cnt2, uniq2, _ = voxel_pool_v14_fast(v_xyz1, None, q1 // 2, use_c99=use_c99)
    oct_1to2 = _build_oct(q1, inv_1to2, len(v_xyz1), len(v_xyz2))
    nbr27_2, nbr7_2 = build_3x3x3_neighbors_v14_fast(uniq2, q2, use_c99=use_c99)

    v_xyz3, _, q3, inv_2to3, cnt3, uniq3, _ = voxel_pool_v14_fast(v_xyz2, None, q2 // 2, use_c99=use_c99)
    oct_2to3 = _build_oct(q2, inv_2to3, len(v_xyz2), len(v_xyz3))
    nbr27_3, nbr7_3 = build_3x3x3_neighbors_v14_fast(uniq3, q3, use_c99=use_c99)

    def _stage(xyz_s: np.ndarray, q_s: np.ndarray, depths: int, P: int):
        ps, invs, pxs, bs, vfs = [], [], [], [], []
        for oid in range(depths):
            p, ip, px, b, vf = pack_blk_geom_v14_fast(xyz_s, q_s, oid, P, use_c99=use_c99)
            ps.append(p); invs.append(ip); pxs.append(px); bs.append(b); vfs.append(vf)
        return np.stack(ps), np.stack(invs), np.stack(pxs), np.stack(bs), np.stack(vfs)

    e0_p, e0_i, e0_px, e0_b, e0_vf = _stage(v_xyz0, q0, 2, 384)
    e1_p, e1_i, e1_px, e1_b, e1_vf = _stage(v_xyz1, q1, 2, 384)
    e2_p, e2_i, e2_px, e2_b, e2_vf = _stage(v_xyz2, q2, 2, 256)
    e3_p, e3_i, e3_px, e3_b, e3_vf = _stage(v_xyz3, q3, 4, 192)
    d_p2, d_i2, d_px2, d_b2, d_vf2 = pack_blk_geom_v14_fast(v_xyz2, q2, 1, 256, use_c99=use_c99)
    d_p1, d_i1, d_px1, d_b1, d_vf1 = pack_blk_geom_v14_fast(v_xyz1, q1, 2, 384, use_c99=use_c99)
    d_p0, d_i0, d_px0, d_b0, d_vf0 = pack_blk_geom_v14_fast(v_xyz0, q0, 3, 384, use_c99=use_c99)

    return {
        'pt_in': pt_in,
        'v_in0': v_in0,
        'pts_raw': pts_raw,
        'apex_xyz': np.asarray(apex, dtype=np.float32).reshape(3),
        'has_prompt': np.array([float(has_prompt)], dtype=np.float32),
        'geo_ms0': geo_ms0,
        'log_cnt0': log_cnt0,
        'inv_pt_v0': inv_pt_v0,
        'v_xyz0': v_xyz0, 'v_xyz1': v_xyz1, 'v_xyz2': v_xyz2, 'v_xyz3': v_xyz3,
        'inv_0to1': inv_0to1, 'oct_0to1': oct_0to1, 'cnt1': cnt1,
        'inv_1to2': inv_1to2, 'oct_1to2': oct_1to2, 'cnt2': cnt2,
        'inv_2to3': inv_2to3, 'oct_2to3': oct_2to3, 'cnt3': cnt3,
        'nbr27_0': nbr27_0, 'nbr7_0': nbr7_0,
        'nbr27_1': nbr27_1, 'nbr7_1': nbr7_1,
        'nbr27_2': nbr27_2, 'nbr7_2': nbr7_2,
        'nbr27_3': nbr27_3, 'nbr7_3': nbr7_3,
        'e0_perm': e0_p, 'e0_inv': e0_i, 'e0_px': e0_px, 'e0_bias': e0_b, 'e0_vflat': e0_vf,
        'e1_perm': e1_p, 'e1_inv': e1_i, 'e1_px': e1_px, 'e1_bias': e1_b, 'e1_vflat': e1_vf,
        'e2_perm': e2_p, 'e2_inv': e2_i, 'e2_px': e2_px, 'e2_bias': e2_b, 'e2_vflat': e2_vf,
        'e3_perm': e3_p, 'e3_inv': e3_i, 'e3_px': e3_px, 'e3_bias': e3_b, 'e3_vflat': e3_vf,
        'd_perm2': d_p2, 'd_inv2': d_i2, 'd_px2': d_px2, 'd_bias2': d_b2, 'd_vf2': d_vf2,
        'd_perm1': d_p1, 'd_inv1': d_i1, 'd_px1': d_px1, 'd_bias1': d_b1, 'd_vf1': d_vf1,
        'd_perm0': d_p0, 'd_inv0': d_i0, 'd_px0': d_px0, 'd_bias0': d_b0, 'd_vf0': d_vf0,
    }


class SylvaOmniLiteV14OnnxRunner:
    """Zero-PyTorch C99+ONNX Runtime inference wrapper for `SylvaOmniLiteV14` (10 classes + v0=0.05m)."""

    def __init__(self, onnx_path: str | Path | None = None, providers: list[str] | None = None):
        p = Path(onnx_path) if onnx_path is not None else default_lite_v14_onnx_path()
        if not p.exists():
            raise FileNotFoundError(f'SylvaOmniLiteV14 ONNX model not found: {p}')
        self._init_onnx_session(p, providers)

    def _init_onnx_session(self, p: Path, providers: list[str] | None = None) -> None:
        import os
        import onnxruntime as ort

        self.onnx_path = p
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        n_cpus = os.cpu_count() or 4
        opts.intra_op_num_threads = max(1, min(8, n_cpus))
        opts.inter_op_num_threads = 1
        req = providers or ['CPUExecutionProvider']
        self.session = ort.InferenceSession(str(p), sess_options=opts, providers=req)
        self.output_names = [o.name for o in self.session.get_outputs()]

    @property
    def available(self) -> bool:
        return self.session is not None

    def _predict_crop_common(
        self,
        pts_xyz: np.ndarray,
        phys: np.ndarray,
        flags: np.ndarray,
        apex_xyz: np.ndarray | None = None,
        has_prompt: float = 1.0,
        *,
        v0: float = 0.05,
        tta_folds: int = 1,
        use_c99: bool = True,
        collect_v3_traits: bool = False,
    ) -> dict[str, Any]:
        pts_in = np.asarray(pts_xyz, dtype=np.float32)[:, :3]
        ap_in = (
            np.asarray(apex_xyz, dtype=np.float32).reshape(3)
            if apex_xyz is not None
            else pts_in.mean(axis=0).astype(np.float32)
        )
        c_xy = pts_in[:, :2].mean(axis=0).astype(np.float32)
        folds = max(1, min(8, int(tta_folds)))

        sems10, insts, seeds, cens, embs = [], [], [], [], []
        stems, sig_s, bases, sig_b, apxs, sig_a = [], [], [], [], [], []
        sp_folds, dbh_cm_folds, dbh_sig_folds, cr_diam_folds, cr_area_folds = [], [], [], [], []
        for k_t in range(folds):
            ang = (k_t % 4) * (math.pi / 2.0)
            flip = (k_t // 4) == 1
            ca, sa = math.cos(ang), math.sin(ang)
            R = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
            R_inv = np.array([[ca, sa], [-sa, ca]], dtype=np.float32)

            pt_t = pts_in.copy()
            ap_t = ap_in.copy()
            if flip:
                pt_t[:, 0] = 2.0 * c_xy[0] - pt_t[:, 0]
                ap_t[0] = 2.0 * c_xy[0] - ap_t[0]
            pt_t[:, :2] = ((pt_t[:, :2] - c_xy[None, :]) @ R.T) + c_xy[None, :]
            ap_t[:2] = ((ap_t[:2] - c_xy) @ R.T) + c_xy
            min_xyz = pt_t.min(axis=0)
            pt_r = pt_t - min_xyz[None, :]

            feed = pack_onnx_feed_dict_v14(
                pt_r, phys, flags, ap_t - min_xyz, has_prompt=has_prompt, v0=v0, use_c99=use_c99,
            )
            out = self.session.run(None, feed)

            def _inv_xy(arr: np.ndarray) -> np.ndarray:
                w = arr + min_xyz[:2][None, :]
                dw = (w - c_xy[None, :]) @ R_inv.T
                if flip:
                    dw[:, 0] = -dw[:, 0]
                return (dw + c_xy[None, :]).astype(np.float32)

            sems10.append(_softmax_np(out[0], axis=-1).astype(np.float32))
            insts.append(_sigmoid_np(out[1]).astype(np.float32))
            seeds.append(_sigmoid_np(out[2]).astype(np.float32))

            cen_abs_r = pt_r + out[3].astype(np.float32)
            cen_abs_w = np.column_stack((_inv_xy(cen_abs_r[:, :2]), cen_abs_r[:, 2] + min_xyz[2]))
            cens.append((cen_abs_w - pts_in).astype(np.float32))
            embs.append(out[4].astype(np.float32))

            stems.append(_inv_xy(out[5].astype(np.float32)))
            sig_s.append(out[6].astype(np.float32))
            bases.append(_inv_xy(out[7].astype(np.float32)))
            sig_b.append(out[8].astype(np.float32))
            ap_w = out[9].astype(np.float32) + min_xyz[None, :]
            ap_w[:, :2] = _inv_xy(out[9][:, :2].astype(np.float32))
            apxs.append(ap_w)
            sig_a.append(out[10].astype(np.float32))

            if collect_v3_traits:
                out_by_name = dict(zip(self.output_names, out))
                sp_folds.append(_softmax_np(out_by_name['species_logits'], axis=-1).astype(np.float32))
                dbh_arr = np.asarray(out_by_name['dbh_pred'], dtype=np.float32)
                dbh_cm_folds.append(dbh_arr[:, 0])
                dbh_sig_folds.append(dbh_arr[:, 1])
                cr_arr = np.asarray(out_by_name['crown_pred'], dtype=np.float32)
                cr_diam_folds.append(cr_arr[:, 0])
                cr_area_folds.append(np.square(np.maximum(cr_arr[:, 1], 0.0)).astype(np.float32))

        sem10_st = np.stack(sems10, axis=0)
        sem9_st = np.concatenate((sem10_st[:, :, :8], (sem10_st[:, :, 8] + sem10_st[:, :, 9])[:, :, None]), axis=-1)
        inst_st = np.stack(insts, axis=0)
        st_stack = np.stack(stems, axis=0)
        bs_stack = np.stack(bases, axis=0)
        ap_stack = np.stack(apxs, axis=0)
        sem9_ep = sem9_st.std(axis=0).astype(np.float32) if folds > 1 else np.zeros((len(pts_in), 9), dtype=np.float32)
        inst_ep = inst_st.std(axis=0).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32)
        emb_m = np.mean(embs, axis=0).astype(np.float32)
        emb_m = (emb_m / np.maximum(np.linalg.norm(emb_m, axis=1, keepdims=True), 1e-6)).astype(np.float32)

        res: dict[str, Any] = {
            'sem10_probs': sem10_st.mean(axis=0).astype(np.float32),
            'sem9_probs': sem9_st.mean(axis=0).astype(np.float32),
            'sem9_epistemic_std': sem9_ep,
            'p_ground_std': sem9_ep[:, 0],
            'p_wood_std': sem9_ep[:, 1],
            'inst_prob': inst_st.mean(axis=0).astype(np.float32),
            'inst_epistemic_std': inst_ep,
            'p_inst_std': inst_ep,
            'seed_prob': np.mean(seeds, axis=0).astype(np.float32),
            'center_off_xyz': np.mean(cens, axis=0).astype(np.float32),
            'emb16': emb_m,
            'stem_xy': st_stack.mean(axis=0).astype(np.float32),
            'sigma_stem': np.mean(sig_s, axis=0).astype(np.float32),
            'sigma_stem_epistemic': np.hypot(st_stack.std(axis=0)[:, 0], st_stack.std(axis=0)[:, 1]).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32),
            'base_xy': bs_stack.mean(axis=0).astype(np.float32),
            'sigma_base': np.mean(sig_b, axis=0).astype(np.float32),
            'sigma_base_epistemic': np.hypot(bs_stack.std(axis=0)[:, 0], bs_stack.std(axis=0)[:, 1]).astype(np.float32) if folds > 1 else np.zeros(len(pts_in), dtype=np.float32),
            'apex_xyz': ap_stack.mean(axis=0).astype(np.float32),
            'sigma_apex': np.mean(sig_a, axis=0).astype(np.float32),
        }
        if collect_v3_traits:
            res.update({
                'has_v3_traits': True,
                'species_probs': np.mean(sp_folds, axis=0).astype(np.float32),
                'dbh_cm_pt': np.mean(dbh_cm_folds, axis=0).astype(np.float32),
                'dbh_sigma_cm_pt': np.mean(dbh_sig_folds, axis=0).astype(np.float32),
                'crown_eq_diam_m_pt': np.mean(cr_diam_folds, axis=0).astype(np.float32),
                'crown_area_m2_pt': np.mean(cr_area_folds, axis=0).astype(np.float32),
            })
        return res

    def predict_crop(
        self,
        pts_xyz: np.ndarray,
        phys: np.ndarray,
        flags: np.ndarray,
        apex_xyz: np.ndarray | None = None,
        has_prompt: float = 1.0,
        *,
        v0: float = 0.05,
        tta_folds: int = 1,
        use_c99: bool = True,
    ) -> dict[str, np.ndarray]:
        return self._predict_crop_common(
            pts_xyz,
            phys,
            flags,
            apex_xyz=apex_xyz,
            has_prompt=has_prompt,
            v0=v0,
            tta_folds=tta_folds,
            use_c99=use_c99,
            collect_v3_traits=False,
        )


def default_lite_v15_onnx_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'sylva_omni_lite_v15.onnx'


def default_lite_v15_int8_onnx_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'weights' / 'sylva_omni_lite_v15_int8.onnx'


class SylvaOmniLiteV15OnnxRunner(SylvaOmniLiteV14OnnxRunner):
    """Zero-PyTorch C99+ONNX Runtime inference wrapper for ``SylvaOmniLiteV15``.

    Loads ``sylva_omni_lite_v15.onnx`` when available, or gracefully falls back
    to ``sylva_omni_lite_v14.onnx`` (reporting ``has_v3_traits=False``).
    """

    def __init__(
        self,
        onnx_path: str | Path | None = None,
        providers: list[str] | None = None,
        *,
        fallback_to_v14: bool = True,
    ):
        if onnx_path is not None:
            p = Path(onnx_path)
            if not p.exists():
                raise FileNotFoundError(f'SylvaOmniLiteV15 ONNX model not found: {p}')
        else:
            p_v15 = default_lite_v15_onnx_path()
            if p_v15.exists():
                p = p_v15
            elif fallback_to_v14 and default_lite_v14_onnx_path().exists():
                p = default_lite_v14_onnx_path()
            else:
                raise FileNotFoundError(f'SylvaOmniLiteV15 ONNX model not found: {p_v15}')
        self._init_onnx_session(p, providers)
        self.has_v3_traits = all(
            k in self.output_names for k in ('species_logits', 'dbh_pred', 'crown_pred')
        )

    def predict_crop(
        self,
        pts_xyz: np.ndarray,
        phys: np.ndarray,
        flags: np.ndarray,
        apex_xyz: np.ndarray | None = None,
        has_prompt: float = 1.0,
        *,
        v0: float = 0.05,
        tta_folds: int = 1,
        use_c99: bool = True,
    ) -> dict[str, Any]:
        res = self._predict_crop_common(
            pts_xyz,
            phys,
            flags,
            apex_xyz=apex_xyz,
            has_prompt=has_prompt,
            v0=v0,
            tta_folds=tta_folds,
            use_c99=use_c99,
            collect_v3_traits=self.has_v3_traits,
        )
        if not self.has_v3_traits:
            res['has_v3_traits'] = False
        return res

