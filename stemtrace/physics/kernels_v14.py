"""C99 ctypes wrapper & NumPy fallback for Phase 10 (`v14`) 12-bit 4-curve voxel/graph preprocessing."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

_LIB_V14: Any | None = None
_TRIED_LOAD_V14 = False

_OFFSETS_27_NP = np.array(
    [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.int64,
)
_AXIAL_7_NP = np.array([13, 4, 22, 10, 16, 12, 14], dtype=np.int64)


def _bind_v14_library(lib: Any) -> Any:
    i64_p = ctypes.POINTER(ctypes.c_int64)
    f32_p = ctypes.POINTER(ctypes.c_float)

    lib.c_morton_3d_v14.argtypes = [ctypes.c_int64, i64_p, ctypes.c_int, i64_p]
    lib.c_morton_3d_v14.restype = ctypes.c_int

    lib.c_hilbert_3d_v14.argtypes = [ctypes.c_int64, i64_p, ctypes.c_int, i64_p]
    lib.c_hilbert_3d_v14.restype = ctypes.c_int

    lib.c_voxel_pool_reduce_v14.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double,
        f32_p, f32_p, i64_p, f32_p, f32_p, f32_p, f32_p,
    ]
    lib.c_voxel_pool_reduce_v14.restype = ctypes.c_int

    lib.c_build_3x3x3_neighbors_v14.argtypes = [ctypes.c_int64, i64_p, i64_p, i64_p, i64_p]
    lib.c_build_3x3x3_neighbors_v14.restype = ctypes.c_int

    lib.c_pack_blk_geom_v14.argtypes = [
        ctypes.c_int64, ctypes.c_int, ctypes.c_int64, i64_p, f32_p,
        i64_p, f32_p, f32_p, i64_p,
    ]
    lib.c_pack_blk_geom_v14.restype = ctypes.c_int
    return lib


def get_c99_v14_lib() -> Any | None:
    """Load or compile `_v14_kernels.so` lazily; return `None` only if no compiler is present."""
    global _LIB_V14, _TRIED_LOAD_V14
    if _LIB_V14 is not None:
        return _LIB_V14
    if _TRIED_LOAD_V14:
        return None
    _TRIED_LOAD_V14 = True
    here = Path(__file__).resolve().parent
    c_path = here / '_v14_kernels.c'
    so_path = here / '_v14_kernels.so'
    if not so_path.exists() and c_path.exists():
        try:
            subprocess.run(
                ['gcc', '-O3', '-ffp-contract=off', '-shared', '-fPIC', str(c_path), '-o', str(so_path), '-lm'],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass
    if so_path.exists():
        try:
            _LIB_V14 = _bind_v14_library(ctypes.CDLL(str(so_path)))
            return _LIB_V14
        except Exception:
            _LIB_V14 = None
    return None


def c99_v14_available() -> bool:
    return get_c99_v14_lib() is not None


def _morton_3d_np_v14(q: np.ndarray, order_id: int) -> np.ndarray:
    c = (
        np.clip(q[:, 0], 0, 4095).astype(np.uint64),
        np.clip(q[:, 1], 0, 4095).astype(np.uint64),
        np.clip(q[:, 2], 0, 4095).astype(np.uint64),
    )
    perms = ((0, 1, 2), (1, 0, 2), (2, 0, 1), (1, 2, 0))
    px, py, pz = perms[order_id % 4]
    x, y, z = c[px], c[py], c[pz]

    def _split12(v: np.ndarray) -> np.ndarray:
        v = v & np.uint64(0xFFF)
        v = (v | (v << np.uint64(16))) & np.uint64(0x0F0000FF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x0F00F00F)
        v = (v | (v << np.uint64(4))) & np.uint64(0xC30C30C3)
        v = (v | (v << np.uint64(2))) & np.uint64(0x249249249)
        return v

    return (_split12(x) | (_split12(y) << np.uint64(1)) | (_split12(z) << np.uint64(2))).astype(np.int64)


def _hilbert_3d_np_v14(q_arr: np.ndarray, *, transpose_xy: bool = False) -> np.ndarray:
    c0 = np.clip(q_arr[:, 1] if transpose_xy else q_arr[:, 0], 0, 4095).astype(np.int64)
    c1 = np.clip(q_arr[:, 0] if transpose_xy else q_arr[:, 1], 0, 4095).astype(np.int64)
    c2 = np.clip(q_arr[:, 2], 0, 4095).astype(np.int64)
    x0, x1, x2 = c0.copy(), c1.copy(), c2.copy()

    bits = 12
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


def encode_curve_3d_v14(q: np.ndarray, order_id: int, *, use_c99: bool = True) -> np.ndarray:
    q_c = np.ascontiguousarray(q, dtype=np.int64)
    oid = int(order_id) % 4
    lib = get_c99_v14_lib() if use_c99 else None
    if lib is not None:
        out = np.empty(len(q_c), dtype=np.int64)
        q_p = q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        o_p = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        if oid < 2:
            lib.c_morton_3d_v14(len(q_c), q_p, oid, o_p)
        else:
            lib.c_hilbert_3d_v14(len(q_c), q_p, 1 if oid == 3 else 0, o_p)
        return out
    if oid < 2:
        return _morton_3d_np_v14(q_c, oid)
    return _hilbert_3d_np_v14(q_c, transpose_xy=(oid == 3))


def voxel_pool_v14_fast(
    xyz: np.ndarray,
    feat: np.ndarray | None,
    q_coords: np.ndarray,
    *,
    v_size_for_geo: float | None = None,
    use_c99: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Fast C99 (or fallback NumPy) 12-bit `[0, 4090]^3` voxel pooling matching `_voxel_pool_v14`."""
    q = np.clip(np.asarray(q_coords, dtype=np.int64), 0, 4090)
    keys = (q[:, 0] << 24) | (q[:, 1] << 12) | q[:, 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    m = len(uniq)
    q_out = np.stack(((uniq >> 24) & 0xFFF, (uniq >> 12) & 0xFFF, uniq & 0xFFF), axis=1).astype(np.int64)
    cnt_f = np.maximum(np.bincount(inv, minlength=m).astype(np.float32), 1.0)

    xyz_f = np.ascontiguousarray(xyz, dtype=np.float32)
    inv_c = np.ascontiguousarray(inv, dtype=np.int64)
    cnt_c = np.ascontiguousarray(cnt_f, dtype=np.float32)
    has_feat = feat is not None and feat.shape[1] > 0
    feat_f = np.ascontiguousarray(feat, dtype=np.float32) if has_feat else None
    c_feat = int(feat_f.shape[1]) if feat_f is not None else 0

    lib = get_c99_v14_lib() if use_c99 else None
    if lib is not None:
        xyz_out = np.empty((m, 3), dtype=np.float32)
        feat_out = np.empty((m, c_feat), dtype=np.float32) if has_feat else None
        geo_stats = np.empty((m, 8), dtype=np.float32) if v_size_for_geo is not None else None
        f32_p = ctypes.POINTER(ctypes.c_float)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        lib.c_voxel_pool_reduce_v14(
            len(xyz_f), m, c_feat, float(v_size_for_geo) if v_size_for_geo is not None else -1.0,
            xyz_f.ctypes.data_as(f32_p),
            feat_f.ctypes.data_as(f32_p) if feat_f is not None else ctypes.cast(None, f32_p),
            inv_c.ctypes.data_as(i64_p),
            cnt_c.ctypes.data_as(f32_p),
            xyz_out.ctypes.data_as(f32_p),
            feat_out.ctypes.data_as(f32_p) if feat_out is not None else ctypes.cast(None, f32_p),
            geo_stats.ctypes.data_as(f32_p) if geo_stats is not None else ctypes.cast(None, f32_p),
        )
        return xyz_out, feat_out, q_out, inv_c, cnt_c, uniq.astype(np.int64), geo_stats

    xyz_out = np.zeros((m, 3), dtype=np.float32)
    np.add.at(xyz_out, inv_c, xyz_f)
    xyz_out = xyz_out / cnt_c[:, None]
    feat_out = None
    if feat_f is not None:
        feat_out = np.zeros((m, c_feat), dtype=np.float32)
        np.add.at(feat_out, inv_c, feat_f)
        feat_out = feat_out / cnt_c[:, None]

    geo_stats = None
    if v_size_for_geo is not None:
        from stemtrace.models.onnx_runtime import _eigh_3x3_symmetric_np

        d_xyz = xyz_f - xyz_out[inv_c]
        outer = (d_xyz[:, :, None] * d_xyz[:, None, :]).reshape(-1, 9)
        cov_flat = np.zeros((m, 9), dtype=np.float32)
        np.add.at(cov_flat, inv_c, outer)
        cov = cov_flat.reshape(m, 3, 3) / cnt_c[:, None, None]
        diag_var = np.maximum(np.diagonal(cov, axis1=1, axis2=2), np.float32(0.0))
        std_norm = np.clip(np.sqrt(diag_var + np.float32(1e-6)) / np.float32(v_size_for_geo), np.float32(0.0), np.float32(1.5))

        linearity = np.zeros((m, 1), dtype=np.float32)
        planarity = np.zeros((m, 1), dtype=np.float32)
        sphericity = np.ones((m, 1), dtype=np.float32)
        vert_e1z = np.zeros((m, 1), dtype=np.float32)
        norm_e3z = np.zeros((m, 1), dtype=np.float32)
        idx_multi = np.flatnonzero(cnt_c >= 2.0)
        if len(idx_multi) > 0:
            reg3 = np.diag(np.array([1.00e-5, 1.25e-5, 1.75e-5], dtype=np.float32))[None, :, :]
            evals, evecs = _eigh_3x3_symmetric_np(cov[idx_multi] + reg3)
            evals = np.maximum(evals, np.float32(1e-6))
            l3, l2, l1 = evals[:, 0:1], evals[:, 1:2], np.maximum(evals[:, 2:3], np.float32(1e-5))
            linearity[idx_multi] = np.clip((l1 - l2) / l1, np.float32(0.0), np.float32(1.0))
            planarity[idx_multi] = np.clip((l2 - l3) / l1, np.float32(0.0), np.float32(1.0))
            sphericity[idx_multi] = np.clip(l3 / l1, np.float32(0.0), np.float32(1.0))
            vert_e1z[idx_multi] = np.abs(evecs[:, 2, 2:3])
            norm_e3z[idx_multi] = np.abs(evecs[:, 2, 0:1])
        geo_stats = np.concatenate((std_norm, linearity, planarity, sphericity, vert_e1z, norm_e3z), axis=-1)

    return xyz_out, feat_out, q_out, inv_c, cnt_c, uniq.astype(np.int64), geo_stats


def build_3x3x3_neighbors_v14_fast(
    uniq_keys: np.ndarray,
    q: np.ndarray,
    *,
    use_c99: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    m = len(uniq_keys)
    if m == 0:
        return np.empty((0, 27), dtype=np.int64), np.empty((0, 7), dtype=np.int64)
    uk = np.ascontiguousarray(uniq_keys, dtype=np.int64)
    qc = np.ascontiguousarray(q, dtype=np.int64)
    lib = get_c99_v14_lib() if use_c99 else None
    if lib is not None:
        nbr27 = np.empty((m, 27), dtype=np.int64)
        nbr7 = np.empty((m, 7), dtype=np.int64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        lib.c_build_3x3x3_neighbors_v14(
            m, uk.ctypes.data_as(i64_p), qc.ctypes.data_as(i64_p),
            nbr27.ctypes.data_as(i64_p), nbr7.ctypes.data_as(i64_p),
        )
        return nbr27, nbr7

    qn = qc[:, None, :] + _OFFSETS_27_NP[None, :, :]
    in_b = (qn >= 0).all(axis=-1) & (qn <= 4090).all(axis=-1)
    q_clip = np.clip(qn, 0, 4090)
    q_keys = (q_clip[:, :, 0] << 24) | (q_clip[:, :, 1] << 12) | q_clip[:, :, 2]
    pos = np.clip(np.searchsorted(uk, q_keys.ravel()), 0, m - 1).reshape(m, 27)
    valid = in_b & (uk[pos] == q_keys)
    nbr27 = np.where(valid, pos, m).astype(np.int64)
    nbr7 = np.ascontiguousarray(nbr27[:, _AXIAL_7_NP])
    return nbr27, nbr7


def pack_blk_geom_v14_fast(
    xyz_s: np.ndarray,
    q_s: np.ndarray,
    order_id: int,
    patch_size: int,
    *,
    use_c99: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = len(q_s)
    code = encode_curve_3d_v14(q_s, order_id, use_c99=use_c99)
    perm = np.ascontiguousarray(np.argsort(code, kind='stable'), dtype=np.int64)
    n_pad = (-m) % int(patch_size)
    np_cnt = (m + n_pad) // int(patch_size)

    lib = get_c99_v14_lib() if use_c99 else None
    if lib is not None:
        xyz_c = np.ascontiguousarray(xyz_s, dtype=np.float32)
        inv = np.empty(m, dtype=np.int64)
        px_rel = np.empty((np_cnt, patch_size, 3), dtype=np.float32)
        bias = np.empty((np_cnt, 1, 1, patch_size), dtype=np.float32)
        vflat = np.empty(np_cnt * patch_size, dtype=np.int64)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        f32_p = ctypes.POINTER(ctypes.c_float)
        lib.c_pack_blk_geom_v14(
            m, int(patch_size), np_cnt,
            perm.ctypes.data_as(i64_p), xyz_c.ctypes.data_as(f32_p),
            inv.ctypes.data_as(i64_p), px_rel.ctypes.data_as(f32_p),
            bias.ctypes.data_as(f32_p), vflat.ctypes.data_as(i64_p),
        )
        return perm, inv, px_rel, bias, vflat

    inv = np.empty_like(perm)
    inv[perm] = np.arange(m, dtype=np.int64)
    xs = xyz_s[perm]
    xs_pad = np.concatenate((xs, np.zeros((n_pad, 3), dtype=xs.dtype)), axis=0) if n_pad > 0 else xs
    px = xs_pad.reshape(np_cnt, patch_size, 3)
    pm = np.ones((np_cnt * patch_size,), dtype=bool)
    if n_pad > 0:
        pm[m:] = False
    pm2 = pm.reshape(np_cnt, patch_size)
    pm_cnt = np.maximum(pm2.sum(axis=1, keepdims=True).astype(np.float32), 1.0)[:, :, None]
    px_mean = (px * pm2[:, :, None].astype(np.float32)).sum(axis=1, keepdims=True) / pm_cnt
    px_rel = ((px - px_mean) * pm2[:, :, None].astype(np.float32)).astype(np.float32)
    bias = np.where(pm2, 0.0, -1e4).astype(np.float32).reshape(np_cnt, 1, 1, patch_size)
    vflat = np.where(pm, np.arange(np_cnt * patch_size, dtype=np.int64), m).astype(np.int64)
    return perm, inv, px_rel, bias, vflat
