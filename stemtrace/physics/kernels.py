"""C99 kernel bindings, standalone ray reconstruction, and conical Beer-Lambert fallback."""

from __future__ import annotations

from collections import defaultdict
import ctypes
from functools import lru_cache
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

_LIB = None


def _compile_v11_kernels(c_path: Path, so_path: Path) -> bool:
    """Best-effort auto-compile of `_v11_kernels.c` into `_v11_kernels.so` using gcc."""
    gcc = shutil.which('gcc')
    if gcc is None or not c_path.exists():
        return False
    cmd = [gcc, '-O3', '-march=native', '-fno-math-errno', '-shared', '-fPIC', str(c_path), '-lm', '-o', str(so_path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        return res.returncode == 0 and so_path.exists()
    except Exception:
        return False


def _load_v11_kernels():
    """Load and bind `_v11_kernels.so` shared library, auto-compiling from C99 source if missing."""
    global _LIB
    if _LIB is not None:
        return _LIB
    so_path = Path(__file__).resolve().with_name('_v11_kernels.so')
    if not so_path.exists():
        c_path = Path(__file__).resolve().with_name('_v11_kernels.c')
        _compile_v11_kernels(c_path, so_path)
    if not so_path.exists():
        raise FileNotFoundError(
            f'Missing compiled C99 kernel library: {so_path}. '
            'Recompile with: gcc -O3 -march=native -fno-math-errno -Wall -Wextra -Werror -shared -fPIC '
            '_v11_kernels.c -lm -o _v11_kernels.so'
        )
    lib = ctypes.CDLL(str(so_path))
    i32 = ctypes.c_int32
    f64 = ctypes.c_double
    vp = ctypes.c_void_p

    # c_march_beer_lambert_v10: 6 int, 6 double, 30 ptrs -> int
    lib.c_march_beer_lambert_v10.restype = i32
    lib.c_march_beer_lambert_v10.argtypes = [i32] * 6 + [f64] * 6 + [vp] * 30

    # c_march_conical_bl_v11: 6 int, 7 double (adds beam_sigma_m), 30 ptrs -> int
    lib.c_march_conical_bl_v11.restype = i32
    lib.c_march_conical_bl_v11.argtypes = [i32] * 6 + [f64] * 7 + [vp] * 30

    # c_bin_geom_wood_v10: 6 int, 4 double, 7 ptrs -> int
    lib.c_bin_geom_wood_v10.restype = i32
    lib.c_bin_geom_wood_v10.argtypes = [i32] * 6 + [f64] * 4 + [vp] * 7

    # c_disk_sum_offsets_f64 & c_disk_bitor_offsets_u32: 6 int, 4 ptrs -> void
    lib.c_disk_sum_offsets_f64.restype = None
    lib.c_disk_sum_offsets_f64.argtypes = [i32] * 6 + [vp] * 4
    lib.c_disk_bitor_offsets_u32.restype = None
    lib.c_disk_bitor_offsets_u32.argtypes = [i32] * 6 + [vp] * 4

    # c_stage1_screen_v10: 4 int, 5 double, 1 int, 3 double, 10 ptrs -> void
    lib.c_stage1_screen_v10.restype = None
    lib.c_stage1_screen_v10.argtypes = [
        i32, i32, i32, i32,
        f64, f64, f64, f64, f64,
        i32, f64, f64, f64,
    ] + [vp] * 10

    # c_corridor_viterbi_v10: 5 int, 2 double, 1 int, 3 double, 17 ptrs -> void
    lib.c_corridor_viterbi_v10.restype = None
    lib.c_corridor_viterbi_v10.argtypes = [
        i32, i32, i32, i32, i32,
        f64, f64,
        i32, f64, f64, f64,
    ] + [vp] * 17

    # c_eval_curves_v10: 4 int, 3 double, 1 int, 3 double, 2 int, 2 double, 7 ptrs -> void
    lib.c_eval_curves_v10.restype = None
    lib.c_eval_curves_v10.argtypes = [
        i32, i32, i32, i32,
        f64, f64, f64,
        i32, f64, f64, f64,
        i32, i32, f64, f64,
    ] + [vp] * 7

    # c_build_llr_volume_v10: 6 int, 2 double, 10 ptrs, int, ptr, int, 12 ptrs -> int
    lib.c_build_llr_volume_v10.restype = i32
    lib.c_build_llr_volume_v10.argtypes = (
        [i32] * 6 + [f64, f64] + [vp] * 10 + [i32, vp, i32] + [vp] * 12
    )

    _LIB = lib
    return _LIB


def bitcount_u32(arr: np.ndarray) -> np.ndarray:
    """Fast vectorized uint32 popcount."""
    x = arr.astype(np.uint32, copy=True)
    x -= (x >> 1) & np.uint32(0x55555555)
    x = (x & np.uint32(0x33333333)) + ((x >> 2) & np.uint32(0x33333333))
    x = (x + (x >> 4)) & np.uint32(0x0F0F0F0F)
    return (((x * np.uint32(0x01010101)) >> np.uint32(24)) & np.uint32(0xFF)).astype(np.int32)


def _disk_kernel(r_vox: float) -> np.ndarray:
    r_int = int(math.ceil(r_vox))
    yy, xx = np.ogrid[-r_int:r_int + 1, -r_int:r_int + 1]
    return (xx * xx + yy * yy) <= (r_vox * r_vox)


@lru_cache(maxsize=16)
def disk_offsets_for_rvox(r_vox: float) -> tuple[np.ndarray, np.ndarray]:
    """Return integer `(du, dv)` offset arrays for discrete disk of radius `r_vox`."""
    ker = _disk_kernel(float(r_vox))
    r_int = ker.shape[0] // 2
    du_idx, dv_idx = np.nonzero(ker)
    return (du_idx - r_int).astype(np.int32), (dv_idx - r_int).astype(np.int32)


def _disk_sum_numpy(field_3d: np.ndarray, r_vox: float) -> np.ndarray:
    if r_vox <= 0.0:
        return field_3d.astype(np.float64, copy=True)
    ker = _disk_kernel(r_vox).astype(np.float64)
    out = np.zeros_like(field_3d, dtype=np.float64)
    _, nu, nv = field_3d.shape
    ru, rv = ker.shape[0] // 2, ker.shape[1] // 2
    padded = np.pad(field_3d.astype(np.float64), ((0, 0), (ru, ru), (rv, rv)), mode='constant')
    for du in range(ker.shape[0]):
        for dv in range(ker.shape[1]):
            if ker[du, dv] > 0.0:
                out += ker[du, dv] * padded[:, du:du + nu, dv:dv + nv]
    return out


def _disk_bitor_numpy(mask_3d: np.ndarray, r_vox: float) -> np.ndarray:
    ker = _disk_kernel(r_vox)
    r_int = ker.shape[0] // 2
    _, nu, nv = mask_3d.shape
    padded = np.pad(mask_3d.astype(np.uint32, copy=False), ((0, 0), (r_int, r_int), (r_int, r_int)), mode='constant')
    out = np.zeros_like(mask_3d, dtype=np.uint32)
    for du in range(ker.shape[0]):
        for dv in range(ker.shape[1]):
            if ker[du, dv]:
                out |= padded[:, du:du + nu, dv:dv + nv]
    return out


def disk_sum_rvox(arr: np.ndarray, r_vox: float = 1.0, *, use_c99: bool = True) -> np.ndarray:
    """Exact 2D disk sum over axes `(1, 2)` by voxel radius `r_vox`."""
    if not use_c99:
        return _disk_sum_numpy(arr, float(r_vox))
    a64 = np.ascontiguousarray(arr, dtype=np.float64)
    nz, nu, nv = a64.shape
    ou, ov = disk_offsets_for_rvox(float(r_vox))
    out = np.empty_like(a64)
    _load_v11_kernels().c_disk_sum_offsets_f64(
        nz, nu, nv, 0, nz, len(ou), ou.ctypes.data, ov.ctypes.data, a64.ctypes.data, out.ctypes.data,
    )
    return out


def disk_bitor_rvox(arr: np.ndarray, r_vox: float = 1.0, *, use_c99: bool = True) -> np.ndarray:
    """Exact 2D disk bitwise OR over axes `(1, 2)` for uint32 pass bitmasks."""
    if not use_c99:
        return _disk_bitor_numpy(arr, float(r_vox))
    a32 = np.ascontiguousarray(arr, dtype=np.uint32)
    nz, nu, nv = a32.shape
    ou, ov = disk_offsets_for_rvox(float(r_vox))
    out = np.empty_like(a32)
    _load_v11_kernels().c_disk_bitor_offsets_u32(
        nz, nu, nv, 0, nz, len(ou), ou.ctypes.data, ov.ctypes.data, a32.ctypes.data, out.ctypes.data,
    )
    return out


def cluster_flight_passes(
    psid: np.ndarray,
    gpst: np.ndarray | None,
    cyl_hi_mask: np.ndarray,
    gap_s: float = 30.0,
) -> tuple[dict[int, dict[str, Any]], str]:
    """Group `point_source_id` values into distinct aircraft flyover passes."""
    lids = [int(x) for x in np.unique(psid[cyl_hi_mask]).tolist()]
    if not lids:
        return {}, 'none'
    if gpst is not None:
        timed: list[tuple[float, int]] = []
        untimed: list[int] = []
        for lid in lids:
            lm = cyl_hi_mask & (psid == lid) & np.isfinite(gpst)
            if lm.any():
                timed.append((float(np.median(gpst[lm])), lid))
            else:
                untimed.append(lid)
        if timed and (max(t for t, _ in timed) - min(t for t, _ in timed) > 1e-3 or len(timed) == 1):
            timed.sort(key=lambda x: (x[0], x[1]))
            clusters: dict[int, dict[str, Any]] = {0: {'psids': [timed[0][1]], 'times': [timed[0][0]]}}
            pass_idx = 0
            prev_t = timed[0][0]
            for med_t, lid in timed[1:]:
                if med_t - prev_t > gap_s:
                    pass_idx += 1
                    clusters[pass_idx] = {'psids': [], 'times': []}
                clusters[pass_idx]['psids'].append(lid)
                clusters[pass_idx]['times'].append(med_t)
                prev_t = med_t
            for lid in untimed:
                pass_idx += 1
                clusters[pass_idx] = {'psids': [lid], 'times': []}
            for pmeta in clusters.values():
                pmeta['median_gps_time'] = float(np.median(pmeta['times'])) if pmeta['times'] else None
                del pmeta['times']
            return clusters, 'gps_time_30s'

    by_mod: dict[int, list[int]] = defaultdict(list)
    for lid in lids:
        by_mod[lid % 10000].append(lid)
    clusters = {
        idx: {'psids': sorted(plids), 'median_gps_time': None}
        for idx, (_, plids) in enumerate(sorted(by_mod.items()))
    }
    return clusters, 'psid_mod_10000'


def _rank_normalize_pass_intensity(
    pts: np.ndarray,
    inten: np.ndarray,
    psids: np.ndarray,
    pass_clusters: dict[int, dict[str, Any]],
) -> np.ndarray:
    """Rank-normalize non-ground return intensity to [0, 1] per aircraft pass."""
    n = len(pts)
    pct = np.full(n, 0.5, dtype=np.float64)
    veg = pts[:, 3] != 2
    clustered_psids: list[int] = []
    for pm in pass_clusters.values():
        clustered_psids.extend(pm['psids'])
        mask = np.isin(psids, pm['psids']) & veg
        vals = inten[mask]
        if len(vals) < 10 or vals.max() <= vals.min():
            continue
        order = np.argsort(vals, kind='mergesort')
        ranks = np.empty(len(vals), dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, len(vals))
        pct[mask] = ranks
    unclustered = veg & ~np.isin(psids, clustered_psids)
    if unclustered.any() and inten[unclustered].max() > inten[unclustered].min():
        vals = inten[unclustered]
        order = np.argsort(vals, kind='mergesort')
        ranks = np.empty(len(vals), dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, len(vals))
        pct[unclustered] = ranks
    return pct


def _fit_line_6dof(ts_r: np.ndarray, P_r: np.ndarray, U_r: np.ndarray) -> dict[str, Any] | None:
    """Fit linear 6-DOF or fallback 3-DOF sensor trajectory from multi-return pulse rays."""
    n = len(ts_r)
    t_mean = float(np.mean(ts_r))
    dt = ts_r - t_mean
    dt_span = float(ts_r.max() - ts_r.min())

    if dt_span >= 0.35 and n >= 20:
        eye3 = np.eye(3)[None, :, :]
        M = eye3 - U_r[:, :, None] * U_r[:, None, :]
        A = np.concatenate([M, M * dt[:, None, None]], axis=2)
        b = np.einsum('nij,nj->ni', M, P_r)
        ATA = np.einsum('nki,nkj->ij', A, A) + 1e-9 * np.eye(6)
        ATb = np.einsum('nki,nk->i', A, b)
        sol = np.linalg.solve(ATA, ATb)
        S0, V = sol[:3], sol[3:]
        speed = float(np.linalg.norm(V))
        if 25.0 <= speed <= 150.0:
            S_t = S0 + np.outer(dt, V)
            vec = S_t - P_r
            dist_s = np.linalg.norm(vec, axis=1, keepdims=True)
            u_pred = vec / np.maximum(dist_s, 1e-9)
            ang = np.degrees(np.arccos(np.clip(np.sum(u_pred * U_r, axis=1), -1.0, 1.0)))
            inl = ang <= max(0.15, float(np.percentile(ang, 90)))
            if int(inl.sum()) >= 20:
                ATA2 = np.einsum('nki,nkj->ij', A[inl], A[inl]) + 1e-9 * np.eye(6)
                ATb2 = np.einsum('nki,nk->i', A[inl], b[inl])
                sol2 = np.linalg.solve(ATA2, ATb2)
                S0_2, V_2 = sol2[:3], sol2[3:]
                if 25.0 <= float(np.linalg.norm(V_2)) <= 150.0:
                    S0, V = S0_2, V_2
                    S_t = S0 + np.outer(dt, V)
                    vec = S_t - P_r
                    u_pred = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
                    ang = np.degrees(np.arccos(np.clip(np.sum(u_pred * U_r, axis=1), -1.0, 1.0)))
            med_ang = float(np.median(ang))
            if med_ang <= 0.15:
                return {
                    'mode': '6dof',
                    't_mean': t_mean,
                    'S0': S0,
                    'V': V,
                    'n_cal_rays': int(n),
                    'dt_span_s': round(dt_span, 3),
                    'speed_mps': round(float(np.linalg.norm(V)), 2),
                    'median_ang_err_deg': round(med_ang, 4),
                    'p95_ang_err_deg': round(float(np.percentile(ang, 95)), 4),
                    'transverse_err_50m_m': round(float(50.0 * math.tan(math.radians(med_ang))), 4),
                }

    if n >= 8:
        eye3 = np.eye(3)[None, :, :]
        M = eye3 - U_r[:, :, None] * U_r[:, None, :]
        ATA = np.einsum('kij->ij', M) + 1e-9 * np.eye(3)
        ATb = np.einsum('nij,nj->i', M, P_r)
        S0 = np.linalg.solve(ATA, ATb)
        vec = S0[None, :] - P_r
        u_pred = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
        ang = np.degrees(np.arccos(np.clip(np.sum(u_pred * U_r, axis=1), -1.0, 1.0)))
        med_ang = float(np.median(ang))
        return {
            'mode': '3dof_static',
            't_mean': t_mean,
            'S0': S0,
            'V': np.zeros(3, dtype=np.float64),
            'n_cal_rays': int(n),
            'dt_span_s': round(dt_span, 3),
            'speed_mps': 0.0,
            'median_ang_err_deg': round(med_ang, 4),
            'p95_ang_err_deg': round(float(np.percentile(ang, 95)), 4),
            'transverse_err_50m_m': round(float(50.0 * math.tan(math.radians(med_ang))), 4),
        }
    return None


def reconstruct_crop_rays(
    pts: np.ndarray,
    intensity: np.ndarray | None = None,
    withheld: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Solve trajectory-free 6-DOF per-pass pulse rays from raw point array `(N, >=8)`."""
    pts = np.asarray(pts, dtype=np.float64)
    n_in = len(pts)
    inten = np.zeros(n_in, dtype=np.float64) if intensity is None else np.asarray(intensity, dtype=np.float64)
    wh = np.zeros(n_in, dtype=bool) if withheld is None else np.asarray(withheld, dtype=bool)

    ok = ~np.isin(pts[:, 3], (7, 18)) & ~wh & np.isfinite(pts[:, :3]).all(axis=1)
    pts = pts[ok]
    inten = inten[ok]

    psids = pts[:, 6].astype(np.int64)
    gps = pts[:, 7]
    valid_t = np.isfinite(gps) & (gps != 0.0)
    pts = pts[valid_t]
    inten = inten[valid_t]
    psids = psids[valid_t]
    gps = gps[valid_t]
    if len(pts) == 0:
        return None

    pass_clusters, _ = cluster_flight_passes(psids, gps, np.ones(len(pts), dtype=bool), 30.0)
    pct = _rank_normalize_pass_intensity(pts, inten, psids, pass_clusters)

    psid_to_pass: dict[int, int] = {}
    for pid, pm in sorted(pass_clusters.items()):
        for ps in pm['psids']:
            psid_to_pass[int(ps)] = int(pid)
    pts_pass_idx = np.array([psid_to_pass.get(int(p), 0) for p in psids], dtype=np.int32)

    keys = np.rec.fromarrays([psids, gps], names='p,t')
    order = np.argsort(keys, kind='mergesort')
    sp = pts[order]
    s_inten_pct = pct[order]
    s_psid = psids[order]
    s_pass = pts_pass_idx[order]
    uniq, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
    n_pulses = len(uniq)

    ret_pulse_idx = np.repeat(np.arange(n_pulses, dtype=np.int32), counts)
    pulse_psid = s_psid[starts]
    pulse_pass_idx = s_pass[starts]
    pulse_gps = sp[starts, 7]

    z_max_p = np.maximum.reduceat(sp[:, 2], starts)
    z_min_p = np.minimum.reduceat(sp[:, 2], starts)
    bot_ord = np.lexsort((sp[:, 2], ret_pulse_idx))
    top_ord = np.lexsort((-sp[:, 2], ret_pulse_idx))
    p_bot_xyz = sp[bot_ord][starts, :3]
    p_top_xyz = sp[top_ord][starts, :3]
    dz_p = z_max_p - z_min_p
    multi_mask = (counts >= 2) & (dz_p >= 8.0)

    traj_by_psid: dict[int, dict[str, Any]] = {}
    unique_psids = [int(x) for x in np.unique(s_psid)]
    for ps in unique_psids:
        sel = multi_mask & (pulse_psid == ps)
        idx_sel = np.flatnonzero(sel)
        if len(idx_sel) < 12:
            continue
        diffs = p_top_xyz[idx_sel] - p_bot_xyz[idx_sel]
        lens = np.linalg.norm(diffs, axis=1)
        valid_l = lens >= 8.0
        if int(valid_l.sum()) >= 12:
            fit = _fit_line_6dof(
                pulse_gps[idx_sel[valid_l]],
                p_top_xyz[idx_sel[valid_l]],
                diffs[valid_l] / lens[valid_l, None],
            )
            if fit is not None:
                fit['psid'] = ps
                fit['pass_idx'] = psid_to_pass.get(ps, 0)
                traj_by_psid[ps] = fit

    missing_psids = [ps for ps in unique_psids if ps not in traj_by_psid]
    if missing_psids:
        for pid, pm in sorted(pass_clusters.items()):
            peer_fits = [traj_by_psid[p] for p in pm['psids'] if p in traj_by_psid]
            need = [p for p in pm['psids'] if p in missing_psids]
            if not need:
                continue
            if peer_fits:
                best_peer = min(peer_fits, key=lambda f: f['median_ang_err_deg'])
                for p in need:
                    cfit = dict(best_peer)
                    cfit['psid'] = int(p)
                    cfit['inherited_from_pass_peer'] = best_peer['psid']
                    traj_by_psid[int(p)] = cfit
            else:
                sel = multi_mask & np.isin(pulse_psid, pm['psids'])
                idx_sel = np.flatnonzero(sel)
                if len(idx_sel) >= 10:
                    diffs = p_top_xyz[idx_sel] - p_bot_xyz[idx_sel]
                    lens = np.linalg.norm(diffs, axis=1)
                    valid_l = lens >= 8.0
                    if int(valid_l.sum()) >= 10:
                        fit = _fit_line_6dof(
                            pulse_gps[idx_sel[valid_l]],
                            p_top_xyz[idx_sel[valid_l]],
                            diffs[valid_l] / lens[valid_l, None],
                        )
                        if fit is not None:
                            for p in need:
                                cfit = dict(fit)
                                cfit['psid'] = int(p)
                                cfit['pass_idx'] = int(pid)
                                traj_by_psid[int(p)] = cfit

    sensor_xyz = np.full((n_pulses, 3), np.nan, dtype=np.float64)
    calibrated_pulse = np.zeros(n_pulses, dtype=bool)
    for ps, fit in traj_by_psid.items():
        pmask = pulse_psid == ps
        if not pmask.any():
            continue
        dt = pulse_gps[pmask] - fit['t_mean']
        sensor_xyz[pmask] = fit['S0'][None, :] + np.outer(dt, fit['V'])
        calibrated_pulse[pmask] = True

    cal_idx = np.flatnonzero(calibrated_pulse)
    S_cal = sensor_xyz[cal_idx]
    Pbot_cal = p_bot_xyz[cal_idx]
    vec_dn = Pbot_cal - S_cal
    dz_dn = vec_dn[:, 2]
    good_ray = dz_dn < -100.0
    cal_idx = cal_idx[good_ray]
    S_cal = S_cal[good_ray]
    Pbot_cal = Pbot_cal[good_ray]
    vec_dn = vec_dn[good_ray]
    dz_dn = vec_dn[:, 2]

    ray_id_of_pulse = np.full(n_pulses, -1, dtype=np.int32)
    ray_id_of_pulse[cal_idx] = np.arange(len(cal_idx), dtype=np.int32)
    ret_ray_idx = ray_id_of_pulse[ret_pulse_idx]

    ret_num = sp[:, 5]
    num_ret = sp[:, 4]
    is_last_multi = (num_ret >= 2) & (ret_num == num_ret)
    is_single = (num_ret == 1) & (ret_num == 1)
    order_w = np.where(is_last_multi, 1.0, np.where(is_single, 0.75, 0.30))
    inten_w = 0.45 + 1.15 * np.clip(s_inten_pct - 0.30, 0.0, 0.70) / 0.70
    ret_wood_w = order_w * inten_w

    pass_summaries = [
        {
            'psid': int(ps),
            'pass_idx': int(fit['pass_idx']),
            'mode': fit['mode'],
            'n_cal_rays': int(fit['n_cal_rays']),
            'sensor_z_m': round(float(fit['S0'][2]), 1),
            'speed_mps': float(fit['speed_mps']),
            'median_ang_err_deg': float(fit['median_ang_err_deg']),
            'p95_ang_err_deg': float(fit['p95_ang_err_deg']),
            'transverse_err_50m_m': float(fit['transverse_err_50m_m']),
        }
        for ps, fit in sorted(traj_by_psid.items())
    ]

    return {
        'points': sp,
        'intensity_pct': s_inten_pct,
        'pass_idx_ret': s_pass,
        'wood_weight_ret': ret_wood_w,
        'ret_ray_idx': ret_ray_idx,
        'ray_sensor_xyz': S_cal,
        'ray_bot_xyz': Pbot_cal,
        'ray_dx_dz': vec_dn[:, 0] / dz_dn,
        'ray_dy_dz': vec_dn[:, 1] / dz_dn,
        'ray_top_z': z_max_p[cal_idx],
        'ray_bot_z': z_min_p[cal_idx],
        'ray_pass_idx': pulse_pass_idx[cal_idx],
        'n_total_pulses': int(n_pulses),
        'n_calibrated_rays': int(len(cal_idx)),
        'n_passes': int(len(pass_clusters)),
        'pass_trajectories': pass_summaries,
    }


def build_local_rotation(
    apex_xy: np.ndarray | tuple[float, float],
    upslope_unit_en: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(apex_xy_f64, R_uv)` rotating East-North into local fall-line `(u, v)` frame."""
    axy = np.asarray(apex_xy, dtype=np.float64)[:2]
    if upslope_unit_en is None or float(np.linalg.norm(upslope_unit_en[:2])) < 1e-6:
        u_vec = np.array([1.0, 0.0], dtype=np.float64)
    else:
        u_vec = np.asarray(upslope_unit_en, dtype=np.float64)[:2]
        u_vec = u_vec / max(float(np.linalg.norm(u_vec)), 1e-9)
    v_vec = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)
    R_uv = np.column_stack((u_vec, v_vec))
    return axy, R_uv


def compute_return_absorption(sp: np.ndarray, pts_non_gnd: np.ndarray) -> np.ndarray:
    """Physical partial pulse absorption weight `pts_absorb` in (0, 1] per return."""
    num_ret = np.maximum(1.0, sp[:, 4].astype(np.float64))
    ret_num = np.clip(sp[:, 5].astype(np.float64), 1.0, num_ret)
    rem = np.maximum(1.0, num_ret - ret_num + 1.0)
    absorb = np.where(pts_non_gnd, 1.0 / rem, 0.0)
    return np.ascontiguousarray(absorb, dtype=np.float64)


def compress_pass_buckets(
    pts_pass: np.ndarray,
    ray_pass: np.ndarray,
    max_buckets: int = 8,
) -> tuple[int, dict[int, int], np.ndarray, np.ndarray]:
    """Map integer pass IDs into compact `[0..P-1]` LOPO buckets."""
    uniq_p = sorted({int(x) for x in np.unique(pts_pass).tolist()} | {int(x) for x in np.unique(ray_pass).tolist()})
    if len(uniq_p) < 2:
        p2b = {p: 0 for p in uniq_p}
        return 1, p2b, np.zeros(len(pts_pass), dtype=np.int32), np.zeros(len(ray_pass), dtype=np.int32)
    P = min(len(uniq_p), max(2, int(max_buckets)))
    p2b = {p: (i % P) for i, p in enumerate(uniq_p)}
    max_id = max(max(uniq_p), 0) + 1
    lut = np.zeros(max_id, dtype=np.int32)
    for p, b in p2b.items():
        if p >= 0:
            lut[p] = b
    pts_b = np.where(pts_pass >= 0, lut[np.clip(pts_pass, 0, max_id - 1)], 0).astype(np.int32)
    ray_b = np.where(ray_pass >= 0, lut[np.clip(ray_pass, 0, max_id - 1)], 0).astype(np.int32)
    return P, p2b, pts_b, ray_b


def _conical_2x2_weights(fu: float, fv: float, dxy: float, inv_2sig2: float, nu: int, nv: int):
    iu0 = int(math.floor(fu))
    iv0 = int(math.floor(fv))
    ws = []
    coords = []
    wsum = 0.0
    for aa in (0, 1):
        iua = iu0 + aa
        if iua < 0 or iua >= nu:
            continue
        dux = (fu - iua) * dxy
        for bb in (0, 1):
            ivb = iv0 + bb
            if ivb < 0 or ivb >= nv:
                continue
            dvy = (fv - ivb) * dxy
            gw = math.exp(-(dux * dux + dvy * dvy) * inv_2sig2)
            ws.append(gw)
            coords.append((iua, ivb))
            wsum += gw
    return coords, ws, wsum


def _march_conical_bl_numpy(
    n_pts: int, n_rays: int, nz: int, nu: int, nv: int, P: int,
    half_xy_m: float, dxy: float, dz: float, z0: float, apex_z: float, ray_z_top: float,
    beam_sigma_m: float,
    pts_uv: np.ndarray, pts_z: np.ndarray, pts_non_gnd: np.ndarray,
    pts_wood_w: np.ndarray, pts_absorb: np.ndarray, pts_pass: np.ndarray,
    pts_bucket: np.ndarray, ret_ray_idx: np.ndarray,
    su: np.ndarray, sv: np.ndarray, sz: np.ndarray,
    du_dz: np.ndarray, dv_dz: np.ndarray, z_bot: np.ndarray,
    ray_pass: np.ndarray, ray_bucket: np.ndarray,
    include_pass_bl: bool,
):
    """Exact pure-NumPy reference implementation of `c_march_conical_bl_v11`."""
    dxy_inv = 1.0 / dxy
    half_dz = 0.5 * dz
    use_cone = beam_sigma_m > 1e-6
    inv_2sig2 = 0.5 / (beam_sigma_m * beam_sigma_m) if use_cone else 0.0

    n_free = np.zeros((nz, nu, nv), dtype=np.int32)
    free_pm = np.zeros((nz, nu, nv), dtype=np.uint32)
    n_hit = np.zeros((nz, nu, nv), dtype=np.int32)
    hit_wood = np.zeros((nz, nu, nv), dtype=np.float64)
    hit_pm = np.zeros((nz, nu, nv), dtype=np.uint32)
    L_free = np.zeros((nz, nu, nv), dtype=np.float64)
    A_hit = np.zeros((nz, nu, nv), dtype=np.float64)
    if P >= 2:
        n_free_p = np.zeros((P, nz, nu, nv), dtype=np.int32)
        n_hit_p = np.zeros((P, nz, nu, nv), dtype=np.int32)
        hit_pm_p = np.zeros((P, nz, nu, nv), dtype=np.uint32)
        L_free_p = np.zeros((P, nz, nu, nv), dtype=np.float64) if include_pass_bl else None
        A_hit_p = np.zeros((P, nz, nu, nv), dtype=np.float64) if include_pass_bl else None
    else:
        n_free_p = L_free_p = n_hit_p = A_hit_p = hit_pm_p = None

    ray_pts_map: list[list[int]] = [[] for _ in range(max(n_rays, 0))]
    for i in range(n_pts):
        r = int(ret_ray_idx[i])
        if 0 <= r < n_rays:
            ray_pts_map[r].append(i)
        elif pts_non_gnd[i]:
            pz = float(pts_z[i])
            iz = int(math.floor((pz - z0) / dz))
            if 0 <= iz < nz and (z0 + (iz + 0.5) * dz) <= ray_z_top:
                fu = (float(pts_uv[i, 0]) + half_xy_m) * dxy_inv
                fv = (float(pts_uv[i, 1]) + half_xy_m) * dxy_inv
                iun, ivn = int(round(fu)), int(round(fv))
                if 0 <= iun < nu and 0 <= ivn < nv:
                    pb = np.uint32(1 << max(0, min(30, int(pts_pass[i]))))
                    n_hit[iz, iun, ivn] += 1
                    hit_wood[iz, iun, ivn] += float(pts_wood_w[i])
                    hit_pm[iz, iun, ivn] |= pb
                    bk = int(pts_bucket[i])
                    if P >= 2 and 0 <= bk < P:
                        n_hit_p[bk, iz, iun, ivn] += 1
                        hit_pm_p[bk, iz, iun, ivn] |= pb
                    if not use_cone:
                        A_hit[iz, iun, ivn] += float(pts_absorb[i])
                        if A_hit_p is not None and 0 <= bk < P:
                            A_hit_p[bk, iz, iun, ivn] += float(pts_absorb[i])
                    else:
                        coords, ws, wsum = _conical_2x2_weights(fu, fv, dxy, inv_2sig2, nu, nv)
                        if wsum > 0.0:
                            for (iua, ivb), gw in zip(coords, ws):
                                dA = float(pts_absorb[i]) * (gw / wsum)
                                A_hit[iz, iua, ivb] += dA
                                if A_hit_p is not None and 0 <= bk < P:
                                    A_hit_p[bk, iz, iua, ivb] += dA

    for r in range(n_rays):
        dedup: dict[tuple[int, int, int], list[Any]] = {}
        overflow: list[tuple[int, int, int, float, float, int]] = []
        for i in ray_pts_map[r]:
            if not pts_non_gnd[i]:
                continue
            pz = float(pts_z[i])
            iz = int(math.floor((pz - z0) / dz))
            if iz < 0 or iz >= nz or (z0 + (iz + 0.5) * dz) > ray_z_top:
                continue
            fu = (float(pts_uv[i, 0]) + half_xy_m) * dxy_inv
            fv = (float(pts_uv[i, 1]) + half_xy_m) * dxy_inv
            iu, iv = int(round(fu)), int(round(fv))
            if not (0 <= iu < nu and 0 <= iv < nv):
                continue
            ww = float(pts_wood_w[i])
            aa = float(pts_absorb[i])
            pb = 1 << max(0, min(30, int(pts_pass[i])))
            bk = int(pts_bucket[i])
            key = (iz, iu, iv)
            if key in dedup:
                rec = dedup[key]
                if ww > rec[0]:
                    rec[0] = ww
                if aa > rec[1]:
                    rec[1] = aa
                    rec[4] = fu
                    rec[5] = fv
                rec[2] |= pb
            elif len(dedup) < 64:
                dedup[key] = [ww, aa, pb, bk, fu, fv]
            else:
                overflow.append((iz, iu, iv, ww, aa, pb))

        for (iz, iu, iv), rec in dedup.items():
            ww, aa, pb, bk, fu, fv = rec
            n_hit[iz, iu, iv] += 1
            hit_wood[iz, iu, iv] += ww
            hit_pm[iz, iu, iv] |= np.uint32(pb)
            if P >= 2 and 0 <= bk < P:
                n_hit_p[bk, iz, iu, iv] += 1
                hit_pm_p[bk, iz, iu, iv] |= np.uint32(pb)
            if not use_cone:
                A_hit[iz, iu, iv] += aa
                if A_hit_p is not None and 0 <= bk < P:
                    A_hit_p[bk, iz, iu, iv] += aa
            else:
                coords, ws, wsum = _conical_2x2_weights(fu, fv, dxy, inv_2sig2, nu, nv)
                if wsum > 0.0:
                    for (iua, ivb), gw in zip(coords, ws):
                        dA = aa * (gw / wsum)
                        A_hit[iz, iua, ivb] += dA
                        if A_hit_p is not None and 0 <= bk < P:
                            A_hit_p[bk, iz, iua, ivb] += dA
                else:
                    A_hit[iz, iu, iv] += aa
                    if A_hit_p is not None and 0 <= bk < P:
                        A_hit_p[bk, iz, iu, iv] += aa
        for iz, iu, iv, ww, aa, pb in overflow:
            n_hit[iz, iu, iv] += 1
            hit_wood[iz, iu, iv] += ww
            hit_pm[iz, iu, iv] |= np.uint32(pb)
            A_hit[iz, iu, iv] += aa

    box_lim = half_xy_m + 2.0 * dxy
    ds_perm = np.sqrt(1.0 + du_dz * du_dz + dv_dz * dv_dz)
    ds_slice = ds_perm * dz
    z_lo_r = np.maximum(z_bot - 0.65, z0)
    z_hi_r = max(z0, ray_z_top)
    u_a = su + (z_lo_r - sz) * du_dz
    u_b = su + (z_hi_r - sz) * du_dz
    v_a = sv + (z_lo_r - sz) * dv_dz
    v_b = sv + (z_hi_r - sz) * dv_dz
    act_rays = np.flatnonzero(
        (np.maximum(u_a, u_b) >= -box_lim)
        & (np.minimum(u_a, u_b) <= box_lim)
        & (np.maximum(v_a, v_b) >= -box_lim)
        & (np.minimum(v_a, v_b) <= box_lim)
    )

    slice_pts_iz = np.clip(np.floor((pts_z - z0) / dz).astype(np.int32), 0, nz)
    slice_lists: list[list[int]] = [[] for _ in range(nz + 1)]
    for i, s_iz in enumerate(slice_pts_iz):
        slice_lists[int(s_iz)].append(i)

    iz_top_free = max(-1, min(nz - 1, int(math.floor((ray_z_top - (z0 + half_dz)) / dz))))
    for iz in range(iz_top_free + 1):
        zk = z0 + (iz + 0.5) * dz
        if zk > ray_z_top:
            break
        jz_lo = max(0, min(nz, int(math.floor((zk - 0.75 - z0) / dz))))
        jz_hi = max(0, min(nz, int(math.floor((zk + 0.75 - z0) / dz))))
        blk = set()
        for jz in range(jz_lo, jz_hi + 1):
            for i in slice_lists[jz]:
                if zk - 0.75 <= pts_z[i] <= zk + 0.75:
                    rr = int(ret_ray_idx[i])
                    if 0 <= rr < n_rays:
                        blk.add(rr)
        zb_lim = zk - 0.65
        for r in act_rays:
            ri = int(r)
            if z_bot[ri] > zb_lim or ri in blk:
                continue
            dz_rel = zk - float(sz[ri])
            fu = (float(su[ri]) + dz_rel * float(du_dz[ri]) + half_xy_m) * dxy_inv
            fv = (float(sv[ri]) + dz_rel * float(dv_dz[ri]) + half_xy_m) * dxy_inv
            iun, ivn = int(round(fu)), int(round(fv))
            rpb = np.uint32(1 << max(0, min(30, int(ray_pass[ri]))))
            rbk = int(ray_bucket[ri]) if P >= 2 else -1
            if 0 <= iun < nu and 0 <= ivn < nv:
                n_free[iz, iun, ivn] += 1
                free_pm[iz, iun, ivn] |= rpb
                if P >= 2 and 0 <= rbk < P:
                    n_free_p[rbk, iz, iun, ivn] += 1
            if not use_cone:
                if 0 <= iun < nu and 0 <= ivn < nv:
                    dL = float(ds_slice[ri])
                    L_free[iz, iun, ivn] += dL
                    if L_free_p is not None and 0 <= rbk < P:
                        L_free_p[rbk, iz, iun, ivn] += dL
            else:
                coords, ws, wsum = _conical_2x2_weights(fu, fv, dxy, inv_2sig2, nu, nv)
                if wsum > 0.0:
                    dsr = float(ds_slice[ri])
                    for (iua, ivb), gw in zip(coords, ws):
                        dL = dsr * (gw / wsum)
                        L_free[iz, iua, ivb] += dL
                        if L_free_p is not None and 0 <= rbk < P:
                            L_free_p[rbk, iz, iua, ivb] += dL

    dz_inv = 1.0 / dz
    p_abs = np.clip(A_hit / (L_free * dz_inv + A_hit + 1.0), 0.0, 0.98)
    sigma_bl = (-np.log(1.0 - p_abs) * dz_inv).astype(np.float32)

    z_ceil = min(z0 + nz * dz, apex_z + 1.0)
    T_pt = np.ones(n_pts, dtype=np.float64)
    ray_tau = np.zeros(max(n_rays, 1), dtype=np.float64)
    col_tau = np.zeros((nu, nv), dtype=np.float64)
    iz_ceil = max(-1, min(nz - 1, int(math.floor((z_ceil - z0) / dz))))

    for iz in range(iz_ceil, -1, -1):
        z_s0 = z0 + iz * dz
        z_s1 = z_s0 + dz
        top = min(z_s1, z_ceil)
        d_z_full = top - z_s0
        if d_z_full <= 0.0:
            continue
        sig_sl = sigma_bl[iz]
        for i in slice_lists[iz]:
            pz = float(pts_z[i])
            if pz < z_s0 or pz >= z_s1:
                continue
            d_z = top - pz
            r = int(ret_ray_idx[i])
            tau = float(ray_tau[r]) if 0 <= r < n_rays else 0.0
            if 0 <= r < n_rays:
                if d_z > 0.0:
                    dz_rel = 0.5 * (top + pz) - float(sz[r])
                    iu = int(round((float(su[r]) + dz_rel * float(du_dz[r]) + half_xy_m) * dxy_inv))
                    iv = int(round((float(sv[r]) + dz_rel * float(dv_dz[r]) + half_xy_m) * dxy_inv))
                    if 0 <= iu < nu and 0 <= iv < nv:
                        tau += float(sig_sl[iu, iv]) * float(ds_perm[r]) * d_z
            else:
                iu = int(round((float(pts_uv[i, 0]) + half_xy_m) * dxy_inv))
                iv = int(round((float(pts_uv[i, 1]) + half_xy_m) * dxy_inv))
                if 0 <= iu < nu and 0 <= iv < nv:
                    tau = float(col_tau[iu, iv])
                    if d_z > 0.0:
                        tau += float(sig_sl[iu, iv]) * d_z
            T_pt[i] = max(1e-4, min(1.0, math.exp(-tau)))

        z_mid_full = 0.5 * (top + z_s0)
        for r in act_rays:
            ri = int(r)
            if z_bot[ri] > z_s1:
                continue
            dz_rel = z_mid_full - float(sz[ri])
            iu = int(round((float(su[ri]) + dz_rel * float(du_dz[ri]) + half_xy_m) * dxy_inv))
            iv = int(round((float(sv[ri]) + dz_rel * float(dv_dz[ri]) + half_xy_m) * dxy_inv))
            if 0 <= iu < nu and 0 <= iv < nv:
                ray_tau[ri] += float(sig_sl[iu, iv]) * float(ds_perm[ri]) * d_z_full
        col_tau += sig_sl.astype(np.float64) * d_z_full

    for i in slice_lists[0]:
        if pts_z[i] < z0:
            r = int(ret_ray_idx[i])
            tau = float(ray_tau[r]) if 0 <= r < n_rays else 0.0
            if r < 0 or r >= n_rays:
                iu = int(round((float(pts_uv[i, 0]) + half_xy_m) * dxy_inv))
                iv = int(round((float(pts_uv[i, 1]) + half_xy_m) * dxy_inv))
                if 0 <= iu < nu and 0 <= iv < nv:
                    tau = float(col_tau[iu, iv])
            T_pt[i] = max(1e-4, min(1.0, math.exp(-tau)))

    return (
        n_free, free_pm, n_hit, hit_wood, hit_pm, L_free, A_hit, sigma_bl, T_pt,
        n_free_p, L_free_p, n_hit_p, A_hit_p, hit_pm_p,
    )


def march_conical_beer_lambert(
    n_pts: int, n_rays: int, nz: int, nu: int, nv: int, P: int,
    half_xy_m: float, dxy: float, dz: float, z0: float, apex_z: float, ray_z_top: float,
    beam_sigma_m: float,
    pts_uv: np.ndarray, pts_z: np.ndarray, pts_non_gnd: np.ndarray,
    pts_wood_w: np.ndarray, pts_absorb: np.ndarray, pts_pass: np.ndarray,
    pts_bucket: np.ndarray, ret_ray_idx: np.ndarray,
    su: np.ndarray, sv: np.ndarray, sz: np.ndarray,
    du_dz: np.ndarray, dv_dz: np.ndarray, z_bot: np.ndarray,
    ray_pass: np.ndarray, ray_bucket: np.ndarray,
    *,
    use_c99: bool = True,
    include_pass_bl: bool = True,
):
    """Run conical beam-frustum Beer-Lambert ray marching via C99 (`c_march_conical_bl_v11`) or NumPy."""
    if not use_c99:
        return _march_conical_bl_numpy(
            n_pts, n_rays, nz, nu, nv, P,
            float(half_xy_m), float(dxy), float(dz), float(z0), float(apex_z), float(ray_z_top),
            float(beam_sigma_m),
            pts_uv, pts_z, pts_non_gnd, pts_wood_w, pts_absorb, pts_pass, pts_bucket, ret_ray_idx,
            su[:n_rays], sv[:n_rays], sz[:n_rays], du_dz[:n_rays], dv_dz[:n_rays], z_bot[:n_rays],
            ray_pass[:n_rays], ray_bucket[:n_rays], include_pass_bl,
        )

    lib = _load_v11_kernels()
    n_free = np.empty((nz, nu, nv), dtype=np.int32)
    free_pm = np.empty((nz, nu, nv), dtype=np.uint32)
    n_hit = np.empty((nz, nu, nv), dtype=np.int32)
    hit_wood = np.empty((nz, nu, nv), dtype=np.float64)
    hit_pm = np.empty((nz, nu, nv), dtype=np.uint32)
    L_free = np.empty((nz, nu, nv), dtype=np.float64)
    A_hit = np.empty((nz, nu, nv), dtype=np.float64)
    sigma_bl = np.empty((nz, nu, nv), dtype=np.float32)
    T_pt = np.empty(max(n_pts, 1), dtype=np.float64)

    if P >= 2:
        n_free_p = np.empty((P, nz, nu, nv), dtype=np.int32)
        n_hit_p = np.empty((P, nz, nu, nv), dtype=np.int32)
        hit_pm_p = np.empty((P, nz, nu, nv), dtype=np.uint32)
        L_free_p = np.empty((P, nz, nu, nv), dtype=np.float64) if include_pass_bl else None
        A_hit_p = np.empty((P, nz, nu, nv), dtype=np.float64) if include_pass_bl else None
    else:
        n_free_p = L_free_p = n_hit_p = A_hit_p = hit_pm_p = None

    dum = np.empty(1, dtype=np.float64)
    dum_i = np.empty(1, dtype=np.int32)
    dum_u = np.empty(1, dtype=np.uint8)
    rc = lib.c_march_conical_bl_v11(
        n_pts, n_rays, nz, nu, nv, P,
        float(half_xy_m), float(dxy), float(dz), float(z0), float(apex_z), float(ray_z_top),
        float(beam_sigma_m),
        pts_uv.ctypes.data if n_pts else dum.ctypes.data,
        pts_z.ctypes.data if n_pts else dum.ctypes.data,
        pts_non_gnd.ctypes.data if n_pts else dum_u.ctypes.data,
        pts_wood_w.ctypes.data if n_pts else dum.ctypes.data,
        pts_absorb.ctypes.data if n_pts else dum.ctypes.data,
        pts_pass.ctypes.data if n_pts else dum_i.ctypes.data,
        pts_bucket.ctypes.data if n_pts else dum_i.ctypes.data,
        ret_ray_idx.ctypes.data if n_pts else dum_i.ctypes.data,
        su.ctypes.data if n_rays else dum.ctypes.data,
        sv.ctypes.data if n_rays else dum.ctypes.data,
        sz.ctypes.data if n_rays else dum.ctypes.data,
        du_dz.ctypes.data if n_rays else dum.ctypes.data,
        dv_dz.ctypes.data if n_rays else dum.ctypes.data,
        z_bot.ctypes.data if n_rays else dum.ctypes.data,
        ray_pass.ctypes.data if n_rays else dum_i.ctypes.data,
        ray_bucket.ctypes.data if n_rays else dum_i.ctypes.data,
        n_free.ctypes.data, free_pm.ctypes.data,
        n_hit.ctypes.data, hit_wood.ctypes.data, hit_pm.ctypes.data,
        L_free.ctypes.data, A_hit.ctypes.data, sigma_bl.ctypes.data,
        T_pt.ctypes.data,
        n_free_p.ctypes.data if n_free_p is not None else 0,
        L_free_p.ctypes.data if L_free_p is not None else 0,
        n_hit_p.ctypes.data if n_hit_p is not None else 0,
        A_hit_p.ctypes.data if A_hit_p is not None else 0,
        hit_pm_p.ctypes.data if hit_pm_p is not None else 0,
    )
    if rc != 0:
        raise RuntimeError(f'c_march_conical_bl_v11 returned {rc}')
    return (
        n_free, free_pm, n_hit, hit_wood, hit_pm, L_free, A_hit, sigma_bl, T_pt[:n_pts],
        n_free_p, L_free_p, n_hit_p, A_hit_p, hit_pm_p,
    )


def bin_geom_wood(
    uv_pts: np.ndarray,
    z_pts: np.ndarray,
    w_eff: np.ndarray,
    ret_ray_idx: np.ndarray,
    ret_bucket: np.ndarray | None,
    n_rays: int,
    vol: dict[str, Any],
    P: int,
    *,
    use_c99: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bin point wood evidence into `(nz, nu, nv)` + optional `(P, nz, nu, nv)` with pulse dedup."""
    nz = len(vol['z_centers'])
    nu, nv = len(vol['u_centers']), len(vol['v_centers'])
    dxy, dz = float(vol['dxy']), float(vol['dz'])
    half_xy_m = float(vol['half_xy_m'])
    z0 = float(vol['z_edges'][0])
    n_pts = len(z_pts)
    if n_pts == 0:
        out = np.zeros((nz, nu, nv), dtype=np.float64)
        out_p = np.zeros((P, nz, nu, nv), dtype=np.float64) if P >= 2 else None
        return out, out_p

    if use_c99:
        uv_c = np.ascontiguousarray(uv_pts, dtype=np.float64)
        z_c = np.ascontiguousarray(z_pts, dtype=np.float64)
        w_c = np.ascontiguousarray(w_eff, dtype=np.float64)
        rr_c = np.ascontiguousarray(ret_ray_idx, dtype=np.int32)
        rb_c = (
            np.ascontiguousarray(ret_bucket, dtype=np.int32)
            if (P >= 2 and ret_bucket is not None)
            else np.empty(1, dtype=np.int32)
        )
        out = np.empty((nz, nu, nv), dtype=np.float64)
        out_p = np.empty((P, nz, nu, nv), dtype=np.float64) if P >= 2 else None
        rc = _load_v11_kernels().c_bin_geom_wood_v10(
            n_pts, max(0, int(n_rays)), nz, nu, nv, P if out_p is not None else 0,
            half_xy_m, dxy, dz, z0,
            uv_c.ctypes.data, z_c.ctypes.data, w_c.ctypes.data,
            rr_c.ctypes.data, rb_c.ctypes.data,
            out.ctypes.data, out_p.ctypes.data if out_p is not None else 0,
        )
        if rc != 0:
            raise RuntimeError(f'c_bin_geom_wood_v10 returned {rc}')
        return out, out_p

    out = np.zeros((nz, nu, nv), dtype=np.float64)
    out_p = np.zeros((P, nz, nu, nv), dtype=np.float64) if P >= 2 else None
    iz = np.floor((z_pts - z0) / dz).astype(np.int32)
    iu = np.rint((uv_pts[:, 0] + half_xy_m) / dxy).astype(np.int32)
    iv = np.rint((uv_pts[:, 1] + half_xy_m) / dxy).astype(np.int32)
    ok = (iz >= 0) & (iz < nz) & (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    seen: dict[int, dict[tuple[int, int, int], list[Any]]] = defaultdict(dict)
    for i in np.flatnonzero(ok):
        r = int(ret_ray_idx[i])
        key = (int(iz[i]), int(iu[i]), int(iv[i]))
        w = float(w_eff[i])
        b = int(ret_bucket[i]) if (out_p is not None and ret_bucket is not None) else 0
        if 0 <= r < n_rays:
            cur = seen[r].get(key)
            if cur is None or w > cur[0]:
                seen[r][key] = [w, b]
        else:
            out[key] += w
            if out_p is not None and 0 <= b < P:
                out_p[(b, *key)] += w
    for d in seen.values():
        for key, (w, b) in d.items():
            out[key] += w
            if out_p is not None and 0 <= b < P:
                out_p[(b, *key)] += w
    return out, out_p


def build_llr_volume(
    vol: dict[str, Any],
    geom_wood: np.ndarray,
    raw_wood: np.ndarray,
    stem_zone: np.ndarray,
    owner_mask: np.ndarray,
    nbr_core: np.ndarray,
    oblique_mult: np.ndarray,
    llr_radial: np.ndarray,
    nbr_pen_val: float,
    *,
    use_bl: bool = True,
    exclude_p: int = -1,
    P: int = 1,
    llr_dl_target: np.ndarray | None = None,
    llr_als_stem: np.ndarray | None = None,
    pass_vols: dict[str, Any] | None = None,
    geom_wood_p: np.ndarray | None = None,
    raw_wood_p: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble full 3D voxel log-likelihood-ratio field via C99 kernel."""
    nz = len(vol['z_centers'])
    nu = len(vol['u_centers'])
    nv = len(vol['v_centers'])
    dz = float(vol['dz'])

    nf = np.ascontiguousarray(vol['n_free'], dtype=np.int32)
    nh = np.ascontiguousarray(vol['n_hit'], dtype=np.int32)
    lf = np.ascontiguousarray(vol['L_free'], dtype=np.float64)
    ah = np.ascontiguousarray(vol['A_hit'], dtype=np.float64)
    sig = np.ascontiguousarray(vol['sigma_bl'], dtype=np.float32)
    gw = np.ascontiguousarray(geom_wood, dtype=np.float64)
    rw = np.ascontiguousarray(raw_wood, dtype=np.float64)
    hpm = np.ascontiguousarray(vol['hit_pass_mask'], dtype=np.uint32)
    obl = np.ascontiguousarray(oblique_mult, dtype=np.float64)
    own = np.ascontiguousarray(owner_mask, dtype=np.float64)
    nbr = np.ascontiguousarray(nbr_core, dtype=np.uint8)
    stz = np.ascontiguousarray(stem_zone, dtype=np.uint8)
    rad = np.ascontiguousarray(llr_radial, dtype=np.float64)
    dl_ptr = 0
    if llr_dl_target is not None:
        dl_c = np.ascontiguousarray(llr_dl_target, dtype=np.float64)
        dl_ptr = dl_c.ctypes.data
    als_ptr = 0
    if llr_als_stem is not None:
        als_c = np.ascontiguousarray(llr_als_stem, dtype=np.float64)
        als_ptr = als_c.ctypes.data

    nfp_ptr = nhp_ptr = lfp_ptr = ahp_ptr = gwp_ptr = rwp_ptr = hpmp_ptr = 0
    if pass_vols is not None and P >= 2 and exclude_p >= 0:
        if pass_vols.get('n_free_p') is not None:
            nfp_c = np.ascontiguousarray(pass_vols['n_free_p'], dtype=np.int32)
            nfp_ptr = nfp_c.ctypes.data
        if pass_vols.get('n_hit_p') is not None:
            nhp_c = np.ascontiguousarray(pass_vols['n_hit_p'], dtype=np.int32)
            nhp_ptr = nhp_c.ctypes.data
        if pass_vols.get('L_free_p') is not None:
            lfp_c = np.ascontiguousarray(pass_vols['L_free_p'], dtype=np.float64)
            lfp_ptr = lfp_c.ctypes.data
        if pass_vols.get('A_hit_p') is not None:
            ahp_c = np.ascontiguousarray(pass_vols['A_hit_p'], dtype=np.float64)
            ahp_ptr = ahp_c.ctypes.data
        if geom_wood_p is not None:
            gwp_c = np.ascontiguousarray(geom_wood_p, dtype=np.float64)
            gwp_ptr = gwp_c.ctypes.data
        if raw_wood_p is not None:
            rwp_c = np.ascontiguousarray(raw_wood_p, dtype=np.float64)
            rwp_ptr = rwp_c.ctypes.data
        if pass_vols.get('hit_pm_p') is not None:
            hpmp_c = np.ascontiguousarray(pass_vols['hit_pm_p'], dtype=np.uint32)
            hpmp_ptr = hpmp_c.ctypes.data

    out_llr = np.empty((nz, nu, nv), dtype=np.float64)
    rc = _load_v11_kernels().c_build_llr_volume_v10(
        nz, nu, nv, int(P), int(exclude_p), 1 if use_bl else 0, dz, float(nbr_pen_val),
        nf.ctypes.data, nh.ctypes.data, lf.ctypes.data, ah.ctypes.data,
        sig.ctypes.data, gw.ctypes.data, rw.ctypes.data, hpm.ctypes.data, obl.ctypes.data,
        own.ctypes.data, 1 if own.ndim == 3 else 0,
        nbr.ctypes.data, 1 if nbr.ndim == 3 else 0,
        stz.ctypes.data, rad.ctypes.data, dl_ptr, als_ptr,
        nfp_ptr, nhp_ptr, lfp_ptr, ahp_ptr, gwp_ptr, rwp_ptr, hpmp_ptr,
        out_llr.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f'c_build_llr_volume_v10 returned {rc}')
    return out_llr


def stage1_screen(
    llr_act: np.ndarray,
    zc_act: np.ndarray,
    cand_u: np.ndarray,
    cand_v: np.ndarray,
    cand_h: np.ndarray,
    cand_gz: np.ndarray,
    cand_prior: np.ndarray,
    apex_z: float,
    u0: float,
    v0: float,
    dxy: float,
    z_stem_top: float,
    *,
    use_length_norm: bool = True,
    alpha_ln: float = 0.55,
    n_stem_ref: float = 20.0,
    n_floor: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run C99 Stage-1 straight/bowed spline screening across all candidate roots."""
    nz_act, nu, nv = llr_act.shape
    n_cand = len(cand_u)
    llr_c = np.ascontiguousarray(llr_act, dtype=np.float64)
    zc_c = np.ascontiguousarray(zc_act, dtype=np.float64)
    cu_c = np.ascontiguousarray(cand_u, dtype=np.float64)
    cv_c = np.ascontiguousarray(cand_v, dtype=np.float64)
    ch_c = np.ascontiguousarray(cand_h, dtype=np.float64)
    gz_c = np.ascontiguousarray(cand_gz, dtype=np.float64)
    pr_c = np.ascontiguousarray(cand_prior, dtype=np.float64)
    out_tot = np.empty(n_cand, dtype=np.float64)
    out_a1u = np.empty(n_cand, dtype=np.float64)
    out_a1v = np.empty(n_cand, dtype=np.float64)
    if n_cand > 0:
        _load_v11_kernels().c_stage1_screen_v10(
            nz_act, nu, nv, n_cand,
            float(apex_z), float(u0), float(v0), float(dxy), float(z_stem_top),
            1 if use_length_norm else 0, float(alpha_ln), float(n_stem_ref), float(n_floor),
            llr_c.ctypes.data, zc_c.ctypes.data,
            cu_c.ctypes.data, cv_c.ctypes.data, ch_c.ctypes.data, gz_c.ctypes.data, pr_c.ctypes.data,
            out_tot.ctypes.data, out_a1u.ctypes.data, out_a1v.ctypes.data,
        )
    return out_tot, out_a1u, out_a1v


def corridor_viterbi_batch(
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    layer_scores: np.ndarray,
    layer_mild_neg: np.ndarray,
    layer_mids: np.ndarray,
    layer_dz: np.ndarray,
    layer_slices: np.ndarray,
    m_stop_k: np.ndarray,
    cand_iu: np.ndarray,
    cand_iv: np.ndarray,
    cand_prior: np.ndarray,
    iu_ref: np.ndarray,
    iv_ref: np.ndarray,
    dxy: float,
    z_stem_top: float,
    *,
    use_length_norm: bool = True,
    alpha_ln: float = 0.55,
    n_stem_ref: float = 20.0,
    n_floor: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run C99 7x7 Viterbi DP corridor search across top-K root candidates."""
    K, stride_m = iu_ref.shape
    max_m = stride_m - 1
    n_layers, nu, nv = layer_scores.shape
    out_scores = np.empty(K, dtype=np.float64)
    u_paths = np.empty((K, stride_m), dtype=np.float64)
    v_paths = np.empty((K, stride_m), dtype=np.float64)
    valid_steps = np.empty((K, stride_m), dtype=np.uint8)
    if K > 0:
        uv_c = np.ascontiguousarray(u_vec, dtype=np.float64)
        vv_c = np.ascontiguousarray(v_vec, dtype=np.float64)
        ls_c = np.ascontiguousarray(layer_scores, dtype=np.float64)
        lm_c = np.ascontiguousarray(layer_mild_neg, dtype=np.float64)
        lmid_c = np.ascontiguousarray(layer_mids, dtype=np.float64)
        ldz_c = np.ascontiguousarray(layer_dz, dtype=np.float64)
        lsl_c = np.ascontiguousarray(layer_slices, dtype=np.float64)
        ms_c = np.ascontiguousarray(m_stop_k, dtype=np.int32)
        ciu_c = np.ascontiguousarray(cand_iu, dtype=np.int32)
        civ_c = np.ascontiguousarray(cand_iv, dtype=np.int32)
        pr_c = np.ascontiguousarray(cand_prior, dtype=np.float64)
        iur_c = np.ascontiguousarray(iu_ref, dtype=np.int32)
        ivr_c = np.ascontiguousarray(iv_ref, dtype=np.int32)
        _load_v11_kernels().c_corridor_viterbi_v10(
            K, n_layers, max_m, nu, nv, float(dxy), float(z_stem_top),
            1 if use_length_norm else 0, float(alpha_ln), float(n_stem_ref), float(n_floor),
            uv_c.ctypes.data, vv_c.ctypes.data,
            ls_c.ctypes.data, lm_c.ctypes.data, lmid_c.ctypes.data, ldz_c.ctypes.data, lsl_c.ctypes.data,
            ms_c.ctypes.data, ciu_c.ctypes.data, civ_c.ctypes.data, pr_c.ctypes.data,
            iur_c.ctypes.data, ivr_c.ctypes.data,
            out_scores.ctypes.data, u_paths.ctypes.data, v_paths.ctypes.data, valid_steps.ctypes.data,
        )
    return out_scores, u_paths, v_paths, valid_steps.astype(bool)


def eval_split_normalized(
    llr_act: np.ndarray,
    u_eval: np.ndarray,
    v_eval: np.ndarray,
    u0: float,
    v0: float,
    dxy: float,
    act_mask: np.ndarray,
    is_stem: np.ndarray,
    *,
    use_length_norm: bool = True,
    alpha_ln: float = 0.55,
    n_stem_ref: float = 20.0,
    n_floor: float = 8.0,
    bilinear_pos: bool = True,
    trilinear_z: bool = False,
    z_eval: np.ndarray | None = None,
    zc0: float = 0.0,
    dz: float = 1.0,
) -> np.ndarray:
    """Evaluate 3D curve log-likelihood via C99 kernel with optional trilinear interpolation."""
    S, nu, nv = llr_act.shape
    K = u_eval.shape[1]
    llr_c = np.ascontiguousarray(llr_act, dtype=np.float64)
    ue_c = np.ascontiguousarray(u_eval, dtype=np.float64)
    ve_c = np.ascontiguousarray(v_eval, dtype=np.float64)
    am_c = np.ascontiguousarray(act_mask, dtype=np.uint8)
    st_c = np.ascontiguousarray(is_stem, dtype=np.uint8)
    ze_ptr = 0
    if trilinear_z and z_eval is not None:
        ze_c = np.ascontiguousarray(z_eval, dtype=np.float64)
        ze_ptr = ze_c.ctypes.data
    out_scores = np.empty(K, dtype=np.float64)
    if K > 0 and S > 0:
        _load_v11_kernels().c_eval_curves_v10(
            S, K, nu, nv, float(u0), float(v0), float(dxy),
            1 if use_length_norm else 0, float(alpha_ln), float(n_stem_ref), float(n_floor),
            1 if bilinear_pos else 0, 1 if trilinear_z else 0, float(zc0), float(dz),
            llr_c.ctypes.data, ue_c.ctypes.data, ve_c.ctypes.data, ze_ptr,
            am_c.ctypes.data, st_c.ctypes.data, out_scores.ctypes.data,
        )
    elif K > 0:
        out_scores.fill(0.0)
    return out_scores


def fit_elastic_projections(
    u_paths: np.ndarray,
    v_paths: np.ndarray,
    z_mids: np.ndarray,
    valid_steps: np.ndarray,
    cu_k: np.ndarray,
    cv_k: np.ndarray,
    ch_k: np.ndarray,
    apex_z: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project each Viterbi path onto a C-inf free-apex 2-mode Euler-Bernoulli spline."""
    K = len(cu_k)
    rtu_k = np.zeros(K, dtype=np.float64)
    rtv_k = np.zeros(K, dtype=np.float64)
    a1u_k = np.zeros(K, dtype=np.float64)
    a1v_k = np.zeros(K, dtype=np.float64)
    a2u_k = np.zeros(K, dtype=np.float64)
    a2v_k = np.zeros(K, dtype=np.float64)

    for k in range(K):
        vm = valid_steps[k]
        z_a = z_mids[vm][::-1]
        u_a = u_paths[k, vm][::-1]
        v_a = v_paths[k, vm][::-1]
        n_obs = len(z_a)
        if n_obs < 3:
            continue
        hk = max(float(ch_k[k]), 1.0)
        f_a = np.clip((float(apex_z) - z_a) / hk, 0.0, 1.0)
        X = np.column_stack((1.0 - f_a, np.sin(math.pi * f_a), np.sin(2.0 * math.pi * f_a)))
        reg = np.diag([0.02 * n_obs, 0.12 * n_obs, 0.45 * n_obs])
        A = X.T @ X + reg
        wu = np.linalg.solve(A, X.T @ (u_a - float(cu_k[k]) * f_a))
        wv = np.linalg.solve(A, X.T @ (v_a - float(cv_k[k]) * f_a))

        rn = math.hypot(float(wu[0]), float(wv[0]))
        if rn > 1.25:
            sc_r = 1.25 / rn
            wu[0] *= sc_r
            wv[0] *= sc_r

        ma1 = min(3.0, 0.06 * hk)
        ma2 = min(1.5, 0.03 * hk)
        n1 = math.hypot(float(wu[1]), float(wv[1]))
        if n1 > ma1 > 0.0:
            wu[1] *= ma1 / n1
            wv[1] *= ma1 / n1
        n2 = math.hypot(float(wu[2]), float(wv[2]))
        if n2 > ma2 > 0.0:
            wu[2] *= ma2 / n2
            wv[2] *= ma2 / n2

        rtu_k[k], a1u_k[k], a2u_k[k] = float(wu[0]), float(wu[1]), float(wu[2])
        rtv_k[k], a1v_k[k], a2v_k[k] = float(wv[0]), float(wv[1]), float(wv[2])

    return rtu_k, rtv_k, a1u_k, a1v_k, a2u_k, a2v_k


def elastic_energy_free_apex(
    h_arr: np.ndarray,
    rtu: np.ndarray,
    rtv: np.ndarray,
    ru: np.ndarray,
    rv: np.ndarray,
    a1u: np.ndarray,
    a1v: np.ndarray,
    a2u: np.ndarray,
    a2v: np.ndarray,
) -> np.ndarray:
    """Physical free-apex Euler-Bernoulli bending + tilt energy (height-consistent)."""
    du_c = ru - rtu
    dv_c = rv - rtv
    return (
        0.60 * (rtu * rtu + rtv * rtv)
        + 0.85 * (du_c * du_c + dv_c * dv_c) / np.maximum(h_arr, 15.0)
        + 0.55 * (a1u * a1u + a1v * a1v)
        + 2.20 * (a2u * a2u + a2v * a2v)
    )
