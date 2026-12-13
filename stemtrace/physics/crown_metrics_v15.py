"""Instance-isolated 3D crown morphology (spread, area, volume, base height) for stemtrace v3.0.0."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull


def extract_crown_metrics_v15(
    pts3: np.ndarray,
    apex_xy: tuple[float, float] | np.ndarray,
    apex_z: float,
    gz_m: float,
    *,
    is_tree_mask: np.ndarray | None = None,
    p_target: np.ndarray | None = None,
    sem_probs: np.ndarray | None = None,
    n_sectors: int = 16,
    gap_thr_m: float = 1.8,
    min_core_radius_m: float = 2.5,
    max_radius_m: float = 24.0,
) -> dict[str, Any]:
    """Extract azimuthally isolated 3D crown spread, area, volume, and base height.

    Eliminates neighbor-crown bleed by scanning outward along ``n_sectors`` azimuths
    in the upper crown zone and stopping at the first radial gap ``>= gap_thr_m``.
    """
    pts = np.asarray(pts3, dtype=np.float64)[:, :3]
    ax, ay = float(apex_xy[0]), float(apex_xy[1])
    h_est = max(4.0, float(apex_z) - float(gz_m))
    n = len(pts)

    veg_base = np.ones(n, dtype=bool)
    if sem_probs is not None and len(sem_probs) == n:
        sp = np.asarray(sem_probs, dtype=np.float64)
        p_gnd = sp[:, 0]
        p_str = sp[:, 4:].sum(axis=1) if sp.shape[1] > 4 else np.zeros(n)
        veg_base &= (p_gnd < 0.45) & (p_str < 0.45)
    if is_tree_mask is not None and len(is_tree_mask) == n:
        veg_base &= np.asarray(is_tree_mask, dtype=bool)
    veg = veg_base.copy()
    if p_target is not None and len(p_target) == n:
        pt = np.asarray(p_target, dtype=np.float64)
        veg &= (pt >= 0.35)

    r_all = np.hypot(pts[:, 0] - ax, pts[:, 1] - ay)
    # Upper 65% crown envelope + stem axis neighborhood
    crown_band = veg & (r_all <= float(max_radius_m)) & (pts[:, 2] >= float(gz_m) + 0.35 * h_est)
    if int(crown_band.sum()) < 8 and p_target is not None:
        # Relax p_target slightly if very sparse upper canopy while preserving ground/structure veto
        crown_band = (
            veg_base
            & (r_all <= float(max_radius_m))
            & (pts[:, 2] >= float(gz_m) + 0.40 * h_est)
            & (np.asarray(p_target, dtype=np.float64) >= 0.20)
        )

    c_idx = np.flatnonzero(crown_band)
    if len(c_idx) < 4:
        return {
            'crown_eq_diam_m': 0.0,
            'crown_max_span_m': 0.0,
            'crown_area_m2': 0.0,
            'crown_volume_m3': 0.0,
            'crown_base_height_m': round(0.5 * h_est, 2),
            'crown_polygon_xy': [],
            'sector_radii_m': [],
            'n_isolated_pts': 0,
        }

    pts_c = pts[c_idx]
    rc = np.hypot(pts_c[:, 0] - ax, pts_c[:, 1] - ay)
    th = np.arctan2(pts_c[:, 1] - ay, pts_c[:, 0] - ax)

    kept_local = np.zeros(len(c_idx), dtype=bool)
    sec_radii: list[float] = []
    step_th = (2.0 * math.pi) / float(n_sectors)
    for s in range(n_sectors):
        lo = -math.pi + s * step_th
        hi = lo + step_th
        sm = (th >= lo) & (th <= hi if s == n_sectors - 1 else th < hi)
        if not sm.any():
            sec_radii.append(0.0)
            continue
        s_idx = np.flatnonzero(sm)
        ord_r = np.argsort(rc[s_idx])
        s_sorted = s_idx[ord_r]
        rs = rc[s_sorted]

        prev = 0.0
        cutoff_pos = len(rs)
        for pos, rv in enumerate(rs):
            rv_f = float(rv)
            if rv_f > float(min_core_radius_m) and (rv_f - prev) >= float(gap_thr_m):
                cutoff_pos = pos
                break
            prev = rv_f

        if cutoff_pos > 0:
            kept_local[s_sorted[:cutoff_pos]] = True
            sec_radii.append(round(float(rs[cutoff_pos - 1]), 3))
        else:
            sec_radii.append(0.0)

    iso_idx = c_idx[kept_local]
    if len(iso_idx) < 4:
        iso_idx = c_idx

    iso_xy = pts[iso_idx, :2]
    # Trim extreme 2% outer noise points around stem centroid
    r_iso = np.hypot(iso_xy[:, 0] - ax, iso_xy[:, 1] - ay)
    r_cap = max(float(np.percentile(r_iso, 98.0)), 1.0)
    trim_m = r_iso <= r_cap
    hull_xy = iso_xy[trim_m] if int(trim_m.sum()) >= 4 else iso_xy

    area = 0.0
    max_span = 0.0
    poly_xy: list[list[float]] = []
    try:
        hull = ConvexHull(hull_xy)
        area = float(hull.volume)  # 2D ConvexHull .volume is planar area
        hv = hull_xy[hull.vertices]
        poly_xy = [[round(float(px), 2), round(float(py), 2)] for px, py in hv]
        diffs = hv[:, None, :] - hv[None, :, :]
        max_span = float(np.sqrt((diffs ** 2).sum(axis=-1).max()))
    except Exception:
        pass

    eq_diam = 2.0 * math.sqrt(max(area, 0.0) / math.pi)

    # Crown base height from radial envelope matching isolated radius
    r_max_iso = max(float(np.percentile(r_iso, 95.0)) if len(r_iso) else 3.0, 2.5)
    tree_col = veg & (r_all <= r_max_iso) & (pts[:, 2] >= float(gz_m) + 1.5) & (pts[:, 2] <= float(apex_z))
    if int(tree_col.sum()) >= 12:
        cbh = float(np.percentile(pts[tree_col, 2], 12.0)) - float(gz_m)
    else:
        cbh = 0.35 * h_est
    cbh = max(1.0, min(cbh, 0.85 * h_est))
    crown_len = max(2.0, h_est - cbh)
    crown_vol = 0.55 * area * crown_len  # paraboloid/ovoid crown fill factor

    return {
        'crown_eq_diam_m': round(eq_diam, 2),
        'crown_max_span_m': round(max_span, 2),
        'crown_area_m2': round(area, 2),
        'crown_volume_m3': round(crown_vol, 1),
        'crown_base_height_m': round(cbh, 2),
        'crown_polygon_xy': poly_xy,
        'sector_radii_m': sec_radii,
        'n_isolated_pts': int(len(iso_idx)),
    }
