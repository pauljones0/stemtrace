"""Direct RANSAC bole DBH fitting, multi-modal DBH fusion, and AGB/carbon allometry for stemtrace v3.0.0."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _fit_circle_3pt(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> tuple[float, float, float] | None:
    ax, ay = float(p1[0]), float(p1[1])
    bx, by = float(p2[0]), float(p2[1])
    cx, cy = float(p3[0]), float(p3[1])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-8:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    rad = math.hypot(ax - ux, ay - uy)
    if not (0.02 <= rad <= 2.25):
        return None
    return ux, uy, rad


def _taubin_circle(xy: np.ndarray) -> tuple[float, float, float] | None:
    xm, ym = xy.mean(axis=0)
    dx, dy = xy[:, 0] - xm, xy[:, 1] - ym
    r2 = dx * dx + dy * dy
    A = np.column_stack((2.0 * dx, 2.0 * dy, np.ones(len(xy), dtype=np.float64)))
    try:
        sol, *_ = np.linalg.lstsq(A, r2, rcond=None)
    except Exception:
        return None
    cx, cy, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    rad2 = cx * cx + cy * cy + c0
    if rad2 <= 0.0:
        return None
    return cx + xm, cy + ym, math.sqrt(rad2)


def fit_bole_dbh_ransac_v15(
    pts3: np.ndarray,
    gz_m: float,
    tree_h_m: float,
    *,
    is_wood_mask: np.ndarray | None = None,
    stem_xy: tuple[float, float] | np.ndarray = (0.0, 0.0),
    n_iters: int = 64,
    inlier_thr_m: float = 0.025,
    max_rmse_cm: float = 3.0,
    min_arc_deg: float = 110.0,
    seed: int = 15,
) -> dict[str, Any]:
    """Fit breast-height diameter (DBH, cm) from lower-bole wood points with RANSAC + Taubin circle refit."""
    pts = np.asarray(pts3, dtype=np.float64)[:, :3]
    n = len(pts)
    invalid = {
        'valid': False,
        'dbh_cm': 0.0,
        'dbh_sigma_cm': 0.0,
        'rmse_cm': 99.0,
        'arc_deg': 0.0,
        'n_inliers': 0,
        'center_xy': [0.0, 0.0],
    }
    if n < 10:
        return invalid

    sx, sy = float(stem_xy[0]), float(stem_xy[1])
    hag = pts[:, 2] - float(gz_m)
    r_stem = np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)
    wood_m = np.asarray(is_wood_mask, dtype=bool) if (is_wood_mask is not None and len(is_wood_mask) == n) else np.ones(n, dtype=bool)

    slice_m = wood_m & (hag >= 0.85) & (hag <= 1.75) & (r_stem <= 2.8)
    if int(slice_m.sum()) < 10:
        slice_m = wood_m & (hag >= 0.70) & (hag <= 2.10) & (r_stem <= 2.8)
    if int(slice_m.sum()) < 10:
        return invalid

    xy = pts[slice_m, :2]
    rng = np.random.default_rng(int(seed))
    best_in: np.ndarray | None = None
    best_cnt = -1
    ns = len(xy)

    for _ in range(int(n_iters)):
        idx = rng.choice(ns, size=3, replace=False)
        c3 = _fit_circle_3pt(xy[idx[0]], xy[idx[1]], xy[idx[2]])
        if c3 is None:
            continue
        ux, uy, rad = c3
        err = np.abs(np.hypot(xy[:, 0] - ux, xy[:, 1] - uy) - rad)
        in_m = err <= float(inlier_thr_m)
        cnt = int(in_m.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_in = in_m

    if best_in is None or best_cnt < 10:
        return invalid

    refit = _taubin_circle(xy[best_in])
    if refit is None:
        return invalid
    cx, cy, rad = refit
    diam_m = 2.0 * rad
    if not (0.04 <= diam_m <= 4.5) or not (0.004 <= diam_m / max(float(tree_h_m), 1.0) <= 0.085):
        return invalid

    in_xy = xy[best_in]
    dists = np.hypot(in_xy[:, 0] - cx, in_xy[:, 1] - cy)
    rmse_cm = float(np.sqrt(np.mean((dists - rad) ** 2)) * 100.0)
    angs = np.arctan2(in_xy[:, 1] - cy, in_xy[:, 0] - cx)
    bins = np.floor((angs + math.pi) / (2.0 * math.pi / 12.0)).astype(int) % 12
    arc_deg = float(len(np.unique(bins)) * 30.0)
    if rmse_cm > float(max_rmse_cm) or arc_deg < float(min_arc_deg):
        return {
            'valid': False,
            'dbh_cm': round(diam_m * 100.0, 2),
            'dbh_sigma_cm': 0.0,
            'rmse_cm': round(rmse_cm, 2),
            'arc_deg': round(arc_deg, 1),
            'n_inliers': int(best_cnt),
            'center_xy': [round(cx, 3), round(cy, 3)],
        }

    dbh_cm = diam_m * 100.0
    sigma_cm = max(1.5, 1.25 * rmse_cm + (1.0 if arc_deg < 180.0 else 0.0))
    return {
        'valid': True,
        'dbh_cm': round(dbh_cm, 2),
        'dbh_sigma_cm': round(sigma_cm, 2),
        'rmse_cm': round(rmse_cm, 2),
        'arc_deg': round(arc_deg, 1),
        'n_inliers': int(best_cnt),
        'center_xy': [round(cx, 3), round(cy, 3)],
    }


def _allometric_dbh_prior_cm(tree_h_m: float, crown_eq_diam_m: float | None, species_cls: int) -> tuple[float, float]:
    h = max(float(tree_h_m), 3.0)
    c = float(crown_eq_diam_m) if (crown_eq_diam_m is not None and crown_eq_diam_m > 0.5) else (0.18 * h)
    # Power-law H + Crown allometry tuned separately for Pacific/temperate conifers vs. broadleaves
    if int(species_cls) == 1:  # Broadleaf
        dbh_cm = 2.65 * (h ** 0.72) * (c ** 0.62)
    elif int(species_cls) == 0:  # Conifer
        dbh_cm = 1.75 * (h ** 0.85) * (c ** 0.42)
    else:  # Generic mixed
        dbh_cm = 2.05 * (h ** 0.80) * (c ** 0.50)
    dbh_cm = max(4.0, min(550.0, dbh_cm))
    sigma_cm = max(4.0, 0.22 * dbh_cm)
    return dbh_cm, sigma_cm


def estimate_dbh_and_biomass_v15(
    tree_h_m: float,
    *,
    species_cls: int = -1,
    crown_eq_diam_m: float | None = None,
    ransac_fit: dict[str, Any] | None = None,
    neural_dbh_cm: float | None = None,
    neural_dbh_sigma_cm: float | None = None,
) -> dict[str, Any]:
    """Fuse direct bole RANSAC fit, neural DBH prediction, and species allometry into DBH + AGB + Carbon."""
    allo_dbh, allo_sig = _allometric_dbh_prior_cm(tree_h_m, crown_eq_diam_m, species_cls)

    terms: list[tuple[float, float, str]] = [(allo_dbh, allo_sig, 'allometry')]
    if neural_dbh_cm is not None and math.isfinite(neural_dbh_cm) and 4.0 <= neural_dbh_cm <= 550.0:
        raw_nsig = float(neural_dbh_sigma_cm) if (neural_dbh_sigma_cm is not None and neural_dbh_sigma_cm > 0.5) else 0.0
        nsig = max(raw_nsig, 4.0, 0.20 * float(neural_dbh_cm))
        terms.append((float(neural_dbh_cm), nsig, 'neural_head'))
    if ransac_fit and ransac_fit.get('valid'):
        rsig = max(1.5, float(ransac_fit.get('dbh_sigma_cm', 2.5)))
        terms.append((float(ransac_fit['dbh_cm']), rsig, 'ransac_bole'))

    weights = [1.0 / (s * s) for _, s, _ in terms]
    w_sum = sum(weights)
    dbh_mid = sum(w * v for w, (v, _, _) in zip(weights, terms)) / w_sum
    var_within = sum(w * (s * s) for w, (_, s, _) in zip(weights, terms)) / w_sum
    var_epi = sum(w * ((v - dbh_mid) ** 2) for w, (v, _, _) in zip(weights, terms)) / w_sum
    sig_fused = math.sqrt(var_within + var_epi)
    dbh_lo = max(3.0, dbh_mid - 1.96 * sig_fused)
    dbh_hi = max(dbh_mid, dbh_mid + 1.96 * sig_fused)

    # Lambert-Ung / Chave wood-density scaled AGB (kg): AGB = alpha * rho * (D^2 * H)^beta
    h = max(float(tree_h_m), 3.0)
    if int(species_cls) == 1:
        rho, coeff, exp_b = 0.58, 0.0673, 0.976
    elif int(species_cls) == 0:
        rho, coeff, exp_b = 0.45, 0.0620, 0.976
    else:
        rho, coeff, exp_b = 0.50, 0.0650, 0.976

    def _agb_from_d(d_cm: float) -> float:
        return float(coeff * ((rho * (max(d_cm, 1.0) ** 2) * h) ** exp_b))

    agb_mid = _agb_from_d(dbh_mid)
    agb_lo = _agb_from_d(dbh_lo)
    agb_hi = _agb_from_d(dbh_hi)
    src = '+'.join(s for _, _, s in terms)

    return {
        'dbh_cm': round(dbh_mid, 2),
        'dbh_ci95_cm': [round(dbh_lo, 2), round(dbh_hi, 2)],
        'dbh_sigma_cm': round(sig_fused, 2),
        'dbh_source': src,
        'agb_kg': round(agb_mid, 1),
        'agb_ci95_kg': [round(agb_lo, 1), round(agb_hi, 1)],
        'carbon_kg': round(0.47 * agb_mid, 1),
        'carbon_ci95_kg': [round(0.47 * agb_lo, 1), round(0.47 * agb_hi, 1)],
    }
