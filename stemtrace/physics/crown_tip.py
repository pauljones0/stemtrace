"""Analytical Beer-Lambert / Weibull crown-tip missing-height correction (zero Track A/B tuning)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def estimate_crown_tip_bias_v11(
    top_pts_uvz: np.ndarray,
    apex_z: float,
    vol_sigma_top: float | None = None,
    *,
    return_num: np.ndarray | None = None,
    num_returns: np.ndarray | None = None,
    beam_radius_m: float = 0.25,
) -> dict[str, Any]:
    """Analytically estimate missing conifer spire tip bias `(tip_bias_m, sigma_tip_m)`.

    Uses extreme-value Weibull order statistics of upper-crown first returns gated by
    physical ALS beam-footprint Poisson void probability `P_miss = exp(-rho_top * pi * r_beam^2)`:
      - Dense broad crowns (`rho_top >= 30 m^-2`): `P_miss < 0.01`, yielding `< 0.01 m` bias.
      - Sparse sharp conifers (`rho_top ~ 4-7 m^-2`, narrow spire): recovers `0.15-0.45 m`.
    """
    pts = np.asarray(top_pts_uvz, dtype=np.float64)
    if len(pts) < 4:
        return {
            'tip_bias_m': 0.12,
            'sigma_tip_m': 0.10,
            'rho_top_pm2': 0.0,
            'tan_alpha': 0.25,
            'k_eff': 2.0,
            'p_miss': 0.5,
        }

    if return_num is not None and len(return_num) == len(pts):
        first_mask = (np.asarray(return_num) <= 1) & np.isfinite(pts[:, :3]).all(axis=1)
        pts_f = pts[first_mask] if int(first_mask.sum()) >= 6 else pts
    else:
        pts_f = pts

    z_max = float(apex_z)
    r0 = np.hypot(pts_f[:, 0], pts_f[:, 1])
    top_band = (pts_f[:, 2] >= z_max - 3.5) & (r0 <= 3.5)
    if int(top_band.sum()) < 4:
        top_band = (pts_f[:, 2] >= z_max - 5.0) & (r0 <= 5.0)
    if int(top_band.sum()) < 4:
        return {
            'tip_bias_m': 0.14,
            'sigma_tip_m': 0.12,
            'rho_top_pm2': 1.0,
            'tan_alpha': 0.25,
            'k_eff': 2.0,
            'p_miss': 0.5,
        }

    sub = pts_f[top_band]
    depth = np.maximum(0.0, z_max - sub[:, 2])
    r_sub = np.hypot(sub[:, 0], sub[:, 1])

    ok_slope = depth >= 0.45
    if int(ok_slope.sum()) >= 4:
        slope_samples = r_sub[ok_slope] / np.maximum(depth[ok_slope], 0.45)
        tan_alpha = float(np.clip(np.percentile(slope_samples, 60.0), 0.16, 0.55))
    else:
        tan_alpha = 0.25

    in_r2 = (r_sub <= 2.0) & (depth <= 2.5)
    n_r2 = int(in_r2.sum())
    if n_r2 >= 4:
        rho_top = float(n_r2) / (math.pi * 2.0 * 2.0)
    else:
        in_r3 = (r_sub <= 3.0) & (depth <= 3.5)
        rho_top = max(0.5, float(int(in_r3.sum())) / (math.pi * 3.0 * 3.0))

    shape_t = np.clip((tan_alpha - 0.16) / (0.50 - 0.16), 0.0, 1.0)
    k_eff = float(1.85 + 0.90 * shape_t)

    sig_top = (
        float(vol_sigma_top)
        if (vol_sigma_top is not None and np.isfinite(vol_sigma_top))
        else min(3.0, 0.12 * rho_top)
    )
    p_trig = float(np.clip(1.0 - math.exp(-max(0.45, sig_top)), 0.45, 0.96))

    lambda_rate = max(0.25, rho_top * p_trig * math.pi * (tan_alpha ** 2) * (1.25 / k_eff))
    scale_m = lambda_rate ** (-1.0 / k_eff)
    gamma_mean = math.gamma(1.0 + 1.0 / k_eff)
    gamma_2 = math.gamma(1.0 + 2.0 / k_eff)

    # Physical beam-footprint Poisson void probability: near 0 when pulse footprint densely blankets tip
    beam_area = math.pi * (float(beam_radius_m) ** 2)
    p_miss = float(math.exp(-max(0.0, rho_top) * beam_area))

    tip_bias = float(np.clip(0.85 * p_miss * gamma_mean * scale_m, 0.0, 0.55))
    weibull_std = math.sqrt(max(1e-6, gamma_2 - gamma_mean * gamma_mean)) * scale_m
    sigma_tip = float(np.clip(max(0.03, 0.55 * p_miss * weibull_std + 0.25 * tip_bias), 0.03, 0.45))

    return {
        'tip_bias_m': round(tip_bias, 4),
        'sigma_tip_m': round(sigma_tip, 4),
        'rho_top_pm2': round(float(rho_top), 3),
        'tan_alpha': round(float(tan_alpha), 4),
        'k_eff': round(float(k_eff), 3),
        'p_miss': round(p_miss, 4),
    }
