"""Biomechanical gravitropic spline priors and species-agnostic allometric bole taper."""

from __future__ import annotations

import math

import numpy as np


def allometric_bole_radius_v11(
    height_m: float,
    z_rel_m: np.ndarray | float,
) -> np.ndarray | float:
    """Estimate physical bole radius [m] at normalized height `z_rel_m` via Kozak taper + DBH allometry."""
    H = max(5.0, float(height_m))
    dbh_m = max(0.08, 0.014 * (H ** 1.08))
    zr = np.clip(np.asarray(z_rel_m, dtype=np.float64), 0.0, H)
    rel = np.clip(zr / H, 0.0, 1.0)
    butt_swell = 1.0 + 0.35 * np.exp(-rel / 0.04)
    r_m = 0.5 * dbh_m * butt_swell * np.power(np.maximum(1.0 - rel, 1e-4), 0.62)
    return float(r_m) if np.isscalar(z_rel_m) else r_m


def asymmetric_lean_log_prior_v11(
    cand_u: np.ndarray | float,
    cand_v: np.ndarray | float,
    cand_h: np.ndarray | float,
    slope_deg: float = 0.0,
    is_flat: bool = False,
    *,
    sigma_lean_deg: float = 5.5,
) -> np.ndarray | float:
    """Anisotropic gravitropic root-lean log-prior matching `v10` degree-scale Gaussian.

    - Preserves zero mean (`mode at (0, 0)` with `log_prior = 0.0`) so upright trees are never biased upslope.
    - Exact azimuthal rotational symmetry when `is_flat=True` or `slope_deg < 2.0`.
    - Mild anisotropic angular tolerance on steep slopes favoring slight downhill phototropism (`u > 0`).
    """
    u = np.asarray(cand_u, dtype=np.float64)
    v = np.asarray(cand_v, dtype=np.float64)
    h = np.maximum(1.0, np.asarray(cand_h, dtype=np.float64))
    r = np.hypot(u, v)
    lean_deg = np.degrees(np.arctan2(r, h))
    s0 = float(sigma_lean_deg)

    if is_flat or float(slope_deg) < 2.0:
        lp = -0.5 * (lean_deg / s0) ** 2
        return float(lp) if (np.isscalar(cand_u) and np.isscalar(cand_v)) else lp

    slope_frac = min(1.0, max(0.0, (float(slope_deg) - 2.0) / 28.0))
    sig_u = np.where(u >= 0.0, s0 * (1.0 + 0.08 * slope_frac), s0 * (1.0 - 0.08 * slope_frac))
    r_safe = np.where(r > 1e-9, r, 1.0)
    cos_az = np.where(r > 1e-9, u / r_safe, 0.0)
    sin_az = np.where(r > 1e-9, v / r_safe, 0.0)
    inv_sig2 = (cos_az * cos_az) / (sig_u * sig_u) + (sin_az * sin_az) / (s0 * s0)
    lp = -0.5 * (lean_deg * lean_deg) * inv_sig2
    return float(lp) if (np.isscalar(cand_u) and np.isscalar(cand_v)) else lp


def gravitropic_beam_energy_v11(
    h_arr: np.ndarray,
    rtu: np.ndarray,
    rtv: np.ndarray,
    ru: np.ndarray,
    rv: np.ndarray,
    a1u: np.ndarray,
    a1v: np.ndarray,
    a2u: np.ndarray,
    a2v: np.ndarray,
    *,
    slope_deg: float = 0.0,
    is_flat: bool = False,
) -> np.ndarray:
    """Free-apex Euler-Bernoulli bending + gravitropic root-lean energy `(>= 0, min at 0)`."""
    h = np.maximum(np.asarray(h_arr, dtype=np.float64), 15.0)
    du_c = ru - rtu
    dv_c = rv - rtv
    e_bend = (
        0.60 * (rtu * rtu + rtv * rtv)
        + 0.55 * (a1u * a1u + a1v * a1v)
        + 2.20 * (a2u * a2u + a2v * a2v)
    )
    if is_flat or float(slope_deg) < 2.0:
        return e_bend + 0.85 * (du_c * du_c + dv_c * dv_c) / h

    slope_frac = min(1.0, max(0.0, (float(slope_deg) - 2.0) / 28.0))
    w_u = np.where(du_c < 0.0, 1.0 + 0.08 * slope_frac, 1.0 - 0.08 * slope_frac)
    return e_bend + 0.85 * (w_u * du_c * du_c + dv_c * dv_c) / h
