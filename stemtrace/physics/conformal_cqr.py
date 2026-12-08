"""Normalized physics-scaled Conformalized Quantile Regression (CQR) & multi-epoch Fisher fusion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def compute_sigma_phys_v11(tree_stats: dict[str, Any]) -> float:
    """Compute per-tree physical uncertainty scale `sigma_phys` [m] (strictly > 0).

    Propagates bare-earth DTM uncertainty, posterior stem spread, Weibull crown-tip
    uncertainty, steep-slope lean sensitivity, and bole occlusion sparsity in quadrature.
    """
    slope_deg = float(tree_stats.get('slope_deg', 0.0) or 0.0)
    tan_s = math.tan(math.radians(min(max(slope_deg, 0.0), 60.0)))

    sig_dtm = float(tree_stats.get('sigma_dtm_m', 0.08) or 0.08)
    sig_post = float(tree_stats.get('posterior_std_m', tree_stats.get('sig_h_m', 0.25)) or 0.25)
    sig_tip = float(tree_stats.get('sigma_tip_m', 0.05) or 0.05)

    lean_m = float(tree_stats.get('lean_m', tree_stats.get('root_offset_m', 0.0)) or 0.0)
    lean_deg = float(tree_stats.get('lean_deg', 0.0) or 0.0)
    n_stem_hits = float(tree_stats.get('n_stem_hits', tree_stats.get('n_stem_voxels', 16.0)) or 16.0)
    margin = float(tree_stats.get('best_margin', tree_stats.get('mode_margin', 6.0)) or 6.0)
    nbr_count = float(tree_stats.get('n_neighbors', 0) or 0)

    dtm_eff = max(0.06, sig_dtm) * (1.0 + 0.35 * tan_s)
    post_eff = max(0.08, sig_post)
    tip_eff = max(0.03, sig_tip)
    lean_eff = 0.08 * abs(lean_m) * tan_s + 0.015 * abs(lean_deg)
    occ_eff = 0.28 / math.sqrt(max(1.0, n_stem_hits))
    ambig_eff = 0.22 * math.exp(-max(0.0, margin) / 4.0) + 0.05 * min(nbr_count, 4.0)

    sig = math.sqrt(
        dtm_eff * dtm_eff
        + post_eff * post_eff
        + tip_eff * tip_eff
        + lean_eff * lean_eff
        + occ_eff * occ_eff
        + ambig_eff * ambig_eff
    )
    return float(np.clip(sig, 0.12, 12.0))


def compute_sigma_phys_v12(
    *,
    slope_deg: float,
    sigma_dtm_m: float,
    posterior_std_m: float,
    sigma_base_net_m: float = 1.2,
    sigma_apex_net_m: float = 1.0,
    n_stem_hits: float = 50.0,
    transmittance_low: float = 0.3,
) -> float:
    """Phase 8 heteroscedastic physical uncertainty scale matching Stage 3c Flow+CQR calibration."""
    tan_s = math.tan(math.radians(min(max(float(slope_deg), 0.0), 65.0)))
    dtm_eff = max(0.08, float(sigma_dtm_m)) * (1.0 + 0.55 * tan_s)
    post_eff = max(0.08, float(posterior_std_m))
    net_eff = math.hypot(max(0.08, float(sigma_base_net_m)), max(0.05, float(sigma_apex_net_m))) * (1.0 + 0.20 * tan_s)
    occ_eff = 0.25 / math.sqrt(max(1.0, float(n_stem_hits))) + 0.35 * max(0.0, 0.5 - float(transmittance_low))
    sig = math.sqrt(dtm_eff ** 2 + post_eff ** 2 + net_eff ** 2 + occ_eff ** 2)
    return float(min(max(sig, 0.15), 12.0))


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 2.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - float(alpha))) / float(n))
    return float(np.quantile(scores, level, method='higher' if level < 1.0 else 'linear'))


def _slope_regime_key(slope_deg: float) -> str:
    if slope_deg < 15.0:
        return 'lt15'
    if slope_deg < 30.0:
        return '15_30'
    return 'ge30'


def fit_normalized_cqr_v11(
    y_true: np.ndarray,
    q_lo_raw: np.ndarray,
    q_mid: np.ndarray,
    q_hi_raw: np.ndarray,
    sigma_phys: np.ndarray,
    slopes_deg: np.ndarray | None = None,
    *,
    alpha: float = 0.05,
    min_regime_n: int = 20,
) -> dict[str, Any]:
    """Fit finite-sample Split Normalized CQR multipliers on held-out calibration data."""
    yt = np.asarray(y_true, dtype=np.float64)
    ql = np.asarray(q_lo_raw, dtype=np.float64)
    qm = np.asarray(q_mid, dtype=np.float64)
    qh = np.asarray(q_hi_raw, dtype=np.float64)
    sp = np.maximum(0.08, np.asarray(sigma_phys, dtype=np.float64))
    _ = qm  # q_mid verified via caller; normalized CQR scales residuals directly by sigma_phys

    scores = np.maximum((ql - yt) / sp, (yt - qh) / sp)

    q_global = _finite_sample_quantile(scores, alpha=alpha)
    regime_q = {'lt15': q_global, '15_30': q_global, 'ge30': q_global}
    regime_n = {'lt15': 0, '15_30': 0, 'ge30': 0}

    if slopes_deg is not None and len(slopes_deg) == len(yt):
        slp = np.asarray(slopes_deg, dtype=np.float64)
        masks = {
            'lt15': slp < 15.0,
            '15_30': (slp >= 15.0) & (slp < 30.0),
            'ge30': slp >= 30.0,
        }
        for rk, m in masks.items():
            cnt = int(m.sum())
            regime_n[rk] = cnt
            if cnt >= int(min_regime_n):
                regime_q[rk] = float(_finite_sample_quantile(scores[m], alpha=alpha))

    return {
        'method': 'normalized_cqr_v11',
        'score_mode': 'cqr',
        'alpha': float(alpha),
        'n_cal': int(len(yt)),
        'q_global': round(float(q_global), 5),
        'regime_q': {k: round(float(v), 5) for k, v in regime_q.items()},
        'regime_n': regime_n,
        'med_score': round(float(np.median(scores)), 4) if len(scores) else 0.0,
    }


def convert_v10_conformal_to_normalized_cqr(
    v10_json: Path | str | dict[str, Any],
    *,
    nominal_sigma_phys_m: float = 1.45,
) -> dict[str, Any]:
    """Zero-leakage conversion of frozen `mondrian_conformal_v10.json` into normalized CQR scales."""
    if isinstance(v10_json, (Path, str)):
        raw = json.loads(Path(v10_json).read_text(encoding='utf-8'))
    else:
        raw = dict(v10_json)

    alpha = float(raw.get('alpha', 0.05))
    sig_ref = max(0.5, float(nominal_sigma_phys_m))
    g_q_m = float(raw.get('global_q_m', 4.053))
    sq = raw.get('slope_q_m', {})

    def _to_mult(q_m: float) -> float:
        return round(max(0.5, float(q_m) / sig_ref), 5)

    return {
        'method': 'normalized_cqr_from_v10_zero_leak',
        'score_mode': 'abs_residual_from_v10',
        'zero_leakage_source': raw.get('zero_leakage_source', 'FOR-instanceV2 test_data'),
        'alpha': alpha,
        'n_cal': int(raw.get('cal_summary', {}).get('n_cal', 174)),
        'nominal_sigma_phys_m': sig_ref,
        'q_global': _to_mult(g_q_m),
        'regime_q': {
            'lt15': _to_mult(float(sq.get('lt15', g_q_m))),
            '15_30': _to_mult(float(sq.get('15_30', g_q_m))),
            'ge30': _to_mult(float(sq.get('ge30', g_q_m))),
        },
        'raw_v10_global_q_m': g_q_m,
    }


def apply_normalized_cqr_v11(
    q_lo_raw: np.ndarray | float,
    q_mid: np.ndarray | float,
    q_hi_raw: np.ndarray | float,
    sigma_phys: np.ndarray | float,
    cqr_cal: dict[str, Any],
    slope_deg: np.ndarray | float = 0.0,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Compute calibrated physics-normalized CQR bounds `(ci_lo, ci_hi, ciw)`."""
    scalar = np.isscalar(q_mid) and np.isscalar(sigma_phys)
    ql = np.atleast_1d(np.asarray(q_lo_raw, dtype=np.float64))
    qm = np.atleast_1d(np.asarray(q_mid, dtype=np.float64))
    qh = np.atleast_1d(np.asarray(q_hi_raw, dtype=np.float64))
    sp = np.maximum(0.08, np.atleast_1d(np.asarray(sigma_phys, dtype=np.float64)))
    slp = np.broadcast_to(np.atleast_1d(np.asarray(slope_deg, dtype=np.float64)), qm.shape)

    rq = cqr_cal.get('regime_q', {})
    qg = float(cqr_cal.get('q_global', cqr_cal.get('q95_norm', 1.8)))
    mult = np.array(
        [float(rq.get(_slope_regime_key(float(s)), qg)) for s in slp],
        dtype=np.float64,
    )

    mode = str(cqr_cal.get('score_mode', 'cqr'))
    if mode == 'abs_residual_from_v10':
        ci_lo = np.minimum(ql, qm - mult * sp)
        ci_hi = np.maximum(qh, qm + mult * sp)
    else:
        ci_lo = ql - mult * sp
        ci_hi = qh + mult * sp

    ci_lo = np.minimum(ci_lo, qm - 0.10)
    ci_hi = np.maximum(ci_hi, qm + 0.10)
    ci_lo = np.maximum(0.5, ci_lo)
    ciw = ci_hi - ci_lo
    if scalar:
        return float(ci_lo[0]), float(ci_hi[0]), float(ciw[0])
    return ci_lo, ci_hi, ciw


def fuse_multiepoch_fisher_v11(
    epoch_preds: list[dict[str, Any]],
    *,
    min_sigma: float = 0.08,
    cqr_cal: dict[str, Any] | None = None,
    slope_deg: float = 0.0,
) -> dict[str, Any]:
    """Inverse-variance Fisher fusion across independent LiDAR epochs."""
    valid = [p for p in epoch_preds if p is not None and np.isfinite(p.get('height_m', np.nan))]
    if not valid:
        return {
            'height_m': float('nan'),
            'sigma_fused_m': float('nan'),
            'ci_lo': float('nan'),
            'ci_hi': float('nan'),
            'ciw_m': float('nan'),
            'n_epochs': 0,
        }
    if len(valid) == 1:
        p0 = valid[0]
        h0 = float(p0['height_m'])
        s0 = max(min_sigma, float(p0.get('sigma_phys_m', 0.8)))
        lo0 = float(p0.get('ci_lo', h0 - 1.96 * s0))
        hi0 = float(p0.get('ci_hi', h0 + 1.96 * s0))
        return {
            'height_m': h0,
            'sigma_fused_m': s0,
            'ci_lo': lo0,
            'ci_hi': hi0,
            'ciw_m': hi0 - lo0,
            'n_epochs': 1,
        }

    hs = np.array([float(p['height_m']) for p in valid], dtype=np.float64)
    sigs = np.array([max(min_sigma, float(p.get('sigma_phys_m', 0.8))) for p in valid], dtype=np.float64)
    w = 1.0 / (sigs * sigs)
    w_sum = float(np.sum(w))
    h_fused = float(np.sum(w * hs) / w_sum)
    sigma_fused = float(1.0 / math.sqrt(w_sum))

    # Excess between-epoch dispersion inflation only when discrepancy significantly exceeds predicted variance
    chi2 = float(np.sum(w * (hs - h_fused) ** 2))
    dof = max(1, len(valid) - 1)
    excess_scale = math.sqrt(1.0 + max(0.0, chi2 / dof - 1.5) * 0.15)
    s_eff = sigma_fused * excess_scale

    if cqr_cal is not None:
        ci_lo, ci_hi, _ = apply_normalized_cqr_v11(
            h_fused - s_eff, h_fused, h_fused + s_eff, s_eff, cqr_cal, slope_deg=slope_deg,
        )
        ci_lo = float(ci_lo)
        ci_hi = float(ci_hi)
    else:
        lo_devs, hi_devs = [], []
        for p, sg in zip(valid, sigs):
            hm = float(p['height_m'])
            lo = float(p.get('ci_lo', hm - 1.96 * sg))
            hi = float(p.get('ci_hi', hm + 1.96 * sg))
            lo_devs.append(min(4.5, max(0.25, (hm - lo) / sg)))
            hi_devs.append(min(4.5, max(0.25, (hi - hm) / sg)))
        q_lo_eff = float(np.average(lo_devs, weights=w))
        q_hi_eff = float(np.average(hi_devs, weights=w))
        ci_lo = max(0.5, h_fused - q_lo_eff * s_eff)
        ci_hi = h_fused + q_hi_eff * s_eff

    return {
        'height_m': round(h_fused, 4),
        'sigma_fused_m': round(s_eff, 4),
        'ci_lo': round(ci_lo, 4),
        'ci_hi': round(ci_hi, 4),
        'ciw_m': round(ci_hi - ci_lo, 4),
        'n_epochs': len(valid),
        'chi2_per_dof': round(chi2 / dof, 4),
    }
