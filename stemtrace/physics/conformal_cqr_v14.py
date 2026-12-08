"""Phase 10 (`v14`) Unsaturated 6-Stratum Adaptive Mondrian Normalized CQR & Multi-Epoch Fisher Fusion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

STRATA_V14: tuple[str, ...] = (
    'flat_clean',
    'flat_occluded',
    'mod_clean',
    'mod_occluded',
    'steep_clean',
    'steep_occluded',
)


def _slope_band_v14(slope_deg: float) -> str:
    slp = float(slope_deg)
    if slp >= 30.0:
        return 'steep'
    if slp >= 15.0:
        return 'mod'
    return 'flat'


def mondrian_stratum_v14(slope_deg: float, lower_bole_vis_frac: float = 0.5) -> str:
    """Assign 6-way `(flat/mod/steep) x (clean/occluded)` Mondrian stratum."""
    band = _slope_band_v14(slope_deg)
    vis = 'clean' if float(lower_bole_vis_frac) >= 0.35 else 'occluded'
    return f'{band}_{vis}'


def compute_sigma_phys_v14(
    *,
    h_m: float,
    sigma_dtm_m: float,
    posterior_std_m: float,
    slope_deg: float,
    lower_bole_vis_frac: float = 0.5,
    lean_deg: float = 0.0,
    tta_base_epistemic_m: float = 0.0,
    flow_post_std_z_m: float = 0.0,
) -> float:
    """Unsaturated tree-height uncertainty scale `sigma_phys_v14` [m] with zero 4.0m saturation clipping."""
    h_eff = max(float(h_m), 10.0)
    sig_dtm = max(0.03, float(sigma_dtm_m))
    post_s = max(0.05, float(posterior_std_m))
    slp = min(max(float(slope_deg), 0.0), 65.0)
    vis = float(np.clip(lower_bole_vis_frac, 0.0, 1.0))
    lean = min(max(abs(float(lean_deg)), 0.0), 40.0)
    tta_b = max(0.0, float(tta_base_epistemic_m))
    flow_s = max(0.0, float(flow_post_std_z_m))

    var_base = 0.14 ** 2 + (0.004 * h_eff) ** 2
    var_dtm = sig_dtm ** 2
    var_post = min(post_s, 1.80 * max(1.0, h_eff / 40.0)) ** 2
    var_tta = (min(tta_b, 2.2) * 0.45 * math.tan(math.radians(min(slp, 55.0)))) ** 2
    var_flow = (0.18 * min(flow_s, 0.05 * max(h_eff, 15.0))) ** 2

    vis_pen = 1.0 + 0.18 * max(0.0, 0.45 - vis)
    slope_pen = 1.0 + 0.35 * max(0.0, (slp - 20.0) / 30.0)
    lean_pen = 1.0 + 0.25 * max(0.0, (lean - 10.0) / 15.0)

    sig = math.sqrt(var_base + var_dtm + var_post + var_tta + var_flow) * vis_pen * slope_pen * lean_pen
    return float(max(0.18, sig))


def _finite_sample_quantile_v14(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.96
    level = min(1.0, math.ceil((n + 1) * (1.0 - float(alpha))) / float(n))
    return float(np.quantile(scores, level, method='higher' if level < 1.0 else 'linear'))


def fit_normalized_cqr_v14(
    y_true: np.ndarray,
    h_pred: np.ndarray,
    sigma_phys: np.ndarray,
    slope_deg: np.ndarray,
    lower_bole_vis_frac: np.ndarray | None = None,
    *,
    q_lo_raw: np.ndarray | None = None,
    q_hi_raw: np.ndarray | None = None,
    alpha: float = 0.05,
    min_regime_n: int = 40,
    sigma_floor: float = 0.18,
) -> dict[str, Any]:
    """Fit 6-stratum hierarchical shrinkage Normalized CQR over strictly held-out plot-disjoint trees."""
    yt = np.asarray(y_true, dtype=np.float64)
    hp = np.asarray(h_pred, dtype=np.float64)
    sc = np.maximum(float(sigma_floor), np.asarray(sigma_phys, dtype=np.float64))
    slp = np.asarray(slope_deg, dtype=np.float64)
    vis = (
        np.full_like(yt, 0.5)
        if lower_bole_vis_frac is None
        else np.asarray(lower_bole_vis_frac, dtype=np.float64)
    )

    scores = np.abs(yt - hp) / sc
    if q_lo_raw is not None and q_hi_raw is not None:
        ql = np.asarray(q_lo_raw, dtype=np.float64)
        qh = np.asarray(q_hi_raw, dtype=np.float64)
        # Mild asymmetric envelope contribution only if raw quantiles miss yt outside hm symmetry
        asym_scores = np.maximum(np.maximum(ql - yt, yt - qh), 0.0) / sc
        scores = np.maximum(scores, 0.85 * scores + 0.15 * asym_scores)

    q_global = max(1.65, _finite_sample_quantile_v14(scores, alpha=alpha))

    bands = np.array([_slope_band_v14(float(s)) for s in slp], dtype=object)
    slope_n: dict[str, int] = {}
    slope_q: dict[str, float] = {}
    for band in ('flat', 'mod', 'steep'):
        mb = bands == band
        nb = int(mb.sum())
        slope_n[band] = nb
        if nb >= int(min_regime_n):
            qb = _finite_sample_quantile_v14(scores[mb], alpha=alpha)
        elif nb > 0:
            qb_raw = _finite_sample_quantile_v14(scores[mb], alpha=alpha)
            wb = float(nb) / float(nb + 25.0)
            qb = wb * qb_raw + (1.0 - wb) * q_global
        else:
            qb = q_global
        slope_q[band] = max(1.65, float(qb))

    strata = np.array([mondrian_stratum_v14(float(s), float(v)) for s, v in zip(slp, vis)], dtype=object)
    regime_n: dict[str, int] = {}
    regime_q: dict[str, float] = {}
    stratum_cov: dict[str, float] = {}
    for sk in STRATA_V14:
        ms = strata == sk
        ng = int(ms.sum())
        regime_n[sk] = ng
        band = sk.split('_', 1)[0]
        q_parent = slope_q[band]
        if ng >= int(min_regime_n):
            qs = _finite_sample_quantile_v14(scores[ms], alpha=alpha)
        elif ng > 0:
            qs_raw = _finite_sample_quantile_v14(scores[ms], alpha=alpha)
            wg = float(ng) / float(ng + 25.0)
            qs = wg * qs_raw + (1.0 - wg) * q_parent
        else:
            qs = q_parent
        qs = max(1.65, float(qs))
        regime_q[sk] = qs
        stratum_cov[sk] = float(np.mean(scores[ms] <= qs)) if ng > 0 else 0.0

    # Self-audit empirical coverage & median width on calibration cohort
    cal_mults = np.array([regime_q[str(s)] for s in strata], dtype=np.float64)
    cal_rads = cal_mults * sc
    cal_cov = float(np.mean(np.abs(yt - hp) <= cal_rads)) if len(yt) else 0.0
    cal_med_w = float(np.median(2.0 * cal_rads)) if len(yt) else 0.0
    sp_p10, sp_p50, sp_p90 = [float(x) for x in np.percentile(sc, [10.0, 50.0, 90.0])] if len(sc) else [0.0, 0.0, 0.0]

    # Legacy 3-bin summary aliases alongside exact 6-stratum Mondrian table
    slope_alias = {
        'lt15': round(slope_q['flat'], 5),
        '15_30': round(slope_q['mod'], 5),
        'ge30': round(slope_q['steep'], 5),
    }

    return {
        'method': 'mondrian_normalized_cqr_v14',
        'alpha': float(alpha),
        'sigma_floor': float(sigma_floor),
        'min_regime_n': int(min_regime_n),
        'cal_n': int(len(yt)),
        'q_global': round(float(q_global), 5),
        'regime_n': regime_n,
        'regime_q': {k: round(float(v), 5) for k, v in regime_q.items()},
        'stratum_q': {k: round(float(v), 5) for k, v in regime_q.items()},
        'slope_n': slope_n,
        'slope_q': {k: round(float(v), 5) for k, v in slope_q.items()},
        'slope_alias_q': slope_alias,
        'stratum_cal_cov': {k: round(float(v), 4) for k, v in stratum_cov.items()},
        'cal_emp_coverage': round(cal_cov, 4),
        'cal_med_width_m': round(cal_med_w, 3),
        'sigma_phys_p10_p50_p90': [round(sp_p10, 4), round(sp_p50, 4), round(sp_p90, 4)],
        'med_score': round(float(np.median(scores)), 4) if len(scores) else 0.0,
    }


def apply_normalized_cqr_v14(
    h_mid: np.ndarray | float,
    sigma_phys_m: np.ndarray | float,
    cal: dict[str, Any] | None,
    *,
    slope_deg: np.ndarray | float = 0.0,
    lower_bole_vis_frac: np.ndarray | float = 0.5,
    q_lo_raw: np.ndarray | float | None = None,
    q_hi_raw: np.ndarray | float | None = None,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Compute sharp calibrated 6-stratum Mondrian Normalized CQR `(ci_lo, ci_hi, ci_width)`."""
    scalar = np.isscalar(h_mid) and np.isscalar(sigma_phys_m)
    hm = np.atleast_1d(np.asarray(h_mid, dtype=np.float64))
    sp = np.atleast_1d(np.asarray(sigma_phys_m, dtype=np.float64))
    slp = np.broadcast_to(np.atleast_1d(np.asarray(slope_deg, dtype=np.float64)), hm.shape)
    vis = np.broadcast_to(np.atleast_1d(np.asarray(lower_bole_vis_frac, dtype=np.float64)), hm.shape)

    if cal is None:
        r = 1.96 * np.maximum(0.18, sp)
        ci_lo = np.maximum(0.5, hm - r)
        ci_hi = hm + r
        ciw = ci_hi - ci_lo
        return (float(ci_lo[0]), float(ci_hi[0]), float(ciw[0])) if scalar else (ci_lo, ci_hi, ciw)

    sig_floor = float(cal.get('sigma_floor', 0.18))
    sp_eff = np.maximum(sig_floor, sp)
    qg = max(1.65, float(cal.get('q_global', 1.96)))
    rq = cal.get('regime_q') or cal.get('stratum_q') or {}
    sq_slope = cal.get('slope_q') or {}

    mults = np.empty_like(hm)
    for i in range(len(hm)):
        sk = mondrian_stratum_v14(float(slp[i]), float(vis[i]))
        if isinstance(rq, dict) and sk in rq:
            mults[i] = float(rq[sk])
        else:
            band = _slope_band_v14(float(slp[i]))
            if isinstance(sq_slope, dict) and band in sq_slope:
                mults[i] = float(sq_slope[band])
            else:
                legacy_k = 'lt15' if band == 'flat' else ('15_30' if band == 'mod' else 'ge30')
                mults[i] = float(rq.get(legacy_k, qg)) if isinstance(rq, dict) else qg
        mults[i] = max(1.65, mults[i])

    rad = mults * sp_eff
    ci_lo = hm - rad
    ci_hi = hm + rad
    if q_lo_raw is not None and q_hi_raw is not None:
        ql = np.atleast_1d(np.asarray(q_lo_raw, dtype=np.float64))
        qh = np.atleast_1d(np.asarray(q_hi_raw, dtype=np.float64))
        ci_lo = np.minimum(ci_lo, 0.70 * ci_lo + 0.30 * ql)
        ci_hi = np.maximum(ci_hi, 0.70 * ci_hi + 0.30 * qh)

    ci_lo = np.maximum(0.5, np.minimum(ci_lo, hm - 0.12))
    ci_hi = np.maximum(ci_hi, hm + 0.12)
    ciw = ci_hi - ci_lo
    if scalar:
        return float(ci_lo[0]), float(ci_hi[0]), float(ciw[0])
    return ci_lo, ci_hi, ciw


def fuse_multiepoch_fisher_v14(
    epoch_preds: list[dict[str, Any]],
    *,
    min_sigma: float = 0.08,
    cqr_cal: dict[str, Any] | None = None,
    slope_deg: float = 0.0,
    lower_bole_vis_frac: float = 0.5,
) -> dict[str, Any]:
    """Inverse-variance Fisher fusion across multi-epoch height estimates with v14 Mondrian CQR."""
    valid = [p for p in epoch_preds if p is not None and np.isfinite(p.get('height_m', np.nan))]
    if not valid:
        return {
            'height_m': float('nan'), 'sigma_fused_m': float('nan'),
            'ci_lo': float('nan'), 'ci_hi': float('nan'), 'ciw_m': float('nan'), 'n_epochs': 0,
        }
    if len(valid) == 1:
        p0 = valid[0]
        h0 = float(p0['height_m'])
        s0 = max(min_sigma, float(p0.get('sigma_phys_m', 0.6)))
        lo0 = float(p0.get('ci_lo', h0 - 1.96 * s0))
        hi0 = float(p0.get('ci_hi', h0 + 1.96 * s0))
        return {'height_m': h0, 'sigma_fused_m': s0, 'ci_lo': lo0, 'ci_hi': hi0, 'ciw_m': hi0 - lo0, 'n_epochs': 1}

    hs = np.array([float(p['height_m']) for p in valid], dtype=np.float64)
    sigs = np.array([max(min_sigma, float(p.get('sigma_phys_m', 0.6))) for p in valid], dtype=np.float64)
    w = 1.0 / (sigs * sigs)
    w_sum = float(np.sum(w))
    h_fused = float(np.sum(w * hs) / w_sum)
    sigma_fused = float(1.0 / math.sqrt(w_sum))

    chi2 = float(np.sum(w * (hs - h_fused) ** 2))
    dof = max(1, len(valid) - 1)
    excess_scale = math.sqrt(1.0 + max(0.0, chi2 / dof - 1.5) * 0.12)
    s_eff = sigma_fused * excess_scale

    if cqr_cal is not None:
        ci_lo, ci_hi, ciw = apply_normalized_cqr_v14(
            h_fused, s_eff, cqr_cal, slope_deg=slope_deg, lower_bole_vis_frac=lower_bole_vis_frac,
        )
        ci_lo, ci_hi, ciw = float(ci_lo), float(ci_hi), float(ciw)
    else:
        ci_lo = max(0.5, h_fused - 1.96 * s_eff)
        ci_hi = h_fused + 1.96 * s_eff
        ciw = ci_hi - ci_lo

    return {
        'height_m': round(h_fused, 4),
        'sigma_fused_m': round(s_eff, 4),
        'ci_lo': round(ci_lo, 4),
        'ci_hi': round(ci_hi, 4),
        'ciw_m': round(ciw, 4),
        'n_epochs': len(valid),
        'chi2_per_dof': round(chi2 / dof, 4),
    }


def load_cqr_v14(path: str | Path | None = None) -> dict[str, Any] | None:
    if path is None:
        cand = Path(__file__).resolve().parents[1] / 'weights' / 'normalized_cqr_v14.json'
        if not cand.exists():
            return None
        path = cand
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'CQR v14 calibration JSON not found: {p}')
    return json.loads(p.read_text(encoding='utf-8'))
