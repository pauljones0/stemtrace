"""Phase 9 (`v13`) Scale-Adaptive Mondrian Normalized CQR & Multi-Epoch Fisher Fusion (zero artificial floor)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


MONDRIAN_STRATA_V13 = ('flat_clean', 'flat_occluded', 'mod_15_30', 'steep_gt30')


def mondrian_stratum_v13(slope_deg: float, lower_bole_vis_frac: float = 0.5) -> str:
    """Assign 4-way slope x lower-bole observability Mondrian stratum."""
    slp = float(slope_deg)
    vis = float(lower_bole_vis_frac)
    if slp >= 30.0:
        return 'steep_gt30'
    if slp >= 15.0:
        return 'mod_15_30'
    return 'flat_clean' if vis >= 0.35 else 'flat_occluded'


def compute_sigma_phys_v13(
    *,
    slope_deg: float,
    sigma_dtm_m: float,
    posterior_std_m: float,
    sigma_tip_m: float = 0.05,
    sigma_base_net_m: float = 0.6,
    sigma_apex_net_m: float = 0.4,
    n_stem_hits: float = 20.0,
    lower_bole_vis_frac: float = 0.5,
    lean_m: float = 0.0,
    lean_deg: float = 0.0,
    best_margin: float = 5.0,
    n_neighbors: int = 0,
) -> float:
    """Sharp calibrated uncertainty scale `sigma_phys_v13` [m] with zero 5.5m artificial floor."""
    tan_s = math.tan(math.radians(min(max(float(slope_deg), 0.0), 65.0)))
    vis = float(np.clip(lower_bole_vis_frac, 0.0, 1.0))

    dtm_eff = max(0.05, float(sigma_dtm_m)) * (1.0 + 0.50 * tan_s)
    post_eff = max(0.08, min(float(posterior_std_m), 4.0))
    tip_eff = max(0.03, float(sigma_tip_m))
    # Neural epistemic dispersion capped sensibly instead of uncalibrated 5.5m raw floor
    b_net = min(max(float(sigma_base_net_m), 0.08), 3.0)
    a_net = min(max(float(sigma_apex_net_m), 0.05), 2.5)
    net_eff = 0.25 * math.hypot(b_net, a_net) * (1.0 + 0.25 * tan_s)
    occ_eff = 0.22 / math.sqrt(max(1.0, float(n_stem_hits))) + 0.35 * max(0.0, 0.35 - vis)
    lean_eff = 0.055 * abs(float(lean_m)) * tan_s + 0.012 * abs(float(lean_deg))
    ambig_eff = 0.20 * math.exp(-max(0.0, float(best_margin)) / 4.0) + 0.04 * min(float(n_neighbors), 4.0)

    sig = math.sqrt(
        dtm_eff * dtm_eff
        + post_eff * post_eff
        + tip_eff * tip_eff
        + net_eff * net_eff
        + occ_eff * occ_eff
        + lean_eff * lean_eff
        + ambig_eff * ambig_eff
    )
    return float(min(max(sig, 0.12), 10.0))


def _finite_sample_quantile_v13(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 2.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - float(alpha))) / float(n))
    return float(np.quantile(scores, level, method='higher' if level < 1.0 else 'linear'))


def fit_mondrian_normalized_cqr_v13(
    y_true: np.ndarray,
    h_pred: np.ndarray,
    sigma_cal: np.ndarray,
    slopes_deg: np.ndarray,
    lower_bole_vis_frac: np.ndarray | None = None,
    *,
    alpha: float = 0.05,
    min_stratum_n: int = 18,
    sigma_floor: float = 0.25,
) -> dict[str, Any]:
    """Fit finite-sample Mondrian Normalized CQR over `|err| / max(sigma_cal, 0.25)` across 4 strata."""
    yt = np.asarray(y_true, dtype=np.float64)
    hp = np.asarray(h_pred, dtype=np.float64)
    sc = np.maximum(float(sigma_floor), np.asarray(sigma_cal, dtype=np.float64))
    slp = np.asarray(slopes_deg, dtype=np.float64)
    vis = (
        np.full_like(yt, 0.5)
        if lower_bole_vis_frac is None
        else np.asarray(lower_bole_vis_frac, dtype=np.float64)
    )

    scores = np.abs(yt - hp) / sc
    q_global = _finite_sample_quantile_v13(scores, alpha=alpha)

    strata = [mondrian_stratum_v13(float(s), float(v)) for s, v in zip(slp, vis)]
    stratum_q: dict[str, float] = {}
    stratum_n: dict[str, int] = {}
    stratum_cov: dict[str, float] = {}
    for sk in MONDRIAN_STRATA_V13:
        m = np.array([st == sk for st in strata], dtype=bool)
        cnt = int(m.sum())
        stratum_n[sk] = cnt
        if cnt >= int(min_stratum_n):
            qk = _finite_sample_quantile_v13(scores[m], alpha=alpha)
            stratum_q[sk] = qk
            stratum_cov[sk] = float(np.mean(scores[m] <= qk))
        else:
            # Conservative parent slope-band backoff or global
            parent_m = (slp < 15.0) if sk.startswith('flat') else m
            qk = _finite_sample_quantile_v13(scores[parent_m], alpha=alpha) if int(parent_m.sum()) >= int(min_stratum_n) else q_global
            stratum_q[sk] = qk
            stratum_cov[sk] = float(np.mean(scores[m] <= qk)) if cnt > 0 else 0.0

    # Keep `regime_q` alias (`lt15`, `15_30`, `ge30`) for 100% compatibility with older callers
    regime_q = {
        'lt15': round(max(stratum_q['flat_clean'], stratum_q['flat_occluded']), 5),
        '15_30': round(stratum_q['mod_15_30'], 5),
        'ge30': round(stratum_q['steep_gt30'], 5),
    }
    return {
        'method': 'mondrian_normalized_cqr_v13',
        'alpha': float(alpha),
        'sigma_floor': float(sigma_floor),
        'n_cal': int(len(yt)),
        'q_global': round(float(q_global), 5),
        'stratum_q': {k: round(float(v), 5) for k, v in stratum_q.items()},
        'stratum_n': stratum_n,
        'stratum_cal_cov': {k: round(float(v), 4) for k, v in stratum_cov.items()},
        'regime_q': regime_q,
        'mean_sigma_cal_m': round(float(np.mean(sc)), 4),
        'med_score': round(float(np.median(scores)), 4) if len(scores) else 0.0,
    }


def apply_normalized_cqr_v13(
    h_mid: np.ndarray | float,
    sigma_phys: np.ndarray | float,
    cqr_cal: dict[str, Any] | None,
    *,
    slope_deg: np.ndarray | float = 0.0,
    lower_bole_vis_frac: np.ndarray | float = 0.5,
    q_lo_raw: np.ndarray | float | None = None,
    q_hi_raw: np.ndarray | float | None = None,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Compute sharp calibrated Mondrian Normalized CQR bounds `(ci_lo, ci_hi, ciw)`."""
    scalar = np.isscalar(h_mid) and np.isscalar(sigma_phys)
    hm = np.atleast_1d(np.asarray(h_mid, dtype=np.float64))
    sp = np.atleast_1d(np.asarray(sigma_phys, dtype=np.float64))
    slp = np.broadcast_to(np.atleast_1d(np.asarray(slope_deg, dtype=np.float64)), hm.shape)
    vis = np.broadcast_to(np.atleast_1d(np.asarray(lower_bole_vis_frac, dtype=np.float64)), hm.shape)

    if cqr_cal is None:
        r = 1.96 * np.maximum(0.15, sp)
        ci_lo = np.maximum(0.5, hm - r)
        ci_hi = hm + r
        ciw = ci_hi - ci_lo
        return (float(ci_lo[0]), float(ci_hi[0]), float(ciw[0])) if scalar else (ci_lo, ci_hi, ciw)

    sig_floor = float(cqr_cal.get('sigma_floor', 0.25))
    sp_eff = np.maximum(sig_floor, sp)
    qg = float(cqr_cal.get('q_global', 2.0))
    sq = cqr_cal.get('stratum_q')
    rq = cqr_cal.get('regime_q', {})

    mults = np.empty_like(hm)
    for i in range(len(hm)):
        sk = mondrian_stratum_v13(float(slp[i]), float(vis[i]))
        if isinstance(sq, dict) and sk in sq:
            mults[i] = float(sq[sk])
        else:
            rk = 'lt15' if float(slp[i]) < 15.0 else ('15_30' if float(slp[i]) < 30.0 else 'ge30')
            mults[i] = float(rq.get(rk, qg))

    rad = mults * sp_eff
    ci_lo = hm - rad
    ci_hi = hm + rad
    if q_lo_raw is not None and q_hi_raw is not None:
        ql = np.atleast_1d(np.asarray(q_lo_raw, dtype=np.float64))
        qh = np.atleast_1d(np.asarray(q_hi_raw, dtype=np.float64))
        # Ensure CQR never artificially shrinks narrower than tightly bracketed calibrated quantile bounds unless wide outlier
        ci_lo = np.minimum(ci_lo, 0.5 * (ci_lo + ql))
        ci_hi = np.maximum(ci_hi, 0.5 * (ci_hi + qh))

    ci_lo = np.maximum(0.5, np.minimum(ci_lo, hm - 0.12))
    ci_hi = np.maximum(ci_hi, hm + 0.12)
    ciw = ci_hi - ci_lo
    if scalar:
        return float(ci_lo[0]), float(ci_hi[0]), float(ciw[0])
    return ci_lo, ci_hi, ciw


def fuse_multiepoch_fisher_v13(
    epoch_preds: list[dict[str, Any]],
    *,
    min_sigma: float = 0.08,
    cqr_cal: dict[str, Any] | None = None,
    slope_deg: float = 0.0,
    lower_bole_vis_frac: float = 0.5,
) -> dict[str, Any]:
    """Inverse-variance Fisher fusion across independent LiDAR epochs with v13 Mondrian CQR."""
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
    excess_scale = math.sqrt(1.0 + max(0.0, chi2 / dof - 1.5) * 0.15)
    s_eff = sigma_fused * excess_scale

    if cqr_cal is not None:
        ci_lo, ci_hi, ciw = apply_normalized_cqr_v13(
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


def load_cqr_v13(path: str | Path | None = None) -> dict[str, Any] | None:
    if path is None:
        cand = Path(__file__).resolve().parents[1] / 'weights' / 'normalized_cqr_v13.json'
        if not cand.exists():
            return None
        path = cand
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'CQR calibration JSON not found: {p}')
    return json.loads(p.read_text(encoding='utf-8'))
