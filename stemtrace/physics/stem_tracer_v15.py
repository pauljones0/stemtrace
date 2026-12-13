"""v3.0.0 structure verification with single-pass floating-noise veto and emergent-spire guard."""

from __future__ import annotations

from typing import Any

import numpy as np

from stemtrace.physics.noise_veto_v15 import filter_floating_aerial_noise_v15
from stemtrace.physics.stem_tracer_v14 import verify_tallest_tree_v14


def _check_emergent_spire_guard_v15(
    pts: np.ndarray,
    hag: np.ndarray,
    probs: np.ndarray,
    pr_struct: np.ndarray,
    is_tw_wire: np.ndarray,
    cx: float,
    cy: float,
    cz: float,
    *,
    num_returns: np.ndarray | None = None,
) -> bool:
    """Rescue tall emergent natural conifer spires false-vetoed at their isolated top 6 m by Tower logits.

    A real 55 m lattice tower has high structure probability all down its shaft and
    lacks a wide, multi-return, low-structure natural conifer foliage skirt between
    25% HAG and (apex - 8 m).
    """
    r_xy = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    top_m = (r_xy <= 4.0) & (np.abs(pts[:, 2] - cz) <= 3.0)
    top_hag = float(hag[top_m].max()) if top_m.any() else float(np.percentile(hag, 99.0))
    if top_hag < 25.0:
        return False

    # Reject real elevated towers/wires if high wire/tower probability persists around lower shaft too
    skirt_z_lo = max(3.0, 0.25 * top_hag)
    skirt_z_hi = max(skirt_z_lo + 4.0, top_hag - 8.0)
    skirt_m = (r_xy <= 8.0) & (hag >= skirt_z_lo) & (hag <= skirt_z_hi) & (~pr_struct)
    shaft_col = (r_xy <= 8.0) & (hag >= skirt_z_lo) & (hag <= skirt_z_hi)
    if int(skirt_m.sum()) < 45 or not shaft_col.any():
        return False

    # Reject if inner shaft column (r <= 3.5 m below top 8 m) has sustained structure signal (real tower shaft inside forest)
    core_col = (r_xy <= 3.5) & (hag >= 0.20 * top_hag) & (hag <= skirt_z_hi)
    if core_col.any() and float(pr_struct[core_col].mean()) >= 0.18:
        return False

    # Must not be dominated by structure/wire probabilities in the middle crown skirt
    p_nontree = probs[:, 4:].sum(axis=1) if probs.shape[1] > 4 else np.zeros(len(probs))
    if float(pr_struct[shaft_col].mean()) >= 0.20 or float(p_nontree[skirt_m].mean()) >= 0.18:
        return False
    if float(is_tw_wire[shaft_col].mean()) >= 0.12:
        return False

    # Require natural lateral crown spread (narrow steel truss masts have tight uniform radius or no crown envelope)
    std_x = float(np.std(pts[skirt_m, 0]))
    std_y = float(np.std(pts[skirt_m, 1]))
    if math_hypot(std_x, std_y) < 1.5:
        return False

    # Check continuous vertical foliage support across 3m Z slices
    z_bins = np.floor(hag[skirt_m] / 3.0).astype(int)
    if len(np.unique(z_bins)) < 3:
        return False

    # If return multiplicity is provided, verify natural canopy produces multi-return penetration
    if num_returns is not None and len(num_returns) == len(pts):
        nr_sk = np.asarray(num_returns, dtype=np.float64)[skirt_m]
        if len(nr_sk) >= 30 and float((nr_sk >= 2).mean()) < 0.08:
            return False

    return True


def math_hypot(a: float, b: float) -> float:
    return (a * a + b * b) ** 0.5


def verify_tallest_tree_v15(
    pts_xyz: np.ndarray,
    sem_probs: np.ndarray,
    dtm_gz: np.ndarray | None = None,
    candidate_apices: list[dict[str, Any]] | None = None,
    *,
    min_height_m: float = 5.0,
    asprs_cls: np.ndarray | None = None,
    flightline_id: np.ndarray | None = None,
    gps_time: np.ndarray | None = None,
    num_returns: np.ndarray | None = None,
    enable_noise_veto: bool = True,
    enable_spire_guard: bool = True,
) -> dict[str, Any]:
    """Verify tallest trees with v15 single-pass floating-noise filtering and emergent-spire tower guard."""
    pts = np.asarray(pts_xyz, dtype=np.float64)[:, :3]
    probs = np.asarray(sem_probs, dtype=np.float64)
    n = len(pts)

    if enable_noise_veto and (asprs_cls is not None or flightline_id is not None):
        nv = filter_floating_aerial_noise_v15(
            pts,
            asprs_cls=asprs_cls,
            flightline_id=flightline_id,
            gps_time=gps_time,
        )
        clean_m = nv['clean_mask']
    else:
        nv = {'clean_mask': np.ones(n, dtype=bool), 'flagged_noise_mask': np.zeros(n, dtype=bool), 'reasons': [], 'stats': {'n_input': n, 'n_flagged': 0}}
        clean_m = nv['clean_mask']

    dtm_sub = np.asarray(dtm_gz, dtype=np.float64)[clean_m] if (dtm_gz is not None and len(dtm_gz) == n) else None
    pts_c = pts[clean_m]
    probs_c = probs[clean_m]
    nr_c = np.asarray(num_returns, dtype=np.float64)[clean_m] if (num_returns is not None and len(num_returns) == n) else None

    # Filter candidate_apices that match flagged floating noise centers directly
    ap_clean: list[dict[str, Any]] = []
    flagged_apices: list[dict[str, Any]] = []
    if candidate_apices:
        flagged_pts = pts[nv['flagged_noise_mask']]
        for ap in candidate_apices:
            if len(flagged_pts) > 0:
                d_fl = np.linalg.norm(flagged_pts - np.array([float(ap['x_m']), float(ap['y_m']), float(ap['z_apex_m'])]), axis=1)
                if float(d_fl.min()) <= 2.5:
                    flagged_apices.append({**ap, 'reject_reason': 'single_pass_floating_noise'})
                    continue
            ap_clean.append(ap)

    base = verify_tallest_tree_v14(
        pts_c,
        probs_c,
        dtm_gz=dtm_sub,
        candidate_apices=ap_clean if ap_clean else None,
        min_height_m=min_height_m,
    )

    pr_cls = np.argmax(probs_c, axis=-1) if len(probs_c) else np.zeros(0, dtype=int)
    pr_struct = np.isin(pr_cls, (4, 5, 6, 7, 8, 9))
    is_tw_wire = np.isin(pr_cls, (5, 6))
    if dtm_sub is not None and len(dtm_sub) == len(pts_c) and np.isfinite(dtm_sub).any():
        hag_c = pts_c[:, 2] - dtm_sub
    elif len(pts_c):
        g_base = float(np.percentile(pts_c[pr_cls == 0, 2], 5.0)) if (pr_cls == 0).any() else float(np.percentile(pts_c[:, 2], 5.0))
        hag_c = pts_c[:, 2] - g_base
    else:
        hag_c = np.zeros(0, dtype=np.float64)

    verified = list(base['verified_apices'])
    kept_rejected: list[dict[str, Any]] = list(flagged_apices)
    for r_ap in base['rejected_apices']:
        if (
            enable_spire_guard
            and r_ap.get('reject_reason') == 'structure_cylinder_veto'
            and len(pts_c) > 0
            and _check_emergent_spire_guard_v15(
                pts_c, hag_c, probs_c, pr_struct, is_tw_wire,
                float(r_ap['x_m']), float(r_ap['y_m']), float(r_ap['z_apex_m']),
                num_returns=nr_c,
            )
        ):
            verified.append({**r_ap, 'spire_guard_rescued': True})
        else:
            kept_rejected.append(r_ap)

    # Map clean-subset masks back to original point indexing
    full_struct = np.zeros(n, dtype=bool)
    full_struct[clean_m] = base['is_struct_comp']
    full_tree = np.zeros(n, dtype=bool)
    full_tree[clean_m] = base['is_verified_tree_pt']
    t_idx = base['tallest_point_idx']
    if t_idx is not None:
        orig_indices = np.flatnonzero(clean_m)
        t_idx = int(orig_indices[int(t_idx)])

    return {
        'verified_apices': verified,
        'rejected_apices': kept_rejected,
        'is_struct_comp': full_struct,
        'is_verified_tree_pt': full_tree,
        'tallest_point_idx': t_idx,
        'noise_veto': nv['stats'],
        'noise_reasons': nv['reasons'],
    }
