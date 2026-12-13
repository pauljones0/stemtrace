"""Single-pass floating aerial noise and Class-12 outlier filtering for stemtrace v3.0.0."""

from __future__ import annotations

from typing import Any

import numpy as np


def filter_floating_aerial_noise_v15(
    pts3: np.ndarray,
    *,
    asprs_cls: np.ndarray | None = None,
    flightline_id: np.ndarray | None = None,
    gps_time: np.ndarray | None = None,
    vertical_gap_thr_m: float = 6.0,
    c12_z_margin_m: float = 3.0,
    gps_burst_sec: float = 0.5,
) -> dict[str, Any]:
    """Flag floating Class-12 overlap noise and vertical-gap-isolated upper aerial blobs.

    Designed around the Renfrew Creek 2023 failure mode: sparse mid-air blobs in
    ASPRS Class 12 (Overlap) recorded over ``0.01-0.07 s`` on a single flightline
    while underlying forest canopy sits cleanly below across multiple passes.
    """
    pts = np.asarray(pts3, dtype=np.float64)[:, :3]
    n = len(pts)
    clean_mask = np.ones(n, dtype=bool)
    flagged_c12 = np.zeros(n, dtype=bool)
    flagged_gap = np.zeros(n, dtype=bool)
    reasons: list[str] = []

    if n < 30:
        return {
            'clean_mask': clean_mask,
            'flagged_noise_mask': ~clean_mask,
            'flagged_class12_mask': flagged_c12,
            'flagged_gap_mask': flagged_gap,
            'reasons': reasons,
            'stats': {'n_input': n, 'n_flagged': 0},
        }

    cls = np.asarray(asprs_cls, dtype=np.int32) if asprs_cls is not None else np.ones(n, dtype=np.int32)
    fl = np.asarray(flightline_id, dtype=np.int64) if flightline_id is not None else np.zeros(n, dtype=np.int64)
    gt = np.asarray(gps_time, dtype=np.float64) if gps_time is not None else None
    n_fl_total = int(len(np.unique(fl))) if flightline_id is not None else 1

    # 1. Single-flightline ASPRS Class 12 upper outlier veto
    non12 = cls != 12
    c12 = cls == 12
    if c12.any() and int(non12.sum()) >= 30:
        z_ref = float(np.percentile(pts[non12, 2], 99.0))
        hi_c12 = c12 & (pts[:, 2] > (z_ref + float(c12_z_margin_m)))
        if hi_c12.any():
            fl_hi = np.unique(fl[hi_c12])
            single_pass = (n_fl_total >= 2 and len(fl_hi) == 1)
            short_burst = False
            if gt is not None and int(hi_c12.sum()) >= 1:
                span_s = float(gt[hi_c12].max() - gt[hi_c12].min())
                short_burst = span_s <= float(gps_burst_sec)
            if single_pass or (short_burst and int(hi_c12.sum()) <= 250):
                flagged_c12 |= hi_c12
                clean_mask &= ~hi_c12
                reasons.append('single_pass_class12_floating_noise')

    # 2. Local vertical-gap-isolated upper aerial outlier check (8 m XY cells)
    z_gnd_est = (
        float(np.percentile(pts[cls == 2, 2], 50.0))
        if (cls == 2).any()
        else float(np.percentile(pts[:, 2], 5.0))
    )
    rem_idx = np.flatnonzero(clean_mask & (cls != 2))
    if len(rem_idx) >= 20:
        cell = 8.0
        x0, y0 = float(pts[rem_idx, 0].min()), float(pts[rem_idx, 1].min())
        gx = np.floor((pts[rem_idx, 0] - x0) / cell).astype(np.int64)
        gy = np.floor((pts[rem_idx, 1] - y0) / cell).astype(np.int64)
        keys = gx * 1000003 + gy
        uniq_cells, inv = np.unique(keys, return_inverse=True)

        cell_gnd: dict[int, float] = {}
        gnd_idx = np.flatnonzero(clean_mask & (cls == 2))
        if len(gnd_idx) > 0:
            ggx = np.floor((pts[gnd_idx, 0] - x0) / cell).astype(np.int64)
            ggy = np.floor((pts[gnd_idx, 1] - y0) / cell).astype(np.int64)
            gkeys = ggx * 1000003 + ggy
            ug_keys, g_inv = np.unique(gkeys, return_inverse=True)
            for gi, uk in enumerate(ug_keys):
                cell_gnd[int(uk)] = float(np.median(pts[gnd_idx[g_inv == gi], 2]))

        for ci in range(len(uniq_cells)):
            sub_idx = rem_idx[inv == ci]
            if len(sub_idx) < 4:
                continue
            z_cell_gnd = cell_gnd.get(int(uniq_cells[ci]), z_gnd_est)
            zs = pts[sub_idx, 2]
            z_sorted = np.sort(zs)
            gaps = np.diff(z_sorted)
            big_gaps = np.flatnonzero(gaps >= float(vertical_gap_thr_m))
            if len(big_gaps) == 0:
                continue
            split_i = int(big_gaps[-1])
            if split_i + 1 < 6:
                continue
            z_lower_top = float(z_sorted[split_i])
            if z_lower_top < z_cell_gnd + 5.0:
                continue
            upper_span = float(z_sorted[-1] - z_sorted[split_i + 1])
            if upper_span > 14.0:
                continue
            z_split = 0.5 * (z_lower_top + float(z_sorted[split_i + 1]))
            upper_idx = sub_idx[zs > z_split]
            if not (1 <= len(upper_idx) <= 220):
                continue
            # Require upper isolated cluster to lack multi-pass confirmation when multi-pass exists
            if n_fl_total >= 2:
                if len(np.unique(fl[upper_idx])) > 1:
                    continue
            else:
                if len(upper_idx) > 60 or gt is None:
                    continue
                if (float(z_sorted[split_i + 1]) - z_lower_top) < max(float(vertical_gap_thr_m), 8.0):
                    continue
                if len(upper_idx) >= 2 and float(gt[upper_idx].max() - gt[upper_idx].min()) > float(gps_burst_sec):
                    continue
            flagged_gap[upper_idx] = True
            clean_mask[upper_idx] = False
            if 'vertical_gap_isolated_aerial_outlier' not in reasons:
                reasons.append('vertical_gap_isolated_aerial_outlier')

    flagged = ~clean_mask
    return {
        'clean_mask': clean_mask,
        'flagged_noise_mask': flagged,
        'flagged_class12_mask': flagged_c12,
        'flagged_gap_mask': flagged_gap,
        'reasons': reasons,
        'stats': {
            'n_input': n,
            'n_flagged': int(flagged.sum()),
            'n_flagged_class12': int(flagged_c12.sum()),
            'n_flagged_gap': int(flagged_gap.sum()),
        },
    }
