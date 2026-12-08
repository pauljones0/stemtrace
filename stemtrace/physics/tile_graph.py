"""Joint multi-tree mutual-exclusion tile graph solver and crop/tile orchestration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from stemtrace.physics.biomechanics import allometric_bole_radius_v11
from stemtrace.physics.conformal_cqr import apply_normalized_cqr_v11
from stemtrace.physics.dtm_inversion import eval_dtm_at_uv, invert_bare_earth_v11
from stemtrace.physics.kernels import build_local_rotation
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11, trace_stem_v11


def detect_crop_candidate_apices_v11(
    pts_xyz: np.ndarray,
    pts_cls: np.ndarray,
    dtm_xy_origin: np.ndarray | tuple[float, float],
    dtm_R_uv: np.ndarray,
    dtm_res: dict[str, Any],
    *,
    core_bounds: tuple[float, float, float, float] | None = None,
    max_trees: int = 24,
    min_apex_sep_m: float = 2.6,
    min_height_m: float = 10.0,
) -> list[dict[str, float]]:
    """Detect distinct CHM canopy apices inside crop/tile domain `(raw world X, Y, Z)`."""
    pts = np.asarray(pts_xyz, dtype=np.float64)[:, :3]
    cls = np.asarray(pts_cls, dtype=np.int32)
    veg = pts[(cls != 2) & np.isfinite(pts).all(axis=1)]
    if len(veg) == 0:
        return []

    org = np.asarray(dtm_xy_origin, dtype=np.float64)[:2]
    veg_uv = (veg[:, :2] - org[None, :]) @ dtm_R_uv
    u_vec = dtm_res['u_centers']
    v_vec = dtm_res['v_centers']
    dxy = float(dtm_res['dxy'])
    half_xy = float(dtm_res['half_xy_m'])
    nu, nv = len(u_vec), len(v_vec)
    gz_grid = dtm_res['gz_grid']

    z_top = np.full((nu, nv), -np.inf, dtype=np.float64)
    iu = np.rint((veg_uv[:, 0] + half_xy) / dxy).astype(np.int32)
    iv = np.rint((veg_uv[:, 1] + half_xy) / dxy).astype(np.int32)
    ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    if not ok.any():
        return []
    np.maximum.at(z_top, (iu[ok], iv[ok]), veg[ok, 2])

    has_z = np.isfinite(z_top)
    chm_raw = np.where(has_z & np.isfinite(gz_grid), np.maximum(0.0, z_top - gz_grid), 0.0)
    chm_fill = maximum_filter(chm_raw, size=3)
    chm_sm = gaussian_filter(chm_fill, sigma=max(0.7, 0.5 / dxy))
    win_cells = max(5, int(round(min_apex_sep_m / dxy)) * 2 + 1)
    peaks = (chm_sm >= maximum_filter(chm_sm, size=win_cells)) & (chm_sm >= float(min_height_m))
    piu, piv = np.nonzero(peaks)
    if len(piu) == 0:
        return []

    # Sort descending by CHM peak height and deduplicate spatially in world XY
    pk_vals = chm_sm[piu, piv]
    order = np.argsort(-pk_vals)
    candidates: list[dict[str, float]] = []

    for idx in order:
        i_u, i_v = int(piu[idx]), int(piv[idx])
        u0, v0 = float(u_vec[i_u]), float(v_vec[i_v])
        wxy = org + np.array([u0, v0]) @ dtm_R_uv.T
        wx, wy = float(wxy[0]), float(wxy[1])
        if core_bounds is not None:
            xmin, ymin, xmax, ymax = core_bounds
            if not (xmin <= wx < xmax and ymin <= wy < ymax):
                continue
        if any(math.hypot(wx - c['x_m'], wy - c['y_m']) < float(min_apex_sep_m) for c in candidates):
            continue

        # Refine exact highest raw LiDAR return inside 1.25 m horizontal cylinder
        d2 = (veg[:, 0] - wx) ** 2 + (veg[:, 1] - wy) ** 2
        near = d2 <= 1.25 * 1.25
        if near.any():
            top_p = veg[near][int(np.argmax(veg[near, 2]))]
            ax, ay, az = float(top_p[0]), float(top_p[1]), float(top_p[2])
        else:
            ax, ay, az = wx, wy, float(z_top[i_u, i_v])
        if not np.isfinite(az):
            continue
        auv = (np.array([ax, ay]) - org) @ dtm_R_uv
        gz_pt, _, _ = eval_dtm_at_uv(dtm_res, auv[0], auv[1])
        h_est = az - float(gz_pt[0])
        if h_est < float(min_height_m):
            continue
        candidates.append({
            'x_m': round(ax, 3),
            'y_m': round(ay, 3),
            'u_m': round(float(auv[0]), 3),
            'v_m': round(float(auv[1]), 3),
            'z_apex_m': round(az, 3),
            'nadir_h_m': round(h_est, 2),
        })
        if len(candidates) >= int(max_trees):
            break

    return candidates


def _pairwise_curve_exclusion_matrix(
    hyps_a: list[dict[str, Any]],
    hyps_b: list[dict[str, Any]],
    *,
    exclude_weight: float = 14.0,
    min_root_sep_m: float = 1.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(Ka, Kb)` pairwise negative barrier potential and minimum 3D curve separation."""
    Ka, Kb = len(hyps_a), len(hyps_b)
    phi = np.zeros((Ka, Kb), dtype=np.float64)
    min_sep = np.full((Ka, Kb), np.inf, dtype=np.float64)
    if Ka == 0 or Kb == 0:
        return phi, min_sep

    ra = np.array([[h['x_root'], h['y_root']] for h in hyps_a], dtype=np.float64)
    rb = np.array([[h['x_root'], h['y_root']] for h in hyps_b], dtype=np.float64)
    root_sep = np.hypot(ra[:, None, 0] - rb[None, :, 0], ra[:, None, 1] - rb[None, :, 1])

    ca = np.stack([np.asarray(h['curve_xyz'], dtype=np.float64) for h in hyps_a], axis=0)  # (Ka, S, 3)
    cb = np.stack([np.asarray(h['curve_xyz'], dtype=np.float64) for h in hyps_b], axis=0)  # (Kb, S, 3)

    for ia in range(Ka):
        za = ca[ia, :, 2]  # descending top->root
        r_a = float(hyps_a[ia].get('bole_radius_base_m', allometric_bole_radius_v11(hyps_a[ia]['h_corr_m'], 0.5)))
        for ib in range(Kb):
            zb = cb[ib, :, 2]
            z_ov_hi = min(float(za[0]), float(zb[0]))
            z_ov_lo = max(float(za[-1]), float(zb[-1]))
            r_b = float(hyps_b[ib].get('bole_radius_base_m', allometric_bole_radius_v11(hyps_b[ib]['h_corr_m'], 0.5)))
            d_excl = max(1.05, 1.3 * (r_a + r_b) + 0.45)

            if z_ov_hi > z_ov_lo + 1.0:
                zq = np.linspace(z_ov_lo, z_ov_hi, 12, dtype=np.float64)
                # np.interp requires ascending xp -> reverse top->root order
                xa_q = np.interp(zq, za[::-1], ca[ia, ::-1, 0])
                ya_q = np.interp(zq, za[::-1], ca[ia, ::-1, 1])
                xb_q = np.interp(zq, zb[::-1], cb[ib, ::-1, 0])
                yb_q = np.interp(zq, zb[::-1], cb[ib, ::-1, 1])
                d_curve = float(np.min(np.hypot(xa_q - xb_q, ya_q - yb_q)))
            else:
                d_curve = float(root_sep[ia, ib])

            d_min = min(d_curve, float(root_sep[ia, ib]))
            min_sep[ia, ib] = d_min

            pen = 0.0
            if d_curve < d_excl:
                frac_c = (d_excl - d_curve) / d_excl
                pen += float(exclude_weight) * (frac_c * frac_c)
            if root_sep[ia, ib] < float(min_root_sep_m):
                frac_r = (float(min_root_sep_m) - float(root_sep[ia, ib])) / float(min_root_sep_m)
                pen += 0.85 * float(exclude_weight) * (frac_r * frac_r)
            if d_min < 0.75:
                pen += 18.0
            phi[ia, ib] = -pen

    return phi, min_sep


def solve_tile_mutual_exclusion_v11(
    tree_hypotheses: list[list[dict[str, Any]]],
    *,
    max_interact_dist_m: float = 16.0,
    exclude_weight: float = 14.0,
    min_root_sep_m: float = 1.10,
    n_icm_sweeps: int = 8,
) -> dict[str, Any]:
    """Solve joint MAP assignment over competing trees subject to 3D bole mutual exclusion."""
    T = len(tree_hypotheses)
    if T == 0:
        return {
            'selected_indices': [],
            'selected_hyps': [],
            'n_conflicts_resolved': 0,
            'greedy_min_bole_sep_m': float('inf'),
            'min_bole_sep_m': float('inf'),
        }

    unaries = [
        np.array([float(h['score']) for h in hyps], dtype=np.float64) if hyps else np.zeros(1, dtype=np.float64)
        for hyps in tree_hypotheses
    ]
    greedy_k = [int(np.argmax(u)) for u in unaries]
    if T == 1:
        k0 = greedy_k[0]
        return {
            'selected_indices': [k0],
            'selected_hyps': [tree_hypotheses[0][k0]],
            'greedy_indices': [k0],
            'n_conflicts_resolved': 0,
            'greedy_min_bole_sep_m': float('inf'),
            'min_bole_sep_m': float('inf'),
            'pairwise_edges': 0,
        }

    # Build sparse neighbor interaction graph among trees with close top curves / roots
    edges: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    adj: list[list[int]] = [[] for _ in range(T)]
    cent_xy = np.array([
        [float(hyps[0]['curve_xyz'][0, 0]), float(hyps[0]['curve_xyz'][0, 1])] if hyps else [0.0, 0.0]
        for hyps in tree_hypotheses
    ], dtype=np.float64)

    for i in range(T):
        if not tree_hypotheses[i]:
            continue
        for j in range(i + 1, T):
            if not tree_hypotheses[j]:
                continue
            d_apex = math.hypot(float(cent_xy[i, 0] - cent_xy[j, 0]), float(cent_xy[i, 1] - cent_xy[j, 1]))
            if d_apex <= float(max_interact_dist_m):
                phi, sep = _pairwise_curve_exclusion_matrix(
                    tree_hypotheses[i], tree_hypotheses[j],
                    exclude_weight=exclude_weight, min_root_sep_m=min_root_sep_m,
                )
                edges[(i, j)] = (phi, sep)
                adj[i].append(j)
                adj[j].append(i)

    # Exact brute-force joint MAP on small interacting systems (up to 4096 combinations)
    total_comb = 1
    for u in unaries:
        total_comb *= max(1, len(u))
        if total_comb > 4096:
            break

    cur_k = list(greedy_k)
    if total_comb <= 4096 and edges:
        import itertools
        best_val = -np.inf
        best_tuple = tuple(cur_k)
        ranges = [range(len(tree_hypotheses[i])) for i in range(T)]
        for comb in itertools.product(*ranges):
            val = sum(float(unaries[i][comb[i]]) for i in range(T))
            for (i, j), (phi, _) in edges.items():
                val += float(phi[comb[i], comb[j]])
            if val > best_val:
                best_val = val
                best_tuple = comb
        cur_k = list(best_tuple)
    elif edges:
        # Deterministic ICM coordinate ascent + greedy initialization conflict breaking
        for _ in range(int(n_icm_sweeps)):
            changed = False
            for i in range(T):
                if not adj[i]:
                    continue
                cand_vals = unaries[i].copy()
                for j in adj[i]:
                    a, b = (i, j) if i < j else (j, i)
                    phi, _ = edges[(a, b)]
                    cand_vals += phi[:, cur_k[j]] if i < j else phi[cur_k[j], :]
                new_k = int(np.argmax(cand_vals))
                if new_k != cur_k[i]:
                    cur_k[i] = new_k
                    changed = True
            if not changed:
                break

    greedy_min_sep = float('inf')
    min_sep_final = float('inf')
    for (i, j), (_, sep) in edges.items():
        g_val = float(sep[greedy_k[i], greedy_k[j]])
        if g_val < greedy_min_sep:
            greedy_min_sep = g_val
        s_val = float(sep[cur_k[i], cur_k[j]])
        if s_val < min_sep_final:
            min_sep_final = s_val

    n_changed = sum(int(cur_k[i] != greedy_k[i]) for i in range(T))
    selected_hyps = [
        tree_hypotheses[i][cur_k[i]] if tree_hypotheses[i] else {}
        for i in range(T)
    ]
    return {
        'selected_indices': cur_k,
        'selected_hyps': selected_hyps,
        'greedy_indices': greedy_k,
        'n_conflicts_resolved': int(n_changed),
        'greedy_min_bole_sep_m': round(greedy_min_sep, 3) if np.isfinite(greedy_min_sep) else float('inf'),
        'min_bole_sep_m': round(min_sep_final, 3) if np.isfinite(min_sep_final) else float('inf'),
        'pairwise_edges': len(edges),
    }


def _slice_rays_near_xy(rays: dict[str, Any], center_xy: np.ndarray, radius_m: float = 15.0) -> dict[str, Any]:
    """Slice ray dictionary cleanly to points/rays within `radius_m` of `center_xy`."""
    sp = rays['points']
    cx, cy = float(center_xy[0]), float(center_xy[1])
    pt_m = (np.abs(sp[:, 0] - cx) <= radius_m) & (np.abs(sp[:, 1] - cy) <= radius_m)
    S_cal = rays['ray_sensor_xyz']
    n_rays = len(S_cal)
    bot_xyz = rays.get('ray_bot_xyz')
    if bot_xyz is not None and n_rays > 0:
        ray_m = (np.abs(bot_xyz[:, 0] - cx) <= radius_m + 6.0) & (np.abs(bot_xyz[:, 1] - cy) <= radius_m + 6.0)
    else:
        ray_m = np.ones(n_rays, dtype=bool)
    remap = np.full(n_rays, -1, dtype=np.int32)
    remap[ray_m] = np.arange(int(ray_m.sum()), dtype=np.int32)
    rr_sub = rays['ret_ray_idx'][pt_m]
    rr_new = np.where((rr_sub >= 0) & (rr_sub < n_rays), remap[np.clip(rr_sub, 0, max(0, n_rays - 1))], -1)
    return {
        'points': sp[pt_m],
        'intensity_pct': rays['intensity_pct'][pt_m] if 'intensity_pct' in rays else np.zeros(int(pt_m.sum())),
        'pass_idx_ret': rays['pass_idx_ret'][pt_m],
        'wood_weight_ret': rays['wood_weight_ret'][pt_m],
        'ret_ray_idx': rr_new.astype(np.int32),
        'ray_sensor_xyz': S_cal[ray_m],
        'ray_bot_xyz': bot_xyz[ray_m] if bot_xyz is not None else np.zeros((0, 3)),
        'ray_dx_dz': rays['ray_dx_dz'][ray_m],
        'ray_dy_dz': rays['ray_dy_dz'][ray_m],
        'ray_top_z': rays['ray_top_z'][ray_m] if 'ray_top_z' in rays else np.zeros(int(ray_m.sum())),
        'ray_bot_z': rays['ray_bot_z'][ray_m],
        'ray_pass_idx': rays['ray_pass_idx'][ray_m],
        'n_total_pulses': rays.get('n_total_pulses', int(ray_m.sum())),
        'n_calibrated_rays': int(ray_m.sum()),
        'n_passes': rays.get('n_passes', 1),
    }


def _shift_dtm_res(dtm_res: dict[str, Any], du: float, dv: float, half_xy_m: float = 14.0, dxy: float = 0.5) -> dict[str, Any]:
    """Extract a shifted local DTM dict `(u_nb, v_nb)` centered at `(du, dv)` in parent coords (`<0.4 ms`)."""
    nu = int(round((2.0 * half_xy_m) / dxy)) + 1
    u_vec = np.linspace(-half_xy_m, half_xy_m, nu, dtype=np.float64)
    v_vec = u_vec.copy()
    UU, VV = np.meshgrid(u_vec + float(du), v_vec + float(dv), indexing='ij')
    gz, sig, slp = eval_dtm_at_uv(dtm_res, UU.ravel(), VV.ravel(), respect_domain=False)
    gz_g = gz.reshape(nu, nu)
    dom_p = dtm_res.get('valid_domain')
    if dom_p is not None:
        h_p = float(dtm_res['half_xy_m'])
        d_p = float(dtm_res['dxy'])
        nu_p, nv_p = dom_p.shape
        iu = np.rint((UU + h_p) / d_p).astype(np.int32)
        iv = np.rint((VV + h_p) / d_p).astype(np.int32)
        in_p = (iu >= 0) & (iu < nu_p) & (iv >= 0) & (iv < nv_p)
        dom = np.where(in_p, dom_p[np.clip(iu, 0, nu_p - 1), np.clip(iv, 0, nv_p - 1)], False)
    else:
        dom = np.ones((nu, nu), dtype=bool)
    return {
        'gz_grid': gz_g,
        'sigma_dtm_grid': sig.reshape(nu, nu),
        'slope_deg_grid': slp.reshape(nu, nu),
        'valid_domain': dom,
        'u_centers': u_vec,
        'v_centers': v_vec,
        'half_xy_m': float(half_xy_m),
        'dxy': float(dxy),
        'ground_tin': dtm_res['ground_tin'],
        'cleaned_ground_uvz': dtm_res['cleaned_ground_uvz'],
        'recovered_ground_uvz': dtm_res['recovered_ground_uvz'],
        'pruned_spikes_uvz': dtm_res['pruned_spikes_uvz'],
        'local_slope_deg': float(dtm_res['local_slope_deg']),
        'diag': dict(dtm_res['diag']),
    }


def trace_crop_with_neighbors_v11(
    rays: dict[str, Any],
    apex_xy: np.ndarray | tuple[float, float],
    apex_z: float,
    upslope_unit_en: np.ndarray | None = None,
    *,
    half_xy_m: float = 22.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    beam_sigma_m: float = 0.18,
    use_c99: bool = True,
    max_competing_trees: int = 2,
    max_neighbor_dist_m: float = 10.5,
    ptv3_preds: dict[str, Any] | None = None,
    dl_preds: dict[str, np.ndarray] | None = None,
    spline_samples: np.ndarray | None = None,
    conformal_cqr: dict[str, Any] | None = None,
    apply_tip_bias: bool = True,
    dtm_res: dict[str, Any] | None = None,
    base_trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Trace target tree alongside competing canopy neighbors via joint mutual-exclusion tile graph."""
    axy, R_uv = build_local_rotation(apex_xy, upslope_unit_en)
    sp = rays['points']
    if dtm_res is None:
        pts_uv = (sp[:, :2] - axy[None, :]) @ R_uv
        pts_uvz = np.column_stack((pts_uv, sp[:, 2]))
        is_last_or_single = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
        dtm_res = invert_bare_earth_v11(
            pts_uvz, sp[:, 3], half_xy_m=half_xy_m, dxy=dxy, is_last_or_single=is_last_or_single,
        )

    z_min: float | None = None
    if base_trace is None:
        z_min = float(np.percentile(sp[:, 2], 1.0))
        vol_t, pv_t = build_conical_beer_lambert_v11(
            rays, axy, upslope_unit_en, apex_z, z_min,
            half_xy_m=half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
        )
        res_t = trace_stem_v11(
            vol_t, rays, pass_vols=pv_t, dtm_res=dtm_res, ptv3_preds=ptv3_preds, dl_preds=dl_preds,
            spline_samples=spline_samples, conformal_cqr=conformal_cqr,
            apply_tip_bias=apply_tip_bias, use_c99=use_c99,
        )
    else:
        res_t = base_trace

    close_nbs = sorted(
        [nb for nb in res_t['neighbors'] if float(nb['dist_m']) <= float(max_neighbor_dist_m)],
        key=lambda nb: float(nb['dist_m']),
    )[:max_competing_trees]
    if not close_nbs or len(res_t['top_k_hypotheses']) < 2:
        out = dict(res_t)
        out['graph_diag'] = {
            'n_active_neighbors': 0,
            'changed_by_graph': False,
            'greedy_height_m': res_t['height_m'],
            'min_bole_sep_m': float('inf'),
        }
        return out

    if z_min is None:
        z_min = float(np.min(sp[:, 2]))

    tree_hyps: list[list[dict[str, Any]]] = [res_t['top_k_hypotheses']]
    for nb in close_nbs:
        nb_xy = axy + np.array([nb['u_m'], nb['v_m']]) @ R_uv.T
        nb_z = float(nb['z_apex_m'])
        rays_nb = _slice_rays_near_xy(rays, nb_xy, radius_m=15.0)
        if rays_nb['n_calibrated_rays'] < 10 or len(rays_nb['points']) < 30:
            continue
        dtm_nb = _shift_dtm_res(dtm_res, float(nb['u_m']), float(nb['v_m']), half_xy_m=14.0, dxy=dxy)
        vol_n, pv_n = build_conical_beer_lambert_v11(
            rays_nb, nb_xy, upslope_unit_en, nb_z, z_min,
            half_xy_m=14.0, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
            include_pass_bl=False, max_pass_buckets=2,
        )
        ext_target = [{'u_m': -float(nb['u_m']), 'v_m': -float(nb['v_m']), 'z_apex_m': float(apex_z)}]
        res_n = trace_stem_v11(
            vol_n, rays_nb, pass_vols=pv_n, dtm_res=dtm_nb, external_neighbors=ext_target,
            apply_tip_bias=apply_tip_bias, fast_neighbor_mode=True,
            use_c99=use_c99, k_hyps=16, top_save_hyps=5,
        )
        if res_n['top_k_hypotheses']:
            tree_hyps.append(res_n['top_k_hypotheses'])

    graph_sol = solve_tile_mutual_exclusion_v11(tree_hyps, min_root_sep_m=1.10)
    k0 = int(graph_sol['selected_indices'][0])
    greedy_sep = float(graph_sol.get('greedy_min_bole_sep_m', float('inf')))
    if k0 != 0 and greedy_sep >= 1.15:
        k0 = 0
    chosen = res_t['top_k_hypotheses'][k0]

    out = dict(res_t)
    out['greedy_height_m'] = res_t['height_m']
    out['greedy_root_uv'] = list(res_t['root_uv'])
    if k0 != 0:
        h_new = float(chosen['h_corr_m'])
        h_old = float(res_t['height_m'])
        delta_h = h_new - h_old
        out['height_m'] = h_new
        out['height_raw_m'] = float(chosen['h_raw_m'])
        out['posterior_height_mean_m'] = round(h_new, 2)
        out['posterior_height_mean_raw_m'] = round(float(chosen['h_raw_m']), 2)
        out['posterior_height_map_m'] = round(h_new, 2)
        out['posterior_height_median_m'] = round(h_new, 2)
        out['root_uv'] = [float(chosen['u_root']), float(chosen['v_root'])]
        out['root_xy'] = [float(chosen['x_root']), float(chosen['y_root'])]
        out['root_gz_m'] = float(chosen['gz_m'])
        out['sigma_dtm_m'] = float(chosen['sig_dtm_m'])
        out['slope_deg'] = float(chosen['slope_deg'])
        out['sigma_phys_m'] = float(chosen['sigma_phys_m'])
        if conformal_cqr is not None:
            ci_lo, ci_hi, ciw = apply_normalized_cqr_v11(
                h_new - float(chosen['sigma_phys_m']),
                h_new,
                h_new + float(chosen['sigma_phys_m']),
                float(chosen['sigma_phys_m']),
                conformal_cqr,
                slope_deg=float(chosen['slope_deg']),
            )
            out['posterior_height_ci95_m'] = [round(float(ci_lo), 2), round(float(ci_hi), 2)]
            out['posterior_height_ci95_width_m'] = round(float(ciw), 2)
        else:
            old_ci = res_t.get('posterior_height_ci95_m', [h_old - 1.0, h_old + 1.0])
            out['posterior_height_ci95_m'] = [round(float(old_ci[0]) + delta_h, 2), round(float(old_ci[1]) + delta_h, 2)]
            out['posterior_height_ci95_width_m'] = round(float(out['posterior_height_ci95_m'][1] - out['posterior_height_ci95_m'][0]), 2)
        out['lean_m'] = round(math.hypot(float(chosen['u_root']), float(chosen['v_root'])), 3)
        out['lean_deg'] = round(math.degrees(math.atan2(out['lean_m'], max(float(chosen['h_raw_m']), 5.0))), 2)
        out['traced_curve_xyz'] = chosen['curve_xyz']
        out['traced_curve_uvz'] = chosen['curve_uvz']

    out['graph_diag'] = {
        'n_active_neighbors': len(tree_hyps) - 1,
        'changed_by_graph': bool(k0 != 0),
        'selected_hyp_idx': int(k0),
        'greedy_height_m': float(res_t['height_m']),
        'min_bole_sep_m': graph_sol['min_bole_sep_m'],
        'n_conflicts_resolved': graph_sol['n_conflicts_resolved'],
    }
    return out


def _estimate_upslope_en(pts_xyz: np.ndarray, pts_cls: np.ndarray, center_xy: np.ndarray) -> np.ndarray | None:
    gnd = pts_xyz[(pts_cls == 2) & np.isfinite(pts_xyz).all(axis=1)]
    if len(gnd) < 6:
        return None
    du = gnd[:, 0] - float(center_xy[0])
    dv = gnd[:, 1] - float(center_xy[1])
    X = np.column_stack((np.ones(len(gnd)), du, dv))
    coef, *_ = np.linalg.lstsq(X, gnd[:, 2], rcond=None)
    grad = math.hypot(float(coef[1]), float(coef[2]))
    if math.degrees(math.atan(grad)) < 2.0:
        return None
    return np.array([float(coef[1]) / grad, float(coef[2]) / grad], dtype=np.float64)


def trace_tile_v11(
    rays: dict[str, Any],
    tile_bounds: tuple[float, float, float, float] | None = None,
    core_bounds: tuple[float, float, float, float] | None = None,
    *,
    min_height_m: float = 10.0,
    min_apex_sep_m: float = 2.6,
    max_trees: int = 32,
    crop_half_xy_m: float = 18.0,
    dxy: float = 0.5,
    dz: float = 1.0,
    beam_sigma_m: float = 0.18,
    use_c99: bool = True,
) -> dict[str, Any]:
    """Trace all trees inside a buffered LiDAR tile `(or core_bounds)` with joint bole graph resolution."""
    sp = rays['points']
    if tile_bounds is None:
        xmin, ymin = np.min(sp[:, 0]), np.min(sp[:, 1])
        xmax, ymax = np.max(sp[:, 0]), np.max(sp[:, 1])
        tile_bounds = (float(xmin), float(ymin), float(xmax), float(ymax))
    if core_bounds is None:
        core_bounds = tile_bounds

    cx = 0.5 * (tile_bounds[0] + tile_bounds[2])
    cy = 0.5 * (tile_bounds[1] + tile_bounds[3])
    half_tile = 0.5 * max(tile_bounds[2] - tile_bounds[0], tile_bounds[3] - tile_bounds[1])
    tile_half = float(min(45.0, max(12.0, half_tile)))
    up_tile = _estimate_upslope_en(sp[:, :3], sp[:, 3], np.array([cx, cy]))
    _, R_tile = build_local_rotation((cx, cy), up_tile)

    pts_tile_uv = (sp[:, :2] - np.array([[cx, cy]])) @ R_tile
    pts_tile_uvz = np.column_stack((pts_tile_uv, sp[:, 2]))
    is_last = (sp[:, 4] <= 1) | (sp[:, 5] == sp[:, 4])
    dtm_tile = invert_bare_earth_v11(
        pts_tile_uvz, sp[:, 3], half_xy_m=tile_half, dxy=dxy, is_last_or_single=is_last,
    )

    apices = detect_crop_candidate_apices_v11(
        sp[:, :3], sp[:, 3], np.array([cx, cy]), R_tile, dtm_tile,
        core_bounds=core_bounds, max_trees=max_trees,
        min_apex_sep_m=min_apex_sep_m, min_height_m=min_height_m,
    )
    if not apices:
        return {'trees': [], 'n_trees': 0, 'dtm_diag': dtm_tile['diag'], 'graph_diag': {'n_conflicts_resolved': 0}}

    z_min = float(np.percentile(sp[:, 2], 1.0))
    tree_results: list[dict[str, Any]] = []
    tree_hyps: list[list[dict[str, Any]]] = []
    for ap in apices:
        axy = np.array([ap['x_m'], ap['y_m']], dtype=np.float64)
        up_en = _estimate_upslope_en(sp[:, :3], sp[:, 3], axy)
        _, R_t = build_local_rotation(axy, up_en)
        ext_nbs = []
        for other in apices:
            if other is ap:
                continue
            dxy_en = np.array([other['x_m'] - ap['x_m'], other['y_m'] - ap['y_m']])
            if float(np.linalg.norm(dxy_en)) <= crop_half_xy_m - 1.0:
                ouv = dxy_en @ R_t
                ext_nbs.append({'u_m': float(ouv[0]), 'v_m': float(ouv[1]), 'z_apex_m': float(other['z_apex_m'])})

        vol_i, pv_i = build_conical_beer_lambert_v11(
            rays, axy, up_en, float(ap['z_apex_m']), z_min,
            half_xy_m=crop_half_xy_m, dxy=dxy, dz=dz, beam_sigma_m=beam_sigma_m, use_c99=use_c99,
        )
        res_i = trace_stem_v11(
            vol_i, rays, pass_vols=pv_i, external_neighbors=ext_nbs, use_c99=use_c99,
            k_hyps=16, top_save_hyps=6,
        )
        tree_results.append(res_i)
        tree_hyps.append(res_i['top_k_hypotheses'])

    sol = solve_tile_mutual_exclusion_v11(tree_hyps)
    final_trees: list[dict[str, Any]] = []
    for i, (res_i, k_sel) in enumerate(zip(tree_results, sol['selected_indices'])):
        rec = dict(res_i)
        if res_i['top_k_hypotheses']:
            ch = res_i['top_k_hypotheses'][k_sel]
            rec['height_m'] = float(ch['h_corr_m'])
            rec['height_raw_m'] = float(ch['h_raw_m'])
            rec['root_xy'] = [float(ch['x_root']), float(ch['y_root'])]
            rec['root_uv'] = [float(ch['u_root']), float(ch['v_root'])]
            rec['root_gz_m'] = float(ch['gz_m'])
            rec['sigma_dtm_m'] = float(ch['sig_dtm_m'])
            rec['sigma_phys_m'] = float(ch['sigma_phys_m'])
            rec['traced_curve_xyz'] = ch['curve_xyz']
            rec['traced_curve_uvz'] = ch['curve_uvz']
        rec['tree_idx_in_tile'] = i
        rec['changed_by_graph'] = bool(k_sel != sol['greedy_indices'][i])
        final_trees.append(rec)

    return {
        'trees': final_trees,
        'n_trees': len(final_trees),
        'dtm_diag': dtm_tile['diag'],
        'graph_diag': {
            'n_conflicts_resolved': sol['n_conflicts_resolved'],
            'min_bole_sep_m': sol['min_bole_sep_m'],
            'pairwise_edges': sol['pairwise_edges'],
        },
    }
