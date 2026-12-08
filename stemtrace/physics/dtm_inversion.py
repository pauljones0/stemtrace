"""Joint bare-earth DTM inversion, rootwad spike pruning, ground recovery, and `sigma_dtm` uncertainty."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

MAX_TERRAIN_EDGE_M = 10.0
FLAT_MAX_TERRAIN_EDGE_M = 16.0
FLAT_MAX_TRIANGLE_RELIEF_M = 3.0
SPARSE_MAX_TERRAIN_EDGE_M = 20.0


def _grid_vectors(half_xy_m: float, dxy: float) -> tuple[np.ndarray, np.ndarray]:
    n = int(round((2.0 * float(half_xy_m)) / float(dxy))) + 1
    c = np.linspace(-float(half_xy_m), float(half_xy_m), n, dtype=np.float64)
    return c, c.copy()


def estimate_local_slope_deg(
    ground_uvz: np.ndarray,
    xy: np.ndarray | tuple[float, float] = (0.0, 0.0),
    radius_m: float = 12.0,
) -> float:
    """Estimate robust planar terrain slope angle in degrees around `xy`."""
    g = np.asarray(ground_uvz, dtype=np.float64)
    if len(g) < 6:
        return 0.0
    xy_arr = np.asarray(xy, dtype=np.float64)[:2]
    d = np.hypot(g[:, 0] - xy_arr[0], g[:, 1] - xy_arr[1])
    for r in (radius_m, 20.0, 35.0):
        sub = g[d <= r]
        if len(sub) >= 8:
            break
    else:
        sub = g
    if len(sub) < 6:
        return 0.0
    du = sub[:, 0] - xy_arr[0]
    dv = sub[:, 1] - xy_arr[1]
    X = np.column_stack((np.ones(len(sub), dtype=np.float64), du, dv))
    w = np.ones(len(sub), dtype=np.float64)
    coef = np.zeros(3, dtype=np.float64)
    for _ in range(3):
        Xw = X * w[:, None]
        ATA = Xw.T @ X + 1e-6 * np.eye(3)
        coef = np.linalg.solve(ATA, Xw.T @ sub[:, 2])
        res = np.abs(sub[:, 2] - X @ coef)
        scale = max(0.15, 1.4826 * float(np.median(res)))
        w = 1.0 / np.maximum(1.0, res / scale)
    grad = math.hypot(float(coef[1]), float(coef[2]))
    return float(math.degrees(math.atan(grad)))


class ClassifiedGroundTIN:
    """Delaunay TIN over clean/inverted bare-earth ground points with triangle quality gating."""

    def __init__(self, ground_xyz: np.ndarray, max_edge_m: float = MAX_TERRAIN_EDGE_M):
        pts = np.asarray(ground_xyz, dtype=np.float64)[:, :3]
        self.points = pts
        self.max_edge_m = float(max_edge_m)
        self.tri = None
        self.max_edge = np.zeros(0, dtype=np.float64)
        self.relief = np.zeros(0, dtype=np.float64)
        self.valid_strict = np.zeros(0, dtype=bool)
        self.valid_relaxed = np.zeros(0, dtype=bool)
        self.valid_sparse = np.zeros(0, dtype=bool)
        self._kdtree = None

        if len(pts) < 3:
            return
        self._kdtree = cKDTree(pts[:, :2])
        try:
            tri = Delaunay(pts[:, :2])
        except Exception:
            return
        self.tri = tri
        verts = tri.simplices
        p0, p1, p2 = pts[verts[:, 0]], pts[verts[:, 1]], pts[verts[:, 2]]
        e01 = np.hypot(p0[:, 0] - p1[:, 0], p0[:, 1] - p1[:, 1])
        e12 = np.hypot(p1[:, 0] - p2[:, 0], p1[:, 1] - p2[:, 1])
        e20 = np.hypot(p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1])
        max_edge = np.maximum(e01, np.maximum(e12, e20))
        z_tri = np.column_stack((p0[:, 2], p1[:, 2], p2[:, 2]))
        relief = z_tri.max(axis=1) - z_tri.min(axis=1)

        self.max_edge = max_edge
        self.relief = relief
        self.valid_strict = max_edge <= self.max_edge_m
        self.valid_relaxed = self.valid_strict | (
            (max_edge <= FLAT_MAX_TERRAIN_EDGE_M) & (relief <= FLAT_MAX_TRIANGLE_RELIEF_M)
        )
        self.valid_sparse = self.valid_relaxed | (max_edge <= SPARSE_MAX_TERRAIN_EDGE_M)

    @property
    def n_points(self) -> int:
        return int(len(self.points))

    def _valid_mask(self, *, allow_sparse: bool = False) -> np.ndarray:
        return self.valid_sparse if allow_sparse else self.valid_relaxed

    def elevations(
        self,
        xy: np.ndarray,
        *,
        allow_sparse: bool = False,
        fallback_idw: bool = False,
    ) -> np.ndarray:
        """Interpolate bare-earth Z at 2D query coordinates `(M, 2)`."""
        xy_arr = np.asarray(xy, dtype=np.float64)
        out = np.full(len(xy_arr), np.nan, dtype=np.float64)
        if self.tri is None or len(xy_arr) == 0:
            if fallback_idw and self._kdtree is not None and len(self.points) >= 1 and len(xy_arr):
                k = min(4, len(self.points))
                dist, idx = self._kdtree.query(xy_arr[:, :2], k=k)
                if k == 1:
                    return self.points[idx, 2].astype(np.float64)
                w = 1.0 / np.maximum(dist, 0.25) ** 2
                return np.sum(w * self.points[idx, 2], axis=1) / np.sum(w, axis=1)
            return out

        valid = self._valid_mask(allow_sparse=allow_sparse)
        simplices = self.tri.find_simplex(xy_arr[:, :2])
        good = (simplices >= 0)
        good_idx = np.flatnonzero(good)
        if len(good_idx):
            s_good = simplices[good_idx]
            keep = valid[s_good]
            g2 = good_idx[keep]
            s2 = s_good[keep]
            if len(g2):
                trans = self.tri.transform[s2]
                bary_xy = np.einsum('nij,nj->ni', trans[:, :2, :2], xy_arr[g2, :2] - trans[:, 2, :])
                w0 = bary_xy[:, 0]
                w1 = bary_xy[:, 1]
                w2 = 1.0 - w0 - w1
                vtx = self.tri.simplices[s2]
                out[g2] = (
                    w0 * self.points[vtx[:, 0], 2]
                    + w1 * self.points[vtx[:, 1], 2]
                    + w2 * self.points[vtx[:, 2], 2]
                )

        if fallback_idw and self._kdtree is not None:
            miss = np.flatnonzero(~np.isfinite(out))
            if len(miss):
                k = min(4, len(self.points))
                dist, idx = self._kdtree.query(xy_arr[miss, :2], k=k)
                if k == 1:
                    out[miss] = self.points[idx, 2]
                else:
                    w = 1.0 / np.maximum(dist, 0.25) ** 2
                    out[miss] = np.sum(w * self.points[idx, 2], axis=1) / np.sum(w, axis=1)
        return out

    def ray_segments(
        self,
        direction: np.ndarray,
        apex_xy: np.ndarray | tuple[float, float] = (0.0, 0.0),
        max_dist_m: float = 28.0,
        step_m: float = 0.25,
        *,
        allow_sparse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample terrain segments along unit direction `(du, dv)` from `apex_xy`."""
        d = np.asarray(direction, dtype=np.float64)[:2]
        norm = max(float(np.linalg.norm(d)), 1e-12)
        d = d / norm
        axy = np.asarray(apex_xy, dtype=np.float64)[:2]
        rs = np.arange(0.0, float(max_dist_m) + 0.5 * step_m, step_m, dtype=np.float64)
        pts_xy = axy[None, :] + rs[:, None] * d[None, :]
        zs = self.elevations(pts_xy, allow_sparse=allow_sparse, fallback_idw=False)
        ok = np.isfinite(zs[:-1]) & np.isfinite(zs[1:])
        return rs[:-1][ok], rs[1:][ok], zs[:-1][ok], zs[1:][ok]


def _prune_rootwad_spikes(gnd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify and remove asymmetric positive stump/rootwad spikes in classified ground."""
    n = len(gnd)
    if n < 12:
        return np.ones(n, dtype=bool), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    ref_stride = max(1, n // 3000)
    ref_gnd = gnd[::ref_stride]
    tree = cKDTree(ref_gnd[:, :2])
    k = min(24, len(ref_gnd))
    dists, idxs = tree.query(gnd[:, :2], k=k)

    du_all = ref_gnd[idxs, 0] - gnd[:, 0:1]
    dv_all = ref_gnd[idxs, 1] - gnd[:, 1:2]
    z_nb = ref_gnd[idxs, 2]
    z_self = gnd[:, 2:3]

    # Prefer outer annular ring [1.15m, 7.5m] so a stump cluster <= 2m wide cannot anchor its own fit
    ring = (dists >= 1.15) & (dists <= 7.5)
    ring_cnt = ring.sum(axis=1)
    fallback_ring = (dists >= 0.35) & (dists <= 9.0)
    use_m = np.where(ring_cnt[:, None] >= 6, ring, fallback_ring)
    use_m &= (dists > 1e-4)

    X = np.stack((np.ones_like(du_all), du_all, dv_all), axis=-1)
    w = use_m.astype(np.float64) / np.maximum(dists, 1.0)
    eye3 = 1e-4 * np.eye(3, dtype=np.float64)[None, :, :]
    coef = np.zeros((n, 3), dtype=np.float64)

    for _ in range(2):
        Xw = X * w[:, :, None]
        ATA = np.einsum('nki,nkj->nij', Xw, X) + eye3
        ATb = np.einsum('nki,nk->ni', Xw, z_nb)
        coef = np.linalg.solve(ATA, ATb[..., None])[..., 0]
        pred_nb = np.einsum('nkj,nj->nk', X, coef)
        err_nb = z_nb - pred_nb
        # Asymmetric Huber: penalize positive outliers in neighbor ring harder than negative
        scale = np.where(err_nb > 0.25, 0.25 / np.maximum(err_nb, 0.25), 1.0)
        scale = np.where(err_nb < -0.55, 0.40, scale)
        w = (use_m.astype(np.float64) / np.maximum(dists, 1.0)) * scale

    z_plane = coef[:, 0]
    res = gnd[:, 2] - z_plane
    tans = np.hypot(coef[:, 1], coef[:, 2])

    # Ridge guard: a real elongated ridge stays elevated for >= 3 ring neighbors at 2.0..7.0 m
    pred_nb = np.einsum('nkj,nj->nk', X, coef)
    ridge_ring = (dists >= 2.0) & (dists <= 7.0)
    peer_anom = ridge_ring & ((z_nb - pred_nb) > 0.35) & (np.abs(z_nb - z_self) <= 0.45)
    n_peer = peer_anom.sum(axis=1)

    has_support = use_m.sum(axis=1) >= 6
    thresh = np.maximum(0.45, 0.28 + 0.22 * np.minimum(tans, 1.5))
    spike = has_support & (res > thresh) & (n_peer < 3)
    return ~spike, res, tans


def _recover_unlabeled_ground(
    clean_gnd: np.ndarray,
    non_gnd: np.ndarray,
    is_last_or_single: np.ndarray | None,
    p_ground_non_gnd: np.ndarray | None = None,
) -> np.ndarray:
    """Recover true bare-earth points left unlabeled inside canopy-occluded voids."""
    if len(clean_gnd) < 6 or len(non_gnd) == 0:
        return np.empty((0, 3), dtype=np.float64)

    cand_mask = np.isfinite(non_gnd).all(axis=1)
    if is_last_or_single is not None and p_ground_non_gnd is not None:
        pg_ng = np.asarray(p_ground_non_gnd, dtype=np.float64)
        cand_mask &= (np.asarray(is_last_or_single, dtype=bool) & (pg_ng >= 0.20)) | (pg_ng >= 0.78)
    elif is_last_or_single is not None:
        cand_mask &= np.asarray(is_last_or_single, dtype=bool)
    elif p_ground_non_gnd is not None:
        cand_mask &= np.asarray(p_ground_non_gnd, dtype=np.float64) >= 0.78
    cands = non_gnd[cand_mask, :3]
    if len(cands) == 0:
        return np.empty((0, 3), dtype=np.float64)

    # Pre-bin into 1.5m macro-cells FIRST (< 5 ms) to reduce 300k+ points to <= 900 cell minima
    cell_u = np.floor(cands[:, 0] / 1.5).astype(np.int64)
    cell_v = np.floor(cands[:, 1] / 1.5).astype(np.int64)
    keys = cell_u * 100003 + cell_v
    order = np.lexsort((cands[:, 2], keys))
    k_sorted = keys[order]
    first_idx = np.empty(len(k_sorted), dtype=bool)
    first_idx[0] = True
    first_idx[1:] = k_sorted[1:] != k_sorted[:-1]
    mins_cand = cands[order[first_idx]]

    gnd_kd = clean_gnd[::max(1, len(clean_gnd) // 4500)]
    tree_g = cKDTree(gnd_kd[:, :2])
    d_nn, _ = tree_g.query(mins_cand[:, :2], k=1)
    mins = mins_cand[d_nn >= 2.0]
    if len(mins) == 0:
        return np.empty((0, 3), dtype=np.float64)

    tin_init = ClassifiedGroundTIN(gnd_kd, max_edge_m=MAX_TERRAIN_EDGE_M)
    z_ref = tin_init.elevations(mins[:, :2], allow_sparse=True, fallback_idw=True)
    plausible = np.isfinite(z_ref) & (mins[:, 2] <= z_ref + 0.35) & (mins[:, 2] >= z_ref - 8.0)
    mins = mins[plausible]
    mins_ref = z_ref[plausible]
    if len(mins) == 0:
        return np.empty((0, 3), dtype=np.float64)

    if len(mins) >= 2:
        comb = np.vstack((gnd_kd[:, :3], mins))
        tree_all = cKDTree(comb[:, :2])
        d_m, idx_m = tree_all.query(mins[:, :2], k=min(6, len(comb)))
        nbr_z = comb[idx_m, 2]
        nbr_mask = d_m > 0.05
        med_nbr = np.array([
            float(np.median(nbr_z[i, nbr_mask[i]])) if nbr_mask[i].any() else float(mins_ref[i])
            for i in range(len(mins))
        ], dtype=np.float64)
        ok_m = np.abs(mins[:, 2] - med_nbr) <= 2.2
        mins = mins[ok_m]

    return mins


@lru_cache(maxsize=8)
def _biharmonic_csc(nu: int, nv: int) -> sparse.csc_matrix:
    """Cached 2D thin-plate biharmonic operator (nullspace = arbitrary planar slopes)."""
    N = nu * nv

    def _idx(iu_arr: np.ndarray, iv_arr: np.ndarray) -> np.ndarray:
        return iu_arr * nv + iv_arr

    iu, iv = np.meshgrid(np.arange(1, nu - 1), np.arange(nv), indexing='ij')
    iu, iv = iu.ravel(), iv.ravel()
    m_u = len(iu)
    r_u = np.arange(m_u)
    D_uu = sparse.csr_matrix(
        (
            np.concatenate([np.ones(m_u), -2.0 * np.ones(m_u), np.ones(m_u)]),
            (np.concatenate([r_u, r_u, r_u]), np.concatenate([_idx(iu - 1, iv), _idx(iu, iv), _idx(iu + 1, iv)])),
        ),
        shape=(m_u, N),
    )

    iu, iv = np.meshgrid(np.arange(nu), np.arange(1, nv - 1), indexing='ij')
    iu, iv = iu.ravel(), iv.ravel()
    m_v = len(iu)
    r_v = np.arange(m_v)
    D_vv = sparse.csr_matrix(
        (
            np.concatenate([np.ones(m_v), -2.0 * np.ones(m_v), np.ones(m_v)]),
            (np.concatenate([r_v, r_v, r_v]), np.concatenate([_idx(iu, iv - 1), _idx(iu, iv), _idx(iu, iv + 1)])),
        ),
        shape=(m_v, N),
    )

    iu, iv = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing='ij')
    iu, iv = iu.ravel(), iv.ravel()
    m_uv = len(iu)
    r_uv = np.arange(m_uv)
    D_uv = sparse.csr_matrix(
        (
            np.concatenate([np.ones(m_uv), -np.ones(m_uv), -np.ones(m_uv), np.ones(m_uv)]),
            (
                np.concatenate([r_uv, r_uv, r_uv, r_uv]),
                np.concatenate([_idx(iu, iv), _idx(iu + 1, iv), _idx(iu, iv + 1), _idx(iu + 1, iv + 1)]),
            ),
        ),
        shape=(m_uv, N),
    )
    return (D_uu.T @ D_uu + D_vv.T @ D_vv + 2.0 * (D_uv.T @ D_uv)).tocsc()


def _solve_thin_plate_dtm(
    nu: int,
    nv: int,
    dxy: float,
    z_obs: np.ndarray,
    w_obs: np.ndarray,
    z_prior: np.ndarray,
    lambda_tp: float = 0.18,
    lambda_anch: float = 1e-3,
) -> np.ndarray:
    """Solve sparse 2D thin-plate biharmonic DTM (zero curvature penalty on planar slopes)."""
    w_flat = w_obs.ravel()
    obs_mask = w_flat > 0.0
    rhs = np.where(obs_mask, w_flat * z_obs.ravel(), lambda_anch * z_prior.ravel())
    W = sparse.diags(np.where(obs_mask, w_flat, lambda_anch), 0, format='csc')
    A = W + (float(lambda_tp) / max(dxy, 0.25)) * _biharmonic_csc(int(nu), int(nv))
    return spsolve(A, rhs).reshape(nu, nv).astype(np.float64)


def invert_bare_earth_v11(
    pts_uvz: np.ndarray,
    pts_cls: np.ndarray,
    half_xy_m: float = 22.0,
    dxy: float = 0.5,
    *,
    is_last_or_single: np.ndarray | None = None,
    valid_ground_mask: np.ndarray | None = None,
    p_ground: np.ndarray | None = None,
) -> dict[str, Any]:
    """Invert bare-earth DTM + uncertainty field `sigma_dtm(u, v)` in fall-line coordinates."""
    pts = np.asarray(pts_uvz, dtype=np.float64)[:, :3]
    cls = np.asarray(pts_cls, dtype=np.int32)
    u_vec, v_vec = _grid_vectors(half_xy_m, dxy)
    nu, nv = len(u_vec), len(vc_vec := v_vec)

    fin = np.isfinite(pts).all(axis=1)
    gnd_allow = np.asarray(valid_ground_mask, dtype=bool) if (valid_ground_mask is not None and len(valid_ground_mask) == len(pts)) else np.ones(len(pts), dtype=bool)
    has_pg = p_ground is not None and len(p_ground) == len(pts)
    pg_arr = np.clip(np.asarray(p_ground, dtype=np.float64), 0.0, 1.0) if has_pg else None

    if pg_arr is not None:
        raw_gnd_mask = (cls == 2) & fin & gnd_allow & (pg_arr >= 0.25)
        if int(raw_gnd_mask.sum()) < 8:
            raw_gnd_mask = (cls == 2) & fin & gnd_allow & (pg_arr >= 0.10)
        if int(raw_gnd_mask.sum()) < 8:
            raw_gnd_mask = (cls == 2) & fin
    else:
        raw_gnd_mask = (cls == 2) & fin & gnd_allow
        if int(raw_gnd_mask.sum()) < 8 and valid_ground_mask is not None:
            raw_gnd_mask = (cls == 2) & fin

    raw_gnd = pts[raw_gnd_mask]
    non_gnd_mask = (cls != 2) & fin
    non_gnd = pts[non_gnd_mask]

    if len(raw_gnd) < 6:
        nan_grid = np.full((nu, nv), np.nan, dtype=np.float64)
        sig_fallback = np.full((nu, nv), 1.5, dtype=np.float64)
        return {
            'gz_grid': nan_grid,
            'sigma_dtm_grid': sig_fallback,
            'slope_deg_grid': np.zeros((nu, nv), dtype=np.float64),
            'valid_domain': np.zeros((nu, nv), dtype=bool),
            'u_centers': u_vec,
            'v_centers': v_vec,
            'half_xy_m': float(half_xy_m),
            'dxy': float(dxy),
            'ground_tin': ClassifiedGroundTIN(raw_gnd, MAX_TERRAIN_EDGE_M),
            'cleaned_ground_uvz': raw_gnd,
            'recovered_ground_uvz': np.empty((0, 3), dtype=np.float64),
            'pruned_spikes_uvz': np.empty((0, 3), dtype=np.float64),
            'local_slope_deg': 0.0,
            'diag': {
                'n_raw_ground': int(len(raw_gnd)),
                'n_pruned_spikes': 0,
                'n_recovered_ground': 0,
                'n_clean_ground': int(len(raw_gnd)),
                'sigma_dtm_med_m': 1.5,
            },
        }

    gnd_stride = max(1, len(raw_gnd) // 4500)
    raw_gnd_work = raw_gnd[::gnd_stride]
    pg_work = pg_arr[raw_gnd_mask][::gnd_stride] if pg_arr is not None else None
    is_clean, res_raw, _ = _prune_rootwad_spikes(raw_gnd_work)
    clean_gnd = raw_gnd_work[is_clean]
    spikes_gnd = raw_gnd_work[~is_clean]
    pg_clean = pg_work[is_clean] if pg_work is not None else None
    pg_ng = pg_arr[non_gnd_mask] if pg_arr is not None else None
    recovered_gnd = _recover_unlabeled_ground(
        clean_gnd,
        non_gnd,
        is_last_or_single=None if is_last_or_single is None else is_last_or_single[non_gnd_mask],
        p_ground_non_gnd=pg_ng,
    )
    all_gnd = np.vstack((clean_gnd, recovered_gnd)) if len(recovered_gnd) else clean_gnd
    if pg_clean is not None:
        all_pg = np.concatenate((pg_clean, np.full(len(recovered_gnd), 0.85, dtype=np.float64)))
    else:
        all_pg = None

    # Solve thin-plate biharmonic DTM on adaptive coarse lattice `dtm_dxy >= 1.0 m` (`~8 ms`)
    dtm_dxy = max(float(dxy), 1.0)
    uc_vec, vc_vec = _grid_vectors(half_xy_m, dtm_dxy)
    nu_c, nv_c = len(uc_vec), len(vc_vec)

    iu = np.rint((all_gnd[:, 0] + float(half_xy_m)) / dtm_dxy).astype(np.int32)
    iv = np.rint((all_gnd[:, 1] + float(half_xy_m)) / dtm_dxy).astype(np.int32)
    in_b = (iu >= 0) & (iu < nu_c) & (iv >= 0) & (iv < nv_c)

    z_obs = np.zeros((nu_c, nv_c), dtype=np.float64)
    w_obs = np.zeros((nu_c, nv_c), dtype=np.float64)
    rough_cell = np.zeros((nu_c, nv_c), dtype=np.float64)

    if in_b.any():
        iu_b, iv_b, z_b = iu[in_b], iv[in_b], all_gnd[in_b, 2]
        flat_c = iu_b * nv_c + iv_b
        ord_c = np.lexsort((z_b, flat_c))
        fc_s = flat_c[ord_c]
        zb_s = z_b[ord_c]
        uniq_c, starts, counts = np.unique(fc_s, return_index=True, return_counts=True)
        c_m1 = counts - 1
        i_q50 = starts + np.rint(0.50 * c_m1).astype(np.int32)
        i_q25 = starts + np.rint(0.25 * c_m1).astype(np.int32)
        i_q75 = starts + np.rint(0.75 * c_m1).astype(np.int32)
        iqr_v = np.where(counts > 1, np.clip(zb_s[i_q75] - zb_s[i_q25], 0.03, 1.5), 0.04)
        w_v = np.where(counts == 1, 8.0, np.minimum(40.0, 6.0 * counts.astype(np.float64)) / (1.0 + 4.0 * iqr_v * iqr_v))
        if all_pg is not None and in_b.any():
            pg_b_s = all_pg[in_b][ord_c]
            pg_cell = np.add.reduceat(pg_b_s, starts) / np.maximum(counts.astype(np.float64), 1.0)
            w_v = w_v * (0.35 + 0.65 * np.clip(pg_cell, 0.0, 1.0))
        z_obs.ravel()[uniq_c] = zb_s[i_q50]
        w_obs.ravel()[uniq_c] = w_v
        rough_cell.ravel()[uniq_c] = iqr_v

    # Downsample TIN node set <= 4500 pts for O(ms) Delaunay queries while dense cells anchor thin-plate grid
    gnd_tin_pts = all_gnd[::max(1, len(all_gnd) // 4500)]
    tin_clean = ClassifiedGroundTIN(gnd_tin_pts, MAX_TERRAIN_EDGE_M)
    UU_c, VV_c = np.meshgrid(uc_vec, vc_vec, indexing='ij')
    uv_flat_c = np.column_stack((UU_c.ravel(), VV_c.ravel()))
    z_tin_hull_c = tin_clean.elevations(uv_flat_c, allow_sparse=True, fallback_idw=False).reshape(nu_c, nv_c)
    z_prior_c = tin_clean.elevations(uv_flat_c, allow_sparse=True, fallback_idw=True).reshape(nu_c, nv_c)
    if not np.isfinite(z_prior_c).all():
        med_g = float(np.median(all_gnd[:, 2]))
        z_prior_c = np.where(np.isfinite(z_prior_c), z_prior_c, med_g)

    obs_mask_c = w_obs > 0.0
    dist_obs_c = distance_transform_edt(~obs_mask_c) * dtm_dxy

    # Exact barycentric TIN centering at well-sampled nodes prevents sloped-cell binning bias
    has_tin = np.isfinite(z_tin_hull_c)
    obs_near = has_tin & (dist_obs_c <= 1.8)
    z_obs_tp = np.where(has_tin, z_tin_hull_c, z_obs)
    w_obs_tp = np.where(obs_mask_c & has_tin, np.maximum(w_obs, 12.0), np.where(obs_near, 8.0, w_obs))

    gz_grid_c = _solve_thin_plate_dtm(nu_c, nv_c, dtm_dxy, z_obs_tp, w_obs_tp, z_prior_c, lambda_tp=0.18)

    grad_u_c, grad_v_c = np.gradient(gz_grid_c, dtm_dxy, dtm_dxy)
    tan_grid_c = np.hypot(grad_u_c, grad_v_c)
    slope_deg_c = np.degrees(np.arctan(tan_grid_c))

    valid_domain_c = has_tin | (dist_obs_c <= 8.0)
    rough_sm_c = gaussian_filter(rough_cell, sigma=max(0.7, 0.7 / dtm_dxy))

    spike_dens_c = np.zeros((nu_c, nv_c), dtype=np.float64)
    if len(spikes_gnd):
        siu = np.rint((spikes_gnd[:, 0] + float(half_xy_m)) / dtm_dxy).astype(np.int32)
        siv = np.rint((spikes_gnd[:, 1] + float(half_xy_m)) / dtm_dxy).astype(np.int32)
        ok_s = (siu >= 0) & (siu < nu_c) & (siv >= 0) & (siv < nv_c)
        if ok_s.any():
            np.add.at(spike_dens_c, (siu[ok_s], siv[ok_s]), 1.0)
    spike_sm_c = gaussian_filter(spike_dens_c, sigma=max(0.8, 0.8 / dtm_dxy))

    sigma_dtm_c = np.clip(
        np.sqrt(
            0.05 ** 2
            + (0.28 * dist_obs_c * np.maximum(0.18, tan_grid_c)) ** 2
            + (0.65 * rough_sm_c) ** 2
            + (0.14 * np.minimum(spike_sm_c, 2.5)) ** 2
        ),
        0.05, 4.0,
    )

    # Upsample coarse solve cleanly to requested `(nu, nv)` grid (`~0.3 ms`)
    if (nu_c, nv_c) == (nu, nv):
        gz_grid, sigma_dtm, slope_deg_grid, valid_domain = gz_grid_c, sigma_dtm_c, slope_deg_c, valid_domain_c
    else:
        fu = np.clip((u_vec + float(half_xy_m)) / dtm_dxy, 0.0, max(0.0, nu_c - 1.000001))
        fv = np.clip((v_vec + float(half_xy_m)) / dtm_dxy, 0.0, max(0.0, nv_c - 1.000001))
        iu0 = np.clip(np.floor(fu).astype(np.int32), 0, max(0, nu_c - 2))
        iv0 = np.clip(np.floor(fv).astype(np.int32), 0, max(0, nv_c - 2))
        du_v, dv_v = (fu - iu0)[:, None], (fv - iv0)[None, :]
        w00 = (1.0 - du_v) * (1.0 - dv_v)
        w10 = du_v * (1.0 - dv_v)
        w01 = (1.0 - du_v) * dv_v
        w11 = du_v * dv_v

        def _up(a: np.ndarray) -> np.ndarray:
            return (
                w00 * a[iu0[:, None], iv0[None, :]]
                + w10 * a[iu0[:, None] + 1, iv0[None, :]]
                + w01 * a[iu0[:, None], iv0[None, :] + 1]
                + w11 * a[iu0[:, None] + 1, iv0[None, :] + 1]
            )

        gz_grid = _up(gz_grid_c)
        sigma_dtm = _up(sigma_dtm_c)
        slope_deg_grid = _up(slope_deg_c)
        iun = np.clip(np.rint(fu).astype(np.int32), 0, nu_c - 1)
        ivn = np.clip(np.rint(fv).astype(np.int32), 0, nv_c - 1)
        valid_domain = valid_domain_c[iun[:, None], ivn[None, :]]

    ground_tin = tin_clean
    local_slope_deg = estimate_local_slope_deg(gnd_tin_pts, (0.0, 0.0))
    return {
        'gz_grid': gz_grid,
        'sigma_dtm_grid': sigma_dtm,
        'slope_deg_grid': slope_deg_grid,
        'valid_domain': valid_domain,
        'u_centers': u_vec,
        'v_centers': v_vec,
        'half_xy_m': float(half_xy_m),
        'dxy': float(dxy),
        'ground_tin': ground_tin,
        'cleaned_ground_uvz': clean_gnd,
        'recovered_ground_uvz': recovered_gnd,
        'pruned_spikes_uvz': spikes_gnd,
        'local_slope_deg': float(local_slope_deg),
        'diag': {
            'n_raw_ground': int(len(raw_gnd)),
            'n_pruned_spikes': int(len(spikes_gnd)),
            'n_recovered_ground': int(len(recovered_gnd)),
            'n_clean_ground': int(len(clean_gnd)),
            'max_spike_res_m': round(float(np.max(res_raw[~is_clean])), 3) if len(spikes_gnd) else 0.0,
            'sigma_dtm_med_m': round(float(np.median(sigma_dtm)), 4),
            'sigma_dtm_center_m': round(float(sigma_dtm[nu // 2, nv // 2]), 4),
            'local_slope_deg': round(float(local_slope_deg), 2),
        },
    }


def eval_dtm_at_uv(
    dtm_res: dict[str, Any],
    u: np.ndarray | float,
    v: np.ndarray | float,
    *,
    respect_domain: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly evaluate `(gz, sigma_dtm, slope_deg)` from an `invert_bare_earth_v11` dict."""
    u_arr = np.atleast_1d(np.asarray(u, dtype=np.float64))
    v_arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
    gz_grid = dtm_res['gz_grid']
    sig_grid = dtm_res['sigma_dtm_grid']
    slp_grid = dtm_res['slope_deg_grid']
    dom = dtm_res.get('valid_domain')
    nu, nv = gz_grid.shape
    half_xy = float(dtm_res['half_xy_m'])
    dxy = float(dtm_res['dxy'])

    fu_raw = (u_arr + half_xy) / dxy
    fv_raw = (v_arr + half_xy) / dxy
    in_bounds = (fu_raw >= -0.01) & (fu_raw <= nu - 0.99) & (fv_raw >= -0.01) & (fv_raw <= nv - 0.99)
    fu = np.clip(fu_raw, 0.0, max(0.0, nu - 1.000001))
    fv = np.clip(fv_raw, 0.0, max(0.0, nv - 1.000001))
    iu0 = np.clip(np.floor(fu).astype(np.int32), 0, max(0, nu - 2))
    iv0 = np.clip(np.floor(fv).astype(np.int32), 0, max(0, nv - 2))
    du = fu - iu0
    dv = fv - iv0
    w00 = (1.0 - du) * (1.0 - dv)
    w10 = du * (1.0 - dv)
    w01 = (1.0 - du) * dv
    w11 = du * dv

    def _interp(arr: np.ndarray) -> np.ndarray:
        return (
            w00 * arr[iu0, iv0]
            + w10 * arr[iu0 + 1, iv0]
            + w01 * arr[iu0, iv0 + 1]
            + w11 * arr[iu0 + 1, iv0 + 1]
        )

    gz_val = _interp(gz_grid)
    sig_val = _interp(sig_grid)
    slp_val = _interp(slp_grid)
    if respect_domain:
        ok = in_bounds.copy()
        if dom is not None:
            iun = np.clip(np.rint(fu).astype(np.int32), 0, nu - 1)
            ivn = np.clip(np.rint(fv).astype(np.int32), 0, nv - 1)
            ok &= dom[iun, ivn]
        gz_val = np.where(ok, gz_val, np.nan)
    return gz_val, sig_val, slp_val
