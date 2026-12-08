"""Phase 9 (`v13`) 3D Ray-Traced Synthetic Structures ("Fake Tall Trees") & Multi-Sensor Steep-Cliff Simulator.

Generates physically realistic non-tree structures in the canonical 9-class SylvaOmni schema:
    0: Ground
    1: TreeWood
    2: TreeLeaf
    3: LowVeg
    4: Building (gable/hip cabins, warehouses, ranger stations)
    5: Tower (USFS steel-lattice fire lookouts, guyed radio masts, HV pylons, tower cranes)
    6: Powerline (parabolic catenary conductors)
    7: Pole (utility poles, streetlamps, fence runs)
    8: VehicleBridge (trucks/cars/deck spans)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from stemtrace.physics.virtual_als_sim import _estimate_native_ground_z, simulate_steep_als_crop

OMNI_CLASSES_V13: tuple[str, ...] = (
    'Ground',
    'TreeWood',
    'TreeLeaf',
    'LowVeg',
    'Building',
    'Tower',
    'Powerline',
    'Pole',
    'VehicleBridge',
)
NUM_CLASSES_V13: int = len(OMNI_CLASSES_V13)
TREE_CLASS_IDS_V13: tuple[int, int] = (1, 2)
NON_TREE_STRUCT_IDS_V13: tuple[int, ...] = (4, 5, 6, 7, 8)


def _sample_segment_points(
    p0: np.ndarray,
    p1: np.ndarray,
    spacing_m: float,
    rng: np.random.Generator,
    *,
    jitter_m: float = 0.03,
    min_pts: int = 4,
) -> np.ndarray:
    """Sample 3D points along line segment [p0, p1] with tiny LiDAR range jitter."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    n = max(min_pts, int(math.ceil(length / max(spacing_m, 0.04))))
    t = rng.uniform(0.0, 1.0, size=n)[:, None]
    pts = p0[None, :] + t * vec[None, :]
    if jitter_m > 0.0:
        pts = pts + rng.normal(0.0, jitter_m, size=pts.shape)
    return pts


def _sample_quad_points(
    origin: np.ndarray,
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    n_pts: int,
    rng: np.random.Generator,
    *,
    thickness_m: float = 0.04,
) -> np.ndarray:
    """Sample 3D points uniformly across parallelogram surface `origin + a*u_vec + b*v_vec`."""
    if n_pts <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    a = rng.uniform(0.0, 1.0, size=(n_pts, 1))
    b = rng.uniform(0.0, 1.0, size=(n_pts, 1))
    n_dir = np.cross(u_vec, v_vec)
    n_norm = float(np.linalg.norm(n_dir))
    pts = origin[None, :] + a * u_vec[None, :] + b * v_vec[None, :]
    if n_norm > 1e-8 and thickness_m > 0.0:
        pts = pts + rng.normal(0.0, thickness_m, size=(n_pts, 1)) * (n_dir / n_norm)[None, :]
    return pts


def _eval_ground_bilinear(xy_q: np.ndarray, z_fn) -> np.ndarray:
    return np.asarray(z_fn(xy_q), dtype=np.float64)


def make_fire_lookout_tower(
    cx: float,
    cy: float,
    z_base: float,
    *,
    height_m: float = 28.0,
    base_half_m: float = 2.6,
    top_half_m: float = 1.2,
    cab_half_m: float = 2.2,
    cab_height_m: float = 3.4,
    yaw_rad: float = 0.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Build a realistic USFS steel-lattice fire lookout tower + catwalk + cab + roof."""
    if rng is None:
        rng = np.random.default_rng(101)
    h_tot = max(10.0, float(height_m))
    cab_z0 = h_tot - cab_height_m - 1.1
    if cab_z0 < 6.0:
        cab_z0 = 0.72 * h_tot
    spacing = max(0.09, 0.16 / math.sqrt(max(density_scale, 0.2)))

    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)

    def _to_world(local_pts: np.ndarray) -> np.ndarray:
        out = local_pts.copy()
        out[:, :2] = local_pts[:, :2] @ rot.T + np.array([[cx, cy]], dtype=np.float64)
        out[:, 2] += z_base
        return out

    chunks: list[np.ndarray] = []
    # 4 corner flared legs + horizontal girts + X-bracing across tiers
    n_tiers = max(3, int(round(cab_z0 / 4.2)))
    zs = np.linspace(0.0, cab_z0, n_tiers + 1)
    corners_xy = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)

    def _tier_ring(z_val: float) -> np.ndarray:
        f = np.clip(z_val / max(cab_z0, 1.0), 0.0, 1.0)
        hw = base_half_m + (top_half_m - base_half_m) * f
        return np.column_stack((corners_xy * hw, np.full(4, z_val)))

    for ti in range(n_tiers):
        r0 = _tier_ring(float(zs[ti]))
        r1 = _tier_ring(float(zs[ti + 1]))
        for ci in range(4):
            ni = (ci + 1) % 4
            # Vertical/battered corner column
            chunks.append(_sample_segment_points(r0[ci], r1[ci], spacing, rng, jitter_m=0.04))
            # Top horizontal girt
            chunks.append(_sample_segment_points(r1[ci], r1[ni], spacing * 1.1, rng, jitter_m=0.03))
            # X-bracing on outer face
            chunks.append(_sample_segment_points(r0[ci], r1[ni], spacing * 1.2, rng, jitter_m=0.03))
            chunks.append(_sample_segment_points(r0[ni], r1[ci], spacing * 1.2, rng, jitter_m=0.03))

        # Interior switchback staircase flight per tier
        p_st0 = np.array([-0.5 * top_half_m if ti % 2 == 0 else 0.5 * top_half_m, -0.4 * top_half_m, zs[ti]])
        p_st1 = np.array([0.5 * top_half_m if ti % 2 == 0 else -0.5 * top_half_m, 0.4 * top_half_m, zs[ti + 1]])
        chunks.append(_sample_segment_points(p_st0, p_st1, spacing * 0.9, rng, jitter_m=0.05))

    # Catwalk deck & perimeter safety railing
    n_deck = int(max(120, 40.0 * (2.0 * cab_half_m + 1.8) ** 2 * density_scale))
    cw = cab_half_m + 0.85
    chunks.append(_sample_quad_points(
        np.array([-cw, -cw, cab_z0]),
        np.array([2.0 * cw, 0.0, 0.0]),
        np.array([0.0, 2.0 * cw, 0.0]),
        n_deck, rng, thickness_m=0.04,
    ))
    rail_corners = np.array([[-cw, -cw], [cw, -cw], [cw, cw], [-cw, cw]], dtype=np.float64)
    for ci in range(4):
        ni = (ci + 1) % 4
        p0 = np.array([rail_corners[ci, 0], rail_corners[ci, 1], cab_z0 + 1.05])
        p1 = np.array([rail_corners[ni, 0], rail_corners[ni, 1], cab_z0 + 1.05])
        chunks.append(_sample_segment_points(p0, p1, spacing, rng, jitter_m=0.03))

    # Lookout cab walls (opaque panels) + 4-slope pyramidal hip roof + lightning spire
    w_pts = int(max(90, 24.0 * cab_half_m * cab_height_m * density_scale))
    z_roof0 = cab_z0 + cab_height_m
    z_peak = h_tot
    for axis_pts in (
        (np.array([-cab_half_m, -cab_half_m, cab_z0]), np.array([2 * cab_half_m, 0.0, 0.0]), np.array([0.0, 0.0, cab_height_m])),
        (np.array([-cab_half_m, cab_half_m, cab_z0]), np.array([2 * cab_half_m, 0.0, 0.0]), np.array([0.0, 0.0, cab_height_m])),
        (np.array([-cab_half_m, -cab_half_m, cab_z0]), np.array([0.0, 2 * cab_half_m, 0.0]), np.array([0.0, 0.0, cab_height_m])),
        (np.array([cab_half_m, -cab_half_m, cab_z0]), np.array([0.0, 2 * cab_half_m, 0.0]), np.array([0.0, 0.0, cab_height_m])),
    ):
        chunks.append(_sample_quad_points(axis_pts[0], axis_pts[1], axis_pts[2], w_pts // 4, rng, thickness_m=0.04))

    ov = cab_half_m + 0.55
    roof_n = int(max(180, 55.0 * (2.0 * ov) ** 2 * density_scale))
    eave_pts = np.array([[-ov, -ov, z_roof0], [ov, -ov, z_roof0], [ov, ov, z_roof0], [-ov, ov, z_roof0]], dtype=np.float64)
    peak = np.array([0.0, 0.0, z_peak], dtype=np.float64)
    for ci in range(4):
        ni = (ci + 1) % 4
        # Triangular facet via barycentric sampling
        a = rng.uniform(0.0, 1.0, size=roof_n // 4)
        b = rng.uniform(0.0, 1.0, size=roof_n // 4)
        flip = a + b > 1.0
        a[flip] = 1.0 - a[flip]
        b[flip] = 1.0 - b[flip]
        c_b = 1.0 - a - b
        tri = a[:, None] * eave_pts[ci][None, :] + b[:, None] * eave_pts[ni][None, :] + c_b[:, None] * peak[None, :]
        tri[:, 2] += rng.normal(0.0, 0.03, size=len(tri))
        chunks.append(tri)
    # Rooftop anemometer / radio whip
    chunks.append(_sample_segment_points(peak, peak + np.array([0.0, 0.0, 1.4]), spacing * 0.7, rng, jitter_m=0.02))

    pts = _to_world(np.vstack(chunks))
    sem = np.full(len(pts), 5, dtype=np.int8)
    # Interior cab footprint suppresses spurious interior trees
    return {
        'xyz': pts,
        'sem': sem,
        'class_id': 5,
        'type': 'fire_lookout_tower',
        'base_xyz': np.array([cx, cy, z_base], dtype=np.float64),
        'top_xyz': np.array([cx, cy, z_base + h_tot + 1.4], dtype=np.float64),
        'height_m': float(h_tot + 1.4),
        'footprint_xy': np.array([cx, cy, max(base_half_m, cab_half_m) + 1.0], dtype=np.float64),
    }


def make_guyed_radio_mast(
    cx: float,
    cy: float,
    z_base: float,
    *,
    height_m: float = 55.0,
    radius_m: float = 0.55,
    n_guys: int = 3,
    yaw_rad: float = 0.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Build a narrow triangular steel communication mast with microwave drums and guy wires."""
    if rng is None:
        rng = np.random.default_rng(202)
    h_tot = max(18.0, float(height_m))
    spacing = max(0.09, 0.15 / math.sqrt(max(density_scale, 0.25)))
    chunks: list[np.ndarray] = []

    angles = [yaw_rad + 2.0 * math.pi * k / 3.0 for k in range(3)]
    legs = np.array([[radius_m * math.cos(a), radius_m * math.sin(a)] for a in angles], dtype=np.float64)
    for k in range(3):
        p0 = np.array([cx + legs[k, 0], cy + legs[k, 1], z_base])
        p1 = np.array([cx + legs[k, 0], cy + legs[k, 1], z_base + h_tot])
        chunks.append(_sample_segment_points(p0, p1, spacing, rng, jitter_m=0.04))

    n_bays = max(6, int(round(h_tot / 3.0)))
    zb = np.linspace(0.0, h_tot, n_bays + 1)
    for bi in range(n_bays):
        for k in range(3):
            nk = (k + 1) % 3
            p0 = np.array([cx + legs[k, 0], cy + legs[k, 1], z_base + zb[bi]])
            p1 = np.array([cx + legs[nk, 0], cy + legs[nk, 1], z_base + zb[bi + 1]])
            chunks.append(_sample_segment_points(p0, p1, spacing * 1.3, rng, jitter_m=0.03))

    # Microwave dishes / equipment platforms at upper heights
    for frac in (0.68, 0.88):
        z_dish = z_base + frac * h_tot
        a_d = float(rng.uniform(0.0, 2.0 * math.pi))
        d_ctr = np.array([cx + 1.15 * math.cos(a_d), cy + 1.15 * math.sin(a_d), z_dish])
        th_d = rng.uniform(0.0, 2.0 * math.pi, size=48)
        r_d = rng.uniform(0.0, 0.85, size=48)
        dish = np.column_stack((
            d_ctr[0] + r_d * np.cos(th_d) * math.sin(a_d),
            d_ctr[1] + r_d * np.cos(th_d) * math.cos(a_d),
            d_ctr[2] + r_d * np.sin(th_d),
        ))
        chunks.append(dish)

    # Diagonal taut guy wires (2 height tiers)
    guy_r = np.clip(0.32 * h_tot, 8.0, 22.0)
    for g_frac in (0.45, 0.82):
        z_att = z_base + g_frac * h_tot
        for gk in range(n_guys):
            ga = yaw_rad + 2.0 * math.pi * gk / n_guys
            p_top = np.array([cx + radius_m * math.cos(ga), cy + radius_m * math.sin(ga), z_att])
            p_anc = np.array([cx + guy_r * math.cos(ga), cy + guy_r * math.sin(ga), z_base + 0.3])
            chunks.append(_sample_segment_points(p_top, p_anc, spacing * 1.8, rng, jitter_m=0.04))

    pts = np.vstack(chunks)
    sem = np.full(len(pts), 5, dtype=np.int8)
    return {
        'xyz': pts,
        'sem': sem,
        'class_id': 5,
        'type': 'guyed_radio_mast',
        'base_xyz': np.array([cx, cy, z_base], dtype=np.float64),
        'top_xyz': np.array([cx, cy, z_base + h_tot], dtype=np.float64),
        'height_m': float(h_tot),
        'footprint_xy': np.array([cx, cy, radius_m + 1.2], dtype=np.float64),
    }


def make_transmission_pylon_and_lines(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    z_ground_fn,
    *,
    height_m: float = 34.0,
    base_half_m: float = 3.2,
    n_wires: int = 3,
    sag_m: float = 2.4,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a pair of tapered HV transmission lattice towers + catenary powerlines (`sem=5` & `sem=6`)."""
    if rng is None:
        rng = np.random.default_rng(303)
    axis = np.asarray(p1_xy, dtype=np.float64) - np.asarray(p0_xy, dtype=np.float64)
    span_len = max(12.0, float(np.linalg.norm(axis)))
    fwd = axis / max(span_len, 1e-6)
    perp = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    spacing = max(0.10, 0.18 / math.sqrt(max(density_scale, 0.25)))

    pylon_pts: list[np.ndarray] = []
    arm_hooks: list[list[np.ndarray]] = []
    corners_loc = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    zb_list = z_ground_fn(np.vstack((p0_xy, p1_xy)))

    for p_idx, (pxy, zb) in enumerate(((p0_xy, float(zb_list[0])), (p1_xy, float(zb_list[1])))):
        n_tiers = max(4, int(round(height_m / 5.0)))
        zs = np.linspace(0.0, height_m * 0.90, n_tiers + 1)

        def _ring(zv: float) -> np.ndarray:
            f = zv / max(height_m, 1.0)
            hw = base_half_m * (1.0 - 0.72 * f)
            loc = corners_loc * hw
            xy = pxy[None, :] + loc[:, 0:1] * fwd[None, :] + loc[:, 1:2] * perp[None, :]
            return np.column_stack((xy, np.full(4, zb + zv)))

        for ti in range(n_tiers):
            r0 = _ring(float(zs[ti]))
            r1 = _ring(float(zs[ti + 1]))
            for ci in range(4):
                ni = (ci + 1) % 4
                pylon_pts.append(_sample_segment_points(r0[ci], r1[ci], spacing, rng, jitter_m=0.04))
                pylon_pts.append(_sample_segment_points(r1[ci], r1[ni], spacing * 1.2, rng))
                pylon_pts.append(_sample_segment_points(r0[ci], r1[ni], spacing * 1.4, rng))

        # Two horizontal cross-arms + shield peak
        arm_z1 = zb + 0.68 * height_m
        arm_z2 = zb + 0.86 * height_m
        arm_span = 4.6
        hooks_here = []
        for az_val, width in ((arm_z1, arm_span), (arm_z2, arm_span * 0.85)):
            a_l = np.r_[pxy - width * perp, az_val]
            a_r = np.r_[pxy + width * perp, az_val]
            pylon_pts.append(_sample_segment_points(a_l, a_r, spacing, rng))
            hooks_here.extend([a_l, a_r])
        peak = np.r_[pxy, zb + height_m]
        for ci in range(4):
            r_top = _ring(float(zs[-1]))
            pylon_pts.append(_sample_segment_points(r_top[ci], peak, spacing, rng))
        hooks_here.append(peak)
        arm_hooks.append(hooks_here[: max(2, min(len(hooks_here), n_wires + 1))])

    wire_pts: list[np.ndarray] = []
    n_span_pts = int(max(60, span_len * 4.5 * density_scale))
    for w_i in range(min(len(arm_hooks[0]), len(arm_hooks[1]))):
        a0, a1 = arm_hooks[0][w_i], arm_hooks[1][w_i]
        s = rng.uniform(0.0, 1.0, size=n_span_pts)
        sag_arr = 4.0 * sag_m * s * (1.0 - s)
        wp = a0[None, :] + s[:, None] * (a1 - a0)[None, :]
        wp[:, 2] -= sag_arr
        wp += rng.normal(0.0, 0.025, size=wp.shape)
        wire_pts.append(wp)

    p_arr = np.vstack(pylon_pts)
    w_arr = np.vstack(wire_pts)
    xyz = np.vstack((p_arr, w_arr))
    sem = np.concatenate((np.full(len(p_arr), 5, dtype=np.int8), np.full(len(w_arr), 6, dtype=np.int8)))
    return {
        'xyz': xyz,
        'sem': sem,
        'class_id': 5,
        'type': 'hv_pylon_powerline',
        'base_xyz': np.r_[p0_xy, float(zb_list[0])],
        'top_xyz': np.r_[p0_xy, float(zb_list[0]) + height_m],
        'height_m': float(height_m),
        'footprint_xy': np.array([float(p0_xy[0]), float(p0_xy[1]), base_half_m + 0.8], dtype=np.float64),
    }


def make_building(
    cx: float,
    cy: float,
    z_base: float,
    *,
    width_x_m: float = 9.0,
    width_y_m: float = 6.5,
    wall_h_m: float = 4.2,
    roof_h_m: float = 2.6,
    yaw_rad: float = 0.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a pitched-roof building / cabin (`sem=4`)."""
    if rng is None:
        rng = np.random.default_rng(404)
    hx, hy = 0.5 * width_x_m, 0.5 * width_y_m
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)

    def _to_world(loc: np.ndarray) -> np.ndarray:
        out = loc.copy()
        out[:, :2] = loc[:, :2] @ rot.T + np.array([[cx, cy]], dtype=np.float64)
        out[:, 2] += z_base
        return out

    chunks: list[np.ndarray] = []
    n_roof = int(max(350, 28.0 * width_x_m * width_y_m * density_scale))
    # Two gable roof slopes overhanging walls by 0.4m
    ov = 0.4
    chunks.append(_sample_quad_points(
        np.array([-hx - ov, -hy - ov, wall_h_m]),
        np.array([2 * (hx + ov), 0.0, 0.0]),
        np.array([0.0, hy + ov, roof_h_m]),
        n_roof // 2, rng, thickness_m=0.04,
    ))
    chunks.append(_sample_quad_points(
        np.array([-hx - ov, hy + ov, wall_h_m]),
        np.array([2 * (hx + ov), 0.0, 0.0]),
        np.array([0.0, -(hy + ov), roof_h_m]),
        n_roof // 2, rng, thickness_m=0.04,
    ))
    # Four vertical walls (sparser than roof as in real ALS)
    n_wall = int(max(120, 4.5 * (width_x_m + width_y_m) * wall_h_m * density_scale))
    for w_o, w_u, w_v in (
        (np.array([-hx, -hy, 0.0]), np.array([width_x_m, 0.0, 0.0]), np.array([0.0, 0.0, wall_h_m])),
        (np.array([-hx, hy, 0.0]), np.array([width_x_m, 0.0, 0.0]), np.array([0.0, 0.0, wall_h_m])),
        (np.array([-hx, -hy, 0.0]), np.array([0.0, width_y_m, 0.0]), np.array([0.0, 0.0, wall_h_m])),
        (np.array([hx, -hy, 0.0]), np.array([0.0, width_y_m, 0.0]), np.array([0.0, 0.0, wall_h_m])),
    ):
        chunks.append(_sample_quad_points(w_o, w_u, w_v, n_wall // 4, rng, thickness_m=0.04))

    pts = _to_world(np.vstack(chunks))
    sem = np.full(len(pts), 4, dtype=np.int8)
    return {
        'xyz': pts,
        'sem': sem,
        'class_id': 4,
        'type': 'building',
        'base_xyz': np.array([cx, cy, z_base], dtype=np.float64),
        'top_xyz': np.array([cx, cy, z_base + wall_h_m + roof_h_m], dtype=np.float64),
        'height_m': float(wall_h_m + roof_h_m),
        'footprint_xy': np.array([cx, cy, math.hypot(hx, hy) + 0.6], dtype=np.float64),
    }


def make_utility_poles_and_wires(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    z_ground_fn,
    *,
    height_m: float = 13.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate wooden/steel roadside utility poles (`sem=7`) + overhead distribution wires (`sem=6`)."""
    if rng is None:
        rng = np.random.default_rng(505)
    axis = np.asarray(p1_xy, dtype=np.float64) - np.asarray(p0_xy, dtype=np.float64)
    span = max(8.0, float(np.linalg.norm(axis)))
    fwd = axis / max(span, 1e-6)
    perp = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    zb = z_ground_fn(np.vstack((p0_xy, p1_xy)))
    spacing = max(0.08, 0.14 / math.sqrt(max(density_scale, 0.25)))

    pole_pts: list[np.ndarray] = []
    hooks: list[list[np.ndarray]] = []
    for pxy, z0 in ((p0_xy, float(zb[0])), (p1_xy, float(zb[1]))):
        # Tapered cylinder pole
        n_p = int(max(45, height_m * 8.0 * density_scale))
        zz = rng.uniform(0.0, height_m, size=n_p)
        th = rng.uniform(0.0, 2.0 * math.pi, size=n_p)
        r = 0.22 - 0.08 * (zz / height_m)
        pole_pts.append(np.column_stack((pxy[0] + r * np.cos(th), pxy[1] + r * np.sin(th), z0 + zz)))
        # Cross-arm near top
        a_l = np.r_[pxy - 1.15 * perp, z0 + height_m - 0.4]
        a_r = np.r_[pxy + 1.15 * perp, z0 + height_m - 0.4]
        pole_pts.append(_sample_segment_points(a_l, a_r, spacing, rng))
        hooks.append([a_l, a_r, np.r_[pxy, z0 + height_m]])

    wire_pts: list[np.ndarray] = []
    n_w = int(max(45, span * 3.5 * density_scale))
    for w_i in range(3):
        a0, a1 = hooks[0][w_i], hooks[1][w_i]
        s = rng.uniform(0.0, 1.0, size=n_w)
        wp = a0[None, :] + s[:, None] * (a1 - a0)[None, :]
        wp[:, 2] -= 4.0 * 0.9 * s * (1.0 - s)
        wire_pts.append(wp + rng.normal(0.0, 0.02, size=wp.shape))

    p_arr = np.vstack(pole_pts)
    w_arr = np.vstack(wire_pts)
    return {
        'xyz': np.vstack((p_arr, w_arr)),
        'sem': np.concatenate((np.full(len(p_arr), 7, dtype=np.int8), np.full(len(w_arr), 6, dtype=np.int8))),
        'class_id': 7,
        'type': 'utility_pole_wires',
        'base_xyz': np.r_[p0_xy, float(zb[0])],
        'top_xyz': np.r_[p0_xy, float(zb[0]) + height_m],
        'height_m': float(height_m),
        'footprint_xy': None,
    }


def make_vehicle(
    cx: float,
    cy: float,
    z_base: float,
    *,
    is_truck: bool = True,
    yaw_rad: float = 0.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a logging truck or passenger vehicle (`sem=8`)."""
    if rng is None:
        rng = np.random.default_rng(606)
    L = rng.uniform(6.5, 11.0) if is_truck else rng.uniform(4.2, 5.0)
    W = rng.uniform(2.3, 2.7) if is_truck else rng.uniform(1.8, 2.0)
    H = rng.uniform(2.9, 3.8) if is_truck else rng.uniform(1.5, 1.8)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    n_pts = int(max(80, 14.0 * L * W * density_scale))
    lx = rng.uniform(-0.5 * L, 0.5 * L, size=n_pts)
    ly = rng.uniform(-0.5 * W, 0.5 * W, size=n_pts)
    on_top = rng.random(n_pts) < 0.65
    lz = np.where(on_top, H + rng.normal(0.0, 0.05, size=n_pts), rng.uniform(0.35, H, size=n_pts))
    pts = np.column_stack((lx, ly, lz))
    pts[:, :2] = pts[:, :2] @ rot.T + np.array([[cx, cy]])
    pts[:, 2] += z_base
    return {
        'xyz': pts,
        'sem': np.full(len(pts), 8, dtype=np.int8),
        'class_id': 8,
        'type': 'truck' if is_truck else 'car',
        'base_xyz': np.array([cx, cy, z_base], dtype=np.float64),
        'top_xyz': np.array([cx, cy, z_base + H], dtype=np.float64),
        'height_m': float(H),
        'footprint_xy': None,
    }


def _apply_als_ray_attributes_to_structs(
    struct_xyz: np.ndarray,
    host_xyz: np.ndarray,
    host_sem: np.ndarray,
    *,
    is_solid_footprint_mask: np.ndarray,
    scan_angle_deg: float,
    fly_az_rad: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate realistic ALS return numbers, intensity & opaque-roof ground shadows."""
    n_s = len(struct_xyz)
    rn_s = np.ones(n_s, dtype=np.float32)
    nr_s = np.ones(n_s, dtype=np.float32)
    # Steel towers & powerlines produce partial penetrations/multi-returns; roofs mostly single returns
    multi = ~is_solid_footprint_mask
    if multi.any():
        r_roll = rng.random(int(multi.sum()))
        nr_m = np.where(r_roll < 0.45, 1.0, np.where(r_roll < 0.85, 2.0, 3.0))
        rn_m = np.ceil(rng.uniform(0.15, 1.0, size=len(nr_m)) * nr_m)
        nr_s[multi] = nr_m.astype(np.float32)
        rn_s[multi] = np.clip(rn_m, 1.0, nr_m).astype(np.float32)
    # Metallic roofs/towers often show distinctive intensity variance compared to foliage
    inten_s = np.clip(rng.normal(0.62, 0.18, size=n_s), 0.05, 0.99).astype(np.float32)

    # Slant-ray shadow check below solid roof panels suppresses spurious host points directly underneath
    keep_host = np.ones(len(host_xyz), dtype=bool)
    if is_solid_footprint_mask.any() and len(host_xyz) > 0:
        sol = struct_xyz[is_solid_footprint_mask]
        tan_b = math.tan(math.radians(float(scan_angle_deg)))
        dx_dz = tan_b * math.cos(float(fly_az_rad))
        dy_dz = tan_b * math.sin(float(fly_az_rad))
        # Bin projected solid roof cells at 0.8m resolution
        sx_p = sol[:, 0] - dx_dz * sol[:, 2]
        sy_p = sol[:, 1] - dy_dz * sol[:, 2]
        hx_p = host_xyz[:, 0] - dx_dz * host_xyz[:, 2]
        hy_p = host_xyz[:, 1] - dy_dz * host_xyz[:, 2]
        x0 = min(float(sx_p.min()), float(hx_p.min()))
        y0 = min(float(sy_p.min()), float(hy_p.min()))
        cs = 0.8
        s_kx = np.floor((sx_p - x0) / cs).astype(np.int64)
        s_ky = np.floor((sy_p - y0) / cs).astype(np.int64)
        s_key = s_kx * 100003 + s_ky
        roof_z_min: dict[int, float] = {}
        for k_i, zv in zip(s_key, sol[:, 2]):
            ki = int(k_i)
            if ki not in roof_z_min or zv < roof_z_min[ki]:
                roof_z_min[ki] = float(zv)
        h_key = np.floor((hx_p - x0) / cs).astype(np.int64) * 100003 + np.floor((hy_p - y0) / cs).astype(np.int64)
        for i in np.flatnonzero(host_sem >= 0):
            rz = roof_z_min.get(int(h_key[i]))
            if rz is not None and host_xyz[i, 2] < rz - 0.4 and rng.random() < 0.82:
                keep_host[i] = False

    return rn_s, nr_s, inten_s, keep_host


def inject_synthetic_structures_v13(
    xyz: np.ndarray,
    *,
    sem: np.ndarray,
    inst: np.ndarray | None = None,
    rn: np.ndarray | None = None,
    nr: np.ndarray | None = None,
    inten: np.ndarray | None = None,
    tree_ids: np.ndarray | None = None,
    tree_bases: np.ndarray | None = None,
    tree_apices: np.ndarray | None = None,
    tree_stem_polylines: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    force_types: tuple[str, ...] | None = None,
    min_height_m: float = 20.0,
    max_height_m: float = 75.0,
    density_scale: float = 1.0,
) -> dict[str, Any]:
    """Composite physically consistent synthetic tall structures (towers/masts/buildings/wires) onto a LiDAR tile.

    Removes intersecting host trees inside tower/building footprints so ground truth `tree_ids`,
    `sem`, `inst` (`-1` on all structures), and occlusion shadows remain strictly valid.
    """
    if rng is None:
        rng = np.random.default_rng(777)

    pts_h = np.asarray(xyz, dtype=np.float64)[:, :3].copy()
    sem_h = np.asarray(sem, dtype=np.int8).copy()
    n_h = len(pts_h)
    inst_h = np.full(n_h, -1, dtype=np.int32) if inst is None else np.asarray(inst, dtype=np.int32).copy()
    rn_h = np.ones(n_h, dtype=np.float32) if rn is None else np.asarray(rn, dtype=np.float32).copy()
    nr_h = np.ones(n_h, dtype=np.float32) if nr is None else np.asarray(nr, dtype=np.float32).copy()
    inten_h = np.full(n_h, 0.5, dtype=np.float32) if inten is None else np.asarray(inten, dtype=np.float32).copy()

    z_gnd_h = _estimate_native_ground_z(pts_h, sem_h)

    def _eval_gnd(xy_q: np.ndarray) -> np.ndarray:
        xy_q = np.atleast_2d(xy_q)
        g_idx = np.flatnonzero(sem_h == 0)
        ref_xy = pts_h[g_idx, :2] if len(g_idx) >= 16 else pts_h[:, :2]
        ref_z = pts_h[g_idx, 2] if len(g_idx) >= 16 else z_gnd_h
        stride = max(1, len(ref_xy) // 3000)
        rxy, rz = ref_xy[::stride], ref_z[::stride]
        d2 = ((xy_q[:, None, :] - rxy[None, :, :]) ** 2).sum(axis=-1)
        k = min(6, len(rxy))
        nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
        w = 1.0 / np.maximum(np.take_along_axis(d2, nn, axis=1), 0.15)
        return np.sum(w * rz[nn], axis=1) / np.sum(w, axis=1)

    xmin, ymin = float(pts_h[:, 0].min()), float(pts_h[:, 1].min())
    xmax, ymax = float(pts_h[:, 0].max()), float(pts_h[:, 1].max())
    span_x, span_y = max(xmax - xmin, 8.0), max(ymax - ymin, 8.0)
    pad_x, pad_y = min(5.0, 0.18 * span_x), min(5.0, 0.18 * span_y)

    choices = list(force_types) if force_types else [
        rng.choice(['fire_lookout_tower', 'guyed_radio_mast', 'hv_pylon_powerline', 'building'])
    ]
    if force_types is None and rng.random() < 0.45:
        choices.append(str(rng.choice(['building', 'utility_pole_wires', 'vehicle'])))

    # Height scaled cleanly relative to scene canopy height so structures genuinely act as fake tall trees
    z_top_scene = float(np.percentile(pts_h[:, 2], 99.0))
    struct_xyz_l, struct_sem_l, solid_mask_l, meta_l = [], [], [], []
    footprints: list[np.ndarray] = []

    for st_idx, st_type in enumerate(choices):
        cx = float(rng.uniform(xmin + pad_x, max(xmin + pad_x + 1.0, xmax - pad_x)))
        cy = float(rng.uniform(ymin + pad_y, max(ymin + pad_y + 1.0, ymax - pad_y)))
        if st_idx > 0 and footprints:
            for _ in range(8):
                ok_d = all(math.hypot(cx - float(fp[0]), cy - float(fp[1])) >= float(fp[2]) + 4.5 for fp in footprints)
                if ok_d:
                    break
                cx = float(rng.uniform(xmin + pad_x, max(xmin + pad_x + 1.0, xmax - pad_x)))
                cy = float(rng.uniform(ymin + pad_y, max(ymin + pad_y + 1.0, ymax - pad_y)))

        zb = float(_eval_gnd(np.array([[cx, cy]]))[0])
        canopy_ref = max(float(min_height_m), z_top_scene - zb + rng.uniform(-3.0, 12.0))
        h_s = float(np.clip(canopy_ref, min_height_m, max_height_m))
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))

        if st_type == 'fire_lookout_tower':
            st = make_fire_lookout_tower(cx, cy, zb, height_m=h_s, yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.ones(len(st['xyz']), dtype=bool)
        elif st_type == 'guyed_radio_mast':
            st = make_guyed_radio_mast(cx, cy, zb, height_m=max(h_s, min_height_m + 6.0), yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        elif st_type == 'hv_pylon_powerline':
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            half_s = float(rng.uniform(10.0, max(12.0, 0.35 * min(span_x, span_y))))
            p0 = np.array([cx - half_s * math.cos(ang), cy - half_s * math.sin(ang)])
            p1 = np.array([cx + half_s * math.cos(ang), cy + half_s * math.sin(ang)])
            st = make_transmission_pylon_and_lines(p0, p1, _eval_gnd, height_m=h_s, density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        elif st_type == 'building':
            st = make_building(
                cx, cy, zb,
                width_x_m=float(rng.uniform(6.5, 13.0)),
                width_y_m=float(rng.uniform(5.0, 10.5)),
                wall_h_m=float(rng.uniform(3.2, 6.5)),
                roof_h_m=float(rng.uniform(1.8, 4.2)),
                yaw_rad=yaw,
                density_scale=density_scale,
                rng=rng,
            )
            is_solid = np.ones(len(st['xyz']), dtype=bool)
        elif st_type == 'utility_pole_wires':
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            half_s = float(rng.uniform(8.0, max(10.0, 0.32 * min(span_x, span_y))))
            p0 = np.array([cx - half_s * math.cos(ang), cy - half_s * math.sin(ang)])
            p1 = np.array([cx + half_s * math.cos(ang), cy + half_s * math.sin(ang)])
            st = make_utility_poles_and_wires(p0, p1, _eval_gnd, height_m=float(rng.uniform(10.0, 17.0)), density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        else:
            st = make_vehicle(cx, cy, zb, is_truck=(rng.random() < 0.6), yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.ones(len(st['xyz']), dtype=bool)

        struct_xyz_l.append(st['xyz'])
        struct_sem_l.append(st['sem'])
        solid_mask_l.append(is_solid)
        if st.get('footprint_xy') is not None:
            footprints.append(st['footprint_xy'])
        meta_l.append({
            'class_id': int(st['class_id']),
            'class_name': OMNI_CLASSES_V13[int(st['class_id'])],
            'type': st['type'],
            'base_xyz': [float(v) for v in st['base_xyz']],
            'top_xyz': [float(v) for v in st['top_xyz']],
            'height_m': float(st['height_m']),
        })

    # Clear colliding non-ground tree points strictly inside structure footprints so trees & steel walls never interpenetrate
    keep_host = np.ones(n_h, dtype=bool)
    removed_tids: set[int] = set()
    for fp in footprints:
        d_xy = np.hypot(pts_h[:, 0] - fp[0], pts_h[:, 1] - fp[1])
        hit_m = (d_xy <= fp[2]) & (sem_h != 0)
        if hit_m.any() and inst_h is not None:
            t_hit = np.unique(inst_h[hit_m & (inst_h > 0)])
            for tid in t_hit:
                if float((hit_m & (inst_h == tid)).sum()) / max(float((inst_h == tid).sum()), 1.0) >= 0.40:
                    removed_tids.add(int(tid))
                    keep_host[inst_h == tid] = False
        keep_host[hit_m] = False

    pts_h_k = pts_h[keep_host]
    sem_h_k = sem_h[keep_host]
    inst_h_k = inst_h[keep_host]
    rn_h_k = rn_h[keep_host]
    nr_h_k = nr_h[keep_host]
    inten_h_k = inten_h[keep_host]

    s_xyz = np.vstack(struct_xyz_l)
    s_sem = np.concatenate(struct_sem_l)
    s_sol = np.concatenate(solid_mask_l)
    rn_s, nr_s, inten_s, keep_sh = _apply_als_ray_attributes_to_structs(
        s_xyz, pts_h_k, sem_h_k,
        is_solid_footprint_mask=s_sol,
        scan_angle_deg=float(rng.uniform(8.0, 20.0)),
        fly_az_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
        rng=rng,
    )
    pts_h_k = pts_h_k[keep_sh]
    sem_h_k = sem_h_k[keep_sh]
    inst_h_k = inst_h_k[keep_sh]
    rn_h_k = rn_h_k[keep_sh]
    nr_h_k = nr_h_k[keep_sh]
    inten_h_k = inten_h_k[keep_sh]

    s_inst = np.full(len(s_xyz), -1, dtype=np.int32)
    xyz_out = np.vstack((pts_h_k, s_xyz)).astype(np.float32)
    sem_out = np.concatenate((sem_h_k, s_sem)).astype(np.int8)
    inst_out = np.concatenate((inst_h_k, s_inst)).astype(np.int32)
    rn_out = np.concatenate((rn_h_k, rn_s)).astype(np.float32)
    nr_out = np.concatenate((nr_h_k, nr_s)).astype(np.float32)
    inten_out = np.concatenate((inten_h_k, inten_s)).astype(np.float32)

    out_tids, out_tbas, out_tapx, out_tspl = tree_ids, tree_bases, tree_apices, tree_stem_polylines
    if tree_ids is not None and len(tree_ids) > 0 and removed_tids:
        keep_t = np.array([int(tid) not in removed_tids for tid in tree_ids], dtype=bool)
        out_tids = tree_ids[keep_t]
        if tree_bases is not None:
            out_tbas = tree_bases[keep_t]
        if tree_apices is not None:
            out_tapx = tree_apices[keep_t]
        if tree_stem_polylines is not None:
            out_tspl = tree_stem_polylines[keep_t]

    return {
        'xyz': xyz_out,
        'sem': sem_out,
        'inst': inst_out,
        'ret_num': rn_out,
        'num_ret': nr_out,
        'inten_pct': inten_out,
        'tree_ids': out_tids,
        'tree_bases': out_tbas,
        'tree_apices': out_tapx,
        'stem_polylines': out_tspl,
        'injected_structures': meta_l,
    }


def simulate_multi_sensor_and_cliff_v13(
    xyz: np.ndarray,
    *,
    sem: np.ndarray | None = None,
    inst: np.ndarray | None = None,
    tree_ids: np.ndarray | None = None,
    tree_apices: np.ndarray | None = None,
    tree_bases: np.ndarray | None = None,
    tree_stem_polylines: np.ndarray | None = None,
    sensor_mode: str = 'als_med',
    slope_deg: float = 30.0,
    upslope_az_rad: float = 0.0,
    ravine_curv: float = 0.0,
    lean_downslope_deg: float = 0.0,
    lean_crossslope_deg: float = 0.0,
    height_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Simulate multi-sensor density/occlusion (TLS/MLS/ULS/ALS-sparse/ALS-dense) + height scaling + 0-55° cliff."""
    if rng is None:
        rng = np.random.default_rng(888)

    pts = np.asarray(xyz, dtype=np.float64)[:, :3].copy()
    sem_arr = None if sem is None else np.asarray(sem, dtype=np.int32).copy()
    inst_arr = None if inst is None else np.asarray(inst, dtype=np.int32).copy()
    t_apx = None if tree_apices is None else np.asarray(tree_apices, dtype=np.float64).copy()
    t_bas = None if tree_bases is None else np.asarray(tree_bases, dtype=np.float64).copy()
    t_spl = None if tree_stem_polylines is None else np.asarray(tree_stem_polylines, dtype=np.float64).copy()

    hs = float(np.clip(height_scale, 0.65, 3.2))
    if abs(hs - 1.0) > 1e-3:
        z_g0 = _estimate_native_ground_z(pts, sem_arr)
        is_g = (sem_arr == 0) if sem_arr is not None else (pts[:, 2] - z_g0 < 0.35)
        cx_p, cy_p = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        rad_s = 1.0 + 0.35 * (hs - 1.0)  # Slight realistic crown/bole widening for scaled giants
        if inst_arr is not None and t_bas is not None and tree_ids is not None and len(tree_ids) > 0:
            for k_t, tid_v in enumerate(tree_ids):
                xb, yb, zb = t_bas[k_t]
                t_bas[k_t, 0] = cx_p + (xb - cx_p) * rad_s
                t_bas[k_t, 1] = cy_p + (yb - cy_p) * rad_s
                if t_apx is not None and k_t < len(t_apx):
                    t_apx[k_t, 0] = t_bas[k_t, 0] + (t_apx[k_t, 0] - xb) * hs
                    t_apx[k_t, 1] = t_bas[k_t, 1] + (t_apx[k_t, 1] - yb) * hs
                    t_apx[k_t, 2] = zb + (t_apx[k_t, 2] - zb) * hs
                if t_spl is not None and k_t < len(t_spl):
                    t_spl[k_t, :, 0] = t_bas[k_t, 0] + (t_spl[k_t, :, 0] - xb) * hs
                    t_spl[k_t, :, 1] = t_bas[k_t, 1] + (t_spl[k_t, :, 1] - yb) * hs
                    t_spl[k_t, :, 2] = zb + (t_spl[k_t, :, 2] - zb) * hs
                m_t = (inst_arr == int(tid_v)) & (~is_g)
                if m_t.any():
                    pts[m_t, 0] = t_bas[k_t, 0] + (pts[m_t, 0] - xb) * rad_s
                    pts[m_t, 1] = t_bas[k_t, 1] + (pts[m_t, 1] - yb) * rad_s
                    pts[m_t, 2] = zb + np.maximum(0.0, pts[m_t, 2] - zb) * hs
            pts[is_g, 0] = cx_p + (pts[is_g, 0] - cx_p) * rad_s
            pts[is_g, 1] = cy_p + (pts[is_g, 1] - cy_p) * rad_s
        else:
            non_g = ~is_g
            pts[:, 0] = cx_p + (pts[:, 0] - cx_p) * rad_s
            pts[:, 1] = cy_p + (pts[:, 1] - cy_p) * rad_s
            pts[non_g, 2] = z_g0[non_g] + np.maximum(0.0, pts[non_g, 2] - z_g0[non_g]) * hs
            if t_bas is not None and len(t_bas) > 0:
                t_bas[:, 0] = cx_p + (t_bas[:, 0] - cx_p) * rad_s
                t_bas[:, 1] = cy_p + (t_bas[:, 1] - cy_p) * rad_s
            if t_apx is not None and t_bas is not None and len(t_apx) == len(t_bas):
                t_apx[:, 0] = cx_p + (t_apx[:, 0] - cx_p) * rad_s
                t_apx[:, 1] = cy_p + (t_apx[:, 1] - cy_p) * rad_s
                t_apx[:, 2] = t_bas[:, 2] + np.maximum(0.0, t_apx[:, 2] - t_bas[:, 2]) * hs

    mode_cfg = {
        'als_sparse': (1, float(rng.uniform(14.0, 24.0)), float(rng.uniform(5.0, 11.0)), 0.55, 0.30),
        'als_med': (int(rng.choice([2, 3])), float(rng.uniform(12.0, 22.0)), float(rng.uniform(12.0, 28.0)), 0.42, 0.20),
        'uls': (int(rng.choice([2, 3, 4])), float(rng.uniform(10.0, 18.0)), float(rng.uniform(45.0, 110.0)), 0.25, 0.10),
        'mls_dropout': (2, 22.0, float(rng.uniform(35.0, 80.0)), 0.15, 0.05),
        'tls': (4, 8.0, float(rng.uniform(85.0, 160.0)), 0.10, 0.04),
    }
    n_p, scan_ang, dens, shadow_s, ggap = mode_cfg.get(sensor_mode, mode_cfg['als_med'])
    sim = simulate_steep_als_crop(
        pts,
        sem=sem_arr,
        inst=inst_arr,
        tree_ids=tree_ids,
        tree_apices=t_apx,
        tree_bases=t_bas,
        tree_stem_polylines=t_spl,
        slope_deg=float(slope_deg),
        upslope_az_rad=float(upslope_az_rad),
        ravine_curv=float(ravine_curv),
        lean_downslope_deg=float(lean_downslope_deg),
        lean_crossslope_deg=float(lean_crossslope_deg),
        n_passes=n_p,
        scan_angle_deg=scan_ang,
        target_density_pts_m2=dens,
        bole_shadow_strength=shadow_s,
        ground_gap_prob=ggap,
        rng=rng,
    )
    if sensor_mode == 'mls_dropout' and len(sim['xyz']) > 1200:
        # MLS scans from ground-up attenuate top upper crown slightly
        z_s = sim['xyz'][:, 2]
        zf = (z_s - z_s.min()) / max(float(z_s.max() - z_s.min()), 1.0)
        keep_m = rng.random(len(z_s)) < np.clip(1.0 - 0.55 * (zf ** 2), 0.35, 1.0)
        if int(keep_m.sum()) >= 600:
            sim['xyz'] = sim['xyz'][keep_m]
            sim['points'] = sim['points'][keep_m]
            sim['keep_indices'] = sim['keep_indices'][keep_m]
            if sim['sem'] is not None:
                sim['sem'] = sim['sem'][keep_m]
            if sim['inst'] is not None:
                sim['inst'] = sim['inst'][keep_m]
    return sim
