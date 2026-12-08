"""Phase 10 (`v14`) 10-Class 3D Ray-Traced Structures, Hard WUI Traps & Dense Multi-Layered Stand Composer.

Extends read-only helpers from `synthetic_structures_v13.py` with:
- 10-class schema splitting `Car` (`8`) vs `TruckBridge` (`9`) (`OMNI_CLASSES_V14`), plus `sem10_to_sem9_np()`.
- Realistic semi-trucks, box trucks, passenger cars, wind turbines, construction tower cranes, ski-lift pylons,
  multi-span bridges/viaducts, and 3-conductor sagging powerlines directly crossing treetops.
- `compose_dense_multilayer_stand_v14`: builds crowded 40–180 tree interlocking overstory + understory stands
  from audited CC-BY-4.0 / MIT individual tree libraries (`BlueCat` / `TUWIEN` / `Yuchen` density regimes) with exact
  3D `treeID`, `Wood/Leaf`, and 9-knot stem polylines.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from stemtrace.physics.synthetic_structures_v13 import (
    _apply_als_ray_attributes_to_structs,
    _estimate_native_ground_z,
    _sample_quad_points,
    _sample_segment_points,
    make_building,
    make_fire_lookout_tower,
    make_guyed_radio_mast,
    make_transmission_pylon_and_lines,
    make_utility_poles_and_wires,
)

OMNI_CLASSES_V14: tuple[str, ...] = (
    'Ground',
    'TreeWood',
    'TreeLeaf',
    'LowVeg',
    'Building',
    'Tower',
    'Powerline',
    'Pole',
    'Car',
    'TruckBridge',
)
NUM_CLASSES_V14: int = len(OMNI_CLASSES_V14)
UNSPLIT_TREE_SEM_V14: int = 10


def sem10_to_sem9_np(sem10: np.ndarray) -> np.ndarray:
    """Collapse internal 10-class array (`Car=8, TruckBridge=9`) cleanly to public 9-class (`VehicleBridge=8`), preserving sentinel `10`."""
    s = np.asarray(sem10, dtype=np.int8).copy()
    s[s == 9] = 8
    return s


def make_passenger_car_v14(
    cx: float,
    cy: float,
    z_base: float,
    *,
    yaw_rad: float = 0.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a compact passenger car / SUV (`sem=8`) with sloped windshield/cabin."""
    if rng is None:
        rng = np.random.default_rng(608)
    L = float(rng.uniform(3.9, 4.9))
    W = float(rng.uniform(1.75, 1.98))
    H_hood = float(rng.uniform(0.85, 1.05))
    H_roof = float(rng.uniform(1.45, 1.75))
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)

    n_pts = int(max(65, 15.0 * L * W * density_scale))
    lx = rng.uniform(-0.5 * L, 0.5 * L, size=n_pts)
    ly = rng.uniform(-0.5 * W, 0.5 * W, size=n_pts)
    cabin_m = (lx >= -0.28 * L) & (lx <= 0.18 * L)
    z_top = np.where(cabin_m, H_roof, H_hood)
    on_top = rng.random(n_pts) < 0.65
    lz = np.where(on_top, z_top + rng.normal(0.0, 0.04, size=n_pts), rng.uniform(0.25, z_top, size=n_pts))
    pts = np.column_stack((lx, ly, lz))
    pts[:, :2] = pts[:, :2] @ rot.T + np.array([[cx, cy]])
    pts[:, 2] += z_base
    return {
        'xyz': pts,
        'sem': np.full(len(pts), 8, dtype=np.int8),
        'class_id': 8,
        'type': 'car',
        'base_xyz': np.array([cx, cy, z_base], dtype=np.float64),
        'top_xyz': np.array([cx, cy, z_base + H_roof], dtype=np.float64),
        'height_m': H_roof,
        'footprint_xy': None,
    }


def make_semi_truck_v14(
    cx: float,
    cy: float,
    z_base: float,
    *,
    yaw_rad: float = 0.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a heavy semi-truck / tractor-trailer or box truck (`sem=9`) distinct in L/W/H from cars."""
    if rng is None:
        rng = np.random.default_rng(609)
    is_semi = bool(rng.random() < 0.7)
    L_tot = float(rng.uniform(11.0, 16.5) if is_semi else rng.uniform(6.8, 9.2))
    W = float(rng.uniform(2.35, 2.65))
    H_trl = float(rng.uniform(3.3, 4.1))
    H_cab = float(rng.uniform(2.8, 3.6))
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)

    n_pts = int(max(130, 16.0 * L_tot * W * density_scale))
    lx = rng.uniform(-0.5 * L_tot, 0.5 * L_tot, size=n_pts)
    ly = rng.uniform(-0.5 * W, 0.5 * W, size=n_pts)
    cab_front = 0.25 * L_tot
    is_cab = lx >= cab_front
    z_hi = np.where(is_cab & (lx >= 0.36 * L_tot), H_cab * 0.72, np.where(is_cab, H_cab, H_trl))
    on_roof = rng.random(n_pts) < 0.62
    on_wall = (~on_roof) & (rng.random(n_pts) < 0.75)
    # Snap wall points onto +/- W/2 sides like real ALS hits
    ly = np.where(on_wall, np.where(rng.random(n_pts) < 0.5, -0.5 * W, 0.5 * W) + rng.normal(0.0, 0.04, size=n_pts), ly)
    lz = np.where(on_roof, z_hi + rng.normal(0.0, 0.04, size=n_pts), rng.uniform(0.65, z_hi, size=n_pts))

    pts = np.column_stack((lx, ly, lz))
    pts[:, :2] = pts[:, :2] @ rot.T + np.array([[cx, cy]])
    pts[:, 2] += z_base
    return {
        'xyz': pts,
        'sem': np.full(len(pts), 9, dtype=np.int8),
        'class_id': 9,
        'type': 'semi_truck' if is_semi else 'box_truck',
        'base_xyz': np.array([cx, cy, z_base], dtype=np.float64),
        'top_xyz': np.array([cx, cy, z_base + H_trl], dtype=np.float64),
        'height_m': H_trl,
        'footprint_xy': None,
    }


def make_wind_turbine_v14(
    cx: float,
    cy: float,
    z_base: float,
    *,
    hub_height_m: float = 55.0,
    blade_len_m: float = 24.0,
    yaw_rad: float = 0.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a ridge-top wind turbine (tapered monopole + nacelle + 3 blades, `sem=5`)."""
    if rng is None:
        rng = np.random.default_rng(701)
    h_hub = max(28.0, float(hub_height_m))
    b_len = max(12.0, float(blade_len_m))
    spacing = max(0.09, 0.16 / math.sqrt(max(density_scale, 0.25)))
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    fwd = np.array([c, s, 0.0])
    right = np.array([-s, c, 0.0])
    up = np.array([0.0, 0.0, 1.0])

    chunks: list[np.ndarray] = []
    # Tapered cylindrical tower
    n_twr = int(max(240, h_hub * 12.0 * density_scale))
    zz = rng.uniform(0.0, h_hub, size=n_twr)
    th = rng.uniform(0.0, 2.0 * math.pi, size=n_twr)
    rad = 2.1 - 1.15 * (zz / h_hub)
    chunks.append(np.column_stack((cx + rad * np.cos(th), cy + rad * np.sin(th), z_base + zz)))

    # Horizontal box nacelle at top
    hub_pt = np.array([cx, cy, z_base + h_hub])
    nac_n = int(max(90, 90.0 * density_scale))
    for _ in range(nac_n):
        chunks.append(
            (hub_pt + rng.uniform(-3.8, 1.8) * fwd + rng.uniform(-1.3, 1.3) * right + rng.uniform(-1.2, 1.3) * up)[None, :]
        )
    # Wait — vectorize nacelle cleanly
    nac_pts = (
        hub_pt[None, :]
        + rng.uniform(-3.8, 1.8, size=(nac_n, 1)) * fwd[None, :]
        + rng.uniform(-1.3, 1.3, size=(nac_n, 1)) * right[None, :]
        + rng.uniform(-1.2, 1.3, size=(nac_n, 1)) * up[None, :]
    )
    chunks = chunks[:1] + [nac_pts]

    # 3 rotor blades rotating around `fwd` axis at rotor hub front
    rotor_ctr = hub_pt + 2.2 * fwd
    roll0 = float(rng.uniform(0.0, 2.0 * math.pi))
    for k in range(3):
        ang = roll0 + 2.0 * math.pi * k / 3.0
        b_dir = math.cos(ang) * right + math.sin(ang) * up
        b_tip = rotor_ctr + b_len * b_dir
        chunks.append(_sample_segment_points(rotor_ctr, b_tip, spacing * 0.8, rng, jitter_m=0.06))
        # Blade chord width
        b_perp = -math.sin(ang) * right + math.cos(ang) * up
        chunks.append(_sample_segment_points(rotor_ctr + 0.25 * b_perp, b_tip + 0.1 * b_perp, spacing * 1.1, rng, jitter_m=0.05))

    pts = np.vstack(chunks)
    z_top = float(pts[:, 2].max())
    return {
        'xyz': pts,
        'sem': np.full(len(pts), 5, dtype=np.int8),
        'class_id': 5,
        'type': 'wind_turbine',
        'base_xyz': np.array([cx, cy, z_base], dtype=np.float64),
        'top_xyz': np.array([cx, cy, z_top], dtype=np.float64),
        'height_m': float(z_top - z_base),
        'footprint_xy': np.array([cx, cy, 2.8], dtype=np.float64),
    }


def make_tower_crane_v14(
    cx: float,
    cy: float,
    z_base: float,
    *,
    height_m: float = 48.0,
    jib_len_m: float = 28.0,
    yaw_rad: float = 0.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a construction tower crane (`sem=5`) — classic false tallest-tree trap near WUI ridges."""
    if rng is None:
        rng = np.random.default_rng(702)
    h_mast = max(22.0, float(height_m))
    jib = max(14.0, float(jib_len_m))
    spacing = max(0.09, 0.16 / math.sqrt(max(density_scale, 0.25)))
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    fwd = np.array([c, s, 0.0])
    right = np.array([-s, c, 0.0])
    up = np.array([0.0, 0.0, 1.0])

    chunks: list[np.ndarray] = []
    half_m = 0.95
    n_bays = max(6, int(round(h_mast / 4.0)))
    zs = np.linspace(0.0, h_mast, n_bays + 1)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64) * half_m
    for bi in range(n_bays):
        for ci in range(4):
            ni = (ci + 1) % 4
            p0 = np.array([cx + corners[ci, 0], cy + corners[ci, 1], z_base + zs[bi]])
            p1 = np.array([cx + corners[ci, 0], cy + corners[ci, 1], z_base + zs[bi + 1]])
            p1n = np.array([cx + corners[ni, 0], cy + corners[ni, 1], z_base + zs[bi + 1]])
            chunks.append(_sample_segment_points(p0, p1, spacing, rng))
            chunks.append(_sample_segment_points(p0, p1n, spacing * 1.3, rng))
            chunks.append(_sample_segment_points(p1, p1n, spacing * 1.3, rng))

    # Apex A-frame spire + horizontal jib + counter-jib + tie cables
    z_jib = z_base + h_mast
    hub = np.array([cx, cy, z_jib])
    spire_top = hub + 6.5 * up
    tip_f = hub + jib * fwd
    tip_b = hub - (0.38 * jib) * fwd
    chunks.append(_sample_segment_points(hub - 0.8 * right, tip_f, spacing, rng))
    chunks.append(_sample_segment_points(hub + 0.8 * right, tip_f, spacing, rng))
    chunks.append(_sample_segment_points(hub + 1.6 * up, tip_f, spacing * 1.2, rng))
    chunks.append(_sample_segment_points(hub, tip_b, spacing, rng))
    chunks.append(_sample_segment_points(hub, spire_top, spacing, rng))
    chunks.append(_sample_segment_points(spire_top, hub + 0.72 * jib * fwd, spacing * 1.2, rng))
    chunks.append(_sample_segment_points(spire_top, tip_b, spacing * 1.2, rng))
    # Hanging hoist cable at 65% jib
    hook_top = hub + 0.65 * jib * fwd
    chunks.append(_sample_segment_points(hook_top, hook_top - min(18.0, 0.4 * h_mast) * up, spacing * 1.4, rng))

    pts = np.vstack(chunks)
    z_top = float(pts[:, 2].max())
    return {
        'xyz': pts,
        'sem': np.full(len(pts), 5, dtype=np.int8),
        'class_id': 5,
        'type': 'tower_crane',
        'base_xyz': np.array([cx, cy, z_base], dtype=np.float64),
        'top_xyz': np.array([cx, cy, z_top], dtype=np.float64),
        'height_m': float(z_top - z_base),
        'footprint_xy': np.array([cx, cy, half_m + 1.2], dtype=np.float64),
    }


def make_ski_lift_and_cable_v14(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    z_ground_fn,
    *,
    height_m: float = 24.0,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate T-bar ski/gondola lift lattice towers (`sem=5`) + sagging haul cables (`sem=6`)."""
    res = make_transmission_pylon_and_lines(
        p0_xy, p1_xy, z_ground_fn, height_m=height_m, base_half_m=1.4, n_wires=2, sag_m=1.6,
        density_scale=density_scale, rng=rng,
    )
    res['type'] = 'ski_lift_cable'
    return res


def make_highway_viaduct_bridge_v14(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    z_ground_fn,
    *,
    deck_clear_m: float = 11.0,
    width_m: float = 10.5,
    density_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a concrete highway viaduct/bridge deck (`sem=9`) + guardrails + optionally trucks on deck."""
    if rng is None:
        rng = np.random.default_rng(704)
    axis = np.asarray(p1_xy, dtype=np.float64) - np.asarray(p0_xy, dtype=np.float64)
    span_len = max(14.0, float(np.linalg.norm(axis)))
    fwd = axis / max(span_len, 1e-6)
    perp = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    zb = float(np.max(z_ground_fn(np.vstack((p0_xy, p1_xy)))))
    z_deck = zb + float(deck_clear_m)

    n_deck = int(max(350, 12.0 * span_len * width_m * density_scale))
    s_u = rng.uniform(0.0, span_len, size=n_deck)[:, None]
    w_v = rng.uniform(-0.5 * width_m, 0.5 * width_m, size=n_deck)[:, None]
    deck_xy = p0_xy[None, :] + s_u * fwd[None, :] + w_v * perp[None, :]
    deck_xyz = np.column_stack((deck_xy, np.full(n_deck, z_deck) + rng.normal(0.0, 0.04, size=n_deck)))

    chunks = [deck_xyz]
    # Support piers underneath
    for frac in (0.25, 0.75):
        pxy = p0_xy + frac * axis
        z_p0 = float(z_ground_fn(pxy[None, :])[0])
        n_pier = int(max(60, 8.0 * max(z_deck - z_p0, 3.0) * density_scale))
        zz = rng.uniform(z_p0, z_deck - 0.3, size=n_pier)
        p_xy = pxy[None, :] + rng.uniform(-0.8, 0.8, size=(n_pier, 1)) * fwd[None, :] + rng.uniform(-2.2, 2.2, size=(n_pier, 1)) * perp[None, :]
        chunks.append(np.column_stack((p_xy, zz)))

    pts = np.vstack(chunks)
    sem = np.full(len(pts), 9, dtype=np.int8)
    # Optionally add a truck traveling on deck
    if rng.random() < 0.7:
        t_pos = p0_xy + float(rng.uniform(0.25, 0.75)) * axis
        yaw = math.atan2(float(fwd[1]), float(fwd[0]))
        trk = make_semi_truck_v14(float(t_pos[0]), float(t_pos[1]), z_deck + 0.05, yaw_rad=yaw, density_scale=density_scale, rng=rng)
        pts = np.vstack((pts, trk['xyz']))
        sem = np.concatenate((sem, trk['sem']))

    return {
        'xyz': pts,
        'sem': sem,
        'class_id': 9,
        'type': 'highway_viaduct_bridge',
        'base_xyz': np.r_[p0_xy, zb],
        'top_xyz': np.r_[p0_xy + 0.5 * axis, z_deck],
        'height_m': float(z_deck - zb),
        'footprint_xy': None,
    }


def inject_synthetic_structures_v14(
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
    max_height_m: float = 82.0,
    density_scale: float = 1.0,
) -> dict[str, Any]:
    """Composite 10-class WUI structures (including wind turbines, cranes, ski lifts, viaducts, cars & trucks)."""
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

    tall_pool = [
        'fire_lookout_tower', 'guyed_radio_mast', 'hv_pylon_powerline',
        'building', 'wind_turbine', 'tower_crane', 'ski_lift_cable',
    ]
    sec_pool = ['building', 'utility_pole_wires', 'semi_truck', 'car', 'highway_viaduct_bridge']
    choices = list(force_types) if force_types else [str(rng.choice(tall_pool))]
    if force_types is None and rng.random() < 0.55:
        choices.append(str(rng.choice(sec_pool)))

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
        canopy_ref = max(float(min_height_m), z_top_scene - zb + rng.uniform(-2.0, 14.0))
        h_s = float(np.clip(canopy_ref, min_height_m, max_height_m))
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))

        if st_type == 'fire_lookout_tower':
            st = make_fire_lookout_tower(cx, cy, zb, height_m=h_s, yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.ones(len(st['xyz']), dtype=bool)
        elif st_type == 'guyed_radio_mast':
            st = make_guyed_radio_mast(cx, cy, zb, height_m=max(h_s, min_height_m + 6.0), yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        elif st_type in ('hv_pylon_powerline', 'canopy_crossing_lines'):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            half_s = float(rng.uniform(10.0, max(12.0, 0.36 * min(span_x, span_y))))
            p0 = np.array([cx - half_s * math.cos(ang), cy - half_s * math.sin(ang)])
            p1 = np.array([cx + half_s * math.cos(ang), cy + half_s * math.sin(ang)])
            h_pl = float(max(min_height_m, h_s - 4.0)) if st_type == 'canopy_crossing_lines' else h_s
            st = make_transmission_pylon_and_lines(p0, p1, _eval_gnd, height_m=h_pl, sag_m=float(rng.uniform(2.0, 5.0)), density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        elif st_type == 'wind_turbine':
            st = make_wind_turbine_v14(cx, cy, zb, hub_height_m=max(h_s * 0.78, 30.0), blade_len_m=float(rng.uniform(14.0, 22.0)), yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        elif st_type == 'tower_crane':
            st = make_tower_crane_v14(cx, cy, zb, height_m=max(h_s, 26.0), jib_len_m=float(rng.uniform(16.0, 26.0)), yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        elif st_type == 'ski_lift_cable':
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            half_s = float(rng.uniform(10.0, max(12.0, 0.35 * min(span_x, span_y))))
            p0 = np.array([cx - half_s * math.cos(ang), cy - half_s * math.sin(ang)])
            p1 = np.array([cx + half_s * math.cos(ang), cy + half_s * math.sin(ang)])
            st = make_ski_lift_and_cable_v14(p0, p1, _eval_gnd, height_m=max(22.0, h_s * 0.85), density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        elif st_type == 'highway_viaduct_bridge':
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            half_s = float(rng.uniform(10.0, max(12.0, 0.35 * min(span_x, span_y))))
            p0 = np.array([cx - half_s * math.cos(ang), cy - half_s * math.sin(ang)])
            p1 = np.array([cx + half_s * math.cos(ang), cy + half_s * math.sin(ang)])
            st = make_highway_viaduct_bridge_v14(p0, p1, _eval_gnd, deck_clear_m=float(rng.uniform(8.0, 18.0)), density_scale=density_scale, rng=rng)
            is_solid = np.ones(len(st['xyz']), dtype=bool)
        elif st_type == 'building':
            st = make_building(
                cx, cy, zb,
                width_x_m=float(rng.uniform(6.5, 13.5)),
                width_y_m=float(rng.uniform(5.0, 11.0)),
                wall_h_m=float(rng.uniform(3.2, 6.8)),
                roof_h_m=float(rng.uniform(1.8, 4.4)),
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
            st = make_utility_poles_and_wires(p0, p1, _eval_gnd, height_m=float(rng.uniform(10.0, 17.5)), density_scale=density_scale, rng=rng)
            is_solid = np.zeros(len(st['xyz']), dtype=bool)
        elif st_type == 'car':
            st = make_passenger_car_v14(cx, cy, zb, yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.ones(len(st['xyz']), dtype=bool)
        else:
            st = make_semi_truck_v14(cx, cy, zb, yaw_rad=yaw, density_scale=density_scale, rng=rng)
            is_solid = np.ones(len(st['xyz']), dtype=bool)

        struct_xyz_l.append(st['xyz'])
        struct_sem_l.append(st['sem'])
        solid_mask_l.append(is_solid)
        if st.get('footprint_xy') is not None:
            footprints.append(st['footprint_xy'])
        meta_l.append({
            'class_id': int(st['class_id']),
            'class_name': OMNI_CLASSES_V14[int(st['class_id'])],
            'type': st['type'],
            'base_xyz': [float(v) for v in st['base_xyz']],
            'top_xyz': [float(v) for v in st['top_xyz']],
            'height_m': float(st['height_m']),
        })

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


def compose_dense_multilayer_stand_v14(
    tree_library: list[dict[str, Any]],
    *,
    span_m: float = 28.0,
    n_overstory: int | None = None,
    n_understory: int | None = None,
    slope_deg: float | None = None,
    target_pts: int = 44000,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Compose a dense interlocking overstory + understory stand (`BlueCat`/`TUWIEN`/`Yuchen` regime) from real CC-BY-4.0 trees.

    Each element of `tree_library` has origin-shifted (`base=[0,0,0]` approx):
      `xyz` (N_t, 3), `sem` (N_t,) in {1=Wood, 2=Leaf, 10=UnsplitTree}, `base` (3,), `apex` (3,), `stem_poly` (9, 3), `height_m` (float).
    """
    if rng is None:
        rng = np.random.default_rng(1414)
    if not tree_library:
        raise ValueError('tree_library must be non-empty')

    half = 0.5 * float(span_m)
    slp = float(rng.uniform(0.0, 42.0)) if slope_deg is None else float(slope_deg)
    az = float(rng.uniform(0.0, 2.0 * math.pi))
    gx_slope = math.tan(math.radians(slp)) * math.cos(az)
    gy_slope = math.tan(math.radians(slp)) * math.sin(az)
    curv = float(rng.uniform(-0.015, 0.015))
    und1, und2 = float(rng.uniform(0.0, 0.35)), float(rng.uniform(0.0, 0.35))

    def _terrain_z(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (
            gx_slope * x
            + gy_slope * y
            + curv * ((x ** 2 - y ** 2) / max(span_m, 10.0))
            + und1 * np.sin(0.25 * x) * np.cos(0.22 * y)
            + und2 * np.cos(0.18 * x + 0.14 * y)
        )

    tall_pool = [t for t in tree_library if float(t.get('height_m', t['apex'][2] - t['base'][2])) >= 16.0]
    short_pool = [t for t in tree_library if 3.5 <= float(t.get('height_m', t['apex'][2] - t['base'][2])) <= 18.0]
    if not tall_pool:
        tall_pool = tree_library
    if not short_pool:
        short_pool = tree_library

    n_over = int(rng.integers(18, 48)) if n_overstory is None else int(n_overstory)
    n_under = int(rng.integers(25, 115)) if n_understory is None else int(n_understory)
    total_trees = n_over + n_under

    # Budget points across ground + low-veg + N trees cleanly so thin understory trunks remain visible!
    n_gnd = int(rng.integers(3200, 6200))
    n_lv = int(rng.integers(600, 1800))
    pt_budget_trees = max(12000, int(target_pts) - n_gnd - n_lv)
    over_budget = int(0.58 * pt_budget_trees)
    under_budget = max(4000, pt_budget_trees - over_budget)

    xyz_chunks: list[np.ndarray] = []
    sem_chunks: list[np.ndarray] = []
    inst_chunks: list[np.ndarray] = []
    t_ids_out: list[int] = []
    t_bases_out: list[np.ndarray] = []
    t_apices_out: list[np.ndarray] = []
    t_spls_out: list[np.ndarray] = []

    # Ground surface
    gx = rng.uniform(-half, half, size=n_gnd)
    gy = rng.uniform(-half, half, size=n_gnd)
    gz = _terrain_z(gx, gy) + rng.normal(0.0, 0.06, size=n_gnd)
    xyz_chunks.append(np.column_stack((gx, gy, gz)))
    sem_chunks.append(np.zeros(n_gnd, dtype=np.int8))
    inst_chunks.append(np.full(n_gnd, -1, dtype=np.int32))

    # Low understory shrub/regeneration patches (sem=3)
    lx = rng.uniform(-half, half, size=n_lv)
    ly = rng.uniform(-half, half, size=n_lv)
    lz = _terrain_z(lx, ly) + rng.uniform(0.15, 1.4, size=n_lv)
    xyz_chunks.append(np.column_stack((lx, ly, lz)))
    sem_chunks.append(np.full(n_lv, 3, dtype=np.int8))
    inst_chunks.append(np.full(n_lv, -1, dtype=np.int32))

    placed_over_xy: list[tuple[float, float]] = []
    placed_under_xy: list[tuple[float, float]] = []
    tid_counter = 1

    def _place_tier(pool: list[dict[str, Any]], count: int, tier_budget: int, min_sep: float, is_understory: bool) -> None:
        nonlocal tid_counter
        pts_per_tree = max(55, tier_budget // max(count, 1))
        occupied = placed_under_xy if is_understory else placed_over_xy
        pad = 1.4
        for _ in range(count):
            src = pool[int(rng.integers(0, len(pool)))]
            cx, cy = 0.0, 0.0
            for _att in range(10):
                cx = float(rng.uniform(-half + pad, half - pad))
                cy = float(rng.uniform(-half + pad, half - pad))
                if all(math.hypot(cx - ox, cy - oy) >= min_sep for ox, oy in occupied):
                    break
            occupied.append((cx, cy))

            t_xyz = np.asarray(src['xyz'], dtype=np.float64).copy()
            t_sem = np.asarray(src['sem'], dtype=np.int8).copy()
            t_bas = np.asarray(src['base'], dtype=np.float64).copy()
            t_apx = np.asarray(src['apex'], dtype=np.float64).copy()
            t_spl = np.asarray(src['stem_poly'], dtype=np.float64).copy()

            # Center XY at tree's base=(0,0) and Z_min=0
            bx0, by0, bz0 = float(t_bas[0]), float(t_bas[1]), float(t_bas[2])
            t_xyz[:, 0] -= bx0; t_xyz[:, 1] -= by0; t_xyz[:, 2] -= bz0
            t_apx[0] -= bx0; t_apx[1] -= by0; t_apx[2] -= bz0
            t_spl[:, 0] -= bx0; t_spl[:, 1] -= by0; t_spl[:, 2] -= bz0
            t_bas[:] = 0.0

            # Scale overstory/understory cleanly for rich interlocking structure
            raw_h = max(3.0, float(t_apx[2]))
            if is_understory:
                h_tgt = float(rng.uniform(4.0, 15.5))
                zs_f = h_tgt / raw_h
                xys_f = zs_f * float(rng.uniform(0.85, 1.15))
            else:
                zs_f = float(rng.uniform(0.82, 1.38))
                xys_f = zs_f * float(rng.uniform(0.80, 1.18))

            th = float(rng.uniform(0.0, 2.0 * math.pi))
            ct, st = math.cos(th), math.sin(th)
            R = np.array([[ct, -st], [st, ct]], dtype=np.float64)
            t_xyz[:, :2] = (t_xyz[:, :2] * xys_f) @ R.T
            t_xyz[:, 2] *= zs_f
            t_apx[:2] = (t_apx[:2] * xys_f) @ R.T
            t_apx[2] *= zs_f
            t_spl[:, :2] = (t_spl[:, :2] * xys_f) @ R.T
            t_spl[:, 2] *= zs_f

            # Preserve Wood (stem) points preferentially during thinning
            if len(t_xyz) > pts_per_tree:
                w_m = t_sem == 1
                w_idx = np.flatnonzero(w_m)
                l_idx = np.flatnonzero(~w_m)
                n_w_keep = min(len(w_idx), max(int(0.45 * pts_per_tree), pts_per_tree - len(l_idx)))
                n_l_keep = max(0, pts_per_tree - n_w_keep)
                sel_w = rng.choice(w_idx, size=n_w_keep, replace=False) if len(w_idx) > n_w_keep else w_idx
                sel_l = rng.choice(l_idx, size=min(n_l_keep, len(l_idx)), replace=False) if len(l_idx) > 0 and n_l_keep > 0 else np.empty(0, dtype=np.int64)
                sel = np.sort(np.concatenate((sel_w, sel_l)))
                if len(sel) < 30:
                    continue
                t_xyz = t_xyz[sel]
                t_sem = t_sem[sel]

            gz_b = float(_terrain_z(np.array([cx]), np.array([cy]))[0])
            shift = np.array([cx, cy, gz_b], dtype=np.float64)
            t_xyz += shift[None, :]
            t_bas += shift
            t_apx += shift
            t_spl += shift[None, :]

            xyz_chunks.append(t_xyz)
            sem_chunks.append(t_sem)
            inst_chunks.append(np.full(len(t_xyz), tid_counter, dtype=np.int32))
            t_ids_out.append(tid_counter)
            t_bases_out.append(t_bas.astype(np.float32))
            t_apices_out.append(t_apx.astype(np.float32))
            t_spls_out.append(t_spl.astype(np.float32))
            tid_counter += 1

    _place_tier(tall_pool, n_over, over_budget, min_sep=2.6, is_understory=False)
    _place_tier(short_pool, n_under, under_budget, min_sep=1.15, is_understory=True)

    xyz_all = np.vstack(xyz_chunks).astype(np.float32)
    sem_all = np.concatenate(sem_chunks).astype(np.int8)
    inst_all = np.concatenate(inst_chunks).astype(np.int32)
    n_tot = len(xyz_all)

    # Realistic multi-return & intensity synthesis
    nr = np.ones(n_tot, dtype=np.float32)
    rn = np.ones(n_tot, dtype=np.float32)
    canopy_m = np.isin(sem_all, (1, 2, UNSPLIT_TREE_SEM_V14))
    nr[canopy_m] = rng.choice([1.0, 2.0, 3.0, 4.0], size=int(canopy_m.sum()), p=[0.35, 0.35, 0.20, 0.10]).astype(np.float32)
    rn[canopy_m] = np.clip(np.ceil(rng.uniform(0.1, 1.0, size=int(canopy_m.sum())) * nr[canopy_m]), 1.0, nr[canopy_m]).astype(np.float32)
    gnd_m = sem_all == 0
    nr[gnd_m] = rng.choice([1.0, 2.0, 3.0], size=int(gnd_m.sum()), p=[0.45, 0.35, 0.20]).astype(np.float32)
    rn[gnd_m] = nr[gnd_m]
    inten = np.where(sem_all == 1, rng.normal(0.55, 0.15, n_tot), np.where(sem_all == 0, rng.normal(0.38, 0.14, n_tot), rng.normal(0.60, 0.16, n_tot)))
    inten = np.clip(inten, 0.05, 0.99).astype(np.float32)

    has_wl = int(np.any(sem_all == 1) and np.any(sem_all == 2))
    return {
        'xyz': xyz_all,
        'sem': sem_all,
        'inst': inst_all,
        'ret_num': rn,
        'num_ret': nr,
        'inten_pct': inten,
        'attr_flags': np.array([1.0, 1.0], dtype=np.float32),
        'has_ground_gt': np.int8(1),
        'has_wood_leaf_gt': np.int8(has_wl),
        'has_inst_gt': np.int8(1 if len(t_ids_out) > 0 else 0),
        'has_struct_gt': np.int8(0),
        'tree_ids': np.asarray(t_ids_out, dtype=np.int32),
        'tree_bases': np.asarray(t_bases_out, dtype=np.float32) if t_bases_out else np.zeros((0, 3), dtype=np.float32),
        'tree_apices': np.asarray(t_apices_out, dtype=np.float32) if t_apices_out else np.zeros((0, 3), dtype=np.float32),
        'stem_polylines': np.asarray(t_spls_out, dtype=np.float32) if t_spls_out else np.zeros((0, 9, 3), dtype=np.float32),
    }
