"""Deterministic synthetic scene and offline showcase for the stemtrace CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from stemtrace.pipeline import run_scan_v15


DEMO_SCENE_NAME = 'steep_cliff_wui_demo.npz'
DEFAULT_DEMO_OUT = 'stemtrace_demo_output'
DEMO_SEED = 99
DEMO_EPSG = 32632
DEMO_ORIGIN_X = 500000.0
DEMO_ORIGIN_Y = 5000000.0
DEMO_SLOPE_DEG = 32.0
DEMO_Z_BASE = 250.0
DEMO_MAX_POINTS = 8000
DEMO_MAX_BYTES = 400 * 1024
DEMO_DESCRIPTION = (
    'Fully synthetic 32-degree stand: three conifers (38 m plumb giant, '
    '26 m downhill leaner, and 24 m smaller conifer), a 55 m lookout tower, '
    'and a low cabin. Fictional UTM 32N coordinates; not a surveyed site.'
)


def demo_scene_path() -> Path:
    for base in Path(__file__).resolve().parents:
        candidate = base / 'examples' / DEMO_SCENE_NAME
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f'Bundled demo scene {DEMO_SCENE_NAME} is not beside the installation; '
        'run_demo() will regenerate it automatically.'
    )


def build_demo_scene(seed: int = DEMO_SEED) -> tuple[np.ndarray, np.ndarray]:
    from stemtrace.physics.synthetic_structures_v13 import (
        _apply_als_ray_attributes_to_structs,
        make_building,
        make_fire_lookout_tower,
    )

    rng = np.random.default_rng(seed)
    tan_slope = math.tan(math.radians(DEMO_SLOPE_DEG))
    gx, gy = np.meshgrid(np.linspace(-30.0, 30.0, 33), np.linspace(-30.0, 30.0, 33))
    gx = gx.ravel()
    gy = gy.ravel()
    gz = DEMO_Z_BASE + gx * tan_slope + rng.normal(0.0, 0.04, size=len(gx))
    ground_xyz = np.column_stack((gx, gy, gz)).astype(np.float64)

    trees = (
        (-12.0, -6.0, 38.0, 1.2),
        (-6.0, 14.0, 26.0, 7.0),
        (-16.0, 10.0, 24.0, 0.4),
    )
    tree_xyz_parts: list[np.ndarray] = []
    tree_sem_parts: list[np.ndarray] = []
    tree_rn_parts: list[np.ndarray] = []
    tree_nr_parts: list[np.ndarray] = []
    tree_intensity_parts: list[np.ndarray] = []

    for index, (apex_x, apex_y, height_m, downhill_lean_x) in enumerate(trees):
        root_x = apex_x + downhill_lean_x
        root_z = DEMO_Z_BASE + root_x * tan_slope
        apex_z = root_z + height_m

        fractions = np.linspace(0.02, 0.80, 200, dtype=np.float64)
        bow_direction = -1.0 if downhill_lean_x > 2.0 else 1.0
        bole_x = (
            apex_x * fractions
            + root_x * (1.0 - fractions)
            + 0.35 * np.sin(np.pi * fractions) * bow_direction
            + rng.normal(0.0, 0.18, size=len(fractions))
        )
        bole_y = apex_y + rng.normal(0.0, 0.18, size=len(fractions))
        bole_z = root_z + fractions * height_m
        tree_xyz_parts.append(np.column_stack((bole_x, bole_y, bole_z)))
        tree_sem_parts.append(np.ones(len(fractions), dtype=np.int8))
        tree_rn_parts.append(rng.choice([2.0, 3.0], size=len(fractions)).astype(np.float64))
        tree_nr_parts.append(np.full(len(fractions), 3.0, dtype=np.float64))
        tree_intensity_parts.append(rng.uniform(0.45, 0.72, size=len(fractions)))

        n_crown = 1050 if index == 0 else 430
        crown_fractions = rng.uniform(0.10, 0.996, size=n_crown)
        max_radius = np.maximum(
            0.8,
            4.4 * np.sin(np.pi * np.clip((crown_fractions - 0.16) / 0.85, 0.0, 1.0)) + 0.6,
        )
        angles = rng.uniform(0.0, 2.0 * math.pi, size=n_crown)
        radii = (rng.uniform(0.10, 1.0, size=n_crown) ** 0.65) * max_radius
        crown_x = np.append(
            apex_x * crown_fractions + root_x * (1.0 - crown_fractions) + radii * np.cos(angles),
            apex_x,
        )
        crown_y = np.append(apex_y + radii * np.sin(angles), apex_y)
        crown_z = np.append(
            np.minimum(
                root_z + crown_fractions * height_m + rng.normal(0.0, 0.22, size=n_crown),
                apex_z,
            ),
            apex_z,
        )
        tree_xyz_parts.append(np.column_stack((crown_x, crown_y, crown_z)))
        tree_sem_parts.append(np.full(len(crown_x), 2, dtype=np.int8))
        tree_rn_parts.append(np.ones(len(crown_x), dtype=np.float64))
        tree_nr_parts.append(rng.choice([1.0, 2.0, 3.0], size=len(crown_x)).astype(np.float64))
        tree_intensity_parts.append(rng.uniform(0.32, 0.56, size=len(crown_x)))

        n_skirt = 110
        skirt_angles = rng.uniform(0.0, 2.0 * math.pi, size=n_skirt)
        skirt_radii = rng.uniform(1.0, 3.2, size=n_skirt)
        skirt_x = apex_x * 0.12 + root_x * 0.88 + skirt_radii * np.cos(skirt_angles)
        skirt_y = apex_y + skirt_radii * np.sin(skirt_angles)
        skirt_z = root_z + rng.uniform(0.0, 0.18, size=n_skirt) * height_m
        tree_xyz_parts.append(np.column_stack((skirt_x, skirt_y, skirt_z)))
        tree_sem_parts.append(np.full(n_skirt, 2, dtype=np.int8))
        tree_rn_parts.append(rng.choice([1.0, 2.0], size=n_skirt).astype(np.float64))
        tree_nr_parts.append(rng.choice([2.0, 3.0], size=n_skirt).astype(np.float64))
        tree_intensity_parts.append(rng.uniform(0.30, 0.50, size=n_skirt))

    host_xyz = np.vstack([ground_xyz, *tree_xyz_parts]).astype(np.float64)
    host_sem = np.concatenate([np.zeros(len(ground_xyz), dtype=np.int8), *tree_sem_parts])
    host_rn = np.concatenate([np.full(len(ground_xyz), 2.0, dtype=np.float64), *tree_rn_parts])
    host_nr = np.concatenate([np.full(len(ground_xyz), 2.0, dtype=np.float64), *tree_nr_parts])
    host_intensity = np.concatenate([
        rng.uniform(0.18, 0.38, size=len(ground_xyz)),
        *tree_intensity_parts,
    ])

    tower = make_fire_lookout_tower(
        14.0,
        -8.0,
        DEMO_Z_BASE + 14.0 * tan_slope,
        height_m=55.0,
        density_scale=0.18,
        rng=rng,
    )
    building = make_building(
        18.0,
        12.0,
        DEMO_Z_BASE + 18.0 * tan_slope,
        width_x_m=8.0,
        width_y_m=6.0,
        wall_h_m=5.0,
        roof_h_m=3.0,
        density_scale=0.15,
        rng=rng,
    )
    structure_xyz = np.vstack((tower['xyz'], building['xyz'])).astype(np.float64)
    structure_sem = np.concatenate((tower['sem'], building['sem']))
    solid_mask = np.concatenate((
        np.zeros(len(tower['xyz']), dtype=bool),
        np.ones(len(building['xyz']), dtype=bool),
    ))
    structure_rn, structure_nr, structure_intensity, keep_host = _apply_als_ray_attributes_to_structs(
        structure_xyz,
        host_xyz,
        host_sem,
        is_solid_footprint_mask=solid_mask,
        scan_angle_deg=12.0,
        fly_az_rad=0.0,
        rng=rng,
    )

    all_xyz = np.vstack((host_xyz[keep_host], structure_xyz)).astype(np.float64)
    all_sem = np.concatenate((host_sem[keep_host], structure_sem))
    all_rn = np.concatenate((host_rn[keep_host], structure_rn)).astype(np.float64)
    all_nr = np.concatenate((host_nr[keep_host], structure_nr)).astype(np.float64)
    all_intensity = np.concatenate((host_intensity[keep_host], structure_intensity)).astype(np.float64)
    n_points = len(all_xyz)

    las_class = np.where(all_sem == 0, 2, np.where(all_sem >= 4, 6, 1)).astype(np.float64)
    return_number = np.clip(all_rn, 1.0, 4.0)
    number_of_returns = np.clip(np.maximum(all_nr, return_number), 1.0, 4.0)
    point_source = np.where(np.arange(n_points) % 2 == 0, 401.0, 402.0)
    gps_time = (
        np.where(point_source == 401.0, 7000.0, 8000.0)
        + np.floor(np.arange(n_points, dtype=np.float64) / 2.0) * 0.25
    )
    intensity = np.clip(all_intensity * 1000.0, 10.0, 1000.0).astype(np.float64)

    points = np.column_stack((
        all_xyz[:, 0] + DEMO_ORIGIN_X,
        all_xyz[:, 1] + DEMO_ORIGIN_Y,
        all_xyz[:, 2],
        las_class,
        number_of_returns,
        return_number,
        point_source,
        gps_time,
    )).astype(np.float64)
    return points, intensity


def write_demo_npz(path: str | Path, seed: int = DEMO_SEED) -> Path:
    points, intensity = build_demo_scene(seed)
    if len(points) > DEMO_MAX_POINTS:
        raise ValueError(f'Demo scene has {len(points)} points; limit is {DEMO_MAX_POINTS}.')
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        points=points,
        intensity=intensity,
        withheld=np.zeros(len(points), dtype=bool),
        epsg=np.int64(DEMO_EPSG),
        description=np.str_(DEMO_DESCRIPTION),
    )
    if output.stat().st_size >= DEMO_MAX_BYTES:
        raise ValueError(f'Demo scene is {output.stat().st_size} bytes; limit is under {DEMO_MAX_BYTES}.')
    return output


def run_demo(
    out_dir: str | Path | None = None,
    *,
    onnx_path: str | Path | None = None,
    device: str = 'cpu',
) -> dict[str, Any]:
    output = Path(out_dir) if out_dir is not None else Path.cwd() / DEFAULT_DEMO_OUT
    temporary_scene: tempfile.TemporaryDirectory[str] | None = None
    try:
        scene = demo_scene_path()
        regenerated = False
    except FileNotFoundError:
        temporary_scene = tempfile.TemporaryDirectory(prefix='stemtrace_demo_scene_')
        scene = write_demo_npz(Path(temporary_scene.name) / DEMO_SCENE_NAME)
        regenerated = True

    try:
        summary = run_scan_v15(
            scene,
            output,
            model='sylva-omni-v3',
            backend='onnx',
            onnx_path=onnx_path,
            device=device,
            detect='panoptic',
            min_height_m=12.0,
            crop_half_xy_m=22.0,
            min_apex_sep_m=8.0,
            dxy=0.75,
        )
    finally:
        if temporary_scene is not None:
            temporary_scene.cleanup()

    if regenerated:
        summary['input_path'] = f'generated:{DEMO_SCENE_NAME}'
    summary['demo_scene'] = {
        'name': DEMO_SCENE_NAME,
        'synthetic': True,
        'real_world_coordinates': False,
        'illustrative_only': True,
        'epsg': DEMO_EPSG,
        'regenerated_fallback': regenerated,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def format_demo_summary(summary: dict[str, Any], out_dir: str | Path | None = None) -> str:
    out_path = Path(out_dir) if out_dir is not None else Path.cwd() / DEFAULT_DEMO_OUT
    out_path = out_path.resolve()
    tallest = summary.get('tallest_verified_tree')
    rejected = summary.get('rejected_structures', [])
    lines = [
        'stemtrace offline demo',
        'Scene: synthetic 32-degree slope with three conifers, a lookout tower, and a cabin.',
        f"Points: {int(summary['n_points']):,} | Verified trees: {int(summary['n_trees'])}",
        f"Runtime: {float(summary.get('runtime_s', 0.0)):.1f} s ({str(summary.get('device', 'cpu')).upper()} ONNX)",
        '',
    ]
    if tallest is None:
        lines.append('Tallest verified tree: none found; inspect the QA report before using this scene.')
    else:
        ci_lo, ci_hi = tallest['ci95_m']
        lines.extend([
            f"Tallest verified tree: {float(tallest['height_m']):.2f} m",
            f"95% uncertainty interval: [{float(ci_lo):.2f}, {float(ci_hi):.2f}] m",
            f"Slope: {float(tallest['slope_deg']):.1f} deg | Lean: {float(tallest['lean_deg']):.1f} deg",
            f"Trace assessment: {str(tallest['verdict']).replace('_', ' ')}",
        ])
        if float(tallest.get('dbh_cm') or 0.0) > 0.0:
            d_ci = tallest.get('dbh_ci95_cm') or [0.0, 0.0]
            lines.append(
                f"Traits: species {tallest.get('species_class', 'unknown')} | "
                f"DBH {float(tallest['dbh_cm']):.1f} cm [{float(d_ci[0]):.1f}, {float(d_ci[1]):.1f}] | "
                f"Crown {float(tallest.get('crown_eq_diam_m') or 0.0):.1f} m | "
                f"AGB {float(tallest.get('agb_kg') or 0.0):,.0f} kg"
            )
    if rejected:
        rejected_text = '; '.join(
            f"{item.get('class_name', 'Unknown')} {float(item.get('height_m') or 0.0):.2f} m"
            for item in rejected
        )
        lines.append(f"Rejected fake-tree structures: {len(rejected)} ({rejected_text})")
    else:
        lines.append('Rejected fake-tree structures: 0')
    if tallest is not None and rejected:
        max_rejected = max(float(item.get('height_m') or 0.0) for item in rejected)
        if max_rejected > float(tallest['height_m']):
            lines.append('The tallest object was rejected as a structure, not reported as a tree.')
    lines.extend([
        '',
        f"Open interactive QA: {out_path / 'qa_report.html'}",
        f"Trees GeoJSON: {out_path / 'trees.geojson'}",
        f"Rejected structures GeoJSON: {out_path / 'rejected_structures.geojson'}",
        f"3D stems PLY: {out_path / 'stems_3d.ply'}",
        f"All GIS, table, 3D, raster, and JSON outputs: {out_path}",
        'Next: stemtrace tallest your_forest.laz --out ./tallest_output',
        'Synthetic demonstration only; not a field measurement or benchmark result.',
    ])
    return '\n'.join(lines)
