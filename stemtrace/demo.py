"""Offline synthetic showcase for the stemtrace command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stemtrace.pipeline import run_scan_v14


DEMO_SCENE_NAME = 'steep_cliff_wui_demo.npz'


def demo_scene_path() -> Path:
    path = Path(__file__).resolve().parents[1] / 'examples' / DEMO_SCENE_NAME
    if not path.is_file():
        raise FileNotFoundError(f'Bundled demo scene not found: {path}')
    return path


def run_demo(out_dir: str | Path) -> dict[str, Any]:
    scene = demo_scene_path()
    summary = run_scan_v14(
        scene,
        out_dir,
        model='sylva-omni-v2',
        backend='onnx',
        detect='panoptic',
        min_height_m=12.0,
        crop_half_xy_m=22.0,
        min_apex_sep_m=8.0,
        max_trees_per_tile=2,
        dxy=0.75,
    )
    summary['demo_scene'] = {
        'name': DEMO_SCENE_NAME,
        'synthetic': True,
        'real_world_coordinates': False,
        'illustrative_only': True,
    }
    (Path(out_dir) / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def format_demo_summary(summary: dict[str, Any], out_dir: str | Path) -> str:
    out_path = Path(out_dir).resolve()
    tallest = summary.get('tallest_verified_tree')
    rejected = summary.get('rejected_structures', [])
    lines = [
        'stemtrace offline demo',
        'Scene: synthetic 35-degree slope with conifers, a leaning tree, a lookout tower, and a building.',
        f"Points: {int(summary['n_points']):,} | Verified trees: {int(summary['n_trees'])}",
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
    if rejected:
        rejected_text = '; '.join(
            f"{item.get('class_name', 'Unknown')} {float(item.get('height_m', 0.0)):.2f} m"
            for item in rejected
        )
        lines.append(f"Rejected fake-tree structures: {len(rejected)} ({rejected_text})")
    else:
        lines.append('Rejected fake-tree structures: 0')
    if tallest is not None and rejected:
        max_rejected = max(float(item.get('height_m', 0.0)) for item in rejected)
        if max_rejected > float(tallest['height_m']):
            lines.append('The tallest object was rejected as a structure, not reported as a tree.')
    lines.extend([
        f"Open interactive QA: {out_path / 'qa_report.html'}",
        f"All GIS, table, 3D, raster, and JSON outputs: {out_path}",
        'Synthetic demonstration only; not a field measurement or benchmark result.',
    ])
    return '\n'.join(lines)
