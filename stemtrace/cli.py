"""Command-line interface for offline demos, point-cloud scans, calibration, and benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from stemtrace import __version__
from stemtrace.pipeline import (
    calibrate_cqr_from_csv,
    calibrate_from_predictions,
    run_benchmark_suite,
    run_pipeline,
    run_scan_v15,
    run_tallest_tree,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='stemtrace',
        description='Steep-terrain 3D Beer-Lambert LiDAR stem tomography & calibrated tree height inventory CLI.',
    )
    parser.add_argument('--version', action='version', version=f'stemtrace {__version__}')
    sub = parser.add_subparsers(dest='command', required=True)

    p_run = sub.add_parser('run', help='Trace stems and export GIS/3D layers from .las/.laz/.copc.laz/.npz or tile dir.')
    p_run.add_argument('input', help='Input point cloud path (.las, .laz, .copc.laz, .npz) or directory of tiles.')
    p_run.add_argument('--out', required=True, help='Output directory for Parquet, GeoJSON, GPKG, PLY, GeoTIFF & HTML.')
    p_run.add_argument('--epochs', nargs='*', default=None, help='Optional additional epoch point clouds for Fisher fusion.')
    p_run.add_argument('--candidates', default=None, help='Optional candidate apices (.geojson, .gpkg, or .csv).')
    p_run.add_argument('--apices', default=None, help='Alias for --candidates.')
    p_run.add_argument('--crs', default=None, help='Override input CRS (e.g., EPSG:3157 or WKT).')
    p_run.add_argument('--cqr', default=None, help='Normalized CQR calibration JSON path (defaults to shipped normalized_cqr_v14.json or "none").')
    p_run.add_argument('--model', default='auto', choices=('auto', 'physics', 'sylva-lite', 'sylva-base', 'sylva-omni-lite', 'sylva-omni-v2', 'sylva-omni-v3', 'omni'), help='Inference model selection (default: auto).')
    p_run.add_argument('--mode', default=None, choices=('auto', 'neural', 'physics'), help='Alias for --model (auto|neural|physics).')
    p_run.add_argument('--backend', default='auto', choices=('auto', 'onnx', 'torch', 'cpu'), help='Execution backend (default: auto).')
    p_run.add_argument('--onnx', default=None, help='Explicit SylvaOmni-v3 / SylvaOmni-v2 / SylvaOmni-Lite / SylvaPTv3-Lite ONNX weights path.')
    p_run.add_argument('--tta-folds', type=int, default=1, help='ONNX dihedral TTA folds 1..8 (default: 1).')
    p_run.add_argument('--detect', default='chm', choices=('chm', 'blind-3d', 'panoptic', 'auto'), help='Candidate apex detection mode (default: chm).')
    p_run.add_argument('--joint-volume', action='store_true', help='Fuse multi-epoch rays into a joint 3D Beer-Lambert + DTM volume.')
    p_run.add_argument('--weights', default=None, help='Optional ONNX/PyTorch checkpoint path or "none".')
    p_run.add_argument('--ptv3-ckpt', default=None, help='Alias for --weights.')
    p_run.add_argument('--ptv3-preds', default=None, help='Optional precomputed PTv3/Sylva prediction .npz path.')
    p_run.add_argument('--device', default='cpu', choices=('cpu', 'cuda', 'auto'), help='Inference device (default: cpu).')
    p_run.add_argument('--format', default='parquet,geojson,gpkg,csv,ply,geotiff,html', help='Comma-separated output formats.')
    p_run.add_argument('--tile-size', type=float, default=60.0, help='Core tile size in metres (default: 60).')
    p_run.add_argument('--buffer', '--tile-overlap', dest='buffer', type=float, default=16.0, help='Overlapping tile margin in metres (default: 16).')
    p_run.add_argument('--streaming-threshold', type=int, default=2_000_000, help='Stream per-tile LAS/LAZ chunks above this point count (default: 2M).')
    p_run.add_argument('--crop-half-xy', type=float, default=20.0, help='Per-tree crop half-width in metres (default: 20).')
    p_run.add_argument('--dxy', type=float, default=0.5, help='Voxel/raster XY grid spacing in metres (default: 0.5).')
    p_run.add_argument('--dz', type=float, default=1.0, help='Voxel Z spacing in metres (default: 1.0).')
    p_run.add_argument('--min-height', type=float, default=10.0, help='Minimum tree apex CHM height in metres (default: 10).')
    p_run.add_argument('--min-sep', type=float, default=2.6, help='Minimum inter-apex separation in metres (default: 2.6).')
    p_run.add_argument('--max-trees-per-tile', type=int, default=64, help='Max candidate trees per tile (default: 64).')
    p_run.add_argument('--no-tip-bias', action='store_true', help='Disable ALS crown tip bias correction.')
    p_run.add_argument('--no-noise-veto', action='store_true', help='Disable single-pass Class-12 floating-noise veto.')
    p_run.add_argument('--no-spire-guard', action='store_true', help='Disable emergent conifer spire rescue guard.')
    p_run.add_argument('--workers', type=int, default=1, help='Worker count (default: 1).')
    p_run.add_argument('--progress', action='store_true', help='Print per-tile progress lines.')

    p_cal = sub.add_parser(
        'calibrate',
        help='Zero-retraining local bias & Normalized CQR calibration from predictions + field survey CSV.',
    )
    p_cal.add_argument('cal_csv', nargs='?', default=None, help='Optional calibration CSV (y_true, height_m, sigma_phys_m).')
    p_cal.add_argument('--predictions', default=None, help='Predictions file (trees.parquet, trees.csv, or trees.geojson).')
    p_cal.add_argument('--field', default=None, help='Field survey CSV with tree_id and reference height.')
    p_cal.add_argument('--out', required=True, help='Output calibration JSON path.')
    p_cal.add_argument('--alpha', type=float, default=0.05, help='Miscoverage target alpha (default: 0.05 for 95%% CI).')
    p_cal.add_argument('--min-regime-n', type=int, default=20, help='Min regime samples before global backoff.')

    p_bench = sub.add_parser('bench', help='Run fast CPU synthetic physics & C99 kernel benchmark.')
    p_bench.add_argument('--seed', type=int, default=42, help='Random seed (default: 42).')

    p_demo = sub.add_parser('demo', help='Run the bundled offline steep-cliff scene and openable QA deliverables.')
    p_demo.add_argument('--out', default='stemtrace_demo_output', help='Output directory (default: ./stemtrace_demo_output).')
    p_demo.add_argument('--json', action='store_true', help='Print the complete run summary as JSON instead of the human summary.')
    p_demo.add_argument('--onnx', default=None, help='Explicit SylvaOmni-v3 / SylvaOmni-v2 ONNX weights path, including quantized Lite models.')
    p_demo.add_argument('--device', default='cpu', choices=('cpu', 'cuda', 'auto'), help='Inference device (default: cpu).')

    p_tall = sub.add_parser('tallest', help='Identify the tallest verified real tree while rejecting anthropogenic fake-tree structures.')
    p_tall.add_argument('input', help='Input point cloud path (.las, .laz, .copc.laz, .npz) or directory of tiles.')
    p_tall.add_argument('--out', default=None, help='Optional output directory for geojson/csv deliverables.')
    p_tall.add_argument('--json-out', default=None, help='Optional path to write JSON answer.')
    p_tall.add_argument('--epochs', nargs='*', default=None, help='Optional additional epochs for Fisher fusion.')
    p_tall.add_argument('--crs', default=None, help='Override input CRS (e.g., EPSG:3157 or WKT).')
    p_tall.add_argument('--cqr', default=None, help='Normalized CQR JSON path or "none".')
    p_tall.add_argument('--model', default='auto', choices=('auto', 'physics', 'sylva-lite', 'sylva-base', 'sylva-omni-lite', 'sylva-omni-v2', 'sylva-omni-v3', 'omni'))
    p_tall.add_argument('--mode', default=None, choices=('auto', 'neural', 'physics'))
    p_tall.add_argument('--backend', default='auto', choices=('auto', 'onnx', 'torch', 'cpu'))
    p_tall.add_argument('--onnx', default=None, help='Explicit SylvaOmni-v3 / SylvaOmni-v2 / SylvaOmni-Lite ONNX path.')
    p_tall.add_argument('--tta-folds', type=int, default=1, help='ONNX dihedral TTA folds 1..8.')
    p_tall.add_argument('--detect', default='panoptic', choices=('chm', 'blind-3d', 'panoptic', 'auto'))
    p_tall.add_argument('--joint-volume', action='store_true')
    p_tall.add_argument('--crop-half-xy', type=float, default=22.0)
    p_tall.add_argument('--min-height', type=float, default=5.0)
    p_tall.add_argument('--device', default='cpu', choices=('cpu', 'cuda', 'auto'))
    p_tall.add_argument('--no-noise-veto', action='store_true', help='Disable single-pass Class-12 floating-noise veto.')
    p_tall.add_argument('--no-spire-guard', action='store_true', help='Disable emergent conifer spire rescue guard.')
    p_tall.add_argument('--progress', action='store_true')

    p_scan = sub.add_parser('scan', help='Run full SylvaOmni panoptic stand scan exporting trees & rejected structures.')
    p_scan.add_argument('input', help='Input point cloud path (.las, .laz, .copc.laz, .npz) or directory of tiles.')
    p_scan.add_argument('--out', required=True, help='Output directory for Parquet, GeoJSON, GPKG, PLY, GeoTIFF & HTML.')
    p_scan.add_argument('--epochs', nargs='*', default=None)
    p_scan.add_argument('--candidates', default=None)
    p_scan.add_argument('--crs', default=None)
    p_scan.add_argument('--cqr', default=None)
    p_scan.add_argument('--model', default='auto', choices=('auto', 'physics', 'sylva-lite', 'sylva-base', 'sylva-omni-lite', 'sylva-omni-v2', 'sylva-omni-v3', 'omni'))
    p_scan.add_argument('--mode', default=None, choices=('auto', 'neural', 'physics'))
    p_scan.add_argument('--backend', default='auto', choices=('auto', 'onnx', 'torch', 'cpu'))
    p_scan.add_argument('--onnx', default=None)
    p_scan.add_argument('--tta-folds', type=int, default=1)
    p_scan.add_argument('--detect', default='panoptic', choices=('chm', 'blind-3d', 'panoptic', 'auto'))
    p_scan.add_argument('--joint-volume', action='store_true')
    p_scan.add_argument('--format', default='parquet,geojson,gpkg,csv,ply,geotiff,html')
    p_scan.add_argument('--device', default='cpu', choices=('cpu', 'cuda', 'auto'))
    p_scan.add_argument('--min-height', type=float, default=10.0)
    p_scan.add_argument('--no-noise-veto', action='store_true', help='Disable single-pass Class-12 floating-noise veto.')
    p_scan.add_argument('--no-spire-guard', action='store_true', help='Disable emergent conifer spire rescue guard.')
    p_scan.add_argument('--progress', action='store_true')

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `stemtrace`."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == 'run':
        summary = run_pipeline(
            args.input,
            args.out,
            apices_path=args.apices,
            candidates_path=args.candidates,
            epochs=args.epochs,
            crs=args.crs,
            cqr_path=args.cqr,
            model=args.model,
            mode=args.mode,
            backend=args.backend,
            onnx_path=args.onnx,
            tta_folds=args.tta_folds,
            detect=args.detect,
            joint_volume=args.joint_volume,
            ptv3_ckpt=args.ptv3_ckpt,
            weights=args.weights,
            ptv3_preds_path=args.ptv3_preds,
            device=args.device,
            formats=args.format,
            tile_size_m=args.tile_size,
            buffer_m=args.buffer,
            streaming_threshold=args.streaming_threshold,
            crop_half_xy_m=args.crop_half_xy,
            dxy=args.dxy,
            dz=args.dz,
            min_height_m=args.min_height,
            min_apex_sep_m=args.min_sep,
            max_trees_per_tile=args.max_trees_per_tile,
            apply_tip_bias=not args.no_tip_bias,
            workers=args.workers,
            enable_noise_veto=not args.no_noise_veto,
            enable_spire_guard=not args.no_spire_guard,
            progress=args.progress,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == 'calibrate':
        if args.predictions and args.field:
            cal = calibrate_from_predictions(
                args.predictions,
                args.field,
                args.out,
                alpha=args.alpha,
                min_regime_n=args.min_regime_n,
            )
        elif args.cal_csv:
            cal = calibrate_cqr_from_csv(args.cal_csv, args.out, alpha=args.alpha, min_regime_n=args.min_regime_n)
        else:
            parser.error('Specify either --predictions <file> --field <survey.csv> or positional <cal_csv>.')
            return 2
        print(json.dumps(cal, indent=2))
        return 0

    if args.command == 'bench':
        bench = run_benchmark_suite(seed=args.seed)
        print(json.dumps(bench, indent=2))
        return 0

    if args.command == 'demo':
        from stemtrace.demo import format_demo_summary, run_demo

        summary = run_demo(args.out, onnx_path=args.onnx, device=args.device)
        print(json.dumps(summary, indent=2) if args.json else format_demo_summary(summary, args.out))
        return 0

    if args.command == 'tallest':
        res = run_tallest_tree(
            args.input,
            out_dir=args.out,
            json_out=args.json_out,
            epochs=args.epochs,
            crs=args.crs,
            cqr_path=args.cqr,
            model=args.model,
            mode=args.mode,
            backend=args.backend,
            onnx_path=args.onnx,
            tta_folds=args.tta_folds,
            detect=args.detect,
            joint_volume=args.joint_volume,
            crop_half_xy_m=args.crop_half_xy,
            min_height_m=args.min_height,
            device=args.device,
            enable_noise_veto=not args.no_noise_veto,
            enable_spire_guard=not args.no_spire_guard,
            progress=args.progress,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == 'scan':
        summary = run_scan_v15(
            args.input,
            args.out,
            candidates_path=args.candidates,
            epochs=args.epochs,
            crs=args.crs,
            cqr_path=args.cqr,
            model=args.model,
            mode=args.mode,
            backend=args.backend,
            onnx_path=args.onnx,
            tta_folds=args.tta_folds,
            detect=args.detect,
            joint_volume=args.joint_volume,
            formats=args.format,
            device=args.device,
            min_height_m=args.min_height,
            enable_noise_veto=not args.no_noise_veto,
            enable_spire_guard=not args.no_spire_guard,
            progress=args.progress,
        )
        print(json.dumps(summary, indent=2))
        return 0

    parser.print_help()
    return 2


if __name__ == '__main__':
    sys.exit(main())
