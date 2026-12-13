"""stemtrace — Steep-terrain 3D LiDAR stem tomography, multi-tree graph tracing, and conformal uncertainty."""

from __future__ import annotations

__version__ = '3.0.0'

from stemtrace.physics.crown_metrics_v15 import extract_crown_metrics_v15
from stemtrace.physics.dbh_biomass_v15 import estimate_dbh_and_biomass_v15, fit_bole_dbh_ransac_v15
from stemtrace.physics.noise_veto_v15 import filter_floating_aerial_noise_v15
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11, trace_stem_v11
from stemtrace.physics.stem_tracer_v12 import trace_crop_with_neighbors_v12, trace_stem_v12
from stemtrace.physics.stem_tracer_v13 import trace_crop_with_neighbors_v13, trace_stem_v13
from stemtrace.physics.stem_tracer_v14 import trace_crop_with_neighbors_v14, trace_stem_v14
from stemtrace.physics.stem_tracer_v15 import verify_tallest_tree_v15
from stemtrace.physics.tile_graph import solve_tile_mutual_exclusion_v11, trace_crop_with_neighbors_v11, trace_tile_v11


def run_pipeline(*args, **kwargs):
    """Run full buffered-tile stem tomography & GIS export pipeline."""
    from stemtrace.pipeline import run_pipeline as _run_pipeline

    return _run_pipeline(*args, **kwargs)


def run_tallest_tree(*args, **kwargs):
    """Identify the tallest verified real tree while rejecting anthropogenic structures."""
    from stemtrace.pipeline import run_tallest_tree as _run_tallest

    return _run_tallest(*args, **kwargs)


def run_scan_v13(*args, **kwargs):
    """Run full panoptic `SylvaOmni` + cliff tomography scan across a LAS/LAZ/COPC/NPZ input."""
    from stemtrace.pipeline import run_scan_v13 as _run_scan

    return _run_scan(*args, **kwargs)


def run_scan_v14(*args, **kwargs):
    """Run full `SylvaOmni-v2` panoptic + cliff tomography + structure-verified scan."""
    from stemtrace.pipeline import run_scan_v14 as _run_scan

    return _run_scan(*args, **kwargs)


def run_scan_v15(*args, **kwargs):
    """Run full `SylvaOmni-v3` panoptic, noise-veto, emergent-spire, crown, DBH & AGB/carbon scan."""
    from stemtrace.pipeline import run_scan_v15 as _run_scan

    return _run_scan(*args, **kwargs)


def run_demo(*args, **kwargs):
    """Run the deterministic offline three-tree synthetic showcase."""
    from stemtrace.demo import run_demo as _run_demo

    return _run_demo(*args, **kwargs)


__all__ = [
    '__version__',
    'build_conical_beer_lambert_v11',
    'estimate_dbh_and_biomass_v15',
    'extract_crown_metrics_v15',
    'filter_floating_aerial_noise_v15',
    'fit_bole_dbh_ransac_v15',
    'run_pipeline',
    'run_tallest_tree',
    'run_scan_v13',
    'run_scan_v14',
    'run_scan_v15',
    'run_demo',
    'solve_tile_mutual_exclusion_v11',
    'trace_crop_with_neighbors_v11',
    'trace_stem_v11',
    'trace_stem_v12',
    'trace_crop_with_neighbors_v12',
    'trace_stem_v13',
    'trace_crop_with_neighbors_v13',
    'trace_stem_v14',
    'trace_crop_with_neighbors_v14',
    'trace_tile_v11',
    'verify_tallest_tree_v15',
]
