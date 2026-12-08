"""Phase 7 (`v11`) physics, conical Beer-Lambert kernels, bare-earth DTM inversion, biomechanics, tile graph & CQR."""

from stemtrace.physics.biomechanics import (
    allometric_bole_radius_v11,
    asymmetric_lean_log_prior_v11,
    gravitropic_beam_energy_v11,
)
from stemtrace.physics.conformal_cqr import (
    apply_normalized_cqr_v11,
    compute_sigma_phys_v11,
    compute_sigma_phys_v12,
    convert_v10_conformal_to_normalized_cqr,
    fit_normalized_cqr_v11,
    fuse_multiepoch_fisher_v11,
)
from stemtrace.physics.crown_tip import estimate_crown_tip_bias_v11
from stemtrace.physics.dl_fusion import (
    attach_ptv3v2_preds_v11,
    build_dl_llr_volumes_v11,
    compute_prompt_native_ownership_v11,
)
from stemtrace.physics.dl_fusion_v12 import (
    adapt_sylva_preds_for_fusion_v12,
    attach_sylva_preds_v12,
    build_clean_pground_for_dtm_v12,
    build_dl_llr_volumes_v12,
    compute_epistemic_ownership_v12,
)
from stemtrace.physics.dtm_inversion import ClassifiedGroundTIN, invert_bare_earth_v11
from stemtrace.physics.multi_epoch_fusion_v12 import (
    build_joint_multiepoch_volume_v12,
    coregister_epochs_ground_v12,
)
from stemtrace.physics.stem_tracer_v11 import build_conical_beer_lambert_v11, trace_stem_v11
from stemtrace.physics.stem_tracer_v12 import trace_crop_with_neighbors_v12, trace_stem_v12
from stemtrace.physics.tile_graph import (
    detect_crop_candidate_apices_v11,
    solve_tile_mutual_exclusion_v11,
    trace_crop_with_neighbors_v11,
    trace_tile_v11,
)
from stemtrace.physics.virtual_als_sim import simulate_steep_als_crop

__all__ = [
    'ClassifiedGroundTIN',
    'adapt_sylva_preds_for_fusion_v12',
    'allometric_bole_radius_v11',
    'apply_normalized_cqr_v11',
    'asymmetric_lean_log_prior_v11',
    'attach_ptv3v2_preds_v11',
    'attach_sylva_preds_v12',
    'build_clean_pground_for_dtm_v12',
    'build_conical_beer_lambert_v11',
    'build_dl_llr_volumes_v11',
    'build_dl_llr_volumes_v12',
    'build_joint_multiepoch_volume_v12',
    'compute_epistemic_ownership_v12',
    'compute_prompt_native_ownership_v11',
    'compute_sigma_phys_v11',
    'compute_sigma_phys_v12',
    'convert_v10_conformal_to_normalized_cqr',
    'coregister_epochs_ground_v12',
    'detect_crop_candidate_apices_v11',
    'estimate_crown_tip_bias_v11',
    'fit_normalized_cqr_v11',
    'fuse_multiepoch_fisher_v11',
    'gravitropic_beam_energy_v11',
    'invert_bare_earth_v11',
    'simulate_steep_als_crop',
    'solve_tile_mutual_exclusion_v11',
    'trace_crop_with_neighbors_v11',
    'trace_crop_with_neighbors_v12',
    'trace_stem_v11',
    'trace_stem_v12',
    'trace_tile_v11',
]
