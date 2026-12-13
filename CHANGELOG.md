# Changelog

All notable changes to `stemtrace` are documented in this file.

## [3.0.0] - 2026-12-13 · `SylvaOmni-v3`

### Added
- **`SylvaOmni-v3` distilled CPU ONNX models (`stemtrace/weights/sylva_omni_lite_v15.onnx`, `sylva_omni_lite_v15_int8.onnx`):** Preserves bit-exact `v14-Lite` 10-class core weights (`core_sha256 = 4b563f31d82493970697f7ddccc12c67a068754881c0eb20c8268f2882a996f7`) while adding a geometry-only 552-dim `MultiScaleTraitHeadV15` predicting conifer/broadleaf probabilities, heteroscedastic DBH + sigma, and crown equivalent diameter / area without return-number/intensity/prompt shortcuts (`trait_head` kept in FP32 inside INT8 QDQ ONNX).
- **Floating-noise veto (`filter_floating_aerial_noise_v15`):** Flags single-pass ASPRS Class-12 / vertical-gap isolated floating aerial noise while preserving multi-pass canopies and single-pass high-crown conifers.
- **Emergent-spire guard (`verify_tallest_tree_v15`):** Prevents false structure rejection of emergent conifer spires (`>= 50 m`) when minor spire tip points trigger `Tower` while surrounding skirt foliage confirms `TreeLeaf`.
- **Isolated crown metrics (`extract_crown_metrics_v15`):** Computes gap-isolated equivalent crown diameter (`m`), crown projection area (`m^2`), crown volume (`m^3`), and crown base height (`m`).
- **RANSAC bole DBH & calibrated biomass fusion (`fit_bole_dbh_ransac_v15`, `estimate_dbh_and_biomass_v15`):** Fuses lower-bole Taubin circle fits (when dense bole wood is available), species-aware allometry, and neural DBH with a calibrated `20%` neural sigma floor + within/epistemic mixture variance into DBH, AGB (`kg`), and carbon (`kg`) 95% intervals.
- **Full `v3.0.0` scan entrypoint & upgraded `demo` (`run_scan_v15`, `stemtrace scan`, `stemtrace demo`):** Exports species, DBH, crown, AGB, and carbon attributes across Parquet, CSV, GeoJSON, GeoPackage, interactive HTML QA reports, and `run_summary.json`.
- **Documentation & verification:** Added `docs/MODEL_CARD_V15.md`, `docs/V3_BENCHMARKS_AND_EVAL.md`, `docs/compute_cost_ledger_v15.json`, `stemtrace/tests/test_v15_core.py`, and `stemtrace/tests/test_v15_e2e.py`.

---

## [2.0.0] - 2026-12-08 · `SylvaOmni-v2`

### Added
- **10-class zero-shot panoptic & steep-cliff ray tomography (`SylvaOmni-v2`):** Distilled `sylva_omni_lite_v14.onnx` (`31.15 MiB`) and QDQ INT8 (`9.66 MiB`) models plus `stemtrace/physics/_v14_kernels.c` C99 sparse voxelization.
- **Six-stratum Mondrian Normalized CQR calibration (`normalized_cqr_v14.json`):** Adaptive slope/occlusion 95% height uncertainty intervals calibrated over 1,110 plot-disjoint trees.
- **Multi-epoch Fisher fusion, streaming LAS/LAZ/COPC tiling, CLI subcommands (`demo`, `tallest`, `scan`, `run`, `calibrate`, `bench`), interactive `qa_report.html`, and commercial-safe MIT clean-room provenance.**
