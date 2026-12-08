# `SylvaOmni-v2` (`v14`) Model Card (`Base`, `CliffAdapterV14`, `SylvaOmni-Lite` FP32 & QDQ INT8 ONNX)

## Model Summary
`SylvaOmni-v2` powers **`stemtrace v2.0.0`** (`stemtrace tallest`, `stemtrace scan`, `stemtrace calibrate`, `stemtrace audit`), unifying 10-class LiDAR forestry + anthropogenic structure segmentation, true 3D one-to-many panoptic tree clustering, and unclipped steep-cliff ray tomography.

- **Semantic Taxonomy (10 Classes):** `0: Ground`, `1: TreeWood`, `2: TreeLeaf`, `3: LowVeg`, `4: Building`, `5: Tower`, `6: Powerline`, `7: Pole`, `8: Car`, `9: TruckBridge`.
- **Dual-Resolution Architecture:** Finer `v0 = 0.05 m` sparse voxel encoding + `12-bit` `[0, 4088]` Morton/Hilbert curves (`204.4 m` tile span at `0.05 m`) + C99 feature packer (`stemtrace/physics/_v14_kernels.c`).
- **Published / Exported Model Variants:**
  - `SylvaOmniFullV14` (PyTorch GPU): `48,688,273` params (`0.5216` peak polish validation score).
  - `CliffAdapterV14`: `104,461` trainable params (`0.398 MiB` FP32) over frozen encoder; drops validation steep-cliff base MAE `2.6762 m -> 2.2423 m`.
  - `SplineFlowMatcherV14`: `4.32 MB` bounded residual trajectory prior; calibration RMSE `1.9529 m -> 1.2695 m`.
  - **`stemtrace/weights/sylva_omni_lite_v14.onnx`** (shipped CPU ONNX FP32): **`31.15 MiB`** (`32.66 MB`, static opset-17, PyTorch-free). Max abs diff vs PyTorch: **`3.34e-05`** (`1.24e-04` C99-packed); H100 throughput **`662,378 pts/s` (`39.86 s/km²`)**.
  - **`stemtrace/weights/sylva_omni_lite_v14_int8.onnx`** (compact QDQ INT8 ONNX): **`9.663 MiB`** (`10.13 MB`), **`98.16%`** argmax agreement on 40k forest crop (**`99.27%`** on 5-val crops).

## 100% Commercial-Safe Provenance
- **Encoder Warm-Start:** `Pointcept/PointTransformerV3` (`MIT`), `260` tensors (`99.96%` of `38,660,608` backbone params).
- **Clean-Room SSL Corpus (`37,165` tiles):** USGS 3DEP (`Public-Domain`), IGN LiDAR HD (`Etalab-2.0`), Canadian Open LiDAR (`OGL-BC`), audited `>=5.09 km` from all 96 Track B/C benchmark trees (`0` within 5 km).
- **Labeled Fine-Tuning & VLM Curation:** `SegmentedForests` (`MIT`), `Cherlet_TLS` (`CC-BY-4.0`), `LAUTx` (`CC-BY-4.0`), `FOR-instance v1` deduplicated (`CC-BY-4.0`, `0` V2 overlap), `TreeScanPL10K`, `Tree_Main_Part_Public`, `ForestSemantic_MS`, `NeurIPS_2023_ULS`, `Synthetic_Forest_ULS` (all `CC-BY-4.0`), plus `2,400` Nebius `gemma-3-27b-it`-curated public USGS/IGN tiles and synthetic ray-traced structures (`inject_synthetic_structures_v14`).
- **Strict Exclusions:** Zero `CC-BY-NC*` (`facebook/sonata`, `Pointcept/Utonia`, `ForestSemantic`), zero `GPL-3.0` (`FOR-instanceV2_train`, `ForestFormer3D`, `SegmentAnyTree`), zero `AGPL-3.0` (`NIBIO_MLS`), and zero retained `DALES-2` data/weights.

## 6-Stratum Mondrian Normalized CQR (`stemtrace/weights/normalized_cqr_v14.json`)
- Calibrated strictly on `1,110` plot-disjoint trees (`cal_emp_coverage = 0.9631`, `cal_med_width_m = 3.921 m`, `sigma_floor = 0.18`).
- Quantiles: `flat_clean = 2.1169`, `flat_occluded = 1.6500`, `mod_clean = 2.5835`, `mod_occluded = 2.1334`, `steep_clean = 3.5107`, `steep_occluded = 1.9814`.

## Limitations & Intended Use Caveats
- On super-dense overlapping MLS understory (`FOR-instanceV2_test` `BlueCat`: `0.2133`), zero-shot instance recall lags GPL-supervised methods trained directly on V2 plots.
- On un-retrained rare urban vehicles (`DALES-2 Trucks = 0.2104`, `Fences = 0.4055`), domain-specific fine-tuning is recommended (zero urban weights are bundled).
- Extreme `44–46°` coastal cliffs with zero lower-bole returns (`918`, `908`) remain hard individual outliers (`~6–10 m`), widening CQR bounds transparently.
- CPU ORT runtime takes `~2.95s` per 40k-pt crop (`13,543` pts/s on 8-vCPU AMD EPYC; `249 ms` C99 packing); GPU ONNX/PyTorch is recommended for km²-scale scanning.
