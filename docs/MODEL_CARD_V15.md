# `SylvaOmni-v3` (`v15`) Model Card (`SylvaOmniFullV15`, `SylvaOmniLiteV15` FP32 & QDQ INT8 ONNX)

## Model Summary
`SylvaOmni-v3` powers **`stemtrace 3.0.0`** (`stemtrace demo`, `stemtrace scan`, `stemtrace tallest`, `stemtrace run`, `stemtrace calibrate`), extending the frozen `v14-Lite` 10-class panoptic forestry backbone with neural species classification (`conifer` vs `broadleaf`), heteroscedastic DBH + uncertainty regression, neural crown equivalent diameter/area estimation, single-pass floating-noise filtering, emergent conifer spire protection, isolated geometric crown metrics, and calibrated DBH/AGB/carbon fusion.

- **Bit-Exact Frozen 10-Class Core (`core_sha256`):** `4b563f31d82493970697f7ddccc12c67a068754881c0eb20c8268f2882a996f7` (`SylvaOmniLiteV14` weights kept bitwise identical inside `SylvaOmniLiteV15.core`). On `stemtrace` 10-class segmentation and panoptic instance tracing, FP32 output parity vs `SylvaOmniLiteV14` is `< 1e-4`.
- **Geometry-Only Multi-Scale Trait Head (`MultiScaleTraitHeadV15`):** Takes a 552-dim multi-scale geometric feature vector per point: `(h[128], d2[128], f3[256], pt_in[:, :14], geo_ms0[26])`. Explicitly excludes LiDAR return-count, intensity, and prompt channels (`pt_in[:, 14:31]`) to prevent multi-return sensor shortcuts.
- **FP32-Protected QDQ INT8 Quantization:** Quantizes backbone `MatMul`/`Gemm` and 15 `Einsum` initializers while keeping all 121 `trait_head` ONNX nodes in FP32 so INT8 trait calibration remains stable (`int8_sem_agree = 97.38%`, `int8_species_agree = 99.12%`, `int8_dbh_rel_diff_pct = 7.42%`).

## Physics & Uncertainty Modules Added in `v3.0.0`
- **`filter_floating_aerial_noise_v15` ([noise_veto_v15.py](../stemtrace/physics/noise_veto_v15.py)):** Flags single-pass ASPRS Class-12 / isolated high-altitude floating noise clouds while preserving multi-pass tree foliage and single-pass high-crown conifers.
- **`verify_tallest_tree_v15` ([stem_tracer_v15.py](../stemtrace/physics/stem_tracer_v15.py)):** Emergent conifer spire guard that prevents false `Tower` rejections when the top spire tip of a verified emergent conifer (`>= 50 m`) is mislabeled as structure while lower skirt foliage is confirmed `TreeLeaf`.
- **`extract_crown_metrics_v15` ([crown_metrics_v15.py](../stemtrace/physics/crown_metrics_v15.py)):** Radial gap isolation (`gap_thr_m=1.8`) for equivalent crown diameter (`m`), crown projection area (`m^2`), crown volume (`m^3`), and crown base height (`m`).
- **`fit_bole_dbh_ransac_v15` & `estimate_dbh_and_biomass_v15` ([dbh_biomass_v15.py](../stemtrace/physics/dbh_biomass_v15.py)):** Lower-bole RANSAC + Taubin circle fit fused with species-aware allometry and neural DBH prediction (calibrated `20%` neural sigma floor + within/epistemic mixture variance -> `92.86%` Track B CI95 coverage on FP32 OOS), plus Lambert-Ung / Chave AGB (`kg`) and carbon (`0.47 * AGB`) intervals.

## Artifacts (`stemtrace/weights/` & Release Checkpoints)
| Artifact | Size | Parity / Agreement | Purpose |
|---|---:|---|---|
| `stemtrace/weights/sylva_omni_lite_v15.onnx` | **32.37 MiB** (33.94 MB; 33,942,216 B) | `max_diff_pt_core = 1.72e-05`; `c99_sem_agree = 1.0000`; `c99_species_agree = 1.0000`; `max_diff_dbh_cm_pt = 0.000732` | Default CPU ONNX FP32 model (65 static inputs, 14 outputs, zero PyTorch) |
| `stemtrace/weights/sylva_omni_lite_v15_int8.onnx` | **9.96 MiB** (10.44 MB; 10,444,097 B) | `int8_sem_agree = 97.38%`; `int8_species_agree = 99.12%`; `int8_dbh_rel_diff_pct = 7.42%` | Compact QDQ INT8 ONNX model with FP32-protected `trait_head` |
| `stemtrace/weights/normalized_cqr_v14.json` | 1.6 KB | `cal_emp_coverage = 0.9631` (1,110 OOF trees) | Six-stratum Mondrian Normalized CQR height uncertainty |
| `sylva_omni_base_v15.pt` *(teacher checkpoint)* | 186.1 MiB (195.14 MB; 195,143,002 B) | `omni_val` `species_macro_f1 = 0.8965`, `bcbt_val` `0.9023` | GPU PyTorch `SylvaOmniFullV15` teacher checkpoint |

*(Backward-compatible `v14` (`SylvaOmni-v2`), `v13`, and `v12` ONNX weights remain in `stemtrace/weights/`.)*

## Commercial-Safe Provenance
- Built directly on the clean-room `v14` backbone ([MODEL_CARD_V14.md](MODEL_CARD_V14.md)) with zero `CC-BY-NC*`, `GPL-3.0`, `AGPL-3.0`, or retained urban weights.
- Augmented trait supervision uses only public permissive datasets (`treescan10k`, `forinst_v1`, `lautx`, `cherlet_tls`) plus Pacific Northwest coastal tall-tree ALS crops (`bcbt_v3`, `zero_eval_leakage_verified = true`, `156` train / `60` val trees).
- All code and shipped weights are distributed under the **MIT License** ([LICENSE](../LICENSE)).

## Validation & Out-of-Sample Highlights
- **Held-Out Validation (`b2_distill_eval.json`, `best_epoch=10`):**
  - `omni_val`: `species_macro_f1 = 0.8817` (`acc = 0.9133`), `dbh_mae_cm = 10.84`, `crown_diam_mae_m = 2.05`
  - `omni_multiret_val` (synthetic multi-return augmentation): `species_macro_f1 = 0.8936` (`acc = 0.9220`), `dbh_mae_cm = 10.86`, `crown_diam_mae_m = 2.10`
  - `bcbt_val` (60 trees): `species_macro_f1 = 0.9250` (`acc = 0.9333`), `dbh_mae_cm = 56.93`, `crown_diam_mae_m = 3.94`
- **Out-of-Sample Track B (`BCBT >= 65 m`, `n=72`):** `94.44%` species accuracy (`68/72` conifer, `98.61%` known rate), `43.88 cm` fused DBH MAE with **`92.86%`** CI95 coverage (beating `45.23 cm` v14 allometry), **`2.88 m`** geometric crown MAE, and **`72/72`** verified (`0` structure rejections) on both FP32 and INT8.

## Honest Limitations
1. **European leaf-on mixed-stand ALS species zero-shot gap (`Weiser Track A`, `n=45`):** Zero-shot `species_macro_f1` is **`0.3757`** (`48.89%` accuracy; `conifer_f1 = 0.6562`, `broadleaf_f1 = 0.0952` on FP32; `0.3822` macro-F1 on INT8). Public training supervision ([v3 trait summary](V3_BENCHMARKS_AND_EVAL.md)) contained `0` European leaf-on mixed-species ALS plots (`cherlet` broadleaves are TLS; `forinst_v1` contributes 26 plots), and upper foliage in tall mixed stands shows conifer bias (`tip_p_struct` and height tracing remain unaffected at `100%` verified). Local species fine-tuning or site-specific calibration is recommended outside Pacific Northwest conifers and supported training domains.
2. **RANSAC bole DBH requires lower-trunk return density:** When sparse airborne LiDAR lacks `>= 10` wood points around `0.85–1.75 m` height with `>= 110 deg` azimuthal arc (`ransac_valid_count = 0` in ALS Track A), DBH automatically falls back to allometry + neural fusion with widened calibrated uncertainty.
3. **Inherited `v14` caveats:** Steep occluded cliffs without lower-bole/ground returns and dense terrestrial understory (`BlueCat` `DetF1@50 = 0.2133`) remain challenging. Full numbers appear in [V3_BENCHMARKS_AND_EVAL.md](V3_BENCHMARKS_AND_EVAL.md).
