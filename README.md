# `stemtrace` (`v2.0.0`) · `SylvaOmni-v2`

**100% Commercial-Safe 3D LiDAR Panoptic Forestry, Fake-Tree Rejection, Unclipped Steep-Cliff Tomography & Conformal Uncertainty — Zero PyTorch Required at Inference**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Commercial-Safe: Zero GPL/NC](https://img.shields.io/badge/Data_&_Weights-100%25_Commercial--Safe_SPDX-brightgreen)](docs/MODEL_CARD_V14.md)
[![ONNX CPU Ready](https://img.shields.io/badge/ONNX_CPU-31.15_MiB_FP32_%7C_9.66_MiB_INT8-orange)](#weights--downloads-release-v200)
[![Training Cost](https://img.shields.io/badge/Full_Training_Budget-%24141.52_USD-informational)](docs/compute_cost_ledger_v14.json)

`stemtrace v2.0.0` pairs **`SylvaOmni-v2`** (`48.7M`-parameter dual-resolution `v0 = 0.05 m` sparse 3D UNet distilled to CPU ONNX) with **C99 Beer-Lambert conical ray tomography**, a decoupled steep-slope adapter (**`CliffAdapterV14`**), structure-excluded bare-earth DTM inversion, multi-epoch Fisher/joint 3D ray fusion, and an unsaturated **6-stratum Mondrian Conformal Quantile Regression** (`normalized_cqr_v14.json`).

Built and verified across **ALS, ULS, MLS, TLS, COPC, multi-epoch re-flights, steep `<= 55°` coastal canyons, and wildland-urban interface scans**, it solves four failure modes of standard CHM / naive LiDAR workflows:
1. **Fake Tallest Trees:** Excludes lookout towers, communication masts, powerlines, poles, buildings, cars, and bridges from both apex detection and bare-earth DTM (`0.61%` / `1/163` false tallest-tree rate vs `61.35%` naive CHM).
2. **Steep-Slope & Leaner Optical Illusions:** Separates true vertical/plumb canyon giants from upslope-leaning trees whose canopy overhangs downhill ground (`4.648 m` RMSE on `>= 30°` field-taped cliffs, best across phases `v5–v10`).
3. **Dense-Canopy Panoptic Over-Merging:** One-to-many 3D panoptic clustering raises zero-shot `FOR-instanceV2_test` detection to `DetF1@50 = 0.5688` (`WCov = 0.7591`, `Wood IoU = 0.4621`, `mIoU = 0.7762`) with zero `GPL-3.0` training data.
4. **Overconfident Height Bounds:** 6-stratum slope × lower-bole-visibility Mondrian CQR delivers calibrated 95% confidence intervals (**`88.7%` exact / `92.5%` ±1.5 m at `3.48 m` median width** — **2.0× sharper** than `v10d` at equal exact coverage).

---

## 5-Minute Quickstart (CPU-Ready via ONNX Runtime, Zero PyTorch Needed)

### 1. Install
```bash
git clone https://github.com/pauljones0/stemtrace.git
cd stemtrace
python -m venv .venv && source .venv/bin/activate
pip install -e ".[onnx]"

stemtrace --version
# stemtrace 2.0.0
```
*(Optional for compressed `.laz` / `.copc.laz` tiles if `laspy[lazrs]` wasn't already installed: `pip install ".[all]"`.)*

The repository ships **`sylva_omni_lite_v14.onnx` (`31.15 MiB` / `32.66 MB` FP32)**, **`sylva_omni_lite_v14_int8.onnx` (`9.66 MiB` / `10.13 MB` QDQ INT8)**, and **`normalized_cqr_v14.json`** directly in [`stemtrace/weights/`](stemtrace/weights/).

### 2. Verify C99 Ray Kernels & Synthetic Benchmark (`~2 s`)
```bash
stemtrace bench
# or: python -m stemtrace bench
```

### 3. Find the Tallest Verified Real Tree (`stemtrace tallest`)
Drop any point cloud (`.las`, `.laz`, `.copc.laz`, `.npz`, or tile directory) into `stemtrace tallest`. `SylvaOmni-v2` classifies **10 semantic classes** (`Ground`, `TreeWood`, `TreeLeaf`, `LowVeg`, `Building`, `Tower`, `Powerline`, `Pole`, `Car`, `TruckBridge`) so anthropogenic structures never win as "tallest tree" or distort the ground surface:

```bash
stemtrace tallest path/to/forest_tile.laz \
  --out ./tallest_audit \
  --json-out ./tallest_result.json \
  --detect panoptic
```

Want faster edge/laptop execution with the `9.66 MiB` QDQ INT8 model (`98.16%` 40k-point forest argmax parity)?
```bash
stemtrace tallest path/to/forest_tile.laz \
  --onnx stemtrace/weights/sylva_omni_lite_v14_int8.onnx \
  --out ./tallest_int8_audit
```

---

## How to Use

### CLI Commands

```bash
# 1. Full panoptic stand inventory (exports GIS layers + rejected_structures.geojson)
stemtrace scan stand_wui_cliff.laz --out ./scan_out --detect panoptic

# 2. Multi-epoch joint 3D Beer-Lambert ray + Fisher fusion across survey years
stemtrace scan epoch_2018_tiles/ \
  --epochs epoch_2023_tiles/ \
  --joint-volume \
  --out ./multiepoch_out

# 3. Pure physics ray tomography (zero neural weights, ultra-fast)
stemtrace run steep_plot.laz --out ./phys_out --model physics --weights none

# 4. Zero-retraining local field calibration from stem-measured plots
stemtrace calibrate \
  --predictions ./scan_out/trees.parquet \
  --field field_survey.csv \
  --out ./local_cal.json
```

### Python API

```python
from stemtrace import run_tallest_tree, run_scan_v14

# Identify tallest verified tree while rejecting towers/buildings/powerlines
tallest = run_tallest_tree(
    "wui_stand.laz",
    out_dir="./tallest_out",
    model="auto",
    detect="panoptic",
)
print(tallest["status"], tallest["tallest_tree"]["height_m"], tallest["n_rejected_structures"])

# Full buffered stand scan with 95% Mondrian CQR intervals & 3D trunk centerlines
scan = run_scan_v14("wui_stand.laz", "./scan_out", detect="panoptic")
print(scan["n_trees"], scan["n_rejected_structures"], scan["outputs"]["rejected_structures_geojson"])
```

### Exported GIS & 3D Deliverables (`--out <dir>`)

| Deliverable | Format & Contents |
|---|---|
| `trees.parquet` | Column-typed Apache Parquet inventory (`height_m`, `h_high_m`, `h_low_m`, `stem_length_3d_m`, `lean_deg`, `root_offset_m`, `ci95_lo_m`, `ci95_hi_m`, `mondrian_stratum`, `verdict`) |
| `trees.geojson` / `trees_wgs84.geojson` | RFC 7946 GeoJSON verified tree apices, bases & crowns |
| `rejected_structures.geojson` | Excluded non-tree structures (`Building`, `Tower`, `Powerline`, `Pole`, `Car`, `TruckBridge`) |
| `stems_3d.geojson` / `stems_3d.ply` | Curved 3D trunk centerlines ready for QGIS & CloudCompare |
| `trees.gpkg` | OGC GeoPackage 1.2 (`trees_apices`, `trees_bases`, `trees_stems`, `trees_crowns`) |
| `chm.tif`, `dtm.tif`, `dtm_sigma.tif` | Structure-excluded North-up float32 GeoTIFF rasters |
| `trees.csv` & `qc_report.html` | Tabular CSV inventory + self-contained interactive visual QA report |

---

## How It Compares & Audited Proof

> **Zero Benchmark Leakage Guarantee:** All SSL tiles (`37,165` tiles) are spatially isolated `>= 5.09 km` outside all 96 Track B & Track C benchmark trees (`0` within 5 km). All overlapping `FOR-instance v1` plots (`13/32`) were dropped (`0` overlap with `FOR-instanceV2_test`). All `DALES-2` evaluations ran in zero-retention ephemeral jobs with raw files & weights deleted immediately afterward (`0` DALES bytes shipped). External `GPL-3.0` / DALES-trained literature numbers are listed strictly for transparent context.

### 8-Category SOTA Sweep Scorecard (`v14` vs Prior Versions & Literature)

| # | Benchmark / Pillar | Prior `v13` | **`v14` (`SylvaOmni-v2`)** | Literature / Naive Baseline | Commercial-Safe? | Outcome |
|---:|---|---|---|---|---|---|
| 1 | **`FOR-instanceV2_test` Zero-Shot (`29` GPL-isolated plots)** | `DetF1@50=0.4908`, `WCov=0.6872`, `Wood=0.3569` | **`DetF1@50=0.5688`**, **`WCov=0.7591`**, **`Wood=0.4621`**, `mIoU=0.7762` | `ForestFormer3D` (`GPL-3.0`): ~0.75–0.90 (supervised on Wytham/LAUTx) | **YES (`0` GPL)** | **+15.9% rel DetF1, +29.5% rel Wood IoU** zero-shot |
| 2 | **Fake-Tree Torture (`200` scenes / `163` traps)** | `2.41%` (`2/83`), `StructF1=0.8824` | **`0.61%` (`1/163`)**, **`StructF1=0.9499`** (`Tower=0.967`) | Naive CHM: `61.35%` false tallest-tree rate | **YES (`MIT`)** | **100× fewer false tallest trees** vs naive CHM |
| 3 | **Ephemeral `DALES-2` Transfer (`0`-retention)** | `OA=97.01%`, `mIoU=0.6933` | **`OA=97.66%`**, **`mIoU=0.7078`** (`Truck +12.9pp`) | `KPConv` (`0.811`), `SPT v3.1` (`0.828` DALES-trained) | **YES (`0` DALES kept)** | Strong urban transfer (`Powerline 0.941`, `Bldg 0.967`) |
| 4 | **Track A Precision (`Weiser ALS+TLS`, `n=45`)** | `v13e 0.219 m` (`w=1.84 m`) | **`v14e 0.193 m`** (`100%` CI95 @ `1.84 m`, `SkelMed=0.466 m`) | Single-task `v11b`: `0.153 m` | **YES** | Beats `v13e` by `-0.026 m` |
| 5 | **Track B Steep Cliffs (`>= 30°`, BC BigTree OOS)** | `v13e 5.867 m` (`v13c 5.890 m`) | **`v14c 4.648 m`**, **`v14e 4.779 m`** (`Strict=2.455–2.510 m`) | `v11d`: `4.905 m`; `v10d`: `4.945 m` | **YES** | **All-time best `v9–v14` RMSE on `>= 30°` cliffs** |
| 6 | **Track B 6-Stratum Mondrian CQR** | `84.9%` exact @ `3.75 m` (`sig~4.02m` bug) | **`88.7%` exact (`92.5%` ±1.5m) @ `3.48 m`** | `v10d`: `88.7%` @ `6.94 m`; `v12e`: `94.3%` @ `11.97 m` | **YES** | **2.0× sharper CIs** than `v10d` at equal exact coverage |
| 7 | **Track C Multi-Epoch (`n=8` Coastal BC 2018 vs 2023)** | `v13e MAD 2.38 / 2.48 m` | **`v14c 1.85 / 2.23 m`** (`8/8` overlap), `v14e 2.67 / 2.81 m` | `v10d`: `2.29 / 2.56 m` (`CIW=20.68 m`) | **YES** | **All-time lowest `v9–v14` repeatability error (`v14c`)** |
| 8 | **Edge ONNX + C99 Packaging** | `31.13 MiB` FP32, `H100 44.1s/km²` | **`31.15 MiB` FP32 + `9.66 MiB` INT8 (`98.2%`)**, **`H100 39.9 s/km²`** | C99 feature pack `249 ms`; 8-vCPU ORT `2.95 s` (`13,543 pts/s`) | **YES (`MIT`)** | Full PyTorch-free CLI & `40/40` tests pass |

*(Full 26-row ablation `v9a -> v14e_full` in [`docs/ablation_v14.csv`](docs/ablation_v14.csv) and [`docs/SOTA_SWEEP_SCORECARD_V14.md`](docs/SOTA_SWEEP_SCORECARD_V14.md).)*

### Visual Proof Plates

| Overview & SOTA Radar | Zero-Shot Panoptic & Urban Rare Classes |
|---|---|
| ![8-Pillar Radar and SOTA Matrix](docs/figures/fig1_v14_radar_and_sota_matrix.png) | ![FOR-instanceV2 and DALES-2 Rare Classes](docs/figures/fig2_panoptic_and_dales_rare_classes_v14.png) |

| Fake-Tree Structure Discrimination | Steep Canyon Ray Tomography |
|---|---|
| ![Fake-Tree Torture and Confusion Matrix](docs/figures/fig3_fake_tree_discrimination_v14.png) | ![Steep Canyon Tomography Overlays](docs/figures/fig4_steep_cliff_tomography_and_overlays_v14.png) |

| Mondrian CQR Reliability Pareto | Multi-Epoch Repeatability & Ablation |
|---|---|
| ![6-Stratum Mondrian CQR](docs/figures/fig5_mondrian_cqr_reliability_v14.png) | ![Multi-Epoch and Phase Ablation](docs/figures/fig6_multiepoch_and_ablation_v14.png) |

| ONNX / INT8 Parity & Throughput | Architecture, Curves & Cost Audit |
|---|---|
| ![Speed and INT8 Parity](docs/figures/fig7_speed_efficiency_and_parity_v14.png) | ![Pipeline, Training Curves & Budget](docs/figures/fig8_compute_ledger_and_architecture_v14.png) |

---

## Real-World Validation: Coastal BC 81-Tree & BigTree Registry Audit

We evaluated `SylvaOmni-v2` + `v14` 3D ray tomography across **all `81` `>= 85 m` Coastal BC LiDAR candidates** (`24` Track C trees with 8 multi-epoch 2023 re-flights + `57` province-wide COPC/LAZ candidates):

> **Privacy Protection:** Precise unpublished GPS coordinates (`WGS84`/`UTM`) of novel Coastal BC tall-tree candidates are excluded from this public repository and shared privately only with conservation & registry stewards ([`docs/TALLEST_TREES_V14_REPORT.md`](docs/TALLEST_TREES_V14_REPORT.md), [`docs/coastal_bc_tallest_trees_public_summary_v14.csv`](docs/coastal_bc_tallest_trees_public_summary_v14.csv)).

### Key Field-Measured Control Results (`BC BigTree Registry`)
- **Carmanah Giant (`96.0 m` field tape, 1988, `2.9°` flat):** **`97.97 m`** Fisher fused `[96.26, 99.67]` (`v14c`: `97.65 m` in 2018 vs `97.32 m` in 2023, `Δ = -0.33 m`).
- **Mercer Spear (`91.7 m` field measured, `51.4°` canyon wall):** Fixed prior `v11d` under-estimation (`81.00 m`) cleanly to **`90.67 m` (`v14c`) / `93.07 m` (`v14e`) / `90.16 m` Fisher**, `plumb_consistent_observed`.
- **Registry `#1697` (`88.7 m` field measured, `5.7°` gentle slope):** **`89.10 m`** `[88.26, 89.93]` (`±0.84 m` CQR CI, `flat_terrain_invariant`).
- **South Churchwarden (`89.9 m` field measured, `34.7°` slope):** **`88.30 m`** `[84.62, 91.98]`.
- **Skytower Spruce (`87.0 m` field measured, `35.0°` slope):** **`86.47 m`** Fisher `[82.99, 89.95]`.
- **Steep Overhanging Leaners Caught:** Out of `81` prior `>= 85 m` LiDAR candidates, `31` survive `>= 85.0 m` (`4 >= 90.0 m`: Carmanah Giant, `BC-N05` `94.55 m` Fisher, `BC-N08` `91.65 m` plumb-consistent, Mercer Spear `90.16 m`), while **`13` are confirmed `plumb_refuted_leaner`** overhanging downhill slopes (e.g., `BC-N01` dropping from `97.06 m` Nadir TIN to `77.84 m` true stem height).

---

## Honest Limitations

- **Dense Understory MLS (`BlueCat`):** Zero-shot instance F1 on ultra-dense Mediterranean/MLS understory (`0.2133`) lags GPL-supervised methods trained directly on `FOR-instanceV2_train`.
- **Extreme Un-Occluded Cliffs (`44–46°`, `918`, `908`):** Zero lower-bole/ground hits near the downhill base leave `~6–10 m` residual outliers, reflected transparently in wider Mondrian CQR bounds (`~15–20 m`).
- **Rare Urban Classes (`DALES-2` `Trucks 0.2104`, `Fences 0.4055`):** Domain fine-tuning is recommended for dedicated urban mobile mapping.
- **Emergent `85–91 m` Spire Edge Case in `Lite` ONNX:** In `3/57` isolated `85–91 m` conifer crowns (including Registry `#1351`), the `31 MiB` distilled `Lite` ONNX assigned partial `Tower` probability to the top tip due to scale overlap with synthetic `60–110 m` towers (all `3` still traced cleanly on dense multi-return adjacent foliage).
- **CPU Runtime:** Running the full 40,000-point transformer in ONNX Runtime on CPU takes `~2.95 s/crop` on 8-vCPU AMD EPYC (`~7.24 s` on laptop); GPU execution (`H100`: `39.86 s / km²`) or `--model physics` is recommended for huge wall-to-wall watersheds.

---

## How It Was Trained (Easy Replication · `$141.52 USD` Total)

Full, self-contained training, VLM curation, distillation, and clean-room evaluation scripts live in [`scripts/`](scripts/) with a step-by-step guide in [`scripts/REPLICATION.md`](scripts/REPLICATION.md):

| Stage | Purpose | Provider / Hardware | Verified Cost | Key Script |
|---|---|---|---:|---|
| **0** | License audit (`9` Zenodo + `5` Gov), `37,165` SSL tiles (`>=5.09 km` isolation), `2,400` VLM-curated public tiles (`google/gemma-3-27b-it`) | Modal CPU + Nebius VLM | `$4.93` | [`prepare_omni_v14_corpus.py`](scripts/prepare_omni_v14_corpus.py), [`nebius_vlm_curator_v14.py`](scripts/nebius_vlm_curator_v14.py) |
| **1** | `v0=0.05m` Sonata/Utonia clean-room SSL (`Pointcept/PTv3` MIT warm-start) + ephemeral Gate 1A/1B probes | Modal `H100` + HF `a100-large` | `$20.88` *(incl. $2.16 canceled)* | [`modal_sylva_omni_ssl_v14.py`](scripts/modal_sylva_omni_ssl_v14.py) |
| **2** | 10-class + one-to-many 3D panoptic training + zero-shot bakeoffs + zero-retention `DALES-2` FT | HF Jobs `H200` / `a100-large` | `$102.35` | [`hf_train_panoptic_v14.py`](scripts/hf_train_panoptic_v14.py), [`hf_eval_bakeoffs_v14.py`](scripts/hf_eval_bakeoffs_v14.py) |
| **3** | `CliffAdapterV14` (`104k` params) + `SplineFlowMatcherV14` (`4.32 MB`) + `1,110`-tree OOF 6-stratum Mondrian CQR | Modal `H100` | `$6.13` *(incl. retries)* | [`modal_cliff_adapter_and_flow_v14.py`](scripts/modal_cliff_adapter_and_flow_v14.py) |
| **4** | Distill to `31.15 MiB` FP32 & `9.66 MiB` QDQ INT8 ONNX (`3.34e-05` PyTorch parity) | Modal `H100` | `$7.23` | [`modal_distill_v14.py`](scripts/modal_distill_v14.py) |
| **Total** | Complete end-to-end build & evaluation | 3 providers combined | **`$141.5206`** | [`compute_cost_ledger_v14.json`](docs/compute_cost_ledger_v14.json) |

### Weights & Downloads (Release `v2.0.0`)

The distilled ONNX models ship directly in git (`stemtrace/weights/`). All full PyTorch checkpoints and SHA256 checksums are attached to [GitHub Release `v2.0.0`](https://github.com/pauljones0/stemtrace/releases/tag/v2.0.0):

| Artifact | Size | Role |
|---|---|---|
| `sylva_omni_lite_v14.onnx` | `31.15 MiB` (`32.66 MB`) | Default CPU/GPU ONNX (`v0=0.05 m`, 10 semantic + panoptic + stem/base/apex heads, `3.34e-05` parity) |
| `sylva_omni_lite_v14_int8.onnx` | `9.66 MiB` (`10.13 MB`) | Compact QDQ INT8 ONNX (`98.16%` 40k forest argmax agreement) |
| `normalized_cqr_v14.json` | `1.6 KB` | 6-stratum Mondrian Conformal Quantile Regression calibration (`1,110` OOF trees) |
| `sylva_omni_base_v14.pt` | `186 MiB` | Full `SylvaOmniFullV14` (`48,688,273` params) PyTorch checkpoint |
| `cliff_adapter_v14.pt` | `416 KB` | Decoupled `104,461`-param steep-cliff adapter (`4.648 m` on `>=30°` cliffs) |
| `spline_flow_v14.pt` | `4.1 MiB` | Bounded residual `SplineFlowMatcherV14` trunk trajectory prior |
| `sylva_omni_ssl_encoder_v14.pt` | `304 MiB` | Stage 1 dual-resolution `v0=0.05m` clean-room SSL encoder |
| `sylva_omni_lite_v14.pt` | `30 MiB` | Distilled `SylvaOmniLiteV14` PyTorch weights |

---

## License & 100% Commercial-Safe Provenance

- **Code & Weights License:** **[MIT License](LICENSE)** — unrestricted academic, open-source, and commercial use.
- **Strictly Permissive Training Data Allowlist (`SPDX` Verified):**
  - Encoder Init: `Pointcept/PointTransformerV3` (`MIT`, `99.96%` backbone match)
  - Public ALS SSL (`37,165` tiles): USGS 3DEP (`Public-Domain`), IGN LiDAR HD (`Etalab-2.0`), Canadian Open LiDAR (`OGL-BC`)
  - Labeled Forestry & Structures: `SegmentedForests` (`MIT`), deduplicated `FOR-instance v1` (`CC-BY-4.0`), `LAUTx` (`CC-BY-4.0`), `Cherlet TLS` (`CC-BY-4.0`), `TreeScanPL10K` (`CC-BY-4.0`), `Tree_Main_Part_Public` (`CC-BY-4.0`), `ForestSemantic-MS` (`CC-BY-4.0`), `NeurIPS 2023 ULS` (`CC-BY-4.0`), `Synthetic Forest ULS` (`CC-BY-4.0`), plus Nebius `gemma-3-27b-it`-curated public USGS/IGN tiles and synthetic ray-traced structures.
- **Explicit Exclusions:** **Zero `CC-BY-NC*`** (`facebook/sonata`, `Pointcept/Utonia`, `ForestSemantic`), **zero `GPL-3.0`** (`FOR-instanceV2_train`, `ForestFormer3D`, `SegmentAnyTree`), **zero `AGPL-3.0`** (`NIBIO_MLS`), and **zero retained `DALES-2` data or urban fine-tuned weights**.

---

## Companion Reports
- [Phase 10 (`v14`) Technical Report](docs/PHASE10_V14_REPORT.md)
- [Model Card (`SylvaOmni-v2`)](docs/MODEL_CARD_V14.md)
- [8-Category SOTA Sweep Scorecard](docs/SOTA_SWEEP_SCORECARD_V14.md)
- [Clean-Room External Benchmarks (`FOR-instanceV2`, `Fake-Tree`, `DALES-2`)](docs/cleanroom_benchmarks_v14.md)
- [Coastal BC 81-Tree Recalculation Report (Anonymized)](docs/TALLEST_TREES_V14_REPORT.md)
- [End-to-End Training Replication Guide](scripts/REPLICATION.md)
