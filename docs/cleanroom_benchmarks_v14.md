# Phase 10 (`v14`) Clean-Room External Benchmarks (`FOR-instanceV2_test`, `Fake-Tree Torture` & Ephemeral `DALES-2`)

## 1. Zero-Shot `FOR-instanceV2_test` (`zenodo:16742708`, 29 Plots, GPL-Isolated)
- **Strict Zero-Shot Isolation:** `0` V2 points used in SSL, Stage 2, CliffAdapter, Flow, or CQR calibration; `13`/32 overlapping V1 plots dropped (`overlap_count = 0`).
- **Progression:**
  - `v12 SylvaPTv3-Base`: `DetF1@50 = 0.0138`, `PQ = 0.0082`, `SQ = 0.5912`, `Wood IoU = 0.2708`, `mIoU = 0.6877`.
  - `v13 SylvaOmni-Base`: `DetF1@50 = 0.4908`, `PQ = 0.3784`, `SQ = 0.7711`, `WCov = 0.6872`, `Wood IoU = 0.3569`, `mIoU = 0.7069`.
  - **`v14 SylvaOmni-v2` (`panoptic_vote_world_tight_v14`):** **`DetF1@50 = 0.5688`**, `Prec = 0.6188`, `Rec = 0.5263`, **`WCov = 0.7591`**, **`Cov = 0.5146`**, **`SQ = 0.8092`**, **`PQ = 0.4603`**, **`Wood IoU = 0.4621`**, `Leaf IoU = 0.9237`, `Ground IoU = 0.9429`, **`mIoU = 0.7762`**.

| Site | Plots | GT Trees | Pred Trees | TP@50 | v13 DetF1@50 | v14 DetF1@50 |
|---|---:|---:|---:|---:|---:|---:|
| **BlueCat** | 1 | 446 | 276 | 77 | 0.1267 | **0.2133** |
| **CULS** | 1 | 20 | 25 | 20 | 0.8837 | **0.8889** |
| **NIBIO** | 7 | 184 | 181 | 149 | 0.7493 | **0.8164** |
| **NIBIO2** | 15 | 837 | 675 | 514 | 0.6001 | **0.6799** |
| **RMIT** | 1 | 64 | 61 | 40 | 0.5254 | **0.6400** |
| **SCION** | 2 | 43 | 76 | 39 | 0.6602 | **0.6555** |
| **TUWIEN** | 1 | 35 | 61 | 15 | 0.2737 | **0.3125** |
| **Yuchen** | 1 | 24 | 51 | 16 | 0.2703 | **0.4267** |

| Test Plot | Site | GT Trees | Pred Trees | TP@50 | Cov |
|---|---|---:|---:|---:|---:|
| `BlueCat_RN_merged_trees_test.ply` | BlueCat | 446 | 276 | 77 | 0.2566 |
| `CULS_CULS_plot_2_annotated_test.ply` | CULS | 20 | 25 | 20 | 0.9370 |
| `NIBIO2_NIBIO2_plot10_annotated_test.ply` | NIBIO2 | 56 | 44 | 29 | 0.4924 |
| `NIBIO2_NIBIO2_plot15_annotated_test.ply` | NIBIO2 | 102 | 66 | 51 | 0.4830 |
| `NIBIO2_NIBIO2_plot1_annotated_test.ply` | NIBIO2 | 58 | 48 | 35 | 0.5596 |
| `NIBIO2_NIBIO2_plot27_annotated_test.ply` | NIBIO2 | 59 | 45 | 35 | 0.5635 |
| `NIBIO2_NIBIO2_plot32_annotated_test.ply` | NIBIO2 | 54 | 43 | 33 | 0.5920 |
| `NIBIO2_NIBIO2_plot34_annotated_test.ply` | NIBIO2 | 55 | 48 | 39 | 0.6144 |
| `NIBIO2_NIBIO2_plot35_annotated_test.ply` | NIBIO2 | 61 | 52 | 31 | 0.4927 |
| `NIBIO2_NIBIO2_plot3_annotated_test.ply` | NIBIO2 | 91 | 66 | 51 | 0.5277 |
| `NIBIO2_NIBIO2_plot48_annotated_test.ply` | NIBIO2 | 28 | 27 | 22 | 0.7187 |
| `NIBIO2_NIBIO2_plot49_annotated_test.ply` | NIBIO2 | 46 | 42 | 35 | 0.7289 |
| `NIBIO2_NIBIO2_plot52_annotated_test.ply` | NIBIO2 | 49 | 47 | 37 | 0.6729 |
| `NIBIO2_NIBIO2_plot53_annotated_test.ply` | NIBIO2 | 30 | 31 | 28 | 0.8110 |
| `NIBIO2_NIBIO2_plot58_annotated_test.ply` | NIBIO2 | 52 | 36 | 32 | 0.5958 |
| `NIBIO2_NIBIO2_plot60_annotated_test.ply` | NIBIO2 | 61 | 44 | 28 | 0.4932 |
| `NIBIO2_NIBIO2_plot6_annotated_test.ply` | NIBIO2 | 35 | 36 | 28 | 0.6819 |
| `NIBIO_MLS_MLS_burumPlot_2_panoptic_test.ply` | NIBIO | 23 | 19 | 16 | 0.6552 |
| `NIBIO_NIBIO_plot_17_annotated_test.ply` | NIBIO | 30 | 29 | 26 | 0.8047 |
| `NIBIO_NIBIO_plot_18_annotated_test.ply` | NIBIO | 27 | 28 | 26 | 0.8219 |
| `NIBIO_NIBIO_plot_1_annotated_test.ply` | NIBIO | 37 | 32 | 25 | 0.5852 |
| `NIBIO_NIBIO_plot_22_annotated_test.ply` | NIBIO | 20 | 22 | 18 | 0.8390 |
| `NIBIO_NIBIO_plot_23_annotated_test.ply` | NIBIO | 28 | 29 | 21 | 0.7057 |
| `NIBIO_NIBIO_plot_5_annotated_test.ply` | NIBIO | 19 | 22 | 17 | 0.7127 |
| `RMIT_RMIT_test_test.ply` | RMIT | 64 | 61 | 40 | 0.6041 |
| `SCION_SCION_plot_31_annotated_test.ply` | SCION | 25 | 40 | 23 | 0.7726 |
| `SCION_SCION_plot_61_annotated_test.ply` | SCION | 18 | 36 | 16 | 0.7714 |
| `TUWIEN_TUWIEN_test_test.ply` | TUWIEN | 35 | 61 | 15 | 0.4427 |
| `Yuchen_2023_dls_merged_230209_panoptic_test.ply` | Yuchen | 24 | 51 | 16 | 0.6139 |

---

## 2. Fake-Tree Torture Benchmark v14 (`200` Held-Out Scenes, `163` Traps)
- Naive CHM False-Tallest-Tree Rate: **`61.35%`**
- **`SylvaOmni-v2` (`v14`) False-Tallest-Tree Rate:** **`0.61%`** (**`1 / 163`**, failure scene: `ft_classic_030_hv_pylon_p.npz`, **`141 / 163` verified real trees**).
- Structure Semantic Performance: Overall Structure **`F1 = 0.9499`**, **`IoU = 0.9046`** (`Tower = 0.9667`, `Building = 0.9474`, `TruckBridge = 0.8127`, `Powerline = 0.6700`).

---

## 3. Ephemeral Zero-Retention `DALES-2` Benchmark (`mbendjilali/DALES-2`, HF `h200`)
- **Clean-Room Zero-Retention Verification:** `ephemeral_tmp_wiped = True`, `weights_discarded_immediately = True`, `0` DALES files in HF dataset repo (`0`), `0` locally.
- **Run 1 Primary (`45 ep, 8x TTA`):** **`OA = 97.66%`**, **`mIoU = 0.7078`** (Frozen Probe: `OA = 95.14%`, `mIoU = 0.4359`).
- **Run 2 Diagnostic (`30 ep, 8x TTA`):** `OA = 97.58%`, `mIoU = 0.6906` (Frozen Probe: `OA = 95.31%`, `mIoU = 0.4429`).

| DALES-8 Class | v12 Frozen Probe | v14 SSL Frozen Probe | v13 FT (18 Ep) | v14 FT Primary (45 Ep, 8x TTA) | v14 FT Run 2 Diag (30 Ep) |
|---|---:|---:|---:|---:|---:|
| **Ground** | 0.9595 | 0.9217 | 0.9742 | **0.9736** | 0.9728 |
| **Buildings** | 0.7954 | 0.7474 | 0.9450 | **0.9674** | 0.9634 |
| **Powerlines** | 0.6562 | 0.6099 | 0.8884 | **0.9408** | 0.9338 |
| **Vegetation** | 0.8246 | 0.8268 | 0.9086 | **0.9338** | 0.9321 |
| **Cars** | 0.3001 | 0.1933 | 0.7237 | **0.6562** | 0.6544 |
| **Poles** | 0.1713 | 0.0941 | 0.5216 | **0.5744** | 0.5158 |
| **Fences** | 0.2278 | 0.1831 | 0.5029 | **0.4055** | 0.4180 |
| **Trucks** | 0.0713 | 0.0078 | 0.0817 | **0.2104** | 0.1348 |
