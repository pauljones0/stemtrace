# stemtrace 3.0.0 · SylvaOmni-v3

**Drop in a forest point cloud. Get tree heights on steep slopes, 3D trunk paths, conifer/broadleaf species, calibrated DBH and biomass/carbon, gap-isolated crown geometry, single-pass floating-noise filtering, calibrated 95% intervals, and a separate list of rejected towers, buildings, powerlines, and vehicles.** Runs on CPU with the included ONNX model, needs no PyTorch at inference, and ships under the MIT license.

[![Release: v3.0.0](https://img.shields.io/badge/release-v3.0.0-blue)](https://github.com/pauljones0/stemtrace/releases/tag/v3.0.0)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CPU inference: ONNX](https://img.shields.io/badge/CPU_inference-ONNX-orange)](#included-models)
[![Standalone tests: 59/59](https://img.shields.io/badge/standalone_tests-59%2F59-brightgreen)](#tests-and-reproducibility)

<img src="docs/figures/fig4_steep_cliff_tomography_and_overlays_v14.png" alt="Steep-cliff tree tracing: raw LiDAR, modeled ground, trunk paths, and height estimates compared with field measurements" width="100%">

*On a cliff, the highest-looking point is not always the top of an upright tree. stemtrace traces the trunk to its root and measures height above that root.*

## Try it in one command

Install from a clean checkout:

```bash
git clone https://github.com/pauljones0/stemtrace.git
cd stemtrace
python -m venv .venv && source .venv/bin/activate
pip install -e ".[onnx]"  # use ".[all]" for .laz/.copc.laz
```

Then run the offline demo:

```bash
stemtrace demo
```

```text
stemtrace offline demo
Scene: synthetic 32-degree slope with three conifers, a lookout tower, and a cabin.
Points: 7,673 | Verified trees: 3
Runtime: 10.5 s (CPU ONNX)

Tallest verified tree: 38.45 m
95% uncertainty interval: [35.86, 41.04] m
Slope: 31.7 deg | Lean: 2.1 deg
Trace assessment: plumb consistent observed
Traits: species unknown | DBH 93.1 cm [37.5, 148.8] | Crown 9.0 m | AGB 8,122 kg
Rejected fake-tree structures: 2 (Tower 55.63 m; Building 8.42 m)
The tallest object was rejected as a structure, not reported as a tree.

Open interactive QA: /path/to/stemtrace/stemtrace_demo_output/qa_report.html
Trees GeoJSON: /path/to/stemtrace/stemtrace_demo_output/trees.geojson
Rejected structures GeoJSON: /path/to/stemtrace/stemtrace_demo_output/rejected_structures.geojson
3D stems PLY: /path/to/stemtrace/stemtrace_demo_output/stems_3d.ply
All GIS, table, 3D, raster, and JSON outputs: /path/to/stemtrace/stemtrace_demo_output
Next: stemtrace tallest your_forest.laz --out ./tallest_output
Synthetic demonstration only; not a field measurement or benchmark result.
```

No data download is needed. The bundled [synthetic scene](examples/README.md) has 7,673 float64 points on a 32-degree slope: a nearly plumb 38 m giant, a 26 m downhill leaner, a smaller 24 m conifer, a taller 55 m lookout tower, and a low cabin. Its fictional UTM 32N coordinates are not a surveyed site. The demo recovers all three trees, places each planted height inside its recovered 95% interval, and rejects both structures.

Open **`stemtrace_demo_output/qa_report.html`** to search, filter, and sort the inventory, inspect the labeled canopy map, and see exactly which structures were rejected. GeoJSON with valid WGS84 coordinates, GeoPackage, CSV, Parquet, 3D stems, rasters, and JSON summaries are written beside it.

To use the smaller quantized model or request machine-readable output:

```bash
stemtrace demo --onnx stemtrace/weights/sylva_omni_lite_v15_int8.onnx --device cpu
stemtrace demo --json --out ./demo_json
```

For compressed `.laz` and `.copc.laz` input, install with `pip install -e ".[all]"` instead; `.[onnx]` alone does not include the `lazrs` decoder.

## What it fixes

| Problem | What stemtrace does | Verified result |
|---|---|---|
| A tower becomes the “tallest tree” | Separates trees from six non-tree structure classes before choosing apices or estimating ground (`core_sha256` frozen) | **0.61% (1/163)** false tallest-tree triggers, versus **61.35%** for a naive canopy-height model (**100× fewer**); **72/72** Coastal BC emergent `>=65m` giants verified (**0** false rejections) |
| Floating aerial noise creates phantom tops | Flags single-pass ASPRS Class-12 / vertical-gap floating clouds before CHM apex selection (`filter_floating_aerial_noise_v15`) | Vetoed cleanly while preserving multi-pass canopies and single-pass high-crown conifers |
| Cliff and lean distort height | Traces the 3D trunk to its root instead of subtracting downhill ground from an overhanging crown | **4.65 m RMSE** on BC BigTree slopes of at least 30 degrees; **2.46–2.51 m** on the strict 53-tree out-of-sample set |
| Old-growth species & DBH are missing or uncalibrated | Pairs a geometry-only 552-dim trait head with lower-bole RANSAC, species allometry, and calibrated mixture uncertainty | **94.44% (`68/72`)** Coastal BC OOS species accuracy (**92.50%** `bcbt_val` macro-F1; **88.17% / 89.36%** `omni_val` / multi-return F1); **43.88 cm** Coastal BC OOS DBH MAE with **92.86%** CI95 coverage (beating **45.23 cm** v2 allometry) and **10.84 cm** `omni_val` DBH MAE |
| Touching neighbors bias crown width | Isolates individual crowns at radial gaps (`gap_thr_m=1.8`) for equivalent diameter, area, volume, and CBH | **2.88 m** OOS geometric crown diameter MAE on Coastal BC (`n=53`) |
| A single height looks too certain | Reports a calibrated 95% interval adapted to slope and lower-trunk visibility | **88.7% exact coverage**, **92.5% within ±1.5 m**, and **3.48 m median interval width** |
| Dense crowns merge together | Uses 3D semantic and instance predictions rather than a flat canopy raster alone | **DetF1@50 0.5688**, **Wood IoU 0.4621**, and **mIoU 0.7762** on 29 unseen FOR-instanceV2 test plots |
| Re-flights disagree | Combines repeat surveys and checks whether their uncertainty intervals overlap | **1.85 m median absolute difference**, **2.23 m mean absolute difference**, and **8/8 interval overlaps** |
| ALS heights need a terrestrial check | Compares airborne estimates with terrestrial LiDAR at Weiser (**n=45**) | **100% (`45/45`)** apex verification preserved; **0.193 m RMSE**, **100% CI95 coverage**, and **1.84 m median interval width** (`v14`); see trait domain note below |
| Urban classes must transfer without retaining training data | Runs a zero-retention DALES-2 semantic transfer check | **OA = 97.66%**, **mIoU = 0.7078**; rare-class limitations below |
| Large areas need faster inference | Supports H100 execution as well as CPU (and 9.96 MiB QDQ INT8 with FP32-protected traits) | **662,378 pts/s**, or **39.86 s/km²** (`v14` FP32 H100); `v15` INT8 keeps **94.44%** Track B species acc & **99.12%** val species agreement |

These are benchmark-specific results, not a promise of equal accuracy on every sensor or forest. See the [SylvaOmni-v3 model card](docs/MODEL_CARD_V15.md), [v3.0.0 benchmarks](docs/V3_BENCHMARKS_AND_EVAL.md), [external benchmark details](docs/cleanroom_benchmarks_v14.md), and [full v2 comparison report](docs/SOTA_SWEEP_SCORECARD_V14.md).

## Use your own point cloud

Accepted input: `.las`, `.laz`, `.copc.laz`, `.npz`, or a directory of tiles.

```bash
# Find the tallest verified tree and export GeoJSON + CSV
stemtrace tallest forest.laz --out ./tallest_output --json-out ./tallest.json

# Map a whole stand and export every deliverable
stemtrace scan forest.laz --out ./scan_output

# Combine repeat surveys in a joint 3D volume
stemtrace scan survey_2018/ --epochs survey_2023/ --joint-volume --out ./repeat_output

# Physics-only mode: no neural weights required
stemtrace run forest.laz --model physics --weights none --out ./physics_output

# Fit local bias and uncertainty corrections from field measurements
stemtrace calibrate \
  --predictions ./scan_output/trees.parquet \
  --field field_survey.csv \
  --out ./local_calibration.json
```

`stemtrace tallest --out` intentionally writes the lightweight GeoJSON and CSV set. Use `stemtrace scan` or `stemtrace demo` when you also want interactive QA, rasters, GeoPackage, Parquet, and 3D stem files.

### Python

```python
from stemtrace import run_demo, run_scan_v15, run_tallest_tree

demo = run_demo()
print(demo["n_trees"], demo["n_rejected_structures"])  # 3, 2

tallest = run_tallest_tree(
    "forest.laz",
    out_dir="./tallest_output",
    detect="panoptic",
)
t = tallest["tallest_tree"]
print(tallest["status"], t["height_m"], t["species_class"], t["dbh_cm"], t["agb_kg"])

scan = run_scan_v15("forest.laz", "./scan_output", detect="panoptic")
print(scan["n_trees"], scan["n_rejected_structures"], scan["noise_veto_flagged_pts"])
print(scan["outputs"]["rejected_structures_geojson"])
```

*(Backward-compatible `run_scan_v14` and `sylva-omni-v2` model flags remain available.)*

### Output guide

| File | What it contains |
|---|---|
| `trees.csv`, `trees.parquet` | Tree height, 95% interval, slope, lean, 3D stem length, ground uncertainty, trace assessment, plus `v3.0.0` `species_class`, conifer/broadleaf probabilities, `dbh_cm` + `dbh_ci95_*` (`dbh_source`), `crown_eq_diam_m`, `crown_area_m2`, `crown_volume_m3`, `crown_base_height_m`, `agb_kg`, `carbon_kg`, and `spire_guard_rescued` |
| `trees.geojson`, `trees_wgs84.geojson` | Crown, trunk, apex, and base features with height, species, DBH, crown, and biomass attributes |
| `rejected_structures.geojson` | Rejected buildings, towers, powerlines, poles, cars, and trucks/bridges |
| `stems_3d.geojson`, `stems_3d.ply` | Curved 3D trunk centerlines for QGIS and CloudCompare |
| `trees.gpkg` | GeoPackage layers for apices, bases, stems, and crowns (including v3 traits) |
| `chm.tif`, `dtm.tif`, `dtm_sigma.tif` | Canopy height, structure-excluded ground, and ground-uncertainty rasters |
| `qa_report.html`, `qc_report.html` | Identical self-contained interactive QA reports with tree search/filters (species, DBH, crown, AGB) and a rejected-structure table |
| `run_summary.json` | Machine-readable inputs, counts, noise-veto flags, tallest tree, rejected structures, runtime, and output paths |

The semantic classes are Ground, TreeWood, TreeLeaf, LowVeg, Building, Tower, Powerline, Pole, Car, and TruckBridge.

## Visual proof

### Rejecting fake tallest trees

<img src="docs/figures/fig3_fake_tree_discrimination_v14.png" alt="Fake-tree rejection benchmark and semantic confusion matrix across towers, buildings, powerlines, and other structures" width="100%">

*Only 1 of 163 structure traps became a false tallest tree; the confusion matrix shows where semantic errors remain.*

### Benchmark and model overview

<img src="docs/figures/fig1_v14_radar_and_sota_matrix.png" alt="Eight-category benchmark overview and comparison with earlier models and published baselines" width="100%">

*Eight benchmark views compare stemtrace with earlier models and published baselines, including the remaining rare-class limitations.*

<details>
<summary><strong>More proof plots and training diagnostics (5 figures)</strong></summary>

### Zero-shot tree instances and urban rare classes

<img src="docs/figures/fig2_panoptic_and_dales_rare_classes_v14.png" alt="Zero-shot tree instance and wood segmentation plus zero-retention urban transfer results" width="100%">

*Zero-shot tree instance and wood segmentation accompany urban transfer results, including weaker Truck and Fence classes.*

### Uncertainty calibration

<img src="docs/figures/fig5_mondrian_cqr_reliability_v14.png" alt="Coverage and interval-width diagnostics for calibrated height uncertainty" width="100%">

*Calibration across 1,110 out-of-fold trees reaches 88.7% exact coverage with a 3.48 m median 95% interval width.*

### Repeat surveys and model comparisons

<img src="docs/figures/fig6_multiepoch_and_ablation_v14.png" alt="Repeat-survey agreement and detailed model comparison results" width="100%">

*All eight repeat-survey pairs have overlapping intervals, while the comparison panels separate accuracy changes by model configuration.*

### CPU, GPU, and quantized-model checks

<img src="docs/figures/fig7_speed_efficiency_and_parity_v14.png" alt="Throughput, runtime, and full-precision versus quantized model agreement" width="100%">

*CPU and H100 timings appear alongside full-precision and quantized-model agreement checks.*

### Architecture, training curves, and cloud cost

<img src="docs/figures/fig8_compute_ledger_and_architecture_v14.png" alt="Model architecture, training curves, and itemized cloud compute spending" width="100%">

*The architecture and training curves accompany the itemized $141.52 cloud-compute ledger.*

</details>

The [detailed model report](docs/PHASE10_V14_REPORT.md) contains the architecture, training sequence, and internal model comparisons without putting those details in the quickstart.

## Coastal BC validation

All **81/81** Coastal BC LiDAR candidates originally estimated at 85 m or taller were recalculated:

- **31/81** remain at least 85.0 m; **13** were confirmed as downhill-overhanging leaners.
- Four clear 90 m results remain: **Carmanah Giant 97.97 m**, **BC-N05 94.55 m**, **BC-N08 91.65 m**, and **Mercer Spear 90.16 m**.
- Carmanah Giant’s fused estimate is **97.97 m [96.26, 99.67]**, compared with a 96.0 m field tape measurement from 1988.
- Mercer Spear, on a 51.4-degree canyon wall, recovered from a prior 81.00 m underestimate to **90.16 m [75.96, 104.37]**.
- BC-N01 fell from a naive **97.06 m** canopy-height estimate to **77.84 m**, a 19.2 m correction caused by downhill crown overhang.

**Privacy:** precise unpublished coordinates are not in this repository. Public tables use case codes; private coordinates belong only with conservation and registry stewards. See the [anonymized 81-tree report](docs/TALLEST_TREES_V14_REPORT.md) and [public summary](docs/coastal_bc_tallest_trees_public_summary_v14.csv).

## Honest limitations

- **European leaf-on mixed-stand ALS zero-shot species classification (`Weiser Track A`, `n=45`):** While `100%` (`45/45`) of apex heights verify cleanly, zero-shot `species_macro_f1` is **`0.3757`** (`48.89%` accuracy; `conifer_f1 = 0.6562`, `broadleaf_f1 = 0.0952` on FP32; `0.3822` macro-F1 on INT8). Public trait-labeled training corpora contained zero European leaf-on mixed-species ALS plots (`cherlet` broadleaves are TLS; `forinst_v1` has 26 crops; `bcbt_v3` is Pacific Northwest giant ALS), and dense foliage weighting shifts mixed stands toward `conifer`. Treat `v3.0.0` neural species predictions outside PNW conifers and supported training domains as exploratory unless locally calibrated.
- **RANSAC lower-bole DBH requires dense trunk returns:** Fitting requires `>= 10` wood points around `0.85–1.75 m` above ground spanning `>= 110 deg` azimuth. Sparse airborne scans without lower-bole returns (`ransac_valid_count = 0`) automatically fall back to allometry + neural DBH fusion with calibrated mixture uncertainty intervals.
- **Dense terrestrial and mobile understory:** BlueCat zero-shot detection F1 is **0.2133**, well behind models supervised directly on comparable plots. Use local fine-tuning and field checks in dense understory.
- **Occluded cliff bases:** missing ground and lower-trunk returns can leave ambiguous roots and wide intervals. Treat those estimates as leads for review, not survey-grade measurements.
- **Large-area runtime:** a 40,000-point `v14` crop takes about **2.95 s on an 8-vCPU AMD EPYC server** and **6.8–7.2 s on a local laptop CPU** (`v15` `32k` OOS crops median **8.15 s** FP32 / **8.96–9.17 s** INT8 on laptop CPU); the measured `v14` H100 rate is **662,378 pts/s (39.86 s/km²)**. Use GPU inference or physics-only mode for very large jobs.
- **Very tall, narrow crowns:** `v3.0.0` adds `verify_tallest_tree_v15` emergent-spire protection (`72/72` Coastal BC `>= 65 m` giants verified, `0` rejected); verify remaining borderline spires (`0.61%` on synthetic torture scenes) in `qa_report.html`.
- **Rare urban objects:** zero-retention DALES-2 transfer is weaker for Trucks (**0.2104 IoU**) and Fences (**0.4055 IoU**) than for Buildings (**0.9674 IoU**) and Powerlines (**0.9408 IoU**). Dedicated urban mapping needs domain-specific validation.

## Training and replication

The cumulative training and evaluation cloud spend across `v2.0.0` (**$141.52 USD**) and incremental `v3.0.0` trait heads (**$10.40 USD**) was **$151.92 USD** (excluding field collection).

| Phase / Provider | Verified spend |
|---|---:|
| Modal (`v2.0.0` data prep, SSL, CQR/flow, distill) | $38.11 |
| Hugging Face Jobs (`v2.0.0` base + polish + bakeoffs) | $102.94 |
| Nebius VLM curation (`v2.0.0`) | $0.47 |
| Hugging Face Jobs (`v3.0.0` `a100-large` teacher + `l40sx1` distill/dev) | $10.40 |
| **Cumulative Total (`v2.0.0 + v3.0.0`)** | **$151.92** |

Training used **37,165 public LiDAR tiles**, spatially audited at least **5.09 km** outside all 96 coastal BC benchmark trees, plus **2,400 public tiles** reviewed for structure curation, and `v3` trait supervision over permissive datasets plus isolated BCBT trait crops (`156` train / `60` val, zero eval overlap). Height calibration used **1,110 out-of-fold trees**. Follow [REPLICATION.md](scripts/REPLICATION.md) and audit [compute_cost_ledger_v15.json](docs/compute_cost_ledger_v15.json) and [compute_cost_ledger_v14.json](docs/compute_cost_ledger_v14.json).

### Included models

| Artifact | Size | Purpose |
|---|---:|---|
| `sylva_omni_lite_v15.onnx` | **32.37 MiB** (33.94 MB) | Default `v3.0.0` CPU static ONNX FP32 model; frozen 10-class core (`max_diff_pt_core = 1.72e-05`, `c99_sem_agree = 1.0000`, `c99_species_agree = 1.0000`) + 552-dim geometry trait head |
| `sylva_omni_lite_v15_int8.onnx` | **9.96 MiB** (10.44 MB) | `v3.0.0` QDQ INT8 ONNX with 121 FP32-protected `trait_head` nodes (**97.38%** sem / **99.12%** species agreement; **94.44%** Track B species acc) |
| `sylva_omni_lite_v14.onnx` | 31.15 MiB (32.66 MB) | Backward-compatible `v2.0.0` FP32 static ONNX model; max PyTorch diff **3.34e-05** |
| `sylva_omni_lite_v14_int8.onnx` | 9.66 MiB (10.13 MB) | Backward-compatible `v2.0.0` QDQ INT8 ONNX model (**98.16%** crop agree) |
| `normalized_cqr_v14.json` | 1.6 KB | Six-stratum height uncertainty calibration |

These files ship in [`stemtrace/weights/`](stemtrace/weights/). Full PyTorch checkpoints (`sylva_omni_base_v15.pt` `186.1 MiB` for `v3.0.0`, plus `v2.0.0` base/SSL/adapter/flow/lite checkpoints) are attached to the [GitHub releases](https://github.com/pauljones0/stemtrace/releases).

## Tests and reproducibility

**59/59 standalone tests pass (60/60 with the optional local Weiser fixture).** The repository discovers 60 unit/e2e tests (`test_cli_e2e.test_05` skips when the local Weiser crop fixture is not bundled; note `test_v14_e2e.TestV14E2E.test_04_onnx_zero_torch_discriminates_tower_and_cpu_latency_audit` runs a 40,000-point CPU ONNX latency check requiring `>= 20 GiB` RAM, so on 16 GiB laptops run each suite sequentially and skip `test_04`).

```bash
python -m unittest -v stemtrace.tests.test_v15_core
python -m unittest -v stemtrace.tests.test_v15_e2e
python -m unittest -v stemtrace.tests.test_demo_cli
python -m unittest -v stemtrace.tests.test_cli_e2e
stemtrace bench
```

Run suites separately as shown above. They use bundled or generated data and write test outputs to temporary directories; the optional Weiser check runs only when its local crop fixture is available.

## License and commercial-safe provenance

- **Code and weights:** [MIT](LICENSE), suitable for academic, open-source, and commercial use.
- **Verified data license allowlist:** MIT, Apache-2.0, BSD-2/3-Clause, CC0-1.0, CC-BY-4.0, Public-Domain, OGL-BC, and Etalab-2.0.
- **Explicit exclusions:** zero CC-BY-NC data, zero GPL-3.0 training data or weights, zero AGPL-3.0 training data or weights, and zero retained DALES-2 data or urban weights.
- **Benchmark isolation:** 13/32 overlapping FOR-instance v1 plots were removed, leaving zero overlap with FOR-instanceV2 test and zero LAUTx overlap. DALES-2 evaluation was zero-retention.

See the [v3.0.0 model card](docs/MODEL_CARD_V15.md) and [v2.0.0 model card](docs/MODEL_CARD_V14.md) for provenance, and the [v3.0.0 benchmarks](docs/V3_BENCHMARKS_AND_EVAL.md) and [external benchmark report](docs/cleanroom_benchmarks_v14.md) for evaluation boundaries.

## Documentation

- [SylvaOmni-v3 model card (`v3.0.0`)](docs/MODEL_CARD_V15.md)
- [v3.0.0 benchmarks & evaluation ledger](docs/V3_BENCHMARKS_AND_EVAL.md)
- [v3.0.0 compute ledger](docs/compute_cost_ledger_v15.json)
- [Changelog](CHANGELOG.md)
- [SylvaOmni-v2 model card (`v2.0.0`)](docs/MODEL_CARD_V14.md)
- [Architecture and training report (`v2.0.0`)](docs/PHASE10_V14_REPORT.md)
- [Benchmark comparison details (`v2.0.0`)](docs/SOTA_SWEEP_SCORECARD_V14.md)
- [External benchmark methods (`v2.0.0`)](docs/cleanroom_benchmarks_v14.md)
- [Anonymized Coastal BC tree report](docs/TALLEST_TREES_V14_REPORT.md)
- [Training replication guide](scripts/REPLICATION.md)
