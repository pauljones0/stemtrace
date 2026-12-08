# Synthetic steep-cliff demo

`steep_cliff_wui_demo.npz` contains 7,673 points in float64 coordinates. The deterministic scene has a 32-degree slope, a nearly plumb 38 m conifer, a 26 m downhill-leaning conifer, a smaller 24 m conifer, a 55 m lookout tower, and a low cabin. It uses fictional round-number UTM 32N coordinates (EPSG:32632), not a surveyed site or unpublished location.

Run it from the repository root:

```bash
stemtrace demo
```

The command uses the shipped ONNX model on CPU and writes `stemtrace_demo_output/` with the complete inventory, interactive HTML QA, GeoJSON, GeoPackage, 3D stems, rasters, CSV, Parquet, and JSON summaries. The verified result is exactly **3 trees and 2 rejected structures**. The recovered 95% intervals contain all three planted heights, the downhill leaner exceeds 6 degrees, and the taller tower is excluded from the tree ranking.

The NPZ stores `points` as a float64 `(N, 8)` array: X, Y, Z, LAS classification, number of returns, return number, point source ID, and GPS time. Separate float64 `intensity`, Boolean `withheld`, integer `epsg`, and synthetic `description` arrays complete the file. No download, private data, or PyTorch installation is used. Valid WGS84 GeoJSON coordinates are transformed from the declared UTM CRS.

Regenerate the binary deterministically with:

```bash
python examples/make_demo_scene.py
```

The regeneration test compares the resulting NPZ with the bundled file byte for byte. If a non-editable wheel does not include `examples/`, `run_demo()` recreates the same scene in a temporary directory automatically.

This scene is for onboarding and regression testing only. Its measurements are synthetic and must not be cited as field validation or benchmark results.
