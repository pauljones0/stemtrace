# Synthetic steep-cliff demo

`steep_cliff_wui_demo.npz` contains 7,800 points in a local Cartesian coordinate system. The deterministic scene has a 35-degree slope, two conifers, an intentionally downhill-leaning tree, a taller lookout tower, and a small building. It has no real-world location or coordinate reference system.

Run it from the repository root:

```bash
stemtrace demo --out ./demo_output
```

The command uses the shipped ONNX model on CPU and writes the complete inventory, interactive HTML QA, GeoJSON, GeoPackage, 3D stems, rasters, CSV, Parquet, and JSON summaries. The terminal reports the tallest verified tree, its 95% uncertainty interval and lean, and every rejected structure.

The NPZ stores `points` as an `(N, 8)` array: X, Y, Z, LAS classification, number of returns, return number, point source ID, and GPS time. A separate `intensity` array contains return intensity. No download, private data, or PyTorch installation is used.

This scene is for onboarding and regression testing only. Its measurements are synthetic and must not be cited as field validation or benchmark results.
