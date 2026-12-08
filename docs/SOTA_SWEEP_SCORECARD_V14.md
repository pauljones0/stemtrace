# `SylvaOmni-v2` / `stemtrace v2.0.0` — 8-Category SOTA Sweep Scorecard (`v14`)

*Commercial-Safe SPDX Only (`MIT / Apache-2.0 / BSD / CC0 / CC-BY-4.0 / OGL-BC / Etalab-2.0 / Public-Domain`). External GPL/NC/DALES-supervised literature values are shown strictly for context.*

| # | Category | Phase 9 (`v13`) | **Phase 10 (`v14` Audited)** | Published / Prior Literature Ref | Commercial-Safe? | Honest Verdict |
|---:|---|---|---|---|---|---|
| 1 | **`FOR-instanceV2_test` Zero-Shot** | `DetF1@50=0.4908`, `WCov=0.6872`, `Wood=0.3569` | **`DetF1@50=0.5688`**, **`WCov=0.7591`**, **`Wood=0.4621`**, `mIoU=0.7762` | `ForestFormer3D` (`GPL-3.0`): ~0.75–0.90 (supervised on Wytham/LAUTx) | **YES (0 GPL)** | **LARGE WIN**: +15.9% rel DetF1 & +29.5% Wood IoU; dense MLS `BlueCat` (`0.2133`) trails GPL-supervised |
| 2 | **Fake-Tree Torture (`200` / `163`)** | `2.41%` (`2/83`), `StructF1=0.8824` | **`0.61%` (`1/163`)**, **`StructF1=0.9499`** | Naive CHM: `61.35%` false rate | **YES** | **FULL SWEEP**: Beats `v13` & `1.0%` goal across 2x larger torture suite |
| 3 | **Ephemeral `DALES-2` (0-Retention)** | `OA=97.01%`, `mIoU=0.6933` (`Truck=0.082`) | **`OA=97.66%`**, **`mIoU=0.7078`**, **`Truck=0.2104`** | `KPConv` (`0.811`), `SPT v3.1` (`0.828` DALES-trained) | **YES (0 DALES retained)** | **STRONG GAIN**: OA hits 97.66%, Trucks +12.9pp, Powerline `0.9408`; trails DALES-trained SPT on `Trucks`/`Fences` |
| 4 | **Track A (`Weiser n=45`)** | `v13e 0.219m` (`v13c 0.206m`), `w=1.84m` | **`v14e 0.193m` (`100% @ 1.84m`)**, `v14b 0.196m` | `v11b (NC)`: `0.153 m` | **YES** | **BEATS v13**: Improved `-0.026 m` over `v13e`; short broadleafs still behind single-task `v11b` |
| 5 | **Track B Steep Cliffs (`>=30°`)** | `v13e 5.867m` (`v13c 5.890m`) | **`v14c 4.648m`**, **`v14e 4.779m`** | `v11d (NC)`: `4.905 m`; `v10d`: `4.945 m` | **YES** | **ALL-TIME SOTA**: Best `>=30°` RMSE in phases v5–v10; Strict `2.455–2.510 m` |
| 6 | **Track B Mondrian CQR** | `84.9%` exact (`w=3.75m`, `sig~4.02m` pinned) | **`88.7%` exact (`92.5%` ±1.5m) @ `3.48m`** | `v10d`: `88.7%` @ `6.94 m`; `v12e`: `94.3%` @ `11.97 m` | **YES** | **PARETO SOTA**: Fixed `4.02m` saturation; `2x` sharper than `v10d` at equal coverage |
| 7 | **Track C Multi-Epoch (`n=8`)** | `v13e MAD 2.38 / 2.48m` (`CIW=14.87m`) | **`v14c 1.85 / 2.23m`**, `v14e 2.67 / 2.81m` (`CIW=13.14m`) | `v10d`: `2.29 / 2.56m` (`CIW=20.68m`) | **YES** | **ALL-TIME BEST (`v14c`)**: `8/8` overlap + new lowest discrepancy in `v14c` |
| 8 | **Zero-PyTorch C99 + ONNX Edge** | `31.13 MiB` FP32, `H100 44.1s/km²`, `31/31 OK` | **`31.15 MiB` + `9.66 MiB` INT8 (`98.2%`)**, `H100 39.9s/km²` | C99 `249ms`; Total CPU ORT `2.95s` | **YES (`MIT`)** | **GPU & SIZE SOTA**: Beats H100 & ONNX FP32/INT8 size targets; CPU ORT latency above `2.5s` goal |
