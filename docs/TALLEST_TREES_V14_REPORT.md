# Coastal BC Tallest-Trees Phase 10 (`SylvaOmni-v2` / `v14`) Recalculation Audit

> **Privacy Notice:** Exact unpublished GPS coordinates (`WGS84` / `UTM`) and site-identifying tiles are intentionally omitted from public files and kept strictly in private BC BigTree Registry exports (`coastal_bc_field_targets_v14.csv`, `tallest_trees_all81_v14.csv`).

## 1. Summary Across All 81 Audited `>= 85 m` Candidates
- **Total trees audited:** `81` succeeded (`24` Cohort 1 Track C + `57`/57 Cohort 2 additional `>= 85 m` COPC candidates; errors=`0`).
- **Surviving `>= 85.0 m` by `SylvaOmni-v2` + `v14` 3D tomography:** **`31`** (`>= 90.0 m`: **`4`**).
- **Confirmed overhanging leaners refuted (`plumb_refuted_leaner`):** **`13`**.
- **Non-tree apex structures flagged by 10-class `SylvaOmni-v2 Lite`:** **`3`** *(Note: Inspection of raw LiDAR returns shows all three — `CA85-16` / BC BigTree Registry `#1351`, `CA85-50`, and `CA85-31` — have dense multi-return conifer crowns with `70.6%–95.3%` multi-return fractions and `1.89–2.82` returns/pulse in the top 10 m, and traced cleanly via adjacent `TreeLeaf` crown points to `79.52–86.90 m`. They reflect a known `SylvaOmni-v2 Lite` edge case where extreme `85–91 m` isolated emergent conifer tips partially overlap synthetic `60–110 m` tower priors; zero real anthropogenic structures exist in the 81-tree dataset.)*

## 2. BC BigTree Registry Controls — Proof of Calibration (`Cohort 1 + Extra Controls`)
*(Note on verdict label: `Carmanah Giant` sits on a flat `2.9°` bench and shows `0.33 m` `2018` vs `2023` repeatability in `v14c`, receiving `steep_occluded_ambiguous` strictly because its `3.41–5.71 m` CQR CI exceeds the strict `2.5 m` `flat_terrain_invariant` CI-width threshold.)*
| Tree | Reg Height | Slope | Nadir TIN | v11d Mean | **v14c (Cliff)** | **v14e (Full+CQR)** | 2023 Ref | **Best v14 Fused** | 95% CQR CI | Lean | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **Carmanah Giant** | 96.0 m | 2.9° | 98.94 m | 97.2763 m | 97.65 m | 97.42 m | 98.29 | **97.97 m** | [96.26, 99.67] m | 2.1° | `steep_occluded_ambiguous` |
| **Mercer Spear** | 91.7 m | 51.4° | 90.61 m | 81.003 m | 90.67 m | 93.07 m | 87.58 | **90.16 m** | [75.96, 104.37] m | 1.1° | `plumb_consistent_observed` |
| **South Churchwarden** | 89.9 m | 34.7° | 88.40 m | 89.6767 m | 88.60 m | 88.30 m | - | **88.30 m** | [84.62, 91.98] m | 0.5° | `steep_occluded_ambiguous` |
| **Skytower Spruce** | 87.0 m | 35.0° | 91.29 m | 88.9509 m | 87.92 m | 87.88 m | 84.83 | **86.47 m** | [82.99, 89.95] m | 2.9° | `steep_occluded_ambiguous` |
| **Mercer Needle** | 92.4 m | 46.4° | 91.17 m | 77.7953 m | 76.74 m | 78.35 m | 80.88 | **79.61 m** | [67.75, 91.47] m | 6.4° | `plumb_refuted_leaner` |
| **Mercer Spire** | 90.6 m | 51.6° | 88.92 m | 74.9021 m | 79.53 m | 77.65 m | 78.74 | **78.35 m** | [71.78, 84.92] m | 6.4° | `plumb_refuted_leaner` |

### Additional Known BC Registry Trees in the Top-80 Corpus (`Cohort 2`, `SylvaOmni-v2 Lite`)
| Code | Registry Tree | Reg H | Dist | Slope | Nadir TIN | **v14 Height** | 95% CQR CI | Collar Low..High | 3D Arc | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| `CA85-19` | Registry #1697 | 88.7 m | 2.3 m | 5.7° | 88.49 m | **89.10 m** | [88.26, 89.93] m | 89.03–88.67 m | 88.54 m | `flat_terrain_invariant` |
| `CA85-09` | Mercer Spear | 91.7 m | 2.1 m | 39.8° | 91.29 m | **88.84 m** | [80.34, 97.34] m | 88.54–87.09 m | 87.89 m | `steep_occluded_ambiguous` |
| `CA85-16` | Registry #1351 | 91.1 m | 2.7 m | 37.4° | 88.40 m | **86.90 m** | [74.13, 99.68] m | 86.13–84.88 m | 85.52 m | `steep_occluded_ambiguous` |
| `CA85-47` | Bees Nest Spruce | 84.0 m | 29.6 m | 28.6° | 86.14 m | **85.67 m** | [83.07, 88.27] m | 86.52–85.65 m | 86.01 m | `plumb_consistent_observed` |
| `CA85-26` | Mercer Pillar | 90.4 m | 0.4 m | 42.4° | 88.33 m | **84.61 m** | [67.89, 101.33] m | 91.89–90.17 m | 91.05 m | `steep_occluded_ambiguous` |

## 3. All 18 Vetted Track C Novel Leads (`BC-N01..BC-N18` Ranked by `Best v14`)
| Case | Region | Slope | Nadir TIN | v11d | **v14c (Cliff)** | **v14e (Single)** | **Best v14** | 95% CQR CI | Collar Low..High | 3D Arc | Lean / Off | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|
| **BC-N05** | Mercer Creek North | 45.7° | 94.64 m | 90.5915 m | 92.51 m | 92.86 m | **94.55 m** *(Fisher 2018+2023)* | [82.12, 106.98] m | 95.09–93.11 m | 94.23 m | 2.1° / 3.5 m | `steep_occluded_ambiguous` |
| **BC-N08** | Tetrahedron / Sechelt Park | 35.1° | 91.11 m | 92.0415 m | 91.71 m | 91.65 m | **91.65 m** | [83.55, 99.75] m | 87.85–86.16 m | 87.05 m | 3.0° / 4.5 m | `plumb_consistent_observed` |
| **BC-N09** | Quatsino / Holberg | 18.8° | 89.47 m | 89.3495 m | 89.24 m | 89.20 m | **89.20 m** | [85.00, 93.41] m | 89.60–89.17 m | 89.42 m | 0.7° / 1.0 m | `steep_occluded_ambiguous` |
| **BC-N13** | Holberg / Stranby | 22.9° | 87.86 m | 88.9401 m | 88.70 m | 88.71 m | **88.71 m** | [85.38, 92.03] m | 90.08–89.50 m | 89.67 m | 1.0° / 1.5 m | `steep_occluded_ambiguous` |
| **BC-N11** | Port Alberni / Nahmint | 38.1° | 88.96 m | 86.1802 m | 85.81 m | 86.99 m | **86.99 m** | [79.13, 94.85] m | 88.36–87.03 m | 87.40 m | 1.3° / 2.0 m | `steep_occluded_ambiguous` |
| **BC-N18** | Upper Carmanah Park | 3.6° | 85.58 m | 85.6539 m | 85.67 m | 86.52 m | **86.52 m** | [84.66, 88.37] m | 85.62–85.61 m | 85.58 m | 0.9° / 1.3 m | `plumb_consistent_observed` |
| **BC-N06** | Golden Ears Prov. Park | 44.8° | 90.55 m | 88.5757 m | 88.27 m | 86.41 m | **86.41 m** | [75.84, 96.97] m | 92.05–90.21 m | 90.72 m | 2.7° / 4.3 m | `steep_occluded_ambiguous` |
| **BC-N16** | Upper Carmanah Park | 0.9° | 86.19 m | 86.169 m | 86.16 m | 86.16 m | **86.16 m** | [84.64, 87.68] m | 86.20–86.23 m | 85.93 m | 2.7° / 4.0 m | `flat_terrain_invariant` |
| **BC-N14** | Mercer Creek North | 40.9° | 87.19 m | 86.3181 m | 85.33 m | 87.21 m | **85.31 m** *(Fisher 2018+2023)* | [79.65, 90.97] m | 87.18–85.83 m | 86.55 m | 3.5° / 5.3 m | `steep_occluded_ambiguous` |
| **BC-N02** | San Juan U-Canyon (SJ1) | 46.9° | 94.50 m | 79.1569 m | 86.03 m | 84.28 m | **84.28 m** | [65.13, 103.43] m | 93.54–89.33 m | 91.53 m | 2.0° / 3.2 m | `steep_occluded_ambiguous` |
| **BC-N03** | Harrison West / Chehalis OGMA | 23.5° | 93.30 m | 80.1476 m | 83.21 m | 82.06 m | **82.06 m** | [71.82, 92.30] m | 81.75–81.72 m | 82.02 m | 6.3° / 9.0 m | `steep_occluded_ambiguous` |
| **BC-N12** | Mercer Creek North | 40.8° | 88.43 m | 82.6658 m | 83.29 m | 83.20 m | **81.72 m** *(Fisher 2018+2023)* | [75.14, 88.29] m | 86.56–84.89 m | 85.74 m | 1.9° / 2.9 m | `steep_occluded_ambiguous` |
| **BC-N07** | Harrison East OGMA | 37.8° | 88.46 m | 80.6566 m | 80.68 m | 80.68 m | **80.68 m** | [64.81, 96.56] m | 83.13–81.96 m | 82.89 m | 5.4° / 7.8 m | `plumb_refuted_leaner` |
| **BC-N17** | Tetrahedron / Sechelt Park | 43.4° | 85.63 m | 82.6424 m | 81.24 m | 79.18 m | **79.18 m** | [70.06, 88.30] m | 84.86–83.10 m | 84.04 m | 1.3° / 1.9 m | `steep_occluded_ambiguous` |
| **BC-N04** | Gordon River / Garbage Cr. | 40.4° | 94.01 m | 81.2748 m | 78.60 m | 78.60 m | **78.60 m** | [68.11, 89.09] m | 81.39–79.82 m | 81.33 m | 10.1° / 14.3 m | `plumb_refuted_leaner` |
| **BC-N15** | Tetrahedron / Sechelt Park | 37.7° | 87.10 m | 82.2073 m | 82.40 m | 78.16 m | **78.16 m** | [71.63, 84.70] m | 83.55–84.30 m | 83.98 m | 2.2° / 3.2 m | `steep_occluded_ambiguous` |
| **BC-N01** | Gordon River / Garbage Cr. | 45.3° | 97.06 m | 80.3544 m | 77.24 m | 77.84 m | **77.84 m** | [68.23, 87.46] m | 82.42–79.94 m | 81.65 m | 6.4° / 9.1 m | `plumb_refuted_leaner` |
| **BC-N10** | San Juan Canyon West (SJ2) | 56.0° | 91.60 m | 77.1731 m | 75.13 m | 75.13 m | **75.13 m** | [57.32, 92.93] m | 87.51–84.64 m | 86.04 m | 2.3° / 3.4 m | `steep_occluded_ambiguous` |

## 4. Top Novel `Cohort 2` Flat/Moderate (`< 25°`) `>= 85 m` Discoveries (`n = 3`) & Overall Top 15 New Audits
| Rank | Code | Nearest Registry (Dist) | Slope | Nadir TIN | **v14 Height** | 95% CQR CI | Collar Low..High | 3D Arc | Lean | Verdict |
|---:|---|---|---:|---:|---:|---|---|---:|---:|---|
| 12 | `CA85-44` | Stubsy (5513.8 m) | 18.4° | 87.49 m | **88.12 m** | [86.32, 89.91] m | 88.36–87.83 m | 87.56 m | 1.1° | `plumb_consistent_observed` |
| 21 | `CA85-48` | WFP_0314 (601.0 m) | 4.6° | 86.02 m | **86.43 m** | [85.64, 87.22] m | 86.44–86.25 m | 86.24 m | 0.6° | `plumb_consistent_observed` |
| 27 | `CA85-58` | WFP_0256 (882.1 m) | 0.9° | 85.74 m | **85.59 m** | [84.73, 86.46] m | 85.68–85.45 m | 85.55 m | 1.0° | `flat_terrain_invariant` |
| 5 | `CA85-60` | Registry #534 (8267.5 m) | 46.8° | 85.40 m | **89.99 m** | [71.13, 108.86] m | 93.18–91.42 m | 92.08 m | 3.5° | `plumb_consistent_observed` |
| 10 | `CA85-29` | Registry #74 (25735.0 m) | 36.3° | 87.14 m | **88.48 m** | [78.63, 98.33] m | 86.88–85.65 m | 86.56 m | 5.0° | `steep_occluded_ambiguous` |
| 13 | `CA85-34` | Registry #1139 (38100.7 m) | 42.8° | 86.56 m | **87.49 m** | [69.87, 105.10] m | 85.31–83.64 m | 84.50 m | 1.9° | `plumb_consistent_observed` |
| 14 | `CA85-24` | Carmanah Giant (138.5 m) | 36.6° | 88.03 m | **87.29 m** | [83.57, 91.02] m | 87.55–86.38 m | 86.95 m | 1.1° | `plumb_consistent_observed` |
| 15 | `CA85-22` | Mercer Pillar (93.8 m) | 45.2° | 88.66 m | **87.12 m** | [72.86, 101.37] m | 91.30–89.96 m | 90.64 m | 1.4° | `steep_occluded_ambiguous` |
| 18 | `CA85-70` | WFP_0249 (7421.4 m) | 37.0° | 86.29 m | **86.56 m** | [82.50, 90.62] m | 86.96–85.62 m | 86.20 m | 0.7° | `plumb_consistent_observed` |
| 23 | `CA85-32` | WFP_0095 (562.6 m) | 45.1° | 88.12 m | **86.23 m** | [74.56, 97.90] m | 88.97–87.54 m | 88.33 m | 2.4° | `plumb_consistent_observed` |
| 25 | `CA85-28` | South Churchwarden (59.0 m) | 30.6° | 88.65 m | **85.82 m** | [81.72, 89.92] m | 86.37–84.29 m | 84.98 m | 3.0° | `steep_occluded_ambiguous` |
| 29 | `CA85-25` | Mercer Needle (232.1 m) | 46.0° | 88.75 m | **85.16 m** | [74.69, 95.62] m | 87.09–85.69 m | 86.39 m | 1.8° | `plumb_consistent_observed` |
| 30 | `CA85-75` | Stubsy (5528.8 m) | 26.9° | 85.75 m | **85.10 m** | [81.39, 88.82] m | 86.42–85.64 m | 86.03 m | 1.2° | `plumb_consistent_observed` |
| 31 | `CA85-77` | Mercer Spire (5202.3 m) | 40.4° | 85.62 m | **85.09 m** | [75.62, 94.56] m | 86.50–85.14 m | 85.51 m | 0.5° | `steep_occluded_ambiguous` |
| 32 | `CA85-46` | LT# NR-007- OGMA (6694.2 m) | 35.6° | 86.65 m | **84.93 m** | [68.96, 100.89] m | 83.46–82.14 m | 82.85 m | 3.8° | `steep_occluded_ambiguous` |
