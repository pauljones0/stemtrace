# `stemtrace v3.0.0` (`SylvaOmni-v3`) Benchmarks & Evaluation Ledger

All numbers below come directly from Hugging Face training/validation logs (`b2_teacher_eval.json`, `b2_distill_eval.json`) and zero-PyTorch CPU out-of-sample runs (`local_oos_eval_v14.json`, `local_oos_eval_v15_fp32.json`, `local_oos_eval_v15_int8.json`) at `max_pts = 32,000`.

---

## 1. Validation Metrics: Teacher (`SylvaOmniFullV15`) vs Distilled Student (`SylvaOmniLiteV15`)

| Split / Metric | `v14` Baseline (`Ep 0`) | `v15` Teacher (`Ep 6`, `a100-large`) | `v15` Distilled Student (`Ep 10`, `l40sx1`) |
|---|---:|---:|---:|
| `omni_val` Species Macro-F1 / Acc | `0.5766` / `0.5793` | **`0.8965`** / `0.8965` | `0.8817` / **`0.9133`** |
| `omni_multiret_val` Species Macro-F1 / Acc | — | — | **`0.8936`** / **`0.9220`** |
| `bcbt_val` (`n=60`) Species Macro-F1 / Acc | `0.3939` / `0.6500` | `0.9023` / `0.9167` | **`0.9250`** / **`0.9333`** |
| `omni_val` DBH MAE (cm) | `19.59` | `10.96` | **`10.84`** (`10.86` multi-ret) |
| `bcbt_val` DBH MAE (cm) | `117.71` | **`44.93`** | `56.93` |
| `omni_val` Crown eq. diam. MAE (m) | `2.09` | **`1.23`** | `2.05` (`2.10` multi-ret) |
| `bcbt_val` Crown eq. diam. MAE (m) | `15.54` | **`3.70`** | `3.94` |
| Fake-Tree Torture False Triggers (`n=163`) | **`1` (`0.61%`)** | `3` (`1.84%`) | **Frozen core preserved (`0.61%`)** |
| Incremental Cloud Compute Spend | — | `$4.36` (`$4.51` w/ retry) | `$0.18` final (`$10.40` total Phase B2 incl. dev runs) |

---

## 2. Out-of-Sample Track B (`BCBT >= 65 m`, `n = 72`; `n_dbh_gt = 70`, `n_crown_gt = 53`)

| Metric | `v14` (`SylvaOmni-v2`) | `v15_fp32` (`SylvaOmni-v3` FP32) | `v15_int8` (`SylvaOmni-v3` INT8) |
|---|---:|---:|---:|
| Species Accuracy (`species_acc`) | `0.0000` (N/A) | **`0.9444`** (`68/72`) | **`0.9444`** |
| Species Known Rate | `0.0000` | **`0.9861`** | **`0.9861`** |
| Allometry DBH MAE (cm) | `45.23` | `48.90` | `49.35` |
| Neural DBH MAE (cm) | — | **`43.74`** | `43.81` |
| **Fused DBH MAE (cm)** | `45.23` | **`43.88`** | `44.96` |
| **Fused DBH 95% CI Coverage** | **`0.9714`** | `0.9286` | `0.9143` |
| Geometric Crown Eq. Diam. MAE (m) | **`2.88`** | **`2.88`** | `4.47` |
| Neural Crown Eq. Diam. MAE (m) | — | `4.43` | **`4.40`** |
| Tip `P(structure)` / `P(tower)` (`>=65m`) | `0.0215` / `0.0067` | `0.0215` / `0.0067` | `0.0193` / `0.0063` |
| Verified `>=65m` Trees (Rejected) | **`72 / 72` (`0` rej)** | **`72 / 72` (`0` rej)** | **`72 / 72` (`0` rej)** |
| Median CPU Latency per Crop (ms) | **`7,271.9`** | `8,152.1` | `9,172.4` |

---

## 3. Out-of-Sample Track A (`Weiser` Leaf-On European ALS, `n = 45`)

| Metric | `v14` (`SylvaOmni-v2`) | `v15_fp32` (`SylvaOmni-v3` FP32) | `v15_int8` (`SylvaOmni-v3` INT8) |
|---|---:|---:|---:|
| Apex Verified Rate | **`1.0000` (`45/45`)** | **`1.0000` (`45/45`)** | **`1.0000` (`45/45`)** |
| Species Accuracy (`species_acc`) | `0.0000` | `0.4889` | `0.4889` |
| Species Macro-F1 (Conifer / Broadleaf) | `0.0000` (`0.000` / `0.000`) | `0.3757` (`0.6562` / `0.0952`) | `0.3822` (`0.6774` / `0.0870`) |
| Species Known Rate | `0.0000` | `0.8889` | `0.8889` |
| Geometric Crown Median Diam. (m) | `15.13` | `15.13` | `15.56` |
| Neural Crown Median Diam. (m) | — | `9.82` | `9.81` |
| Fused DBH Median (cm) | `130.71` | `115.64` | `118.47` |
| RANSAC Bole Valid Fits | `0` | `0` | `0` |
| Median CPU Latency per Crop (ms) | `8,475.9` | **`8,146.2`** | `8,959.3` |

**Track A Species Gap Diagnostic:** Across `45` European mixed-stand leaf-on ALS trees (`conifer=31`, `broadleaf=14`), conifer precision is moderate (`21/31` conifers predicted `conifer`), whereas `12/14` broadleaves (`AcePse_BR08`, `QuePet_BR06`) shifted to `conifer` when densely foliated crowns dominated unweighted per-tree point pooling (`p_pan >= 0.35`). Inspection confirms zero European leaf-on mixed-species ALS plots existed in the public trait-labeled training split (`treescan10k` and `lautx` are TLS/mixed coniferous; `cherlet` broadleaves are TLS; `forinst_v1` has 26 crops; `bcbt` is PNW giant ALS). Both `v15` ONNX models still preserve **100% (`45/45`)** `v14` apex height verification.

---

## 4. Bundled Offline Demo Scene (`examples/steep_cliff_wui_demo.npz`, Synthetic 32-deg Slope)

| Metric | `v14` (`SylvaOmni-v2`) | `v15_fp32` (`SylvaOmni-v3` FP32) | `v15_int8` (`SylvaOmni-v3` INT8) |
|---|---:|---:|---:|
| Mode Used | `sylva-omni-v2-onnx` | `sylva-omni-v3-onnx` | `sylva-omni-v3-onnx` |
| Verified Trees / Rejected Structures | `3` / `2` | `3` / `2` | `3` / `2` |
| Tallest Height & 95% CI Width (m) | `38.4505` (`5.18`) | `38.4505` (`5.18`) | `38.4681` (`4.89`) |
| Tallest Species Class (`P_con` / `P_bro`) | `unknown` (`0.50` / `0.50`) | `unknown` (`0.5317` / `0.4683`) | `broadleaf` (`0.3971` / `0.6029`) |
| Tallest DBH & 95% CI (cm) | `114.10` `[64.90, 163.30]` (`allometry`) | `93.13` `[37.45, 148.81]` (`allometry+neural_head`) | `94.54` `[20.62, 168.47]` (`allometry+neural_head`) |
| Tallest Crown Eq. Diam. (m) / AGB (kg) | `9.02` / `12,072.0` | `9.02` / `8,122.0` | `9.02` / `10,013.6` |
| CPU Runtime (s) | `10.195` | `9.838` | **`6.927`** |

---

## 5. ONNX Export Parity & INT8 Preservation (`b2_distill_eval.json`)

- `fp32_bytes = 33,942,216` (`32.37 MiB`), `int8_bytes = 10,444,097` (`9.96 MiB`; `15` QDQ `Einsum` tensors; `121` `trait_head` nodes kept FP32)
- Exact static PyTorch-vs-ORT FP32 diff: `max_diff_pt_core = 1.72e-05`, `max_diff_sem10_prob_pt = 1.8e-06`, `max_diff_species_prob_pt = 6.1e-06`, `max_diff_dbh_cm_pt = 0.000732 cm`, `max_diff_crown_diam_m_pt = 0.000124 m`
- C99-packed ORT vs PyTorch agreement: `c99_sem_agree = 1.0000`, `c99_species_agree = 1.0000`, `max_diff_dbh_cm_c99 = 0.1072 cm`, `max_diff_crown_diam_m_c99 = 0.0231 m`
- INT8 vs C99 FP32 agreement: `int8_sem_agree = 0.9738`, `int8_species_agree = 0.9912`, `int8_dbh_rel_diff_pct = 7.42%`
