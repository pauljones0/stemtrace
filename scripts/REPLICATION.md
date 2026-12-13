# Reproducing `SylvaOmni-v2` (`v14`) End-to-End (`$141.52 USD` Total)

All Phase 10 (`v14`) weights (`SylvaOmni-v2 Base`, `SylvaOmni SSL Encoder`, `CliffAdapterV14`, `SplineFlowMatcherV14`, distilled `SylvaOmni-Lite` FP32 & QDQ INT8 ONNX, and `normalized_cqr_v14.json`) are published under the **MIT License** on GitHub Release `v2.0.0` so you do not need to retrain from scratch unless you want to modify architectures or train on your own LiDAR holdings.

> **100% Commercial-Safe Provenance:** Every script in this directory strictly enforces the permissive SPDX allowlist (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `Public-Domain`, `OGL-BC`, `Etalab-2.0`). `CC-BY-NC*` (`facebook/sonata`, `Pointcept/Utonia`, `ForestSemantic`), `GPL-3.0` (`FOR-instanceV2_train`, `ForestFormer3D`, `SegmentAnyTree`), and `AGPL-3.0` (`NIBIO_MLS`) sources are explicitly blocked in `prepare_omni_v14_corpus.py`. Note that `prepare_omni_v14_corpus.py` and `benchmark_phase10_v14.py` assume pre-staged Zenodo/USGS/IGN/OGL-BC downloads and local benchmark ROI archives if run from raw Step 0.

---

## 1. Environment & Credentials

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[onnx]"
pip install torch huggingface_hub hf_transfer openai modal laspy lazrs

export HF_TOKEN="<your-huggingface-write-token>"
export HF_V14_REPO="<your-hf-username>/sylva-omni-v14"
export NEBIUS_API_KEY="<your-nebius-token-factory-key>"   # Only for Stage 0 VLM structure curation
```

Never commit or echo tokens inside tracked files or HF Job commands.

---

## 2. Five-Stage Training & Distillation Pipeline

| Stage | Script | Compute Hardware | Verified Runtime / Spend | Output |
|---|---|---|---:|---|
| **0A. License Audit & Public Shards** | `prepare_omni_v14_corpus.py`, `modal_prep_v14.py` (`--mode build_all`) | Modal CPU (`8–16 cores`) | `$4.46` | `37,165` spatial-isolated SSL tiles (`>=5.09 km` from Track B/C), `9` permissive labeled forestry sources (`13`/32 overlapping `FOR-instance v1` plots removed), `200` Fake-Tree torture scenes, `2,400` isometric thumbnails |
| **0B. VLM Structure Curation** | `nebius_vlm_curator_v14.py`, `modal_prep_v14.py` (`--mode merge_vlm`) | Nebius `google/gemma-3-27b-it` | `$0.47` (`2,400/2,400`) | Audited urban/forestry tiles (`has_truck=318, car=419, tower_or_mast=567, powerline=530, building=386`) |
| **1A. Dual-Res Clean-Room SSL** | `modal_sylva_omni_ssl_v14.py` | Modal `H100` (`4` epochs, `v0=0.05m`) | `$17.87` | `sylva_omni_ssl_encoder_v14.pt` (`Pointcept/PTv3` MIT warm-start `99.96%` backbone match) |
| **1B. Ephemeral Clean-Room Gates** | `modal_sylva_omni_ssl_v14.py`, `hf_gate1b_dales_v14.py` | Modal `H100` + HF `a100-large` | `$0.86` (Gate 1A + 1B) | Confirms `+0.0336` SSL val gain (`struct9=0.3543`) and ephemeral frozen linear probe (`OA=95.14%` on `DALES-2`, zero data retained) |
| **2. 10-Class + Panoptic Training** | `hf_train_panoptic_v14.py` | HF Jobs `H200` (`~12.1 hrs` total main + polish) | `$60.45` (`$42.96 + $17.49`) | `sylva_omni_base_v14.pt` (`48.69M` params; `DetF1@50=0.5688` zero-shot on `FOR-instanceV2_test`) |
| **2B. Ephemeral Bakeoffs & `DALES-2`** | `hf_eval_bakeoffs_v14.py`, `hf_dales2_ephemeral_ft_v14.py` | HF `a100-large` + ephemeral `H200` | `$41.91` (`$1.36` bakeoffs + `$40.55` FT runs 1 & 2) | Zero-shot `FOR-instanceV2_test`, `200`-scene Fake-Tree (`0.61%`), zero-retention `DALES-2` (`OA=97.66%, mIoU=0.7078`) |
| **3. CliffAdapter, Flow & Mondrian CQR** | `modal_cliff_adapter_and_flow_v14.py` | Modal `H100` (`14` ep adapter + `50` ep flow) | `$4.84` (incl. dev retries) | `cliff_adapter_v14.pt` (`104k` params), `spline_flow_v14.pt`, `normalized_cqr_v14.json` (`1,110` OOF cal trees) |
| **4. CPU ONNX Distillation + INT8** | `modal_distill_v14.py` | Modal `H100` (`12` epochs + ORT static QDQ) | `$7.23` | `sylva_omni_lite_v14.onnx` (`31.15 MiB`, `3.34e-05` parity) & `sylva_omni_lite_v14_int8.onnx` (`9.66 MiB`, `98.2%` agree) |

Exact verified spend across all runs (including aborted dev retries): **`$141.5206 USD`** (`Modal $38.1074`, `HF Jobs $102.9433`, `Nebius $0.4699`; see `docs/compute_cost_ledger_v14.json`).

---

## 3. Command Walkthrough

```bash
# Stage 0: Build permissive corpus shards & 2,400 VLM thumbnails, then curate with Gemma-3-27B
python scripts/prepare_omni_v14_corpus.py
python scripts/modal_prep_v14.py --mode build_all
python scripts/nebius_vlm_curator_v14.py --max-items 2400
python scripts/modal_prep_v14.py --mode merge_vlm

# Stage 1: Clean-room v0=0.05m Sonata/Utonia SSL pretraining + Gate 1A/1B
python scripts/modal_sylva_omni_ssl_v14.py --mode all --epochs 4
python scripts/hf_gate1b_dales_v14.py

# Stage 2: 10-class + true 3D panoptic training (H200) & clean-room zero-shot bakeoffs
python scripts/hf_train_panoptic_v14.py --repo-id "$HF_V14_REPO"
python scripts/hf_eval_bakeoffs_v14.py --repo-id "$HF_V14_REPO"

# Stage 3: CliffAdapterV14 + SplineFlowMatcherV14 + 6-stratum Mondrian CQR
python scripts/modal_cliff_adapter_and_flow_v14.py --cliff-epochs 14 --flow-epochs 50

# Stage 4: Distill to 31.15 MiB FP32 + 9.66 MiB INT8 ONNX & run unit tests
python scripts/modal_distill_v14.py --epochs 12
python -m unittest discover -s stemtrace/tests -v
```

### Running Stage 1–2 on Academic H100 Slurm Clusters (e.g., Digital Research Alliance of Canada)
Because `hf_train_panoptic_v14.py` and `modal_sylva_omni_ssl_v14.py` use standard PyTorch + pure-PyTorch `torch.eigh` / sparse 3D conv ops (no custom NVCC extensions needed beyond `torch` + `scipy` + `laspy` once pre-tokenized or streamed via `/project`), Stage 1–2 can be run directly on academic Slurm H100 clusters (`Fir`, `Nibi`, `Rorqual`, `Trillium`) by pre-staging the permissive Zenodo/USGS/IGN/OGL-BC dataset shards on login nodes before submitting compute jobs.

---

## 4. `v3.0.0` Incremental Stage (`SylvaOmni-v3`, `+$10.40 USD` / `$151.92 USD` Cumulative)

`v3.0.0` keeps the clean-room `v14-Lite` 10-class core bit-exact (`core_sha256 = 4b563f31d82493970697f7ddccc12c67a068754881c0eb20c8268f2882a996f7`) and trains only trait estimation (`species`, `dbh`, `crown`) on public trait-labeled forestry crops (`treescan10k`, `forinst_v1`, `lautx`, `cherlet_tls`) plus isolated BCBT trait crops (`156` train / `60` val, `zero_eval_leakage_verified = true`).

| Stage | Script | Hardware | Verified Spend | Output |
|---|---|---|---:|---|
| **5A. `v15` Teacher Training** | `scripts/hf_train_v15_teacher.py` | HF Jobs `a100-large` | `$4.36` (`$4.51` w/ initial retry) | `sylva_omni_base_v15.pt` (`186.1 MiB`; `omni_val` `0.8965` F1, `bcbt_val` `0.9023` F1) |
| **5B. 3-View Cached Frozen-Core Distillation & INT8 QDQ** | `scripts/hf_distill_v15_lite.py` | HF Jobs `l40sx1` (final run) | `$0.18` final (`$5.89` across all distill iterations/dev runs) | `sylva_omni_lite_v15.onnx` (`32.37 MiB`), `sylva_omni_lite_v15_int8.onnx` (`9.96 MiB`, 121 `trait_head` nodes kept FP32) |

Exact verified `v3.0.0` incremental spend across all Hugging Face Jobs (including dev iterations and failed parity checks): **`$10.3970 USD`**, bringing cumulative `v2.0.0 + v3.0.0` spend to **`$151.9176 USD`** (see [`docs/compute_cost_ledger_v15.json`](../docs/compute_cost_ledger_v15.json)).

```bash
export HF_V15_REPO="<your-hf-username>/sylva-omni-v14-private"

# Train v15 teacher on A100 (updates docs/output ledger safely via budget guard)
python scripts/hf_launch_v15.py --job teacher --flavor a100-large --timeout 2h --max-usd 4.60

# Distill geometry-only MultiScaleTraitHeadV15 + FP32/INT8 ONNX export on L40S
python scripts/hf_launch_v15.py --job distill --flavor l40sx1 --timeout 12m --max-usd 0.28

# Verify v15 unit & e2e suites
python -m unittest -v stemtrace.tests.test_v15_core
python -m unittest -v stemtrace.tests.test_v15_e2e
```

