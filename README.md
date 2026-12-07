# CS221 — SemEval-2026 Task 3 (DimABSA): Track A, Subtask 2 (DimASTE)

Controlled empirical comparison of **End-to-End QLoRA LLM (`Qwen2.5-7B-Instruct`)** vs **Hybrid 2-Stage + Sinkhorn OT Calibration** for English Dimensional Aspect Sentiment Triplet Extraction (**DimASTE**) on `eng-rest` (ACOS / Yelp) and `eng-lap` (ACOS / Amazon Reviews 2023).

## Architecture Overview

1. **Stage 1 — Generative Triplet Span Extraction (`src/03_stage1_train_infer.py` / Kaggle T4 16GB):**
   - `Qwen/Qwen2.5-7B-Instruct` fine-tuned with **4-bit NF4 QLoRA** (`r=16, lora_alpha=32`, completion-only loss) on joint-domain explicit `(Aspect, Opinion)` pairs.
   - **Span Validation & Repair:** case-insensitive & Penn-Treebank whitespace alignment back to exact input substrings, explicit `NULL` filtering on Dev/Test (`0.00% NULL`), and per-sentence `(A, O)` deduplication.
   - Ablations include **Multi-Task Learning** with Category `C` (`stage1_mtl`) and **Self-Consistency Batch Voting (`N=3`)**.
2. **Stage 2 — Continuous Valence–Arousal Regression (`src/04_stage2_deberta.py` / Local RTX 5060 `bf16`):**
   - `microsoft/deberta-v3-base` with **Dual-Marker `[ASP]` + `[OPN]`** special tokens (nearest non-overlapping occurrence disambiguation) and `[CLS] + mean([ASP]) + mean([OPN])` dual MLP heads.
   - Trained with **Gaussian LogSigma Uncertainty-Weighted MSE** (`log_var_v`, `log_var_a` with dedicated `lr_log_var=5e-3`) and `bitsandbytes.optim.AdamW8bit`.
3. **Post-Processing — Sinkhorn Optimal Transport (`src/05_sinkhorn_calib.py`):**
   - Uses `POT` (`ot.sinkhorn` / `ot.bregman.sinkhorn_log`) to transport predicted 2D `(V, A)` distributions toward the Train empirical distribution. Hyperparameters `(target_mode, reg, alpha)` are tuned strictly on `Dev` (`val_tune`) and applied once to `Test` (`eval_heldout`).

---

## Verified Test Results (`eval_heldout`, 1,000 sentences/domain)

Evaluated against untouched `data/raw/*_test_task2.jsonl` with `< 1e-9` parity verified against the official SemEval-2026 scorer (`data/official_eval/metrics_subtask_1_2_3.py`), and `B = 1,000` Paired Bootstrap 95% CI:

| System | `eng-rest cF1` (95% CI) | `eng-lap cF1` (95% CI) | `Exact Pair-F1` (rest / lap) | `Matched VA-RMSE` (rest / lap) |
| :--- | :---: | :---: | :---: | :---: |
| *Official Baseline: Qwen3-14B (QLoRA)* | `0.4483` | `0.3827` | — | — |
| *SemEval-2026 Mean (22 teams)* | `0.5686` | `0.5123` | — | — |
| *Reference (Hybrid 32B): TeamLasse (2026)* | `0.6391` | `0.5513` | — | — |
| **Local Baseline: E2E `Qwen2.5-7B` QLoRA** | `0.6389` `[0.6182, 0.6598]` | `0.5629` `[0.5437, 0.5872]` | `0.6982 / 0.6113` | `1.1742 / 1.0890` |
| **Hybrid Primary Raw (`S1 N=1 + Dual-LogSigma s42`)** | `0.6645` `[0.6452, 0.6852]` | **`0.5781`** `[0.5571, 0.6028]` | **`0.7121 / 0.6240`** | `0.9282 / 1.0108` |
| **Hybrid Primary + Sinkhorn OT (`α*=0.30/0.00`)** | **`0.6663`** `[0.6468, 0.6870]` | **`0.5781`** `[0.5571, 0.6028]` | **`0.7121 / 0.6240`** | **`0.8902` / `1.0108`** |
| *Ablation: `S1(N=3 Voting) + Dual-LogSigma s42`* | `0.6623` `[0.6428, 0.6832]` | **`0.5823`** `[0.5627, 0.6050]` | `0.7098 / 0.6277` | `0.9283 / 0.9920` |
| *Ablation: `S1-MTL(N=1) + Dual-LogSigma s42`* | `0.6549` `[0.6339, 0.6759]` | `0.5392` `[0.5191, 0.5622]` | `0.7023 / 0.5814` | `0.9379 / 1.0007` |

- **Hybrid + Sinkhorn vs Local E2E Baseline (`7B`):** `+0.0274` `cF1` on `eng-rest` (`p = 0.0000`) and `+0.0152` `cF1` on `eng-lap` (`p = 0.0190`).

---

## Repository Structure

```text
CS221_DimABSA/
├── data/
│   ├── official_eval/                # Official SemEval-2026 scorer & sample fixtures
│   └── raw/                          # Official eng-rest & eng-lap Train/Dev/Test JSONLs
├── notebooks/
│   ├── kaggle_day2_e2e_baseline.ipynb
│   ├── kaggle_day3_stage1.ipynb
│   └── kaggle_day3_stage1_mtl.ipynb
└── src/
    ├── 00_check_env.py               # Environment & Blackwell sm_120 CUDA smoke test
    ├── 00_download_data.py           # Download official DimABSA2026 JSONLs & scorer
    ├── 01_eda_and_sample.py          # EDA stats, plots & stratified 50-sample export
    ├── 02_metrics.py                 # Official-parity cF1, Exact/Relaxed Pair-F1, VA-RMSE, Bootstrap CI
    ├── 03_stage1_train_infer.py      # QLoRA LLM (e2e / stage1 / stage1_mtl) + Span Repair + Voting
    ├── 04_stage2_deberta.py          # DeBERTa-v3 Dual-Marker [ASP]/[OPN] + LogSigma MSE regressor
    ├── 04b_run_stage2_day3_ablation.py
    ├── 04c_export_day3_handoff.py
    ├── 05_sinkhorn_calib.py          # Hybrid fusion, Sinkhorn OT calibration, parity & Bootstrap CI
    └── 06_error_and_viz.py           # 4-category error breakdown, modifier perturbation & case studies
```

---

## Reproduction Guide

### 1. Environment & Data Setup
Tested on Python `3.11.15`, PyTorch `2.11.0+cu128`, `transformers 5.22.1`, `peft 0.21.2`, `bitsandbytes 0.50.2`, `POT 0.9.7.post1`:

```powershell
python src/00_check_env.py
python src/00_download_data.py
python src/01_eda_and_sample.py
```

### 2. Stage 1 & E2E Baseline (Kaggle T4 16GB)
Run the self-contained 1-click notebooks in `notebooks/` on Kaggle T4 GPU and extract downloaded archives under `outputs/`:
- `notebooks/kaggle_day2_e2e_baseline.ipynb` -> `outputs/day2_e2e_outputs/`
- `notebooks/kaggle_day3_stage1.ipynb` -> `outputs/day3_stage1_outputs/`
- `notebooks/kaggle_day3_stage1_mtl.ipynb` (optional MTL) -> `outputs/day3_stage1_mtl_outputs/`

### 3. Stage 2 Training & Multi-Seed Ablation (Local RTX 5060 `bf16`)
```powershell
python src/04b_run_stage2_day3_ablation.py
python src/04c_export_day3_handoff.py
```

### 4. Hybrid Fusion, Sinkhorn OT & Day 5 Diagnostics
```powershell
python src/05_sinkhorn_calib.py
python src/06_error_and_viz.py
```
