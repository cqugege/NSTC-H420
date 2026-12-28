# NSTC-H420

Code and de-identified data for **From Global to Local: Nested-Sampling Target Calibration for Railway-Target Image Quality Assessment**.

The repository contains the H420 human-MOS benchmark, nested-sampling teacher features, evaluation scripts, and cross-subdomain transfer results for Nested-Sampling Target Calibration (NSTC).

## Repository layout

```text
NSTC-H420/
├─ code/
│  ├─ run_final.py              # main ladder, ablations, stats; reads packaged data/intermediates
│  ├─ run_domain_transfer.py    # k=1/2/4/8/11 summaries, 12x12 transfer matrices, per-domain reliability
│  └─ lodo_pooled.py            # pooled LODO metrics and paired bootstrap CI
├─ data/
│  ├─ nested_teacher_features_420.csv   # 420 x (patch metadata + 55 NSTC features)
│  ├─ human_mos_aligned_420.csv         # H420 image metadata, rater-adjusted A/B/composite MOS
│  ├─ teacher_horizontal_vertical.csv   # per-teacher whole/target/nested results (Table 1)
│  ├─ per_teacher_estimates.csv         # per-teacher whole/target/nested estimates
│  ├─ all_labels_2816.csv               # teacher-derived labels for the 2,816-image corpus
│  ├─ e3_cv_folds_420.csv               # fixed domain-stratified 5-fold assignments
│  ├─ e6_oof_predictions.csv            # teacher/target-only baseline OOF predictions
│  ├─ e6_comparison_metrics.csv
│  ├─ e2_model_metrics_420.csv
│  ├─ human_ratings/
│  │  ├─ ratings_5level_unique.csv      # de-identified A-group 5-level ratings (5,269)
│  │  ├─ bws_long_unique.csv            # de-identified B-group BWS trials (4,200 trials)
│  │  └─ bg_qc.csv                      # de-identified background-QC judgments (704)
│  └─ domain_transfer/                  # selected-k subsets, LODO, matrices, reliability
├─ results/
│  ├─ final_oof_predictions_420.csv     # NSTC / baseline OOF predictions on H420
│  ├─ main_ladder.csv
│  ├─ main_paired_bootstrap.csv
│  ├─ nstc_ablation.csv
│  ├─ nstc_stratified.csv
│  ├─ calibration.json
│  └─ repeated_cv.json
├─ figures/
│  └─ nested_sampling_3panel.png
├─ requirements.txt
└─ README.md
```

## Data notes

- **H420 human MOS**: 420 railway-target crops from 12 keyword groups; 143 participants; de-identified cleaned ratings are included. Composite MOS and per-image reliability fields are in `human_mos_aligned_420.csv`.
- **Nested teacher features**: 11 frozen whole-image NR-IQA teachers scored the target box (`min`), whole image (`max`), and nested boxes; `nested_teacher_features_420.csv` stores the per-image target, whole, area-slope, residual and `r2` features and the H420 composite MOS.
- **Raw railway images are not redistributed** in this repository; they are available from the corresponding author under the project's data-use agreement. All experimental variables needed to reproduce the reported tables are included in the derived CSVs above.
- Keyword groups are scraping strata, used in the paper as domain proxies; they are not claimed to be validated semantic domains.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+, NumPy, pandas, SciPy and scikit-learn.

## Reproducing the reported experiments

From the repository root:

```bash
python code/run_domain_transfer.py
python code/lodo_pooled.py
```

`run_domain_transfer.py` reads `data/nested_teacher_features_420.csv`, `data/human_mos_aligned_420.csv` and `data/human_ratings/`, and writes the selected-k summaries, 12x12 transfer matrices, LODO fold results and per-domain split-half reliability to `results/domain_transfer/`.

`run_final.py` documents the full main-ladder pipeline. It also expects the raw source CSV files used to build nested features; set `IQA_SOURCE_CSV_DIR` to their directory if you have access to the raw railway corpus:

```bash
set IQA_SOURCE_CSV_DIR=path\to\source_csv   # Windows PowerShell: $env:IQA_SOURCE_CSV_DIR="..."; 
python code/run_final.py
```

The packaged `results/` and `data/domain_transfer/` files are the exact outputs corresponding to the manuscript tables.

## Key results in the manuscript

| Result | File |
|---|---|
| Teacher horizontal/vertical comparison (Table 1) | `data/teacher_horizontal_vertical.csv` |
| Main ladder (Table 2) | `results/main_ladder.csv` |
| Main paired bootstrap CI | `results/main_paired_bootstrap.csv` |
| Robustness / LODO / calibration | `results/main_ladder.csv`, `data/domain_transfer/lodo_12folds.csv`, `results/calibration.json` |
| Selected-k cross-subdomain summaries | `data/domain_transfer/domain_transfer_selected_k_summary.csv` |
| 12x12 transfer matrices | `data/domain_transfer/domain_transfer_matrix_nstc_full.csv`, `domain_transfer_matrix_ridge_target.csv` |
| Per-domain reliability | `data/domain_transfer/domain_reliability.csv` |

## Contact

Corresponding author: Guanghui Huang, Chongqing University, `hgh@cqu.edu.cn`.

## Fine-tuning / few-shot / pilot scripts (v5)

- `code/finetune_baselines/`: fine-tuning scripts for TOPIQ-NR, MUSIQ, NIMA and few-shot/TT-NSD/MTFD/multi-view pilots.
- `results/finetune/`: 5-fold OOF fine-tuned baseline metrics and paired bootstrap (seed 20261222).
- `results/fewshot/`: 10%/25% label-efficiency comparison.
- `results/pilots/`: pilot summaries.
- Model weights must be placed in the local cache; see each script's `_env.py`; pretrained weights are not redistributed.
