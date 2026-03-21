# Robust Subject-Independent vGRF Estimation from Wearable Accelerometers

This repository contains MATLAB training/inference pipelines and analysis artifacts for subject-independent estimation of vertical ground reaction force (vGRF) from wearable accelerometry, including accuracy, robustness, and deployment trade-off analysis.

## Repository Layout

- `UNIFIED_TRAIN_COMPARE_MODELS_FULL_NO_BILSTM.m`: End-to-end training, LOSO evaluation, robustness tests, Friedman/Kendall statistics, and final model export.
- `RUN_INFERENCE_COMPARE_ALL_FINALMODELS_v1_OPTION_A.m`: Compare all exported final models on one CSV and export Option-A figure + comparative table.
- `RUN_INFERENCE_FINALMODEL_UNIQUE_v1.m`: Full-model comparison inference script with subplot output.
- `PLOT_STATS_Friedman_Boxplot_Ranks.m`: Fold-level RMSE boxplot and Friedman mean-rank figure generation.
- `GERAR_FIGURA.m`: RMSE vs latency figure generation.
- `scripts/submission_hardening_report.py`: Submission-focused post-hoc statistics, robustness summaries, and publication-ready figures.
- `RUN_SUBMISSION_PACKAGE.ps1`: Convenience wrapper to generate submission artifacts.

## MATLAB Requirements

- MATLAB R2022b+ recommended.
- Toolboxes used in this repo:
  - Deep Learning Toolbox
  - Statistics and Machine Learning Toolbox
  - Econometrics Toolbox (ARIMAX/regARIMA)

## Reproducible Submission Package

Run from repository root:

```powershell
python scripts/submission_hardening_report.py --fold-metrics TABLE_all_models_fold_metrics.csv --robustness TABLE_robustness.csv --out-dir submission_package --fig-dir figs --seed 42 --n-bootstrap 5000
```

Or use:

```powershell
./RUN_SUBMISSION_PACKAGE.ps1
```

Generated outputs:

- `submission_package/SUBMISSION_model_summary.csv`
- `submission_package/SUBMISSION_pairwise_vs_best_rmse.csv`
- `submission_package/SUBMISSION_robustness_summary_by_model.csv`
- `submission_package/SUBMISSION_robustness_summary_by_stress.csv`
- `submission_package/SUBMISSION_rmse_pivot_by_fold.csv`
- `submission_package/SUBMISSION_report.md`
- `figs/submission_pareto_rmse_latency.(png|pdf)`
- `figs/submission_rmse_ci.(png|pdf)`
- `figs/submission_robustness_heatmap_ri.(png|pdf)`

## Notes on Metrics

- `MAPE` in training/inference scripts is computed on active-force regions only, preventing inflated percentage errors caused by near-zero vGRF samples.
- Statistical evidence is provided both as omnibus testing (Friedman + Kendall's W) and pairwise fold-matched Wilcoxon tests with Holm correction.

## Submission Readiness

Use `IEEE_SUBMISSION_CHECKLIST.md` before final upload.
## Lumbar Transfer Prep (MPU6050)

If your target cohort files are mixed raw counts (`acc*_counts`) and already-scaled accelerations (`acc*`), run:

```powershell
python scripts/prepare_mpu6050_lumbar_dataset.py --in-dir data --out-dir data_prepared_lumbar
```

This creates standardized CSVs with unified columns:

- `time_s`
- `accX_g`, `accY_g`, `accZ_g`
- `P6_LS_acc_x/y/z` (lumbar-style aliases)
- `P6_RS_acc_x/y/z` (compatibility aliases for existing inference scripts)

A QC report is also generated at:

- `data_prepared_lumbar/preparation_report.csv`

## One-Click Lumbar Transfer (Parkinson Batch)

After preparing target CSVs (`data_prepared_lumbar`), run in MATLAB:

```matlab
RUN_TRANSFER_LUMBAR_PARKINSON_BATCH_v1
```

The script will prefer models from `RESULTS_UNIFIED_COMPARE_v1_LUMBAR` and
ask for a folder selection if that directory is missing.

Expected outputs are written to:

- `data_prepared_lumbar/TRANSFER_BATCH_RESULTS/TABLE_transfer_file_model_summary.csv`
- `data_prepared_lumbar/TRANSFER_BATCH_RESULTS/TABLE_transfer_model_summary.csv`
- `data_prepared_lumbar/TRANSFER_BATCH_RESULTS/TRANSFER_report.md`
- `data_prepared_lumbar/TRANSFER_BATCH_RESULTS/PREDICTIONS_WIDE/*.csv`

For source-model retraining with lumbar channels, run
`UNIFIED_TRAIN_COMPARE_MODELS_FULL_NO_BILSTM.m` and select `LUMBAR` in the
sensor preset dialog. (Manual override remains available via:)

```matlab
CFG.sensorPreset = 'LUMBAR';
```

## Python-Only LOSO + Transfer (No MATLAB)

If MATLAB is unavailable, run this end-to-end pipeline in terminal:

```powershell
python scripts/run_loso_transfer_python.py --source-dir "data/LOSO TREINO/LOSO TREINO" --target-dir "data_prepared_lumbar" --out-dir "python_transfer_outputs" --sensor lumbar --win-len 30 --step 3 --rf-estimators 200 --boosting-estimators 200
```

For a faster run (CPU-parallel RF + fast boosting with safe fallback):

```bash
python scripts/run_loso_transfer_python.py --source-dir "data/LOSO TREINO/LOSO TREINO" --target-dir "data_prepared_lumbar" --out-dir "python_transfer_outputs_fast" --sensor lumbar --win-len 30 --step 3 --rf-estimators 160 --boosting-estimators 160 --rf-n-jobs -1 --fast-mode
```

Outputs:

- `python_transfer_outputs/TABLE_all_models_fold_metrics_python.csv`
- `python_transfer_outputs/MODELS/FINALMODEL_*.pkl`
- `python_transfer_outputs/TABLE_transfer_file_model_summary_python.csv`
- `python_transfer_outputs/TABLE_transfer_model_summary_python.csv`
- `python_transfer_outputs/TRANSFER_report_python.md`
