# Journal of Biomechanics best-practices reanalysis

## Purpose

This branch separates methodological choices from model-family comparisons for the Journal of Biomechanics call on best practices for wearable inertial sensing.

The primary question is no longer which model wins a benchmark. It is how common evaluation and preprocessing choices alter apparent subject-independent vGRF performance.

## Cohort lock

The historical benchmark analyzed P02-P10 (9 participants, 80 retained walking trials). P01 is not present in the processed benchmark used for the published result tables. The reanalysis therefore defaults to P02-P10 so that all ablations remain directly comparable to the historical benchmark. Do not silently add P01 without documenting why the original benchmark omitted it and rerunning all primary analyses.

## Three isolated ablations

`python scripts/best_practices_ablation.py --source-dir "data/LOSO TREINO/LOSO TREINO" --out-dir results/best_practices`

The script produces three independent analyses using Ridge and Random Forest as representative linear/nonlinear models.

### A. Validation protocol

Historical causal filtering and per-file normalization are held fixed while the split changes:

- `random_window`: deliberately optimistic control; overlapping/correlated windows can cross train/test boundaries.
- `trial_disjoint`: complete trials are held out, but the same participants can occur in train and test.
- `LOSO`: entire participants are held out; this is the subject-independent primary protocol.

### B. Normalization

LOSO and causal filtering are held fixed while normalization changes:

- `per_file`: historical offline baseline; statistics use the entire recording, including future samples in the test recording.
- `train_global`: mean/SD are estimated only from training-participant samples and then frozen for test inference.
- `causal_running`: EWMA normalization uses only samples available up to the current time.

The pre-existing real-data normalization ablation reported, at STEP=3:

| Model | Strategy | RMSE (N) | R2 |
|---|---|---:|---:|
| Random Forest | per-file | 133.28 +/- 44.85 | 0.743 +/- 0.132 |
| Random Forest | train-global | 140.66 +/- 35.61 | 0.716 +/- 0.118 |
| Random Forest | causal-running | 142.10 +/- 45.99 | 0.691 +/- 0.218 |
| Ridge | per-file | 202.51 +/- 47.98 | 0.399 +/- 0.310 |
| Ridge | train-global | 204.71 +/- 34.39 | 0.398 +/- 0.185 |
| Ridge | causal-running | 209.09 +/- 44.31 | 0.370 +/- 0.249 |

These values are retained as prior verified results; the consolidated script should reproduce them when run on the same processed CSV inputs.

### C. Filtering causality

LOSO and train-only global normalization are held fixed while filtering changes:

- `causal`: fourth-order 10-Hz Butterworth implemented with `lfilter`.
- `zero_phase`: fourth-order 10-Hz Butterworth implemented with `filtfilt`; this is an offline upper-bound control and must not be described as real-time compatible.

## Outputs

The script writes:

- `experiment_manifest.json` with cohort, parameters, trial counts, and SHA-256 hashes of every input CSV;
- fold-level and summary CSVs for validation, normalization, and filtering;
- paired RMSE comparisons for normalization and filtering with bootstrap 95% CIs and Wilcoxon signed-rank p-values.

## Reporting rules

1. Do not use MAPE as a primary metric because vGRF contains near-zero swing-phase values.
2. Keep the nine-model historical benchmark as context/secondary analysis; use RF and Ridge for the methodological ablations.
3. Treat per-file z-scoring as offline full-recording normalization, not training-only normalization.
4. Treat `filtfilt` as a noncausal offline control only.
5. Do not call per-file z-scoring label leakage; it is test-recording/future-sample access.
6. Keep perturbation robustness secondary in the best-practices paper. The key claim should concern validation, preprocessing, and deployment-valid inference.
7. Do not claim that P01 was 'reserved for external validation' unless this is documented by the original analysis record.

## Manuscript direction

Recommended working title:

**Subject-independent vGRF estimation from wearable accelerometry: how validation, normalization, and signal causality alter apparent performance**

Recommended central claim:

> Evaluation choices that appear innocuous can materially alter reported wearable-biomechanics accuracy. Subject-disjoint validation and deployment-compatible preprocessing should therefore be treated as part of the model specification, not as implementation details.
