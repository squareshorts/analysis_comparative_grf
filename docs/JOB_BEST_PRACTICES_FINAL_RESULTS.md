# Journal of Biomechanics best-practices reanalysis: final results

This document records the corrected reanalysis of the wearable force-estimation benchmark for the Journal of Biomechanics collection on best practices for wearable inertial sensors.

## Provenance corrections

- The analyzed cohort is P02-P10: 9 participants and 80 comfortable-walking trials.
- P01 is excluded because the source dataset reports that insole data were unavailable for that participant.
- Input: right-shank IMU acceleration (`P6_RS_acc_x/y/z`).
- Target: `rightTotalForce_N_`, the synchronized right pressure-insole total-force signal. It is not a force-platform GRF channel.
- The Grouvel et al. synchronized CSV row grid is 100 Hz. Windows are 30 samples (300 ms), with STEP=3 (30 ms).

## Validation-level ablation

Random Forest:

| Validation | RMSE (N) | MAE (N) | R2 |
|---|---:|---:|---:|
| Random-window | 92.80 +/- 4.10 | 60.81 +/- 2.71 | 0.887 +/- 0.009 |
| Trial-disjoint | 102.68 +/- 10.39 | 68.41 +/- 8.01 | 0.862 +/- 0.015 |
| LOSO | 133.93 +/- 43.84 | 96.53 +/- 34.66 | 0.746 +/- 0.107 |

Random-window validation understates unseen-subject LOSO RMSE by 30.7%. Trial-disjoint validation understates it by 23.3%.

## Normalization ablation under LOSO + causal filtering

Random Forest:

- Per-file offline: 133.93 +/- 43.84 N.
- Training-only fixed: 141.39 +/- 32.80 N; paired delta +7.46 N, 95% bootstrap CI [-4.12, 20.68], Wilcoxon p=0.496.
- Causal running: 142.35 +/- 41.58 N; paired delta +8.43 N, 95% bootstrap CI [3.71, 12.81], raw p=0.0195; Holm-adjusted p=0.039.

Thus fixed training-only normalization preserves Random Forest performance within paired uncertainty, while fully running normalization carries a modest 6.3% RMSE penalty.

## Filter-causality ablation under LOSO + training-only normalization

Random Forest:
- causal: 141.39 +/- 32.80 N
- zero-phase: 140.47 +/- 38.45 N
- paired zero-phase minus causal delta: -0.92 N, 95% CI [-8.12, 6.97], p=0.652

Ridge:
- causal: 207.56 +/- 34.33 N
- zero-phase: 184.28 +/- 36.87 N
- paired delta: -23.27 N, 95% CI [-33.37, -13.00], p=0.0078

Filter causality is therefore model dependent: zero-phase filtering provides no clear benefit for Random Forest but materially improves Ridge. Real-time claims should be evaluated using the actual causal implementation.

## Main conclusion

The dominant source of apparent performance inflation is the validation unit, not the Random Forest preprocessing choices. For deployment to unseen users, subject-disjoint evaluation and preprocessing information boundaries should be part of the model specification rather than treated as implementation details.
