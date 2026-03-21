param(
    [string]$FoldMetrics = "TABLE_all_models_fold_metrics.csv",
    [string]$Robustness = "TABLE_robustness.csv",
    [string]$OutDir = "submission_package",
    [string]$FigDir = "figs",
    [int]$Seed = 42,
    [int]$NBootstrap = 5000
)

$ErrorActionPreference = "Stop"

python scripts/submission_hardening_report.py `
    --fold-metrics $FoldMetrics `
    --robustness $Robustness `
    --out-dir $OutDir `
    --fig-dir $FigDir `
    --seed $Seed `
    --n-bootstrap $NBootstrap