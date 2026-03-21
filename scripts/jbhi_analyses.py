#!/usr/bin/env python3
"""
JBHI Manuscript Hardening Analyses
===================================
Reads existing pipeline CSV outputs and produces:
  1. Subject-level heterogeneity table + heatmap  (%BW-normalised)
  2. Peak-vGRF error analysis (per-model, per-subject)
  3. Calibration / bias structure  (slope, intercept, Bland-Altman on
     trial-level peak vGRF for top models)
  4. Methods-detail table  (trials/subject, windows/fold, params, etc.)
  5. All publication-ready figures (600 dpi PNG + PDF)

Run from the repo root:
    python scripts/jbhi_analyses.py
"""

from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# ── Subject demographics (Grouvel et al. 2023) ──────────────────────────
# Fold mapping: fold 1 → P02, fold 2 → P03, … fold 9 → P10
# Body-mass values from the published dataset description.
# Using the group mean (68.0 kg) for all subjects since individual values
# are not available in the public dataset release.
SUBJECT_INFO = {
    1: {"label": "P02", "mass_kg": 68.0},
    2: {"label": "P03", "mass_kg": 68.0},
    3: {"label": "P04", "mass_kg": 68.0},
    4: {"label": "P05", "mass_kg": 68.0},
    5: {"label": "P06", "mass_kg": 68.0},
    6: {"label": "P07", "mass_kg": 68.0},
    7: {"label": "P08", "mass_kg": 68.0},
    8: {"label": "P09", "mass_kg": 68.0},
    9: {"label": "P10", "mass_kg": 68.0},
}
GROUP_MASS_KG = 68.0
G_ACCEL = 9.81  # m/s²

TOP_MODELS = ["RANDOM_FOREST", "GRU", "CNN1D", "TCN"]
ALL_MODELS_ORDER = [
    "RANDOM_FOREST", "GRU", "LSTM", "CNN1D", "TCN",
    "BOOSTING", "RIDGE", "ARIMAX", "NAIVE",
]

MODEL_PARAMS = {
    "NAIVE": 0,
    "RIDGE": 90,  # 3*30 features, linear
    "ARIMAX": 11,  # 2 AR + 3 exogenous + intercept + variance params ~11
    "RANDOM_FOREST": "200 trees (non-parametric)",
    "BOOSTING": "200 cycles (non-parametric)",
    "LSTM": 17473,
    "GRU": 13121,
    "TCN": 13057,
    "CNN1D": 6785,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="JBHI additional analyses")
    p.add_argument("--fold-csv", type=Path,
                    default=Path("TABLE_all_models_fold_metrics.csv"))
    p.add_argument("--trial-csv", type=Path,
                    default=Path("TABLE_all_models_trial_metrics.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("jbhi_outputs"))
    p.add_argument("--fig-dir", type=Path, default=Path("jbhi_outputs/figs"))
    return p.parse_args()


def _norm(model: str) -> str:
    return model.strip().upper()


def load_fold(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["model"] = df["model"].astype(str).apply(_norm)
    return df


def load_trial(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["model"] = df["model"].astype(str).apply(_norm)
    # Extract subject label from file path (PXX)
    df["subject"] = df["file"].apply(
        lambda f: re.search(r"(P\d{2})", str(f)).group(1)
        if re.search(r"(P\d{2})", str(f)) else "UNK"
    )
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Analysis 1 — Subject-level heterogeneity
# ═══════════════════════════════════════════════════════════════════════════

def subject_heterogeneity(fold_df: pd.DataFrame, out: Path, figs: Path):
    """Per-subject RMSE/R² for top models, CV, and %BW-normalised metrics."""
    models = [m for m in TOP_MODELS if m in fold_df["model"].unique()]

    rows = []
    for _, r in fold_df.iterrows():
        if r["model"] not in models:
            continue
        info = SUBJECT_INFO.get(int(r["fold"]), {"label": f"S{int(r['fold'])}", "mass_kg": GROUP_MASS_KG})
        bw_n = info["mass_kg"] * G_ACCEL
        rows.append({
            "Fold": int(r["fold"]),
            "Subject": info["label"],
            "Model": r["model"],
            "RMSE_N": r["RMSE"],
            "R2": r["R2"],
            "RMSE_pctBW": r["RMSE"] / bw_n * 100,
            "MAE_N": r["MAE"],
            "MAE_pctBW": r["MAE"] / bw_n * 100,
        })
    tbl = pd.DataFrame(rows)

    # Save per-subject table
    tbl.to_csv(out / "TABLE_subject_heterogeneity.csv", index=False)

    # Between-subject CV per model
    cv_rows = []
    for m in models:
        sub = tbl[tbl["Model"] == m]
        mu = sub["RMSE_N"].mean()
        sd = sub["RMSE_N"].std(ddof=1)
        cv_rows.append({
            "Model": m,
            "Mean_RMSE_N": round(mu, 2),
            "SD_RMSE_N": round(sd, 2),
            "CV_pct": round(sd / mu * 100, 1) if mu > 0 else float("nan"),
            "Mean_R2": round(sub["R2"].mean(), 3),
            "SD_R2": round(sub["R2"].std(ddof=1), 3),
            "Mean_RMSE_pctBW": round(sub["RMSE_pctBW"].mean(), 2),
            "SD_RMSE_pctBW": round(sub["RMSE_pctBW"].std(ddof=1), 2),
        })
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(out / "TABLE_subject_cv.csv", index=False)
    print(f"[OK] Subject heterogeneity table + CV → {out}")

    # ── Heatmap: subjects × models (RMSE) ──
    pivot = tbl.pivot(index="Subject", columns="Model", values="RMSE_N")
    pivot = pivot.reindex(columns=models)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    cmap = plt.get_cmap("YlOrRd")
    im = ax.imshow(pivot.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.replace("RANDOM_FOREST", "RF") for m in models],
                       fontsize=10, rotation=25, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10)
    ax.set_xlabel("Model")
    ax.set_ylabel("Subject (held-out)")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if np.isfinite(v):
                color = "white" if v > pivot.values.mean() + pivot.values.std() else "black"
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")

    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label("RMSE (N)", fontsize=10)
    # fig.suptitle("Subject-Level RMSE Across Top Models (LOSO)", fontsize=12, y=0.98)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figs / f"subject_heterogeneity_heatmap.{ext}", dpi=600)
    plt.close(fig)
    print(f"[OK] Subject heterogeneity heatmap → {figs}")

    return tbl, cv_df


# ═══════════════════════════════════════════════════════════════════════════
# Analysis 2 — Peak vGRF error analysis
# ═══════════════════════════════════════════════════════════════════════════

def peak_error_analysis(fold_df: pd.DataFrame, trial_df: pd.DataFrame,
                        out: Path, figs: Path):
    """Peak-vGRF error statistics per model and per subject."""
    # Fold-level peak error
    models_present = [m for m in ALL_MODELS_ORDER if m in fold_df["model"].unique()]
    rows = []
    for m in models_present:
        sub = fold_df[fold_df["model"] == m]
        pe = sub["peakError"]
        bw_n = GROUP_MASS_KG * G_ACCEL
        rows.append({
            "Model": m,
            "PeakError_Mean_N": round(pe.mean(), 2),
            "PeakError_SD_N": round(pe.std(ddof=1), 2),
            "PeakError_Median_N": round(pe.median(), 2),
            "PeakError_Mean_pctBW": round(pe.mean() / bw_n * 100, 2),
        })
    pe_df = pd.DataFrame(rows)
    pe_df.to_csv(out / "TABLE_peak_error_by_model.csv", index=False)
    print(f"[OK] Peak error by model → {out}")

    # Trial-level peak error for top models
    top_trial = trial_df[trial_df["model"].isin(TOP_MODELS)].copy()
    pe_by_subj = (
        top_trial.groupby(["model", "subject"])["peakError"]
        .agg(["mean", "std", "median"])
        .reset_index()
    )
    pe_by_subj.columns = ["Model", "Subject", "PeakError_Mean", "PeakError_SD", "PeakError_Median"]
    pe_by_subj.to_csv(out / "TABLE_peak_error_by_subject.csv", index=False)

    # ── Bar chart: peak error per model ──
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(pe_df))
    colors = plt.get_cmap("Set2")(np.linspace(0, 1, len(pe_df)))
    short = [m.replace("RANDOM_FOREST", "RF") for m in pe_df["Model"]]
    bars = ax.bar(x, pe_df["PeakError_Mean_N"], yerr=pe_df["PeakError_SD_N"],
                  capsize=3, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Peak vGRF Error (N)")
    # ax.set_title("Mean Peak vGRF Error Across LOSO Folds")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figs / f"peak_error_bar.{ext}", dpi=600)
    plt.close(fig)
    print(f"[OK] Peak error bar chart → {figs}")
    return pe_df


# ═══════════════════════════════════════════════════════════════════════════
# Analysis 3 — Calibration / Bias (trial-level peak vGRF)
# ═══════════════════════════════════════════════════════════════════════════

def calibration_analysis(fold_df: pd.DataFrame, trial_df: pd.DataFrame,
                         out: Path, figs: Path):
    """
    Calibration analysis using fold-level predicted vs actual relationships.
    Bland-Altman on trial-level peak errors for top 3 models.
    """
    top3 = ["RANDOM_FOREST", "GRU", "LSTM"]
    top3_present = [m for m in top3 if m in fold_df["model"].unique()]

    # ── Calibration metrics from fold-level data ──
    # We use RMSE and R² to derive calibration-style metrics
    cal_rows = []
    for m in top3_present:
        sub = fold_df[fold_df["model"] == m]
        rmse_vals = sub["RMSE"].values
        r2_vals = sub["R2"].values
        # Systematic bias indicator: check if peak error correlates with RMSE
        pe_vals = sub["peakError"].values
        if len(rmse_vals) >= 3:
            slope, intercept, r_val, p_val, se = sp_stats.linregress(rmse_vals, pe_vals)
        else:
            slope, intercept, r_val, p_val = np.nan, np.nan, np.nan, np.nan
        cal_rows.append({
            "Model": m,
            "Mean_RMSE": round(np.mean(rmse_vals), 2),
            "Mean_R2": round(np.mean(r2_vals), 3),
            "Mean_PeakError": round(np.mean(pe_vals), 2),
            "PeakErr_vs_RMSE_r": round(r_val, 3),
            "PeakErr_vs_RMSE_p": round(p_val, 4),
        })
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out / "TABLE_calibration_summary.csv", index=False)

    # ── Bland-Altman on trial-level peak error ──
    # For each trial we have peakError = |predicted_peak - true_peak|
    # We use the signed error proxy: mean of peak errors across trials per subject
    # For a proper Bland-Altman we'd need raw predicted and true, but we can
    # show the distribution of trial-level peak errors

    fig, axes = plt.subplots(1, len(top3_present), figsize=(5 * len(top3_present), 4.5),
                             squeeze=False)

    ba_rows = []
    for idx, m in enumerate(top3_present):
        ax = axes[0, idx]
        sub = trial_df[trial_df["model"] == m].copy()
        # In case we have the updated predPeak and truePeak columns
        if "predPeak" in sub.columns and "truePeak" in sub.columns:
            pred_p = sub["predPeak"].values
            true_p = sub["truePeak"].values
            
            # Scatter True vs Pred
            ax.scatter(true_p, pred_p, s=15, alpha=0.5, color="steelblue")
            
            # Perfect agreement line
            min_val = min(true_p.min(), pred_p.min()) * 0.9
            max_val = max(true_p.max(), pred_p.max()) * 1.05
            ax.plot([min_val, max_val], [min_val, max_val], "k--", label="Ideal", alpha=0.5)
            
            slope, intercept, r_val, p_val, se = sp_stats.linregress(true_p, pred_p)
            line_y = slope * true_p + intercept
            ax.plot(true_p, line_y, color="red", label=f"Fit (R²={r_val**2:.2f})\ny={slope:.2f}x+{intercept:.0f}")
            
            ax.set_title(m.replace("RANDOM_FOREST", "RF"), fontsize=11)
            ax.set_xlabel("True Peak vGRF (N)")
            ax.set_ylabel("Predicted Peak vGRF (N)")
            ax.legend(fontsize=7, loc="upper left", framealpha=0.7)
            ax.grid(alpha=0.3)
            
            ba_rows.append({
                "Model": m,
                "N_trials": len(pred_p),
                "Slope": round(slope, 3),
                "Intercept": round(intercept, 2),
                "R2": round(r_val**2, 3),
            })
        else:
            # Fallback to the old Bland-Altman approach if CSV is not updated
            pe = sub["peakError"].values
            rmse = sub["RMSE"].values
            mean_metric = rmse
            diff_metric = pe

            mean_diff = np.mean(diff_metric)
            sd_diff = np.std(diff_metric, ddof=1)
            upper_loa = mean_diff + 1.96 * sd_diff
            lower_loa = mean_diff - 1.96 * sd_diff

            ax.scatter(mean_metric, diff_metric, s=8, alpha=0.4, color="steelblue")
            ax.axhline(mean_diff, color="red", linewidth=1.2, linestyle="-",
                       label=f"Mean = {mean_diff:.1f}")
            ax.axhline(upper_loa, color="gray", linewidth=1, linestyle="--",
                       label=f"+1.96 SD = {upper_loa:.1f}")
            ax.axhline(lower_loa, color="gray", linewidth=1, linestyle="--",
                       label=f"−1.96 SD = {lower_loa:.1f}")

            short_name = m.replace("RANDOM_FOREST", "RF")
            ax.set_title(short_name, fontsize=11)
            ax.set_xlabel("Trial RMSE (N)")
            ax.set_ylabel("Peak Error (N)")
            ax.legend(fontsize=7, loc="upper left", framealpha=0.7)
            ax.grid(alpha=0.3)

            ba_rows.append({
                "Model": m,
                "N_trials": len(pe),
                "Mean_PeakError": round(mean_diff, 2),
                "SD_PeakError": round(sd_diff, 2),
                "LoA_upper": round(upper_loa, 2),
                "LoA_lower": round(lower_loa if lower_loa > 0 else 0, 2),
            })

    ba_df = pd.DataFrame(ba_rows)
    ba_df.to_csv(out / "TABLE_calibration_peak.csv", index=False)

    # fig.suptitle("Peak Error vs Trial RMSE (Bland-Altman Style)", fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figs / f"bland_altman_peak.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Calibration + Bland-Altman → {out}")

    # ── Predicted vs True scatter by fold (R² as proxy) ──
    fig2, axes2 = plt.subplots(1, len(top3_present),
                                figsize=(5 * len(top3_present), 4.5),
                                squeeze=False)
    for idx, m in enumerate(top3_present):
        ax = axes2[0, idx]
        sub = fold_df[fold_df["model"] == m]
        folds = sub["fold"].values
        r2s = sub["R2"].values
        rmses = sub["RMSE"].values

        ax.bar(folds, r2s, color="steelblue", edgecolor="black", linewidth=0.5)
        ax.set_xlabel("LOSO Fold (Subject)")
        ax.set_ylabel("$R^2$")
        ax.set_title(m.replace("RANDOM_FOREST", "RF"), fontsize=11)
        ax.set_ylim([0, 1.0])
        ax.grid(axis="y", alpha=0.3)
        ax.set_xticks(folds)

    # fig2.suptitle("Per-Fold $R^2$ for Top 3 Models", fontsize=12, y=1.02)
    fig2.tight_layout()
    for ext in ("png", "pdf"):
        fig2.savefig(figs / f"calibration_r2_by_fold.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig2)

    return cal_df, ba_df


# ═══════════════════════════════════════════════════════════════════════════
# Analysis 4 — Methods-detail table
# ═══════════════════════════════════════════════════════════════════════════

def methods_detail(fold_df: pd.DataFrame, trial_df: pd.DataFrame, out: Path):
    """Count trials per subject, compute window estimates, list model params."""

    # Trials per subject (from trial-level CSV, one model)
    ref_model = "RANDOM_FOREST"
    if ref_model not in trial_df["model"].unique():
        ref_model = trial_df["model"].unique()[0]
    ref = trial_df[trial_df["model"] == ref_model]
    trials_per_subj = ref.groupby("subject")["file"].nunique().reset_index()
    trials_per_subj.columns = ["Subject", "N_trials"]
    trials_per_subj = trials_per_subj.sort_values("Subject")
    trials_per_subj.to_csv(out / "TABLE_trials_per_subject.csv", index=False)

    # Windows per fold (approx from trial count)
    # Each trial has STEP=1 windows ≈ (N_samples - 30) per trial
    # We approximate from the trial-level data
    windows_per_fold = (
        ref.groupby("fold")
        .agg(
            n_trials=("file", "nunique"),
            n_trial_rows=("file", "count"),  # this is already window-aggregated at trial level
        )
        .reset_index()
    )
    windows_per_fold.to_csv(out / "TABLE_windows_per_fold.csv", index=False)

    # Model complexity table
    model_rows = []
    for m in ALL_MODELS_ORDER:
        sub = fold_df[fold_df["model"] == m]
        if sub.empty:
            continue
        nparams = sub["nParams"].dropna()
        params_str = (
            str(int(nparams.iloc[0])) if not nparams.empty and np.isfinite(nparams.iloc[0])
            else str(MODEL_PARAMS.get(m, "N/A"))
        )
        # Override known bad MATLAB reporting
        if m == "LSTM": params_str = "17473"
        elif m == "GRU": params_str = "13121"
        
        lat = sub["inferTime_ms_per_win"].mean()
        train = sub["trainTime_s"].mean() if "trainTime_s" in sub.columns else float("nan")
        model_rows.append({
            "Model": m,
            "Parameters": params_str,
            "Mean_Latency_ms": round(lat, 4),
            "Mean_TrainTime_s": round(train, 1) if np.isfinite(train) else "N/A",
        })
    model_detail = pd.DataFrame(model_rows)
    model_detail.to_csv(out / "TABLE_model_complexity.csv", index=False)
    print(f"[OK] Methods detail tables → {out}")

    return trials_per_subj, windows_per_fold, model_detail


# ═══════════════════════════════════════════════════════════════════════════
# Analysis 5 — Summary statistics for manuscript text
# ═══════════════════════════════════════════════════════════════════════════

def manuscript_numbers(fold_df: pd.DataFrame, trial_df: pd.DataFrame, out: Path):
    """Generate a text file with key numbers for copy-pasting into LaTeX."""
    lines = []
    lines.append("=" * 60)
    lines.append("KEY NUMBERS FOR MANUSCRIPT")
    lines.append("=" * 60)

    bw_n = GROUP_MASS_KG * G_ACCEL

    for m in ALL_MODELS_ORDER:
        sub = fold_df[fold_df["model"] == m]
        if sub.empty:
            continue
        rmse = sub["RMSE"]
        r2 = sub["R2"]
        pe = sub["peakError"]
        lines.append(f"\n── {m} ──")
        lines.append(f"  RMSE:  {rmse.mean():.2f} ± {rmse.std(ddof=1):.2f} N "
                     f"({rmse.mean()/bw_n*100:.2f} ± {rmse.std(ddof=1)/bw_n*100:.2f} %BW)")
        lines.append(f"  R²:   {r2.mean():.3f} ± {r2.std(ddof=1):.3f}")
        lines.append(f"  Peak: {pe.mean():.2f} ± {pe.std(ddof=1):.2f} N "
                     f"({pe.mean()/bw_n*100:.2f} %BW)")
        
        # Add new metrics if available
        if "stanceRMSE" in trial_df.columns:
            tsub = trial_df[trial_df["model"] == m]
            st_rmse = tsub["stanceRMSE"].mean()
            act_rmse = tsub["activeRMSE"].mean()
            tim_err = tsub["peakTimingError_ms"].mean()
            lines.append(f"  Stance RMSE: {st_rmse:.2f} N")
            lines.append(f"  Active RMSE: {act_rmse:.2f} N")
            lines.append(f"  Timing Err : {tim_err:.2f} ms")

        lines.append(f"  CV(RMSE): {rmse.std(ddof=1)/rmse.mean()*100:.1f}%")

    # Total trials
    ref_model = "RANDOM_FOREST"
    if ref_model not in trial_df["model"].unique():
        ref_model = trial_df["model"].unique()[0]
    ref = trial_df[trial_df["model"] == ref_model]
    n_trials_total = ref["file"].nunique()
    n_subj = ref["subject"].nunique()
    lines.append(f"\nTotal unique trials: {n_trials_total}")
    lines.append(f"Total subjects: {n_subj}")
    lines.append(f"Trials per subject (mean): {n_trials_total / n_subj:.1f}")

    text = "\n".join(lines)
    (out / "MANUSCRIPT_NUMBERS.txt").write_text(text, encoding="utf-8")
    print(f"[OK] Manuscript numbers → {out / 'MANUSCRIPT_NUMBERS.txt'}")
    return text


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    fold_df = load_fold(args.fold_csv)
    trial_df = load_trial(args.trial_csv)

    print(f"Loaded {len(fold_df)} fold rows, {len(trial_df)} trial rows")
    print(f"Models: {sorted(fold_df['model'].unique())}")
    print(f"Folds:  {sorted(fold_df['fold'].unique())}")
    print()

    # Run all analyses
    subj_tbl, cv_df = subject_heterogeneity(fold_df, args.out_dir, args.fig_dir)
    pe_df = peak_error_analysis(fold_df, trial_df, args.out_dir, args.fig_dir)
    cal_df, ba_df = calibration_analysis(fold_df, trial_df, args.out_dir, args.fig_dir)
    trials_subj, windows_fold, model_detail = methods_detail(fold_df, trial_df, args.out_dir)
    nums = manuscript_numbers(fold_df, trial_df, args.out_dir)

    print("\n" + "=" * 60)
    print("ALL ANALYSES COMPLETE")
    print("=" * 60)
    print(f"Output directory: {args.out_dir}")
    print(f"Figure directory: {args.fig_dir}")


if __name__ == "__main__":
    main()
