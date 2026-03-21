#!/usr/bin/env python3
"""Generate submission-grade analysis artifacts from fold and robustness tables."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


REQUIRED_FOLD_COLS = {
    "fold",
    "model",
    "RMSE",
    "MAE",
    "R2",
    "p95",
    "inferTime_ms_per_win",
}

REQUIRED_ROBUST_COLS = {
    "fold",
    "model",
    "stress",
    "RMSE_base",
    "RMSE_stress",
    "DeltaRMSE",
    "RI",
}


@dataclass
class FriedmanResult:
    n_blocks: int
    n_models: int
    statistic: float
    p_value: float
    kendalls_w: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a submission package with statistical summaries, "
            "pairwise comparisons, and publication-ready figures."
        )
    )
    parser.add_argument(
        "--fold-metrics",
        type=Path,
        default=Path("TABLE_all_models_fold_metrics.csv"),
        help="Path to TABLE_all_models_fold_metrics.csv",
    )
    parser.add_argument(
        "--robustness",
        type=Path,
        default=Path("TABLE_robustness.csv"),
        help="Path to TABLE_robustness.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("submission_package"),
        help="Directory where CSV/MD outputs are saved",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("figs"),
        help="Directory where figures are saved",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap confidence intervals",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=5000,
        help="Number of bootstrap samples for CI estimation",
    )
    return parser.parse_args()


def short_model_name(model: str) -> str:
    return "RF" if model == "RANDOM_FOREST" else model


def check_required_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def normalize_model_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["model"] = out["model"].astype(str).str.strip().str.upper()
    return out


def bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 5000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    x = values[np.isfinite(values)]
    if x.size == 0:
        return math.nan, math.nan
    if x.size == 1:
        return float(x[0]), float(x[0])
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(x, size=x.size, replace=True)
        boot[i] = float(np.mean(sample))
    lower = np.quantile(boot, alpha / 2)
    upper = np.quantile(boot, 1 - alpha / 2)
    return float(lower), float(upper)


def holm_bonferroni(pvals: Iterable[float]) -> list[float]:
    arr = np.asarray(list(pvals), dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)

    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return out.tolist()

    idx = np.where(finite_mask)[0]
    p = arr[finite_mask]
    order = np.argsort(p)
    p_sorted = p[order]

    m = len(p_sorted)
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for i, pv in enumerate(p_sorted):
        adj = (m - i) * pv
        running_max = max(running_max, adj)
        adjusted_sorted[i] = min(1.0, running_max)

    inv_order = np.empty(m, dtype=int)
    inv_order[order] = np.arange(m)
    adjusted = adjusted_sorted[inv_order]
    out[idx] = adjusted
    return out.tolist()


def safe_minmax(series: pd.Series) -> pd.Series:
    x = series.astype(float).copy()
    finite = np.isfinite(x.to_numpy())
    if not finite.any():
        return pd.Series(np.zeros(len(x)), index=x.index, dtype=float)
    mn = float(np.nanmin(x))
    mx = float(np.nanmax(x))
    if abs(mx - mn) < 1e-12:
        return pd.Series(np.zeros(len(x)), index=x.index, dtype=float)
    return (x - mn) / (mx - mn)


def compute_friedman(rmse_pivot: pd.DataFrame) -> FriedmanResult | None:
    complete = rmse_pivot.dropna(axis=0, how="any")
    if complete.shape[0] < 2 or complete.shape[1] < 2:
        return None
    vectors = [complete[col].to_numpy() for col in complete.columns]
    stat, p = friedmanchisquare(*vectors)
    n = complete.shape[0]
    k = complete.shape[1]
    w = float(stat) / (n * (k - 1))
    return FriedmanResult(
        n_blocks=n,
        n_models=k,
        statistic=float(stat),
        p_value=float(p),
        kendalls_w=float(w),
    )


def compute_pairwise_vs_best(rmse_pivot: pd.DataFrame, best_model: str) -> pd.DataFrame:
    rows = []
    base = rmse_pivot[best_model]

    for model in rmse_pivot.columns:
        if model == best_model:
            continue
        paired = pd.concat([base, rmse_pivot[model]], axis=1).dropna()
        paired.columns = [best_model, model]
        if paired.empty:
            rows.append(
                {
                    "best_model": best_model,
                    "competitor_model": model,
                    "n_pairs": 0,
                    "median_delta_rmse_competitor_minus_best": math.nan,
                    "mean_delta_rmse_competitor_minus_best": math.nan,
                    "wins_best": 0,
                    "ties": 0,
                    "losses_best": 0,
                    "rank_biserial_like": math.nan,
                    "wilcoxon_stat": math.nan,
                    "wilcoxon_p": math.nan,
                }
            )
            continue

        diffs = (paired[model] - paired[best_model]).to_numpy(dtype=float)
        finite = np.isfinite(diffs)
        diffs = diffs[finite]

        if diffs.size == 0:
            stat = math.nan
            p = math.nan
        else:
            nz = diffs[diffs != 0]
            if nz.size == 0:
                stat = 0.0
                p = 1.0
            else:
                stat, p = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
                stat = float(stat)
                p = float(p)

        wins_best = int((paired[best_model] < paired[model]).sum())
        ties = int((paired[best_model] == paired[model]).sum())
        losses_best = int((paired[best_model] > paired[model]).sum())

        non_ties = wins_best + losses_best
        if non_ties == 0:
            rbc_like = math.nan
        else:
            rbc_like = (wins_best - losses_best) / non_ties

        rows.append(
            {
                "best_model": best_model,
                "competitor_model": model,
                "n_pairs": int(diffs.size),
                "median_delta_rmse_competitor_minus_best": float(np.median(diffs)),
                "mean_delta_rmse_competitor_minus_best": float(np.mean(diffs)),
                "wins_best": wins_best,
                "ties": ties,
                "losses_best": losses_best,
                "rank_biserial_like": rbc_like,
                "wilcoxon_stat": stat,
                "wilcoxon_p": p,
            }
        )

    out = pd.DataFrame(rows)
    out["wilcoxon_p_holm"] = holm_bonferroni(out["wilcoxon_p"].to_list())
    return out.sort_values(
        by=["wilcoxon_p_holm", "mean_delta_rmse_competitor_minus_best"],
        ascending=[True, False],
        na_position="last",
    ).reset_index(drop=True)


def mark_pareto(summary: pd.DataFrame) -> pd.Series:
    costs = summary[["rmse_mean", "latency_mean_ms"]].to_numpy(dtype=float)
    n = costs.shape[0]
    is_eff = np.ones(n, dtype=bool)
    for i in range(n):
        if not np.isfinite(costs[i]).all():
            is_eff[i] = False
            continue
        for j in range(n):
            if i == j or not np.isfinite(costs[j]).all():
                continue
            if (costs[j][0] <= costs[i][0]) and (costs[j][1] <= costs[i][1]):
                if (costs[j][0] < costs[i][0]) or (costs[j][1] < costs[i][1]):
                    is_eff[i] = False
                    break
    return pd.Series(is_eff, index=summary.index)


def build_model_summary(
    fold_df: pd.DataFrame,
    robustness_df: pd.DataFrame | None,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> pd.DataFrame:
    rows = []
    grp = fold_df.groupby("model", sort=False)
    for model, g in grp:
        rmse = g["RMSE"].to_numpy(dtype=float)
        ci_low, ci_high = bootstrap_mean_ci(rmse, rng=rng, n_boot=n_bootstrap)
        p25 = float(np.nanpercentile(rmse, 25))
        p75 = float(np.nanpercentile(rmse, 75))

        if "nParams" in g:
            nparams_vals = g["nParams"].to_numpy(dtype=float)
            if np.isfinite(nparams_vals).any():
                nparams_median = float(np.nanmedian(nparams_vals))
            else:
                nparams_median = math.nan
        else:
            nparams_median = math.nan

        rows.append(
            {
                "model": model,
                "n_folds": int(g["fold"].nunique()),
                "rmse_mean": float(np.nanmean(g["RMSE"])),
                "rmse_std": float(np.nanstd(g["RMSE"], ddof=1)),
                "rmse_median": float(np.nanmedian(g["RMSE"])),
                "rmse_iqr": p75 - p25,
                "rmse_ci95_low": ci_low,
                "rmse_ci95_high": ci_high,
                "mae_mean": float(np.nanmean(g["MAE"])),
                "r2_mean": float(np.nanmean(g["R2"])),
                "p95_mean": float(np.nanmean(g["p95"])),
                "latency_mean_ms": float(np.nanmean(g["inferTime_ms_per_win"])),
                "latency_std_ms": float(np.nanstd(g["inferTime_ms_per_win"], ddof=1)),
                "train_time_mean_s": float(np.nanmean(g["trainTime_s"]))
                if "trainTime_s" in g
                else math.nan,
                "nparams_median": nparams_median,
            }
        )

    summary = pd.DataFrame(rows).sort_values("rmse_mean", ascending=True).reset_index(
        drop=True
    )
    summary["rank_rmse"] = np.arange(1, len(summary) + 1)
    summary["pareto_efficient"] = mark_pareto(summary)

    if robustness_df is not None and not robustness_df.empty:
        rb = (
            robustness_df.groupby("model", as_index=False)
            .agg(
                robustness_delta_mean=("DeltaRMSE", "mean"),
                robustness_delta_std=("DeltaRMSE", "std"),
                robustness_delta_worst=("DeltaRMSE", "max"),
                robustness_ri_mean=("RI", "mean"),
                robustness_ri_worst=("RI", "max"),
            )
            .reset_index(drop=True)
        )
        summary = summary.merge(rb, how="left", on="model")
        ri_for_norm = summary["robustness_ri_mean"].fillna(summary["robustness_ri_mean"].median())
        summary["score_ri_norm"] = safe_minmax(ri_for_norm)
        summary["deployment_score"] = (
            0.60 * safe_minmax(summary["rmse_mean"])
            + 0.20 * safe_minmax(summary["latency_mean_ms"])
            + 0.20 * summary["score_ri_norm"]
        )
    else:
        summary["deployment_score"] = (
            0.75 * safe_minmax(summary["rmse_mean"])
            + 0.25 * safe_minmax(summary["latency_mean_ms"])
        )

    summary["rank_deployment"] = (
        summary["deployment_score"].rank(method="min", ascending=True).astype(int)
    )
    return summary.sort_values("rank_rmse", ascending=True).reset_index(drop=True)


def build_robustness_summaries(
    robustness_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    by_model = (
        robustness_df.groupby("model", as_index=False)
        .agg(
            n_folds=("fold", "nunique"),
            n_stresses=("stress", "nunique"),
            delta_rmse_mean=("DeltaRMSE", "mean"),
            delta_rmse_std=("DeltaRMSE", "std"),
            delta_rmse_worst=("DeltaRMSE", "max"),
            ri_mean=("RI", "mean"),
            ri_std=("RI", "std"),
            ri_worst=("RI", "max"),
        )
        .sort_values("ri_mean", ascending=True)
        .reset_index(drop=True)
    )

    by_stress = (
        robustness_df.groupby("stress", as_index=False)
        .agg(
            n_models=("model", "nunique"),
            delta_rmse_mean=("DeltaRMSE", "mean"),
            delta_rmse_std=("DeltaRMSE", "std"),
            ri_mean=("RI", "mean"),
            ri_std=("RI", "std"),
        )
        .sort_values("ri_mean", ascending=False)
        .reset_index(drop=True)
    )

    matrix = robustness_df.pivot_table(
        index="model",
        columns="stress",
        values="RI",
        aggfunc="mean",
    )
    return by_model, by_stress, matrix


def plot_pareto(summary: pd.DataFrame, fig_dir: Path) -> tuple[Path, Path]:
    ordered = summary.sort_values("rmse_mean", ascending=True).reset_index(drop=True)
    colors = plt.get_cmap("tab10", len(ordered))

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for i, row in ordered.iterrows():
        ax.scatter(
            row["latency_mean_ms"],
            row["rmse_mean"],
            s=70,
            color=colors(i),
            edgecolors="black",
            linewidths=0.35,
            zorder=3,
        )
        ax.text(
            row["latency_mean_ms"] * 1.01,
            row["rmse_mean"] * 1.002,
            short_model_name(row["model"]),
            fontsize=9,
            va="center",
        )

    pareto = ordered[ordered["pareto_efficient"]].sort_values("latency_mean_ms")
    if len(pareto) >= 2:
        ax.plot(
            pareto["latency_mean_ms"],
            pareto["rmse_mean"],
            linestyle="--",
            linewidth=1.2,
            color="black",
            label="Pareto frontier",
            zorder=2,
        )

    ax.grid(alpha=0.3, linewidth=0.7)
    ax.set_xlabel("Inference latency (ms/window)")
    ax.set_ylabel("RMSE (N)")
    if len(pareto) >= 2:
        ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    png = fig_dir / "submission_pareto_rmse_latency.png"
    pdf = fig_dir / "submission_pareto_rmse_latency.pdf"
    fig.savefig(png, dpi=600)
    fig.savefig(pdf)
    plt.close(fig)
    return png, pdf


def plot_rmse_ci(summary: pd.DataFrame, fig_dir: Path) -> tuple[Path, Path]:
    ordered = summary.sort_values("rmse_mean", ascending=True).reset_index(drop=True)
    y = np.arange(len(ordered))
    x = ordered["rmse_mean"].to_numpy(dtype=float)
    lo = ordered["rmse_ci95_low"].to_numpy(dtype=float)
    hi = ordered["rmse_ci95_high"].to_numpy(dtype=float)
    xerr = np.vstack([x - lo, hi - x])

    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ax.errorbar(
        x,
        y,
        xerr=xerr,
        fmt="o",
        color="#0b5fa5",
        ecolor="#5d8cc0",
        elinewidth=1.4,
        capsize=3,
        markersize=5,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([short_model_name(m) for m in ordered["model"]])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("RMSE (N)")

    fig.tight_layout()
    png = fig_dir / "submission_rmse_ci.png"
    pdf = fig_dir / "submission_rmse_ci.pdf"
    fig.savefig(png, dpi=600)
    fig.savefig(pdf)
    plt.close(fig)
    return png, pdf


def plot_robustness_heatmap(ri_matrix: pd.DataFrame, fig_dir: Path) -> tuple[Path, Path] | None:
    if ri_matrix.empty:
        return None

    matrix = ri_matrix.copy()
    matrix = matrix.sort_index(axis=0).sort_index(axis=1)
    data = matrix.to_numpy(dtype=float)

    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return None

    vlim = np.quantile(np.abs(finite), 0.95)
    vlim = max(vlim, 1e-6)
    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad(color="#d9d9d9")

    fig_w = max(7.2, 1.2 * matrix.shape[1] + 3.0)
    fig_h = max(4.5, 0.45 * matrix.shape[0] + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(
        np.ma.masked_invalid(data),
        cmap=cmap,
        aspect="auto",
        vmin=-vlim,
        vmax=vlim,
    )
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels(matrix.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels([short_model_name(m) for m in matrix.index])
    ax.set_xlabel("Stress condition")
    ax.set_ylabel("Model")

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("RI (DeltaRMSE / RMSE_base)")

    fig.tight_layout()
    png = fig_dir / "submission_robustness_heatmap_ri.png"
    pdf = fig_dir / "submission_robustness_heatmap_ri.pdf"
    fig.savefig(png, dpi=600)
    fig.savefig(pdf)
    plt.close(fig)
    return png, pdf


def write_markdown_report(
    out_file: Path,
    summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    robustness_model: pd.DataFrame | None,
    robustness_stress: pd.DataFrame | None,
    friedman: FriedmanResult | None,
    figure_paths: list[Path],
) -> None:
    best = summary.sort_values("rmse_mean", ascending=True).iloc[0]
    pareto_models = summary[summary["pareto_efficient"]]["model"].tolist()
    sig_count = int((pairwise["wilcoxon_p_holm"] < 0.05).sum()) if not pairwise.empty else 0

    lines: list[str] = []
    lines.append("# Submission Hardening Report")
    lines.append("")
    lines.append(
        f"Generated at: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')} (UTC)"
    )
    lines.append("")
    lines.append("## Core Performance Summary")
    lines.append("")
    lines.append(
        f"- Best mean RMSE model: **{best['model']}** "
        f"({best['rmse_mean']:.2f} N, 95% CI [{best['rmse_ci95_low']:.2f}, {best['rmse_ci95_high']:.2f}], "
        f"latency {best['latency_mean_ms']:.4f} ms/window)."
    )
    lines.append(
        f"- Pareto-efficient models (RMSE vs latency): "
        f"{', '.join(pareto_models) if pareto_models else 'None'}."
    )
    lines.append(
        f"- Pairwise Wilcoxon vs best model with Holm correction: "
        f"{sig_count} significant competitor differences at alpha=0.05."
    )

    if friedman is not None:
        lines.append(
            f"- Friedman omnibus RMSE test: chi2={friedman.statistic:.4f}, "
            f"p={friedman.p_value:.3e}, Kendall W={friedman.kendalls_w:.4f} "
            f"(N={friedman.n_blocks}, k={friedman.n_models})."
        )

    if robustness_model is not None and not robustness_model.empty:
        rb_best = robustness_model.sort_values("ri_mean", ascending=True).iloc[0]
        rb_worst_stress = robustness_stress.sort_values("ri_mean", ascending=False).iloc[0]
        lines.append("")
        lines.append("## Robustness Summary")
        lines.append("")
        lines.append(
            f"- Most robust by mean RI: **{rb_best['model']}** "
            f"(mean RI={rb_best['ri_mean']:.4f}, worst-case RI={rb_best['ri_worst']:.4f})."
        )
        lines.append(
            f"- Most challenging stress condition: **{rb_worst_stress['stress']}** "
            f"(mean RI={rb_worst_stress['ri_mean']:.4f})."
        )

    lines.append("")
    lines.append("## Generated Figures")
    lines.append("")
    for p in figure_paths:
        lines.append(f"- `{p.as_posix()}`")

    lines.append("")
    lines.append("## Files To Cite In Manuscript")
    lines.append("")
    lines.append("- `SUBMISSION_model_summary.csv`")
    lines.append("- `SUBMISSION_pairwise_vs_best_rmse.csv`")
    lines.append("- `SUBMISSION_robustness_summary_by_model.csv`")
    lines.append("- `SUBMISSION_robustness_summary_by_stress.csv`")
    lines.append("- `SUBMISSION_rmse_pivot_by_fold.csv`")
    lines.append("")

    out_file.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    fold_path = args.fold_metrics
    robust_path = args.robustness
    out_dir = args.out_dir
    fig_dir = args.fig_dir

    if not fold_path.exists():
        raise FileNotFoundError(f"Fold metrics file not found: {fold_path}")
    if not robust_path.exists():
        print(f"[WARN] Robustness file not found: {robust_path}. Continuing without it.")
        robust_path = None

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fold_df = pd.read_csv(fold_path)
    check_required_columns(fold_df, REQUIRED_FOLD_COLS, fold_path.name)
    fold_df = normalize_model_column(fold_df)
    fold_df["fold"] = pd.to_numeric(fold_df["fold"], errors="coerce")

    robust_df: pd.DataFrame | None = None
    if robust_path is not None:
        robust_df = pd.read_csv(robust_path)
        check_required_columns(robust_df, REQUIRED_ROBUST_COLS, robust_path.name)
        robust_df = normalize_model_column(robust_df)
        robust_df["fold"] = pd.to_numeric(robust_df["fold"], errors="coerce")

    summary = build_model_summary(
        fold_df=fold_df,
        robustness_df=robust_df,
        rng=rng,
        n_bootstrap=args.n_bootstrap,
    )
    best_model = summary.sort_values("rmse_mean", ascending=True).iloc[0]["model"]

    rmse_pivot = (
        fold_df.pivot_table(index="fold", columns="model", values="RMSE", aggfunc="mean")
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    friedman = compute_friedman(rmse_pivot)
    pairwise = compute_pairwise_vs_best(rmse_pivot, best_model=best_model)

    robustness_model = None
    robustness_stress = None
    ri_matrix = pd.DataFrame()
    if robust_df is not None and not robust_df.empty:
        robustness_model, robustness_stress, ri_matrix = build_robustness_summaries(robust_df)

    figure_paths: list[Path] = []
    figure_paths.extend(plot_pareto(summary, fig_dir))
    figure_paths.extend(plot_rmse_ci(summary, fig_dir))
    heatmap_out = plot_robustness_heatmap(ri_matrix, fig_dir)
    if heatmap_out is not None:
        figure_paths.extend(list(heatmap_out))

    summary_out = out_dir / "SUBMISSION_model_summary.csv"
    pairwise_out = out_dir / "SUBMISSION_pairwise_vs_best_rmse.csv"
    pivot_out = out_dir / "SUBMISSION_rmse_pivot_by_fold.csv"
    report_out = out_dir / "SUBMISSION_report.md"

    summary.to_csv(summary_out, index=False)
    pairwise.to_csv(pairwise_out, index=False)
    rmse_pivot.to_csv(pivot_out, index=True)

    if robustness_model is not None:
        robustness_model.to_csv(
            out_dir / "SUBMISSION_robustness_summary_by_model.csv", index=False
        )
    if robustness_stress is not None:
        robustness_stress.to_csv(
            out_dir / "SUBMISSION_robustness_summary_by_stress.csv", index=False
        )
    if not ri_matrix.empty:
        ri_matrix.to_csv(out_dir / "SUBMISSION_robustness_ri_matrix.csv", index=True)

    write_markdown_report(
        out_file=report_out,
        summary=summary,
        pairwise=pairwise,
        robustness_model=robustness_model,
        robustness_stress=robustness_stress,
        friedman=friedman,
        figure_paths=figure_paths,
    )

    print(f"[OK] Wrote model summary: {summary_out}")
    print(f"[OK] Wrote pairwise table: {pairwise_out}")
    print(f"[OK] Wrote RMSE pivot: {pivot_out}")
    if robustness_model is not None:
        print(
            "[OK] Wrote robustness summaries: "
            f"{out_dir / 'SUBMISSION_robustness_summary_by_model.csv'} and "
            f"{out_dir / 'SUBMISSION_robustness_summary_by_stress.csv'}"
        )
    print(f"[OK] Wrote report: {report_out}")
    print(f"[OK] Generated {len(figure_paths)} figures under {fig_dir}")


if __name__ == "__main__":
    main()
