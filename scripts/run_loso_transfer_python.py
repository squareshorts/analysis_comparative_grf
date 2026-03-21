#!/usr/bin/env python3
"""MATLAB-free lumbar LOSO training + transfer inference pipeline."""

from __future__ import annotations

import argparse
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge


TIME_CANDIDATES = ["x_Time", "time_s", "time", "Time", "timestamp", "Timestamp", "t"]
TARGET_CANDIDATES = ["rightTotalForce_N_", "rightTotalForce_N", "rightTotalForce", "vGRF", "vgrf", "GRFz", "Fz"]

SENSOR_CANDIDATES = {
    "lumbar": {
        "x": ["P6_LS_acc_x", "P6_RS_acc_x", "accX_g", "accX", "accX_counts"],
        "y": ["P6_LS_acc_y", "P6_RS_acc_y", "accY_g", "accY", "accY_counts"],
        "z": ["P6_LS_acc_z", "P6_RS_acc_z", "accZ_g", "accZ", "accZ_counts"],
    },
    "tibial": {
        "x": ["P6_RS_acc_x", "P6_LS_acc_x", "accX_g", "accX", "accX_counts"],
        "y": ["P6_RS_acc_y", "P6_LS_acc_y", "accY_g", "accY", "accY_counts"],
        "z": ["P6_RS_acc_z", "P6_LS_acc_z", "accZ_g", "accZ", "accZ_counts"],
    },
}


@dataclass
class PreparedSignal:
    X: np.ndarray
    y: np.ndarray | None
    t_end: np.ndarray
    fs: float
    col_x: str
    col_y: str
    col_z: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LOSO lumbar models and run transfer inference without MATLAB")
    p.add_argument("--source-dir", type=Path, default=Path("data/LOSO TREINO/LOSO TREINO"))
    p.add_argument("--target-dir", type=Path, default=Path("data_prepared_lumbar"))
    p.add_argument("--out-dir", type=Path, default=Path("python_transfer_outputs"))
    p.add_argument("--sensor", type=str, default="lumbar", choices=["lumbar", "tibial"])
    p.add_argument("--win-len", type=int, default=30)
    p.add_argument("--step", type=int, default=3)
    p.add_argument("--cutoff-hz", type=float, default=10.0)
    p.add_argument("--filter-order", type=int, default=4)
    p.add_argument("--fs-fallback", type=float, default=100.0)
    p.add_argument("--lsb-per-g", type=float, default=16384.0)
    p.add_argument("--count-threshold", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-source-files", type=int, default=0, help="0 means all files")
    p.add_argument("--max-target-files", type=int, default=0, help="0 means all files")
    p.add_argument("--rf-estimators", type=int, default=200)
    p.add_argument("--boosting-estimators", type=int, default=200)
    p.add_argument("--rf-n-jobs", type=int, default=1, help="Random Forest parallel workers (-1 = all cores)")
    p.add_argument("--fast-mode", action="store_true", help="Use faster boosting backend (HistGradientBoostingRegressor)")
    return p.parse_args()


def resolve_first(cols: list[str], candidates: list[str]) -> str | None:
    cset = set(cols)
    for c in candidates:
        if c in cset:
            return c
    return None


def parse_subject_id(file_name: str) -> str:
    m = re.search(r"(P\d{2})", file_name)
    if m:
        return m.group(1)
    m2 = re.search(r"(\d+)", file_name)
    if m2:
        return f"S{m2.group(1)}"
    return f"SUBJ_{Path(file_name).stem}"


def to_g(raw: np.ndarray, col_name: str, lsb_per_g: float, count_threshold: float) -> np.ndarray:
    is_count = col_name.lower().endswith("_counts")
    if is_count:
        return raw / lsb_per_g
    if np.nanmax(np.abs(raw)) > count_threshold:
        # Guard against accidental count-like raw streams.
        return raw / lsb_per_g
    return raw


def estimate_fs(t: np.ndarray, fs_fallback: float) -> float:
    if t.size < 5:
        return fs_fallback
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size < 5:
        return fs_fallback
    return float(1.0 / np.median(dt))


def safe_z(x: np.ndarray) -> np.ndarray:
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd < 1e-12:
        return x - mu
    return (x - mu) / sd


def preprocess_axes(ax: np.ndarray, ay: np.ndarray, az: np.ndarray, fs: float, cutoff_hz: float, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if fs <= 2 * cutoff_hz:
        raise ValueError(f"fs={fs:.3f} too low for cutoff={cutoff_hz:.3f}")
    b, a = butter(order, cutoff_hz / (fs / 2), btype="low")
    axf = lfilter(b, a, ax)
    ayf = lfilter(b, a, ay)
    azf = lfilter(b, a, az)
    return safe_z(axf), safe_z(ayf), safe_z(azf)


def window_signal(acc: np.ndarray, y: np.ndarray | None, t: np.ndarray, win_len: int, step: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    n = acc.shape[0]
    last_start = n - win_len
    if last_start < 1:
        return np.empty((0, acc.shape[1] * win_len), dtype=float), None if y is None else np.empty((0,), dtype=float), np.empty((0,), dtype=float)

    starts = np.arange(0, last_start, step, dtype=int)
    X = np.empty((starts.size, acc.shape[1] * win_len), dtype=float)
    y_out = None if y is None else np.empty((starts.size,), dtype=float)
    t_end = np.empty((starts.size,), dtype=float)

    for i, st in enumerate(starts):
        en = st + win_len
        w = acc[st:en, :]
        X[i, :] = w.T.reshape(-1)
        idx_end = en - 1
        t_end[i] = t[idx_end]
        if y is not None:
            y_out[i] = y[idx_end]

    return X, y_out, t_end


def prepare_file(df: pd.DataFrame, sensor: str, win_len: int, step: int, cutoff_hz: float, filter_order: int, fs_fallback: float, lsb_per_g: float, count_threshold: float, require_target: bool) -> PreparedSignal:
    cols = list(df.columns)
    cands = SENSOR_CANDIDATES[sensor]

    col_x = resolve_first(cols, cands["x"])
    col_y = resolve_first(cols, cands["y"])
    col_z = resolve_first(cols, cands["z"])
    if col_x is None or col_y is None or col_z is None:
        raise ValueError(f"missing acc cols: x={col_x}, y={col_y}, z={col_z}")

    t_col = resolve_first(cols, TIME_CANDIDATES)
    target_col = resolve_first(cols, TARGET_CANDIDATES)
    if require_target and target_col is None:
        raise ValueError("missing target vGRF column")

    ax = pd.to_numeric(df[col_x], errors="coerce").to_numpy(dtype=float)
    ay = pd.to_numeric(df[col_y], errors="coerce").to_numpy(dtype=float)
    az = pd.to_numeric(df[col_z], errors="coerce").to_numpy(dtype=float)

    ax = to_g(ax, col_x, lsb_per_g, count_threshold)
    ay = to_g(ay, col_y, lsb_per_g, count_threshold)
    az = to_g(az, col_z, lsb_per_g, count_threshold)

    if t_col is not None:
        t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)
    else:
        n0 = min(ax.size, ay.size, az.size)
        t = np.arange(n0, dtype=float) / fs_fallback

    if target_col is not None:
        yt = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=float)
        n = min(ax.size, ay.size, az.size, t.size, yt.size)
        y = yt[:n]
    else:
        n = min(ax.size, ay.size, az.size, t.size)
        y = None

    ax, ay, az, t = ax[:n], ay[:n], az[:n], t[:n]
    if y is not None:
        y = y[:n]

    fs = estimate_fs(t, fs_fallback)
    axf, ayf, azf = preprocess_axes(ax, ay, az, fs, cutoff_hz, filter_order)
    acc = np.column_stack([axf, ayf, azf])

    X, yw, t_end = window_signal(acc, y, t, win_len, step)
    return PreparedSignal(X=X, y=yw, t_end=t_end, fs=fs, col_x=col_x, col_y=col_y, col_z=col_z)


def metric_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    e = y_pred - y_true
    rmse = float(np.sqrt(np.nanmean(e**2)))
    mae = float(np.nanmean(np.abs(e)))
    den = float(np.nansum((y_true - np.nanmean(y_true)) ** 2))
    num = float(np.nansum(e**2))
    r2 = float("nan") if den < 1e-12 else float(1.0 - num / den)
    thr = max(1e-3, 0.05 * float(np.nanpercentile(np.abs(y_true), 95)))
    mask = np.abs(y_true) >= thr
    mape = float(np.nanmean(np.abs(e[mask]) / np.abs(y_true[mask])) * 100.0) if np.any(mask) else float("nan")
    p95 = float(np.nanpercentile(np.abs(e), 95))
    i_t = int(np.nanargmax(y_true))
    i_p = int(np.nanargmax(y_pred))
    peak_error = float(np.abs(y_pred[i_p] - y_true[i_t]))
    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "MAPE": mape,
        "p95": p95,
        "peakError": peak_error,
    }


def build_models(args: argparse.Namespace) -> dict[str, object]:
    boosting = (
        HistGradientBoostingRegressor(
            random_state=args.seed,
            max_iter=args.boosting_estimators,
            learning_rate=0.05,
            max_depth=3,
        )
        if args.fast_mode
        else GradientBoostingRegressor(
            random_state=args.seed,
            n_estimators=args.boosting_estimators,
            learning_rate=0.05,
            max_depth=3,
        )
    )
    return {
        "RIDGE": Ridge(alpha=1.0),
        "RANDOM_FOREST": RandomForestRegressor(
            n_estimators=args.rf_estimators,
            random_state=args.seed,
            n_jobs=args.rf_n_jobs,
        ),
        "BOOSTING": boosting,
    }


def safe_fit(model_obj: object, X: np.ndarray, y: np.ndarray) -> object:
    try:
        model_obj.fit(X, y)
        return model_obj
    except PermissionError:
        if isinstance(model_obj, HistGradientBoostingRegressor):
            fallback = GradientBoostingRegressor(
                random_state=model_obj.random_state,
                n_estimators=int(model_obj.max_iter),
                learning_rate=model_obj.learning_rate,
                max_depth=model_obj.max_depth,
            )
            fallback.fit(X, y)
            return fallback
        if hasattr(model_obj, "set_params") and hasattr(model_obj, "n_jobs"):
            model_obj.set_params(n_jobs=1)
            model_obj.fit(X, y)
            return model_obj
        raise


def train_loso(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, dict], dict]:
    source_files = sorted(args.source_dir.glob("*.csv"))
    if args.max_source_files > 0:
        source_files = source_files[: args.max_source_files]
    if not source_files:
        raise FileNotFoundError(f"No source CSVs found in {args.source_dir}")

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    subj_parts: list[np.ndarray] = []
    file_parts: list[np.ndarray] = []

    skipped = 0
    for f in source_files:
        df = pd.read_csv(f)
        try:
            P = prepare_file(
                df,
                sensor=args.sensor,
                win_len=args.win_len,
                step=args.step,
                cutoff_hz=args.cutoff_hz,
                filter_order=args.filter_order,
                fs_fallback=args.fs_fallback,
                lsb_per_g=args.lsb_per_g,
                count_threshold=args.count_threshold,
                require_target=True,
            )
        except Exception:
            skipped += 1
            continue

        if P.X.shape[0] == 0:
            skipped += 1
            continue

        subj = parse_subject_id(f.name)
        X_parts.append(P.X)
        y_parts.append(P.y)
        subj_parts.append(np.full(P.X.shape[0], subj, dtype=object))
        file_parts.append(np.full(P.X.shape[0], f.name, dtype=object))

    if not X_parts:
        raise RuntimeError("No valid source windows were generated.")

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    subjects = np.concatenate(subj_parts)
    files = np.concatenate(file_parts)

    unique_subjects = np.unique(subjects)
    if unique_subjects.size < 2:
        raise RuntimeError(
            f"LOSO requires at least 2 subjects; found {unique_subjects.size}"
        )
    rows = []

    for fold_idx, held_subj in enumerate(unique_subjects, start=1):
        tr = subjects != held_subj
        te = subjects == held_subj

        if not np.any(tr) or not np.any(te):
            continue

        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]

        mu = float(np.nanmean(ytr))
        sd = float(np.nanstd(ytr))
        if not np.isfinite(sd) or sd < 1e-12:
            sd = 1.0
        ytrn = (ytr - mu) / sd

        for model_name, model_obj in build_models(args).items():
            t0 = time.perf_counter()
            model_obj = safe_fit(model_obj, Xtr, ytrn)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            ypn = model_obj.predict(Xte)
            infer_time = time.perf_counter() - t1
            yp = ypn * sd + mu

            M = metric_block(yte, yp)
            rows.append(
                {
                    **M,
                    "fold": fold_idx,
                    "heldout_subject": held_subj,
                    "model": model_name,
                    "trainTime_s": train_time,
                    "inferTime_ms_per_win": (infer_time / max(len(yte), 1)) * 1000.0,
                }
            )

    fold_df = pd.DataFrame(rows)

    # Train final models on all source data.
    mu_all = float(np.nanmean(y))
    sd_all = float(np.nanstd(y))
    if not np.isfinite(sd_all) or sd_all < 1e-12:
        sd_all = 1.0
    yn_all = (y - mu_all) / sd_all

    final_models: dict[str, dict] = {}
    for model_name, model_obj in build_models(args).items():
        model_obj = safe_fit(model_obj, X, yn_all)
        final_models[model_name] = {
            "model": model_obj,
            "muY": mu_all,
            "sdY": sd_all,
            "sensor": args.sensor,
            "win_len": args.win_len,
            "step": args.step,
            "cutoff_hz": args.cutoff_hz,
            "filter_order": args.filter_order,
            "fs_fallback": args.fs_fallback,
            "lsb_per_g": args.lsb_per_g,
            "count_threshold": args.count_threshold,
        }

    dataset_info = {
        "n_source_files": len(source_files),
        "n_skipped_source_files": skipped,
        "n_source_windows": int(X.shape[0]),
        "n_subjects": int(unique_subjects.size),
        "subjects": unique_subjects.tolist(),
    }
    return fold_df, final_models, dataset_info


def run_transfer(args: argparse.Namespace, final_models: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_files = sorted(args.target_dir.glob("*.csv"))
    if args.max_target_files > 0:
        target_files = target_files[: args.max_target_files]
    if not target_files:
        raise FileNotFoundError(f"No target CSVs found in {args.target_dir}")

    target_files = [f for f in target_files if f.name.lower() not in {"preparation_report.csv"}]
    if not target_files:
        raise RuntimeError("Target folder only contains non-signal CSV files")

    rows = []

    pred_dir = args.out_dir / "PREDICTIONS_WIDE"
    pred_dir.mkdir(parents=True, exist_ok=True)

    for f in target_files:
        df = pd.read_csv(f)
        per_file_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for model_name, bundle in final_models.items():
            try:
                P = prepare_file(
                    df,
                    sensor=bundle["sensor"],
                    win_len=bundle["win_len"],
                    step=bundle["step"],
                    cutoff_hz=bundle["cutoff_hz"],
                    filter_order=bundle["filter_order"],
                    fs_fallback=bundle["fs_fallback"],
                    lsb_per_g=bundle["lsb_per_g"],
                    count_threshold=bundle["count_threshold"],
                    require_target=False,
                )
            except ValueError:
                continue

            if P.X.shape[0] == 0:
                continue

            t0 = time.perf_counter()
            ypn = bundle["model"].predict(P.X)
            infer_t = time.perf_counter() - t0
            yp = ypn * bundle["sdY"] + bundle["muY"]

            rows.append(
                {
                    "file": f.name,
                    "model": model_name,
                    "nWindows": int(P.X.shape[0]),
                    "fs_est_hz": float(P.fs),
                    "infer_ms_per_win": float((infer_t / max(P.X.shape[0], 1)) * 1000.0),
                    "pred_mean_N": float(np.nanmean(yp)),
                    "pred_std_N": float(np.nanstd(yp)),
                    "pred_p05_N": float(np.nanpercentile(yp, 5)),
                    "pred_p50_N": float(np.nanpercentile(yp, 50)),
                    "pred_p95_N": float(np.nanpercentile(yp, 95)),
                    "pred_min_N": float(np.nanmin(yp)),
                    "pred_max_N": float(np.nanmax(yp)),
                    "colAccX_used": P.col_x,
                    "colAccY_used": P.col_y,
                    "colAccZ_used": P.col_z,
                }
            )
            per_file_preds[model_name] = (P.t_end, yp)

        if per_file_preds:
            ref_model = sorted(per_file_preds.keys())[0]
            t_ref = per_file_preds[ref_model][0]
            W = pd.DataFrame({"t_end_s": t_ref})
            for m, (tm, ym) in per_file_preds.items():
                if tm.shape[0] != t_ref.shape[0] or np.any(np.abs(tm - t_ref) > 1e-9):
                    ymr = np.interp(t_ref, tm, ym)
                else:
                    ymr = ym
                W[f"y_pred_{m}"] = ymr
            W.to_csv(pred_dir / f"{f.stem}_predictions_wide.csv", index=False)

    transfer_df = pd.DataFrame(rows)
    if transfer_df.empty:
        raise RuntimeError("Transfer inference produced no rows")

    model_rows = []
    for m, g in transfer_df.groupby("model", sort=False):
        model_rows.append(
            {
                "model": m,
                "nFiles": int(g["file"].nunique()),
                "mean_nWindows": float(g["nWindows"].mean()),
                "infer_ms_per_win_mean": float(g["infer_ms_per_win"].mean()),
                "infer_ms_per_win_std": float(g["infer_ms_per_win"].std(ddof=1)),
                "pred_std_mean_N": float(g["pred_std_N"].mean()),
                "pred_p05_mean_N": float(g["pred_p05_N"].mean()),
                "pred_p95_mean_N": float(g["pred_p95_N"].mean()),
                "pred_dynamic_span_mean_N": float((g["pred_p95_N"] - g["pred_p05_N"]).mean()),
            }
        )
    model_df = pd.DataFrame(model_rows).sort_values("infer_ms_per_win_mean", ascending=True)
    return transfer_df, model_df


def write_report(out_md: Path, args: argparse.Namespace, dataset_info: dict, fold_df: pd.DataFrame, model_df: pd.DataFrame) -> None:
    by_model = (
        fold_df.groupby("model", as_index=False)
        .agg(
            rmse_mean=("RMSE", "mean"),
            rmse_std=("RMSE", "std"),
            r2_mean=("R2", "mean"),
            latency_mean_ms=("inferTime_ms_per_win", "mean"),
        )
        .sort_values("rmse_mean", ascending=True)
    )

    lines: list[str] = []
    lines.append("# Python LOSO + Transfer Report")
    lines.append("")
    lines.append("## Source Training")
    lines.append("")
    lines.append(f"- Source dir: `{args.source_dir}`")
    lines.append(f"- Sensor preset: `{args.sensor}`")
    lines.append(f"- Files read: `{dataset_info['n_source_files']}`")
    lines.append(f"- Files skipped: `{dataset_info['n_skipped_source_files']}`")
    lines.append(f"- Windows generated: `{dataset_info['n_source_windows']}`")
    lines.append(f"- Subjects (LOSO): `{dataset_info['n_subjects']}`")
    lines.append("")
    lines.append("### LOSO Summary")
    lines.append("")
    lines.append("| Model | RMSE mean | RMSE std | R2 mean | Latency mean (ms/win) |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in by_model.iterrows():
        lines.append(
            f"| {r['model']} | {r['rmse_mean']:.2f} | {r['rmse_std']:.2f} | {r['r2_mean']:.3f} | {r['latency_mean_ms']:.4f} |"
        )

    lines.append("")
    lines.append("## Target Transfer (Descriptive)")
    lines.append("")
    lines.append(f"- Target dir: `{args.target_dir}`")
    lines.append("- Note: no target vGRF labels, so no RMSE/R2 here.")
    lines.append("")
    lines.append("| Model | nFiles | Latency mean (ms/win) | Pred std mean (N) | Dynamic span mean (N) |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in model_df.iterrows():
        lines.append(
            f"| {r['model']} | {int(r['nFiles'])} | {r['infer_ms_per_win_mean']:.4f} | {r['pred_std_mean_N']:.2f} | {r['pred_dynamic_span_mean_N']:.2f} |"
        )

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = args.out_dir / "MODELS"
    models_dir.mkdir(parents=True, exist_ok=True)

    fold_df, final_models, dataset_info = train_loso(args)
    fold_path = args.out_dir / "TABLE_all_models_fold_metrics_python.csv"
    fold_df.to_csv(fold_path, index=False)

    for model_name, bundle in final_models.items():
        joblib.dump(bundle, models_dir / f"FINALMODEL_{model_name}_ALLDATA.pkl")

    transfer_df, model_df = run_transfer(args, final_models)
    transfer_path = args.out_dir / "TABLE_transfer_file_model_summary_python.csv"
    model_path = args.out_dir / "TABLE_transfer_model_summary_python.csv"
    transfer_df.to_csv(transfer_path, index=False)
    model_df.to_csv(model_path, index=False)

    report_path = args.out_dir / "TRANSFER_report_python.md"
    write_report(report_path, args, dataset_info, fold_df, model_df)

    print(f"[OK] LOSO fold metrics: {fold_path}")
    print(f"[OK] Final models (.pkl): {models_dir}")
    print(f"[OK] Transfer file/model summary: {transfer_path}")
    print(f"[OK] Transfer model summary: {model_path}")
    print(f"[OK] Report: {report_path}")


if __name__ == "__main__":
    main()