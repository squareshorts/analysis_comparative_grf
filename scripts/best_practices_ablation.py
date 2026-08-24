#!/usr/bin/env python3
"""Best-practices ablations for tibial-accelerometer vGRF estimation.

The experiment is intentionally split into three interpretable analyses:

A) Validation protocol (historical offline preprocessing held fixed)
   - random-window split (optimistic/leakage-prone control)
   - trial-disjoint split
   - leave-one-subject-out (LOSO; primary subject-independent estimate)

B) Normalization under LOSO + causal filtering
   - per-file z-score (historical offline baseline; uses the full recording)
   - train-only global z-score (deployment-compatible across held-out subjects)
   - causal running z-score (EWMA; no future samples)

C) Filtering causality under LOSO + train-only normalization
   - causal Butterworth (lfilter)
   - zero-phase Butterworth (filtfilt; offline upper-bound control)

Only Ridge and Random Forest are used in the ablations. This keeps the experiment
focused on pipeline choices rather than another model horse race.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, lfilter
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, ShuffleSplit

TIME_CANDIDATES = ("x_Time", "time_s", "time", "Time", "timestamp", "Timestamp", "t")
ACC_X_CANDIDATES = ("P6_RS_acc_x", "accX")
ACC_Y_CANDIDATES = ("P6_RS_acc_y", "accY")
ACC_Z_CANDIDATES = ("P6_RS_acc_z", "accZ")
TARGET_CANDIDATES = ("rightTotalForce_N_", "rightTotalForce_N", "vGRF", "vgrf", "GRFz", "Fz")


@dataclass(frozen=True)
class Trial:
    path: Path
    subject: str
    trial: str
    fs: float
    acc_raw: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class WindowSet:
    X: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    trial: np.ndarray


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source-dir", type=Path, default=Path("data/LOSO TREINO/LOSO TREINO"))
    p.add_argument("--out-dir", type=Path, default=Path("best_practices_outputs"))
    p.add_argument("--subjects", nargs="*", default=[f"P{i:02d}" for i in range(2, 11)],
                   help="Analyzed cohort; default reproduces P02-P10 (P01 excluded).")
    p.add_argument("--win-len", type=int, default=30)
    p.add_argument("--step", type=int, default=3,
                   help="Use STEP=3 for ablations to match the existing normalization analysis.")
    p.add_argument("--cutoff-hz", type=float, default=10.0)
    p.add_argument("--filter-order", type=int, default=4)
    p.add_argument("--fs-fallback", type=float, default=100.0)
    p.add_argument("--ewma-alpha", type=float, default=0.99)
    p.add_argument("--rf-estimators", type=int, default=100,
                   help="100 matches the existing normalization-ablation script.")
    p.add_argument("--rf-n-jobs", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--skip-validation", action="store_true")
    p.add_argument("--skip-normalization", action="store_true")
    p.add_argument("--skip-filtering", action="store_true")
    return p.parse_args()


def first_present(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    cset = set(columns)
    for c in candidates:
        if c in cset:
            return c
    return None


def subject_from_name(name: str) -> str:
    m = re.search(r"(P\d{2})", name, flags=re.IGNORECASE)
    return m.group(1).upper() if m else "UNK"


def estimate_fs(t: np.ndarray, fallback: float) -> float:
    if t.size < 5:
        return fallback
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size < 5:
        return fallback
    return float(1.0 / np.median(dt))


def read_trial(path: Path, fs_fallback: float) -> Trial:
    df = pd.read_csv(path)
    cx = first_present(df.columns, ACC_X_CANDIDATES)
    cy = first_present(df.columns, ACC_Y_CANDIDATES)
    cz = first_present(df.columns, ACC_Z_CANDIDATES)
    ct = first_present(df.columns, TARGET_CANDIDATES)
    if None in (cx, cy, cz, ct):
        raise ValueError(f"missing required columns in {path.name}: x={cx}, y={cy}, z={cz}, target={ct}")

    cols = [cx, cy, cz, ct]
    arr = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(arr).all(axis=1)
    arr = arr[valid]
    if arr.shape[0] < 40:
        raise ValueError(f"too few valid samples in {path.name}")

    tcol = first_present(df.columns, TIME_CANDIDATES)
    if tcol is None:
        fs = fs_fallback
    else:
        tt = pd.to_numeric(df.loc[valid, tcol], errors="coerce").to_numpy(dtype=float)
        fs = estimate_fs(tt, fs_fallback)

    subj = subject_from_name(path.name)
    return Trial(path=path, subject=subj, trial=path.stem, fs=fs, acc_raw=arr[:, :3], y=arr[:, 3])


def discover_trials(source_dir: Path, subjects: set[str], fs_fallback: float) -> list[Trial]:
    paths = sorted(source_dir.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {source_dir}")
    trials: list[Trial] = []
    skipped: list[tuple[str, str]] = []
    for p in paths:
        subj = subject_from_name(p.name)
        if subj not in subjects:
            continue
        if "gait" not in p.name.lower():
            continue
        try:
            trials.append(read_trial(p, fs_fallback))
        except Exception as exc:
            skipped.append((p.name, str(exc)))
    if not trials:
        raise RuntimeError("No valid gait trials found for the requested subjects")
    found = sorted({t.subject for t in trials})
    missing = sorted(subjects.difference(found))
    if missing:
        raise RuntimeError(f"Missing requested subjects: {missing}; found={found}")
    if skipped:
        print("Skipped files:")
        for name, why in skipped:
            print(f"  {name}: {why}")
    return trials


def filter_acc(acc: np.ndarray, fs: float, cutoff_hz: float, order: int, mode: str) -> np.ndarray:
    if fs <= 2 * cutoff_hz:
        raise ValueError(f"fs={fs:.3f} too low for cutoff={cutoff_hz:.3f}")
    b, a = butter(order, cutoff_hz / (fs / 2), btype="low")
    if mode == "causal":
        return np.column_stack([lfilter(b, a, acc[:, j]) for j in range(3)])
    if mode == "zero_phase":
        return np.column_stack([filtfilt(b, a, acc[:, j]) for j in range(3)])
    raise ValueError(mode)


def safe_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    sd = np.std(x, axis=0)
    sd = np.where(np.isfinite(sd) & (sd >= 1e-12), sd, 1.0)
    return mu, sd


def causal_ewma_zscore(x: np.ndarray, alpha: float) -> np.ndarray:
    """Streaming z-score with no future samples, matching the previous ablation logic."""
    out = np.zeros_like(x, dtype=float)
    for ch in range(x.shape[1]):
        mu = float(x[0, ch])
        var = 0.0
        for i, val in enumerate(x[:, ch]):
            diff = float(val) - mu
            mu_new = alpha * mu + (1.0 - alpha) * float(val)
            var = alpha * var + (1.0 - alpha) * diff * (float(val) - mu_new)
            mu = mu_new
            sd = math.sqrt(var) if var > 1e-12 else 1.0
            out[i, ch] = np.clip((float(val) - mu) / sd, -10.0, 10.0)
    return out


def window_one(acc: np.ndarray, y: np.ndarray, win_len: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    starts = np.arange(0, n - win_len, step, dtype=int)
    X = np.empty((len(starts), 3 * win_len), dtype=np.float32)
    yy = np.empty(len(starts), dtype=np.float64)
    for i, st in enumerate(starts):
        en = st + win_len
        X[i] = acc[st:en].T.reshape(-1)
        yy[i] = y[en - 1]
    return X, yy


def make_windowset(processed: list[tuple[Trial, np.ndarray]], win_len: int, step: int) -> WindowSet:
    Xs, ys, ss, ts = [], [], [], []
    for trial, acc in processed:
        X, y = window_one(acc, trial.y, win_len, step)
        Xs.append(X)
        ys.append(y)
        ss.append(np.full(len(y), trial.subject, dtype=object))
        ts.append(np.full(len(y), trial.trial, dtype=object))
    return WindowSet(np.vstack(Xs), np.concatenate(ys), np.concatenate(ss), np.concatenate(ts))


def model_factories(seed: int, rf_estimators: int, rf_n_jobs: int):
    return {
        "Ridge": lambda: Ridge(alpha=1.0),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=rf_estimators, random_state=seed, n_jobs=rf_n_jobs
        ),
    }


def metrics(y: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    e = yp - y
    rmse = float(np.sqrt(np.mean(e**2)))
    mae = float(np.mean(np.abs(e)))
    den = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float("nan") if den <= 1e-12 else float(1.0 - np.sum(e**2) / den)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def fit_predict(Xtr, ytr, Xte, factories):
    ym = float(np.mean(ytr))
    ys = float(np.std(ytr))
    if not np.isfinite(ys) or ys < 1e-12:
        ys = 1.0
    ytrn = (ytr - ym) / ys
    out = {}
    for name, make in factories.items():
        mdl = make()
        mdl.fit(Xtr, ytrn)
        out[name] = mdl.predict(Xte) * ys + ym
    return out


def offline_per_file_processed(trials, cutoff, order):
    out = []
    for t in trials:
        f = filter_acc(t.acc_raw, t.fs, cutoff, order, "causal")
        mu, sd = safe_stats(f)
        out.append((t, (f - mu) / sd))
    return out


def validation_ablation(trials, args) -> pd.DataFrame:
    """Compare protocol optimism while holding historical preprocessing fixed."""
    ws = make_windowset(
        offline_per_file_processed(trials, args.cutoff_hz, args.filter_order),
        args.win_len,
        args.step,
    )
    factories = model_factories(args.seed, args.rf_estimators, args.rf_n_jobs)
    rows = []

    protocols = []
    ss = ShuffleSplit(n_splits=9, test_size=1 / 9, random_state=args.seed)
    protocols.append(("random_window", list(ss.split(ws.X))))

    n_trial_splits = min(9, len(np.unique(ws.trial)))
    gkf = GroupKFold(n_splits=n_trial_splits)
    protocols.append(("trial_disjoint", list(gkf.split(ws.X, ws.y, groups=ws.trial))))

    loso_splits = []
    for held in sorted(np.unique(ws.subject)):
        te = np.flatnonzero(ws.subject == held)
        tr = np.flatnonzero(ws.subject != held)
        loso_splits.append((tr, te))
    protocols.append(("LOSO", loso_splits))

    for protocol, splits in protocols:
        for k, (tr, te) in enumerate(splits, 1):
            pred = fit_predict(ws.X[tr], ws.y[tr], ws.X[te], factories)
            held_subject = ""
            if protocol == "LOSO":
                held_subject = str(np.unique(ws.subject[te])[0])
            for model, yp in pred.items():
                rows.append({
                    "analysis": "validation",
                    "protocol": protocol,
                    "fold": k,
                    "heldout_subject": held_subject,
                    "model": model,
                    **metrics(ws.y[te], yp),
                    "n_train_windows": len(tr),
                    "n_test_windows": len(te),
                })
    return pd.DataFrame(rows)


def loso_processed(trials: list[Trial], held: str, filter_mode: str, norm_mode: str, args):
    filtered = [(t, filter_acc(t.acc_raw, t.fs, args.cutoff_hz, args.filter_order, filter_mode)) for t in trials]
    train_filtered = [a for t, a in filtered if t.subject != held]
    if not train_filtered:
        raise RuntimeError("empty training fold")

    train_mu, train_sd = safe_stats(np.vstack(train_filtered))
    processed = []
    for t, a in filtered:
        if norm_mode == "per_file":
            mu, sd = safe_stats(a)
            z = (a - mu) / sd
        elif norm_mode == "train_global":
            z = (a - train_mu) / train_sd
        elif norm_mode == "causal_running":
            z = causal_ewma_zscore(a, args.ewma_alpha)
        else:
            raise ValueError(norm_mode)
        processed.append((t, z))
    ws = make_windowset(processed, args.win_len, args.step)
    tr = np.flatnonzero(ws.subject != held)
    te = np.flatnonzero(ws.subject == held)
    return ws, tr, te


def normalization_ablation(trials, args) -> pd.DataFrame:
    factories = model_factories(args.seed, args.rf_estimators, args.rf_n_jobs)
    rows = []
    for held in sorted({t.subject for t in trials}):
        for norm_mode in ("per_file", "train_global", "causal_running"):
            ws, tr, te = loso_processed(trials, held, "causal", norm_mode, args)
            pred = fit_predict(ws.X[tr], ws.y[tr], ws.X[te], factories)
            for model, yp in pred.items():
                rows.append({
                    "analysis": "normalization",
                    "strategy": norm_mode,
                    "fold": held,
                    "model": model,
                    **metrics(ws.y[te], yp),
                    "n_train_windows": len(tr),
                    "n_test_windows": len(te),
                })
    return pd.DataFrame(rows)


def filtering_ablation(trials, args) -> pd.DataFrame:
    factories = model_factories(args.seed, args.rf_estimators, args.rf_n_jobs)
    rows = []
    for held in sorted({t.subject for t in trials}):
        for filter_mode in ("causal", "zero_phase"):
            ws, tr, te = loso_processed(trials, held, filter_mode, "train_global", args)
            pred = fit_predict(ws.X[tr], ws.y[tr], ws.X[te], factories)
            for model, yp in pred.items():
                rows.append({
                    "analysis": "filtering",
                    "filter": filter_mode,
                    "fold": held,
                    "model": model,
                    **metrics(ws.y[te], yp),
                    "n_train_windows": len(tr),
                    "n_test_windows": len(te),
                })
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, factor: str) -> pd.DataFrame:
    return (
        df.groupby(["model", factor], as_index=False)
        .agg(
            RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
            MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"),
            R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
            n_folds=("RMSE", "size"),
        )
    )


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def paired_stats(df: pd.DataFrame, factor: str, reference: str, comparisons: list[str], args) -> pd.DataFrame:
    rows = []
    for model in sorted(df.model.unique()):
        piv = df[df.model == model].pivot(index="fold", columns=factor, values="RMSE")
        if reference not in piv:
            continue
        for alt in comparisons:
            if alt not in piv:
                continue
            p = piv[[reference, alt]].dropna()
            delta, lo, hi = bootstrap_mean_diff(p[alt].to_numpy(), p[reference].to_numpy(), args.bootstrap, args.seed)
            try:
                w = wilcoxon(p[alt], p[reference], alternative="two-sided", zero_method="wilcox")
                pval = float(w.pvalue)
            except ValueError:
                pval = float("nan")
            rows.append({
                "model": model,
                "reference": reference,
                "comparison": alt,
                "delta_RMSE_N": delta,
                "delta_RMSE_CI95_low_N": lo,
                "delta_RMSE_CI95_high_N": hi,
                "wilcoxon_p": pval,
                "n_pairs": len(p),
            })
    return pd.DataFrame(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    subjects = {s.upper() for s in args.subjects}
    trials = discover_trials(args.source_dir, subjects, args.fs_fallback)

    manifest = {
        "source_dir": str(args.source_dir),
        "subjects": sorted({t.subject for t in trials}),
        "n_subjects": len({t.subject for t in trials}),
        "n_trials": len(trials),
        "trial_counts": pd.Series([t.subject for t in trials]).value_counts().sort_index().to_dict(),
        "win_len": args.win_len,
        "step": args.step,
        "cutoff_hz": args.cutoff_hz,
        "filter_order": args.filter_order,
        "ewma_alpha": args.ewma_alpha,
        "rf_estimators": args.rf_estimators,
        "seed": args.seed,
        "inputs": {t.path.name: sha256_file(t.path) for t in trials},
    }
    (args.out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not args.skip_validation:
        val = validation_ablation(trials, args)
        val.to_csv(args.out_dir / "validation_ablation_folds.csv", index=False)
        summarize(val, "protocol").to_csv(args.out_dir / "validation_ablation_summary.csv", index=False)

    if not args.skip_normalization:
        norm = normalization_ablation(trials, args)
        norm.to_csv(args.out_dir / "normalization_ablation_folds.csv", index=False)
        summarize(norm, "strategy").to_csv(args.out_dir / "normalization_ablation_summary.csv", index=False)
        paired_stats(norm, "strategy", "per_file", ["train_global", "causal_running"], args).to_csv(
            args.out_dir / "normalization_ablation_paired.csv", index=False
        )

    if not args.skip_filtering:
        filt = filtering_ablation(trials, args)
        filt.to_csv(args.out_dir / "filtering_ablation_folds.csv", index=False)
        summarize(filt, "filter").to_csv(args.out_dir / "filtering_ablation_summary.csv", index=False)
        paired_stats(filt, "filter", "causal", ["zero_phase"], args).to_csv(
            args.out_dir / "filtering_ablation_paired.csv", index=False
        )

    print(json.dumps({"status": "OK", "n_subjects": manifest["n_subjects"], "n_trials": manifest["n_trials"]}))


if __name__ == "__main__":
    main()
