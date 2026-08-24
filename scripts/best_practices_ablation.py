#!/usr/bin/env python3
"""Best-practices reanalysis for the wearable plantar-force benchmark.

The public Grouvel et al. SYNC_DATA CSV files are on a synchronized 100-Hz
row grid. The column ``x_Time`` belongs to the insole data block and is not
used as the master sampling clock. The target ``rightTotalForce_N_`` is the
right pressure-insole total force, not a force-platform channel.

Analyses:
  1. validation level: random-window vs trial-disjoint vs LOSO;
  2. normalization: complete-recording vs training-only vs causal running;
  3. filtering: causal vs zero-phase under training-only normalization.

Outputs retain fold-level rows, aggregate summaries, paired participant-level
contrasts, input hashes, and a machine-readable manifest.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, lfilter
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, ShuffleSplit

FS_HZ = 100.0
WINDOW_SAMPLES = 30
STEP_SAMPLES = 3
CUTOFF_HZ = 10.0
FILTER_ORDER = 4
SEED = 42


@dataclass
class Trial:
    path: Path
    subject: str
    trial: str
    acc: np.ndarray
    y: np.ndarray


def parse_subject(name: str) -> str:
    match = re.search(r"(P\d{2})", name, re.I)
    if not match:
        raise ValueError(f"Could not parse participant from {name}")
    return match.group(1).upper()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_trials(source_dir: Path) -> list[Trial]:
    required = ["P6_RS_acc_x", "P6_RS_acc_y", "P6_RS_acc_z", "rightTotalForce_N_"]
    trials: list[Trial] = []
    for filename in sorted(glob.glob(str(source_dir / "*.csv"))):
        df = pd.read_csv(filename, usecols=required)
        arr = df[required].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        arr = arr[np.isfinite(arr).all(axis=1)]
        trials.append(
            Trial(
                path=Path(filename),
                subject=parse_subject(os.path.basename(filename)),
                trial=Path(filename).stem,
                acc=arr[:, :3],
                y=arr[:, 3],
            )
        )
    subjects = sorted({t.subject for t in trials})
    expected = [f"P{i:02d}" for i in range(2, 11)]
    if subjects != expected:
        raise RuntimeError(f"Expected P02-P10, found {subjects}")
    if len(trials) != 80:
        raise RuntimeError(f"Expected 80 gait trials, found {len(trials)}")
    return trials


def filter_axes(acc: np.ndarray, mode: str) -> np.ndarray:
    b, a = butter(FILTER_ORDER, CUTOFF_HZ / (FS_HZ / 2.0), btype="low")
    fn = lfilter if mode == "causal" else filtfilt
    return np.column_stack([fn(b, a, acc[:, j]) for j in range(3)])


def axis_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    sd = np.std(x, axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def causal_running_zscore(x: np.ndarray, alpha: float = 0.99) -> np.ndarray:
    z = np.zeros_like(x, dtype=float)
    for j in range(3):
        mu = float(x[0, j])
        var = 0.0
        for i, value in enumerate(x[:, j]):
            diff = float(value) - mu
            new_mu = alpha * mu + (1.0 - alpha) * float(value)
            var = alpha * var + (1.0 - alpha) * diff * (float(value) - new_mu)
            mu = new_mu
            sd = math.sqrt(var) if var > 1e-12 else 1.0
            z[i, j] = np.clip((float(value) - mu) / sd, -10.0, 10.0)
    return z


def window_signal(acc: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = np.arange(0, len(y) - WINDOW_SAMPLES, STEP_SAMPLES, dtype=int)
    X = np.empty((len(starts), 3 * WINDOW_SAMPLES), dtype=np.float32)
    yy = y[starts + WINDOW_SAMPLES - 1]
    for k, start in enumerate(starts):
        X[k] = acc[start : start + WINDOW_SAMPLES].T.reshape(-1)
    return X, yy


def build_window_set(
    trials: list[Trial], filter_mode: str, normalization: str, held_subject: str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    filtered = [(trial, filter_axes(trial.acc, filter_mode)) for trial in trials]

    if normalization == "train_global":
        if held_subject is None:
            raise ValueError("train_global requires held_subject")
        training_samples = np.vstack([a for trial, a in filtered if trial.subject != held_subject])
        train_mu, train_sd = axis_stats(training_samples)

    X_parts, y_parts, subject_parts, trial_parts = [], [], [], []
    for trial, acc in filtered:
        if normalization == "per_file":
            mu, sd = axis_stats(acc)
            z = (acc - mu) / sd
        elif normalization == "train_global":
            z = (acc - train_mu) / train_sd
        elif normalization == "causal_running":
            z = causal_running_zscore(acc)
        else:
            raise ValueError(normalization)

        X, yy = window_signal(z, trial.y)
        X_parts.append(X)
        y_parts.append(yy)
        subject_parts.append(np.full(len(yy), trial.subject, dtype=object))
        trial_parts.append(np.full(len(yy), trial.trial, dtype=object))

    return (
        np.vstack(X_parts),
        np.concatenate(y_parts),
        np.concatenate(subject_parts),
        np.concatenate(trial_parts),
    )


def model_factories() -> dict[str, object]:
    return {
        "Ridge": lambda: Ridge(alpha=1.0),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=200,
            max_features=1.0 / 3.0,
            random_state=SEED,
            n_jobs=-1,
        ),
    }


def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> dict[str, np.ndarray]:
    y_mu = float(y_train.mean())
    y_sd = float(y_train.std()) or 1.0
    y_scaled = (y_train - y_mu) / y_sd
    predictions: dict[str, np.ndarray] = {}
    for name, factory in model_factories().items():
        model = factory()
        model.fit(X_train, y_scaled)
        predictions[name] = model.predict(X_test) * y_sd + y_mu
    return predictions


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    error = y_pred - y_true
    denominator = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "R2": float(1.0 - np.sum(error**2) / denominator),
    }


def evaluate_validation(trials: list[Trial]) -> pd.DataFrame:
    X, y, subjects, trial_ids = build_window_set(trials, "causal", "per_file")
    protocols: list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]] = []

    random_splits = list(ShuffleSplit(n_splits=9, test_size=1.0 / 9.0, random_state=SEED).split(X))
    protocols.append(("random_window", random_splits))

    trial_splits = list(GroupKFold(n_splits=9).split(X, y, groups=trial_ids))
    protocols.append(("trial_disjoint", trial_splits))

    loso_splits = []
    for held in sorted(np.unique(subjects)):
        loso_splits.append((np.flatnonzero(subjects != held), np.flatnonzero(subjects == held)))
    protocols.append(("LOSO", loso_splits))

    rows = []
    for protocol, splits in protocols:
        for fold, (train_idx, test_idx) in enumerate(splits, 1):
            predictions = fit_predict(X[train_idx], y[train_idx], X[test_idx])
            for model, pred in predictions.items():
                rows.append(
                    {
                        "analysis": "validation",
                        "protocol": protocol,
                        "fold": fold,
                        "model": model,
                        **metrics(y[test_idx], pred),
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                    }
                )
    return pd.DataFrame(rows)


def evaluate_loso(trials: list[Trial], filter_mode: str, normalization: str, label: str) -> pd.DataFrame:
    rows = []
    for held in sorted({trial.subject for trial in trials}):
        X, y, subjects, _ = build_window_set(
            trials,
            filter_mode,
            normalization,
            held if normalization == "train_global" else None,
        )
        train_idx = np.flatnonzero(subjects != held)
        test_idx = np.flatnonzero(subjects == held)
        predictions = fit_predict(X[train_idx], y[train_idx], X[test_idx])
        for model, pred in predictions.items():
            rows.append(
                {
                    "analysis": label,
                    "fold": held,
                    "model": model,
                    "filter": filter_mode,
                    "strategy": normalization,
                    **metrics(y[test_idx], pred),
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                }
            )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, factor: str) -> pd.DataFrame:
    return df.groupby(["model", factor], as_index=False).agg(
        RMSE_mean=("RMSE", "mean"),
        RMSE_sd=("RMSE", "std"),
        MAE_mean=("MAE", "mean"),
        MAE_sd=("MAE", "std"),
        R2_mean=("R2", "mean"),
        R2_sd=("R2", "std"),
        n=("RMSE", "size"),
    )


def paired_contrasts(df: pd.DataFrame, factor: str, reference: str, comparisons: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for model in sorted(df.model.unique()):
        pivot = df[df.model == model].pivot(index="fold", columns=factor, values="RMSE")
        for comparison in comparisons:
            pair = pivot[[reference, comparison]].dropna()
            difference = pair[comparison].to_numpy() - pair[reference].to_numpy()
            boot = difference[rng.integers(0, len(difference), (5000, len(difference)))].mean(axis=1)
            try:
                p = float(wilcoxon(pair[comparison], pair[reference]).pvalue)
            except ValueError:
                p = float("nan")
            rows.append(
                {
                    "model": model,
                    "reference": reference,
                    "comparison": comparison,
                    "delta_RMSE_N": float(difference.mean()),
                    "CI95_low": float(np.quantile(boot, 0.025)),
                    "CI95_high": float(np.quantile(boot, 0.975)),
                    "wilcoxon_p": p,
                    "n_pairs": len(difference),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trials = load_trials(args.source_dir)
    input_manifest = pd.DataFrame(
        [
            {
                "subject": t.subject,
                "file": t.path.name,
                "n_rows": len(t.y),
                "sha256": sha256(t.path),
            }
            for t in trials
        ]
    )
    input_manifest.to_csv(args.out_dir / "input_manifest.csv", index=False)

    manifest = {
        "n_subjects": 9,
        "n_trials": 80,
        "subjects": sorted({t.subject for t in trials}),
        "source_sync_row_rate_hz": FS_HZ,
        "window_samples": WINDOW_SAMPLES,
        "window_ms": 1000 * WINDOW_SAMPLES / FS_HZ,
        "step_samples": STEP_SAMPLES,
        "step_ms": 1000 * STEP_SAMPLES / FS_HZ,
        "cutoff_hz": CUTOFF_HZ,
        "filter_order": FILTER_ORDER,
        "target": "rightTotalForce_N_ (right pressure-insole total force)",
        "input": "P6_RS_acc_x/y/z (right-shank IMU acceleration)",
        "random_seed": SEED,
        "random_forest": {"n_estimators": 200, "max_features": "1/3"},
    }
    (args.out_dir / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2))

    validation = evaluate_validation(trials)
    validation.to_csv(args.out_dir / "validation_folds.csv", index=False)
    summarize(validation, "protocol").to_csv(args.out_dir / "validation_summary.csv", index=False)

    normalization = pd.concat(
        [
            evaluate_loso(trials, "causal", strategy, "normalization")
            for strategy in ["per_file", "train_global", "causal_running"]
        ],
        ignore_index=True,
    )
    normalization.to_csv(args.out_dir / "normalization_folds.csv", index=False)
    summarize(normalization, "strategy").to_csv(args.out_dir / "normalization_summary.csv", index=False)
    paired_contrasts(
        normalization,
        "strategy",
        "per_file",
        ["train_global", "causal_running"],
    ).to_csv(args.out_dir / "normalization_paired.csv", index=False)

    filtering = pd.concat(
        [
            evaluate_loso(trials, mode, "train_global", "filtering")
            for mode in ["causal", "zero_phase"]
        ],
        ignore_index=True,
    )
    filtering.to_csv(args.out_dir / "filtering_folds.csv", index=False)
    summarize(filtering, "filter").to_csv(args.out_dir / "filtering_summary.csv", index=False)
    paired_contrasts(filtering, "filter", "causal", ["zero_phase"]).to_csv(
        args.out_dir / "filtering_paired.csv", index=False
    )


if __name__ == "__main__":
    main()
