#!/usr/bin/env python3
"""Prepare mixed-format lumbar MPU6050 CSVs for transfer/inference workflows."""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd


TIME_CANDIDATES = [
    "time_s",
    "time",
    "Time",
    "x_Time",
    "timestamp",
    "Timestamp",
    "t",
]

X_CANDIDATES = [
    "P6_LS_acc_x",
    "P6_RS_acc_x",
    "accX",
    "accX_counts",
    "ax",
]
Y_CANDIDATES = [
    "P6_LS_acc_y",
    "P6_RS_acc_y",
    "accY",
    "accY_counts",
    "ay",
]
Z_CANDIDATES = [
    "P6_LS_acc_z",
    "P6_RS_acc_z",
    "accZ",
    "accZ_counts",
    "az",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standardize lumbar IMU CSVs with mixed MPU6050 formats "
            "(counts or g) into a unified transfer-ready schema."
        )
    )
    parser.add_argument("--in-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data_prepared_lumbar"))
    parser.add_argument(
        "--lsb-per-g",
        type=float,
        default=16384.0,
        help="MPU6050 scale factor for +-2g mode (default: 16384 LSB/g)",
    )
    parser.add_argument(
        "--count-threshold",
        type=float,
        default=20.0,
        help="If max(|acc|) exceeds this, treat signal as raw counts.",
    )
    parser.add_argument(
        "--sat-count-threshold",
        type=float,
        default=32767.0,
        help="Absolute raw count regarded as ADC saturation.",
    )
    parser.add_argument(
        "--sat-g-threshold",
        type=float,
        default=1.99,
        help="Absolute g value regarded as clipping for +-2g mode.",
    )
    parser.add_argument(
        "--fs-fallback-hz",
        type=float,
        default=100.0,
        help="Sampling rate used to synthesize time when no time column exists.",
    )
    return parser.parse_args()


def find_first(cols: list[str], candidates: list[str]) -> str | None:
    colset = set(cols)
    for c in candidates:
        if c in colset:
            return c
    return None


def estimate_fs(t: np.ndarray) -> float:
    if t.size < 5:
        return math.nan
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size < 5:
        return math.nan
    return float(1.0 / np.median(dt))


def prepare_axis(raw: pd.Series, col_name: str, lsb_per_g: float, count_threshold: float) -> tuple[np.ndarray, str]:
    x = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
    is_count_name = col_name.lower().endswith("_counts")
    is_count_magnitude = np.nanmax(np.abs(x)) > count_threshold
    if is_count_name or is_count_magnitude:
        return x / lsb_per_g, "counts"
    return x, "g"


def main() -> None:
    args = parse_args()

    in_dir = args.in_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(in_dir / "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {in_dir}")

    report_rows = []

    for f in files:
        p = Path(f)
        df = pd.read_csv(p)
        cols = list(df.columns)

        t_col = find_first(cols, TIME_CANDIDATES)
        x_col = find_first(cols, X_CANDIDATES)
        y_col = find_first(cols, Y_CANDIDATES)
        z_col = find_first(cols, Z_CANDIDATES)

        if x_col is None or y_col is None or z_col is None:
            raise ValueError(
                f"{p.name}: missing columns. Found time={t_col}, x={x_col}, y={y_col}, z={z_col}"
            )

        gx, fmt_x = prepare_axis(df[x_col], x_col, args.lsb_per_g, args.count_threshold)
        gy, fmt_y = prepare_axis(df[y_col], y_col, args.lsb_per_g, args.count_threshold)
        gz, fmt_z = prepare_axis(df[z_col], z_col, args.lsb_per_g, args.count_threshold)

        if t_col is not None:
            t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)
            n = int(min(t.size, gx.size, gy.size, gz.size))
            t = t[:n]
            time_col_used = t_col
        else:
            n = int(min(gx.size, gy.size, gz.size))
            t = np.arange(n, dtype=float) / args.fs_fallback_hz
            time_col_used = "_generated_100hz"

        gx = gx[:n]
        gy = gy[:n]
        gz = gz[:n]

        fmt = "counts->g" if "counts" in {fmt_x, fmt_y, fmt_z} else "g"

        raw_x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=float)[:n]
        raw_y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)[:n]
        raw_z = pd.to_numeric(df[z_col], errors="coerce").to_numpy(dtype=float)[:n]

        if fmt == "counts->g":
            sat_x = np.nanmean(np.abs(raw_x) >= args.sat_count_threshold)
            sat_y = np.nanmean(np.abs(raw_y) >= args.sat_count_threshold)
            sat_z = np.nanmean(np.abs(raw_z) >= args.sat_count_threshold)
        else:
            sat_x = np.nanmean(np.abs(gx) >= args.sat_g_threshold)
            sat_y = np.nanmean(np.abs(gy) >= args.sat_g_threshold)
            sat_z = np.nanmean(np.abs(gz) >= args.sat_g_threshold)

        out = pd.DataFrame(
            {
                "time_s": t,
                "accX_g": gx,
                "accY_g": gy,
                "accZ_g": gz,
                "P6_LS_acc_x": gx,
                "P6_LS_acc_y": gy,
                "P6_LS_acc_z": gz,
                "P6_RS_acc_x": gx,
                "P6_RS_acc_y": gy,
                "P6_RS_acc_z": gz,
            }
        )

        out_path = out_dir / p.name
        out.to_csv(out_path, index=False)

        fs = estimate_fs(t)
        report_rows.append(
            {
                "file": p.name,
                "n_samples": n,
                "duration_s": float(t[-1] - t[0]) if n > 1 else math.nan,
                "fs_est_hz": fs,
                "input_time_col": time_col_used,
                "input_x_col": x_col,
                "input_y_col": y_col,
                "input_z_col": z_col,
                "input_format": fmt,
                "max_abs_g_x": float(np.nanmax(np.abs(gx))),
                "max_abs_g_y": float(np.nanmax(np.abs(gy))),
                "max_abs_g_z": float(np.nanmax(np.abs(gz))),
                "sat_pct_x": float(100.0 * sat_x),
                "sat_pct_y": float(100.0 * sat_y),
                "sat_pct_z": float(100.0 * sat_z),
            }
        )

    report = pd.DataFrame(report_rows).sort_values("file")
    report_path = out_dir / "preparation_report.csv"
    report.to_csv(report_path, index=False)

    n_counts = int((report["input_format"] == "counts->g").sum())
    n_g = int((report["input_format"] == "g").sum())
    print(f"[OK] Processed {len(report)} files")
    print(f"[OK] counts->g files: {n_counts} | already-g files: {n_g}")
    print(f"[OK] Saved standardized files to: {out_dir}")
    print(f"[OK] Saved QC report: {report_path}")


if __name__ == "__main__":
    main()