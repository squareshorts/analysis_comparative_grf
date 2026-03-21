#!/usr/bin/env python3
"""
Normalization Ablation Pipeline
===============================
This script trains Random Forest and Ridge under three normalization strategies:
1. Per-file z-score (baseline used in the benchmark)
2. Global train-set z-score
3. Causal running z-score (EWMA)

It outputs a summary table for the manuscript.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge


def estimate_fs(t: np.ndarray, fs_fallback: float = 100.0) -> float:
    if t.size < 5:
        return fs_fallback
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size < 5:
        return fs_fallback
    return float(1.0 / np.median(dt))

def causal_ewma_zscore(x: np.ndarray, alpha: float = 0.99) -> np.ndarray:
    """Causal running z-score using EWMA."""
    n = len(x)
    z = np.zeros(n)
    if n == 0:
        return z
    
    mu = x[0]
    var = 0.0
    
    for i in range(n):
        val = x[i]
        diff = val - mu
        mu_new = alpha * mu + (1 - alpha) * val
        var = alpha * var + (1 - alpha) * diff * (val - mu_new)
        mu = mu_new
        
        std = np.sqrt(var) if var > 1e-12 else 1.0
        # To avoid massive early spikes before variance stabilizes,
        # we can blend or just clamp.
        z[i] = (val - mu) / std
        
    return np.clip(z, -10, 10)

def load_and_filter(file_path: Path, cutoff_hz: float = 10.0, filter_order: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(file_path)
    
    # Tibial columns
    col_x = "P6_RS_acc_x" if "P6_RS_acc_x" in df.columns else "accX"
    col_y = "P6_RS_acc_y" if "P6_RS_acc_y" in df.columns else "accY"
    col_z = "P6_RS_acc_z" if "P6_RS_acc_z" in df.columns else "accZ"
    target_col = "rightTotalForce_N_" if "rightTotalForce_N_" in df.columns else "vGRF"
    t_col = "time_s" if "time_s" in df.columns else ("x_Time" if "x_Time" in df.columns else None)
    
    ax = pd.to_numeric(df[col_x], errors="coerce").fillna(0).to_numpy(dtype=float)
    ay = pd.to_numeric(df[col_y], errors="coerce").fillna(0).to_numpy(dtype=float)
    az = pd.to_numeric(df[col_z], errors="coerce").fillna(0).to_numpy(dtype=float)
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).to_numpy(dtype=float)
    
    if t_col is not None:
        t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)
        fs = estimate_fs(t)
    else:
        fs = 100.0
        
    # Low-pass filter (causal)
    b, a = butter(filter_order, cutoff_hz / (fs / 2), btype="low")
    axf = lfilter(b, a, ax)
    ayf = lfilter(b, a, ay)
    azf = lfilter(b, a, az)
    
    acc_filtered = np.column_stack([axf, ayf, azf])
    return acc_filtered, y, df

def window_signal(acc: np.ndarray, y: np.ndarray, win_len: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    n = acc.shape[0]
    last_start = n - win_len
    if last_start < 1:
        return np.empty((0, acc.shape[1] * win_len)), np.empty(0)
        
    starts = np.arange(0, last_start, step, dtype=int)
    X = np.empty((starts.size, acc.shape[1] * win_len), dtype=float)
    y_out = np.empty(starts.size, dtype=float)
    
    for i, st in enumerate(starts):
        en = st + win_len
        X[i, :] = acc[st:en, :].T.reshape(-1)
        y_out[i] = y[en - 1]
        
    return X, y_out

def extract_subject(name: str) -> str:
    m = re.search(r"(P\d{2})", name)
    if m:
        return m.group(1)
    return "UNK"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path("data/LOSO TREINO/LOSO TREINO"))
    parser.add_argument("--out-dir", type=Path, default=Path("jbhi_outputs"))
    parser.add_argument("--win-len", type=int, default=30)
    parser.add_argument("--step", type=int, default=3)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    
    files = sorted(args.source_dir.glob("*.csv"))
    if not files:
        print("No files found!")
        return

    print(f"Loading {len(files)} files...")
    
    # We need to store original filtered signals to compute global normalization
    # Structure: list of dicts { 'subj': str, 'acc': np.ndarray, 'y': np.ndarray }
    raw_data = []
    
    for f in files:
        acc, y, _ = load_and_filter(f)
        subj = extract_subject(f.name)
        raw_data.append({'subj': subj, 'acc': acc, 'y': y})
        
    subjects = sorted(list(set(d['subj'] for d in raw_data)))
    print(f"Subjects: {subjects}")
    
    results = []
    
    # Models to test
    models = {
        'Ridge': lambda: Ridge(alpha=1.0),
        'RandomForest': lambda: RandomForestRegressor(n_estimators=100, n_jobs=1, random_state=42)
    }
    
    strategies = ['per_file', 'causal_ewma', 'global']
    
    for held_subj in subjects:
        print(f"\n--- Fold: Held out {held_subj} ---")
        
        # 1. Prepare data for the 3 strategies
        X_train_dict = {s: [] for s in strategies}
        y_train_list = []
        X_test_dict = {s: [] for s in strategies}
        y_test_list = []
        
        train_accs = [d['acc'] for d in raw_data if d['subj'] != held_subj]
        
        # Compute global stats from training data
        global_acc = np.vstack(train_accs)
        glob_mu = np.mean(global_acc, axis=0)
        glob_sd = np.std(global_acc, axis=0)
        glob_sd[glob_sd < 1e-12] = 1.0
        
        # Target scaling (from training only)
        y_train_all = np.concatenate([d['y'] for d in raw_data if d['subj'] != held_subj])
        y_mu = np.mean(y_train_all)
        y_sd = np.std(y_train_all)
        if y_sd < 1e-12: y_sd = 1.0
        
        # Process files
        for d in raw_data:
            acc = d['acc']
            y = d['y']
            is_test = (d['subj'] == held_subj)
            
            # --- Per file ---
            mu_f = np.mean(acc, axis=0)
            sd_f = np.std(acc, axis=0)
            sd_f[sd_f < 1e-12] = 1.0
            acc_perfile = (acc - mu_f) / sd_f
            
            # --- Global ---
            acc_global = (acc - glob_mu) / glob_sd
            
            # --- Causal ---
            acc_causal = np.zeros_like(acc)
            for ch in range(3):
                acc_causal[:, ch] = causal_ewma_zscore(acc[:, ch], alpha=0.99)
                
            # Windowing
            X_pf, y_w = window_signal(acc_perfile, y, args.win_len, args.step)
            X_gl, _   = window_signal(acc_global, y, args.win_len, args.step)
            X_ca, _   = window_signal(acc_causal, y, args.win_len, args.step)
            
            y_norm = (y_w - y_mu) / y_sd
            
            if is_test:
                X_test_dict['per_file'].append(X_pf)
                X_test_dict['global'].append(X_gl)
                X_test_dict['causal_ewma'].append(X_ca)
                y_test_list.append(y_w) # keep original scale for test
            else:
                X_train_dict['per_file'].append(X_pf)
                X_train_dict['global'].append(X_gl)
                X_train_dict['causal_ewma'].append(X_ca)
                y_train_list.append(y_norm)
                
        # Combine
        y_test = np.concatenate(y_test_list)
        y_train = np.concatenate(y_train_list)
        
        for strat in strategies:
            X_tr = np.vstack(X_train_dict[strat])
            X_te = np.vstack(X_test_dict[strat])
            
            print(f"  Strategy: {strat} | Train: {X_tr.shape}, Test: {X_te.shape}")
            
            for m_name, m_func in models.items():
                t0 = time.time()
                clf = m_func()
                clf.fit(X_tr, y_train)
                
                ypn = clf.predict(X_te)
                yp = ypn * y_sd + y_mu
                
                err = yp - y_test
                rmse = np.sqrt(np.mean(err**2))
                
                den = np.sum((y_test - np.mean(y_test))**2)
                r2 = 1.0 - np.sum(err**2)/den if den > 0 else float('nan')
                
                print(f"    {m_name:12s} -> RMSE: {rmse:.2f}  R2: {r2:.3f}")
                
                results.append({
                    'Fold': held_subj,
                    'Strategy': strat,
                    'Model': m_name,
                    'RMSE': rmse,
                    'R2': r2
                })
                
    df_res = pd.DataFrame(results)
    df_res.to_csv(args.out_dir / "TABLE_normalization_ablation.csv", index=False)
    
    # Aggregated Summary
    summary = df_res.groupby(['Model', 'Strategy'])[['RMSE', 'R2']].agg(['mean', 'std']).reset_index()
    # Flatten columns
    summary.columns = ['Model', 'Strategy', 'RMSE_mean', 'RMSE_std', 'R2_mean', 'R2_std']
    summary.to_csv(args.out_dir / "TABLE_normalization_ablation_summary.csv", index=False)
    
    print("\n[OK] Ablation finished. Results saved.")

if __name__ == "__main__":
    main()
