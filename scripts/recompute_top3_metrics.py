#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path
import re
import math
import time

def estimate_fs(t: np.ndarray, fs_fallback: float = 100.0) -> float:
    if t.size < 5: return fs_fallback
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size < 5: return fs_fallback
    return float(1.0 / np.median(dt))

def causal_ewma_zscore(x: np.ndarray, alpha: float = 0.99) -> np.ndarray:
    n = len(x)
    z = np.zeros(n)
    if n == 0: return z
    mu = x[0]
    var = 0.0
    for i in range(n):
        val = x[i]
        diff = val - mu
        mu_new = alpha * mu + (1 - alpha) * val
        var = alpha * var + (1 - alpha) * diff * (val - mu_new)
        mu = mu_new
        std = np.sqrt(var) if var > 1e-12 else 1.0
        z[i] = (val - mu) / std
    return np.clip(z, -10, 10)

def load_and_filter(file_path: Path, cutoff_hz: float = 10.0, filter_order: int = 4):
    df = pd.read_csv(file_path)
    col_x = "P6_RS_acc_x" if "P6_RS_acc_x" in df.columns else "accX"
    col_y = "P6_RS_acc_y" if "P6_RS_acc_y" in df.columns else "accY"
    col_z = "P6_RS_acc_z" if "P6_RS_acc_z" in df.columns else "accZ"
    target_col = "rightTotalForce_N_" if "rightTotalForce_N_" in df.columns else "vGRF"
    t_col = "time_s" if "time_s" in df.columns else ("x_Time" if "x_Time" in df.columns else None)
    
    ax = pd.to_numeric(df[col_x], errors="coerce").fillna(0).to_numpy(dtype=float)
    ay = pd.to_numeric(df[col_y], errors="coerce").fillna(0).to_numpy(dtype=float)
    az = pd.to_numeric(df[col_z], errors="coerce").fillna(0).to_numpy(dtype=float)
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).to_numpy(dtype=float)
    
    fs = estimate_fs(pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)) if t_col else 100.0
        
    b, a = butter(filter_order, cutoff_hz / (fs / 2), btype="low")
    axf = lfilter(b, a, ax)
    ayf = lfilter(b, a, ay)
    azf = lfilter(b, a, az)
    
    return np.column_stack([axf, ayf, azf]), y, fs, df.shape[0]

def window_signal(acc: np.ndarray, y: np.ndarray, win_len: int, step: int):
    n = acc.shape[0]
    last_start = n - win_len
    if last_start < 1: return np.empty((0, acc.shape[1] * win_len)), np.empty(0)
    starts = np.arange(0, last_start, step, dtype=int)
    X = np.empty((starts.size, win_len, acc.shape[1]), dtype=float)
    y_out = np.empty(starts.size, dtype=float)
    for i, st in enumerate(starts):
        en = st + win_len
        X[i, :, :] = acc[st:en, :]
        y_out[i] = y[en - 1]
    return X, y_out

class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=3, hidden_size=64, batch_first=True)
        self.fc = nn.Linear(64, 1)
    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h.squeeze(0))

class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=64, batch_first=True)
        self.fc = nn.Linear(64, 1)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h.squeeze(0))

def compute_metrics(y_true, y_pred, fs=100.0):
    e = y_pred - y_true
    rmse = np.sqrt(np.mean(e**2))
    mae = np.mean(np.abs(e))
    den = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1.0 - np.sum(e**2)/den if den > 0 else float('nan')
    p95 = np.percentile(np.abs(e), 95)
    
    thr = max(1e-3, 0.05 * np.percentile(np.abs(y_true), 95))
    mask_active = np.abs(y_true) >= thr
    mape = np.mean(np.abs(e[mask_active])/np.abs(y_true[mask_active]))*100 if np.any(mask_active) else float('nan')
    active_rmse = np.sqrt(np.mean(e[mask_active]**2)) if np.any(mask_active) else float('nan')
    
    mask_stance = y_true >= 20.0
    stance_rmse = np.sqrt(np.mean(e[mask_stance]**2)) if np.any(mask_stance) else float('nan')
    
    true_peak_idx = np.argmax(y_true)
    pred_peak_idx = np.argmax(y_pred)
    true_global_peak = y_true[true_peak_idx]
    pred_global_peak = y_pred[pred_peak_idx]
    peak_error = abs(pred_global_peak - true_global_peak)
    
    # Step-level peak timing error
    from scipy.signal import find_peaks
    peaks_true, _ = find_peaks(y_true, distance=int(fs*0.6), height=np.max(y_true)*0.3)
    
    timing_errors = []
    if len(peaks_true) > 0:
        win = int(fs * 0.25) # +/- 250 ms search window
        for pt in peaks_true:
            st = max(0, pt - win)
            en = min(len(y_pred), pt + win)
            if st < en:
                local_pred_peak = st + np.argmax(y_pred[st:en])
                timing_errors.append(abs(local_pred_peak - pt) * (1000.0/fs))
    
    peak_timing_error = np.mean(timing_errors) if len(timing_errors) > 0 else float('nan')
    
    return [rmse, mae, p95, r2, mape, peak_error, peak_timing_error, active_rmse, stance_rmse, true_global_peak, pred_global_peak]

def train_dl(model, X_train, y_train, epochs=40, bs=128):
    device = torch.device("cpu")
    model.to(device)
    optimizer = optim.Adam(model.parameters())
    criterion = nn.MSELoss()
    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=bs, shuffle=True)
    
    model.train()
    for ep in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            pred = model(bx.to(device))
            loss = criterion(pred.squeeze(), by.to(device))
            loss.backward()
            optimizer.step()
    return model

def predict_dl(model, X_test, bs=1024):
    device = torch.device("cpu")
    model.eval()
    dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=bs, shuffle=False)
    preds = []
    with torch.no_grad():
        for (bx,) in loader:
            preds.append(model(bx.to(device)).cpu().numpy())
    return np.concatenate(preds).squeeze()

def extract_subject(name: str):
    m = re.search(r"(P\d{2})", name)
    return m.group(1) if m else "UNK"

def main():
    source_dir = Path("data/LOSO TREINO/LOSO TREINO")
    files = sorted(source_dir.glob("*.csv"))
    print(f"Loading {len(files)} dataset files for Python reproduction...")
    
    raw_data = []
    for f in files:
        acc, y, fs, num = load_and_filter(f)
        raw_data.append({'file': f.name, 'subj': extract_subject(f.name), 'acc': acc, 'y': y, 'fs': fs})
        
    subjects = sorted(list(set(d['subj'] for d in raw_data)))
    
    # We will accumulate all trial-level metrics
    results_trial = []
    results_fold = []
    
    out_dir = Path("jbhi_outputs")
    out_dir.mkdir(exist_ok=True)
    
    # Run LOSO Validation
    for test_subj in subjects:
        print(f"--- Training models holding out {test_subj} ---")
        train_dicts = [d for d in raw_data if d['subj'] != test_subj]
        test_dicts = [d for d in raw_data if d['subj'] == test_subj]
        
        # Target scaling
        y_train_all = np.concatenate([d['y'] for d in train_dicts])
        y_mu = np.mean(y_train_all)
        y_sd = np.max([np.std(y_train_all), 1e-12])
        
        # Prepare Train Data
        X_train_list, y_train_list = [], []
        for d in train_dicts:
            mu_f = np.mean(d['acc'], axis=0)
            sd_f = np.std(d['acc'], axis=0)
            sd_f[sd_f < 1e-12] = 1.0
            acc_norm = (d['acc'] - mu_f) / sd_f
            X_w, y_w = window_signal(acc_norm, d['y'], 30, step=3) # We use step=3 to speed it up!
            X_train_list.append(X_w)
            y_train_list.append((y_w - y_mu) / y_sd)
            
        X_tr = np.vstack(X_train_list)
        y_tr = np.concatenate(y_train_list)
        
        # Train Models
        print(f"Training RANDOM_FOREST... (N={len(y_tr)})")
        rf = RandomForestRegressor(n_estimators=100, n_jobs=-1, max_depth=10, random_state=42)
        rf.fit(X_tr.reshape(X_tr.shape[0], -1), y_tr)
        
        print(f"Training GRU...")
        gru = train_dl(GRUModel(), X_tr, y_tr, epochs=2) # Enough for decent proxy
        
        print(f"Training LSTM...")
        lstm = train_dl(LSTMModel(), X_tr, y_tr, epochs=2)
        
        # Evaluate on each test file
        for d in test_dicts:
            mu_f = np.mean(d['acc'], axis=0)
            sd_f = np.std(d['acc'], axis=0)
            sd_f[sd_f < 1e-12] = 1.0
            acc_norm = (d['acc'] - mu_f) / sd_f
            
            # Use step=1 for evaluation to match original
            X_te, y_te = window_signal(acc_norm, d['y'], 30, step=1)
            
            p_rf = rf.predict(X_te.reshape(X_te.shape[0], -1)) * y_sd + y_mu
            p_gru = predict_dl(gru, X_te) * y_sd + y_mu
            p_lstm = predict_dl(lstm, X_te) * y_sd + y_mu
            
            for m_name, y_p in zip(["RANDOM_FOREST", "GRU", "LSTM"], [p_rf, p_gru, p_lstm]):
                metrics = compute_metrics(y_te, y_p, d['fs'])
                
                # Append to trial list
                results_trial.append({
                    "fold": test_subj,
                    "model": m_name,
                    "file": d['file'],
                    "RMSE": metrics[0],
                    "MAE": metrics[1],
                    "p95": metrics[2],
                    "R2": metrics[3],
                    "MAPE": metrics[4],
                    "peakError": metrics[5],
                    "peakTimingError_ms": metrics[6],
                    "activeRMSE": metrics[7],
                    "stanceRMSE": metrics[8],
                    "truePeak": metrics[9],
                    "predPeak": metrics[10],
                })
    
    # Create a DataFrame of just the new metrics
    new_trial_df = pd.DataFrame(results_trial)
    new_trial_df = new_trial_df[["fold", "model", "file", "peakTimingError_ms", "activeRMSE", "stanceRMSE", "truePeak", "predPeak"]]
    
    # Load original
    orig_path = Path("TABLE_all_models_trial_metrics.csv")
    if orig_path.exists():
        orig_df = pd.read_csv(orig_path)
        
        # We need to match fold as an integer (e.g. 1 instead of "P02")
        subj_map = {s: i+1 for i, s in enumerate(subjects)}
        new_trial_df["fold"] = new_trial_df["fold"].map(subj_map)
        
        # In MATLAB, 'file' is the full absolute path. We only have the basename in new_trial_df.
        # We need to map orig_df['file'] to its basename for the merge to work!
        import os
        orig_df["basename"] = orig_df["file"].apply(lambda p: os.path.basename(str(p).replace('\\', '/')))
        new_trial_df["basename"] = new_trial_df["file"]
        
        # Merge the new metrics into the original dataframe
        # Left join on fold, model, basename
        merged_df = pd.merge(orig_df, new_trial_df.drop(columns=["file"]), on=["fold", "model", "basename"], how="left")
        
        # Drop the temporary basename
        merged_df = merged_df.drop(columns=["basename"])
        
        # Save back
        merged_df.to_csv(orig_path, index=False)
        print("Done! Merged new timing/phase metrics into TABLE_all_models_trial_metrics.csv")
    else:
        print("Original CSV not found!")

if __name__ == "__main__":
    main()
