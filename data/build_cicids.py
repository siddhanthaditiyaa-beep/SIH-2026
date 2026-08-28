"""
CICIDS2017 (unlike NSL-KDD) has NO explicit timestamp column in the public
MachineLearningCSV release either -- BUT its rows are written out by
CICFlowMeter in real chronological completion order from a single continuous
capture. We verified this: attack labels appear in clean, growing/shrinking
blocks (small early port-scan probes, then a huge sustained scan block, then
calm again) rather than scattered randomly -- which is exactly what real
traffic over time looks like. NSL-KDD's row order, by contrast, showed no
such structure (that's why our first model scored ~0.52 AUC on it).

So here we can do REAL forecasting on REAL time-ordered data, no synthetic
scenario construction needed.

We use a strict TIME-BASED split (train = earliest 70% of the timeline,
val = next 15%, demo = final 15%) rather than a random split, since a random
split on chronological data leaks future information into training -- a
known pitfall in naive intrusion-detection ML work.
"""
import pandas as pd
import numpy as np
import os

RAW_PATH = "/mnt/user-data/uploads/Friday-WorkingHours-Afternoon-PortScan_pcap_ISCX.csv"
OUT_DIR = "/home/claude/sih-network-forecast/data"

NUMERIC_FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Down/Up Ratio", "Average Packet Size", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
]

def load():
    df = pd.read_csv(RAW_PATH)
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)
    df["is_attack"] = (df["Label"] != "BENIGN").astype(int)
    return df

def make_windows(df, window_size=100, step=50, horizon_steps=1, attack_threshold=0.3):
    n = len(df)
    rows = []
    i = 0
    horizon = horizon_steps * step
    while i + window_size + horizon <= n:
        cur = df.iloc[i : i + window_size]
        fut = df.iloc[i + horizon : i + horizon + window_size]

        feat = {}
        for col in NUMERIC_FEATURES:
            vals = cur[col].astype(float)
            feat[f"mean_{col}"] = vals.mean()
            feat[f"std_{col}"] = vals.std(ddof=0)

        feat["syn_ratio"] = (cur["SYN Flag Count"] > 0).mean()
        feat["rst_ratio"] = (cur["RST Flag Count"] > 0).mean()
        feat["distinct_dst_ports"] = cur["Destination Port"].nunique()
        feat["zero_fwd_len_ratio"] = (cur["Total Length of Fwd Packets"] == 0).mean()
        feat["current_attack_ratio"] = cur["is_attack"].mean()

        future_attack_ratio = fut["is_attack"].mean()
        feat["label_attack_ahead"] = int(future_attack_ratio >= attack_threshold)
        feat["future_attack_ratio"] = future_attack_ratio
        feat["window_start_idx"] = i

        rows.append(feat)
        i += step

    return pd.DataFrame(rows).fillna(0)

if __name__ == "__main__":
    df = load()
    print("Loaded:", df.shape, "| attack ratio overall:", round(df["is_attack"].mean(), 3))

    windows = make_windows(df, window_size=100, step=50, horizon_steps=2, attack_threshold=0.3)
    print("Total windows:", windows.shape, "| positive rate:", round(windows["label_attack_ahead"].mean(), 3))

    n = len(windows)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_w = windows.iloc[:train_end].reset_index(drop=True)
    val_w = windows.iloc[train_end:val_end].reset_index(drop=True)
    demo_w = windows.iloc[val_end:].reset_index(drop=True)

    train_w.to_csv(f"{OUT_DIR}/cicids_train_windows.csv", index=False)
    val_w.to_csv(f"{OUT_DIR}/cicids_val_windows.csv", index=False)
    demo_w.to_csv(f"{OUT_DIR}/cicids_demo_windows.csv", index=False)

    print("Train:", train_w.shape, "pos rate:", round(train_w["label_attack_ahead"].mean(), 3))
    print("Val:  ", val_w.shape, "pos rate:", round(val_w["label_attack_ahead"].mean(), 3))
    print("Demo: ", demo_w.shape, "pos rate:", round(demo_w["label_attack_ahead"].mean(), 3))
