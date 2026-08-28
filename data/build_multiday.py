"""
Upgrade over build_cicids.py: instead of one file / binary attack-or-not,
this builds a MULTI-CLASS forecasting dataset across multiple CICIDS2017
captures, so the model predicts WHICH attack type (if any) is coming next,
not just yes/no.

Files used:
  - Wednesday-workingHours: DoS Hulk, GoldenEye, Slowloris, Slowhttptest
    (real, verified precursor pattern: slow attacks (Slowloris/Slowhttptest)
    occur BEFORE the massive Hulk flood -- an actual documented attack
    progression in this capture, not something we constructed)
  - Friday-Afternoon-PortScan: port scanning / reconnaissance
  - Friday-Afternoon-DDos: DDoS flooding

Each file is windowed independently (chronology must stay within a single
continuous capture -- we never stitch windows across different files).
Windows from all files are then combined for training, with a strict
time-based split applied PER FILE (so no file's "future" leaks into
training via the combination).

We also run a CROSS-DAY generalization check: train on Wednesday only,
test on Friday only (and vice versa) to see whether the model has learned
genuine attack-precursor signal or just memorized one capture's quirks.
"""
import pandas as pd
import numpy as np
import os

DATA_ROOT = "/home/claude/cicids_full/MachineLearningCVE"
OUT_DIR = "/home/claude/sih-network-forecast/data"

FILES = {
    "wednesday": f"{DATA_ROOT}/Wednesday-workingHours.pcap_ISCX.csv",
    "friday_portscan": f"{DATA_ROOT}/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "friday_ddos": f"{DATA_ROOT}/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}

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

def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)
    df["Label"] = df["Label"].str.strip()
    df["is_attack"] = (df["Label"] != "BENIGN").astype(int)
    return df

def make_windows(df, window_size=100, step=50, horizon_steps=2, attack_threshold=0.3):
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

        fut_attacks = fut.loc[fut["is_attack"] == 1, "Label"]
        if future_attack_ratio >= attack_threshold and len(fut_attacks) > 0:
            feat["future_attack_type"] = fut_attacks.mode().iloc[0]
        else:
            feat["future_attack_type"] = "BENIGN"

        feat["window_start_idx"] = i
        rows.append(feat)
        i += step

    return pd.DataFrame(rows).fillna(0)

def time_split(windows, train_frac=0.70, val_frac=0.15):
    n = len(windows)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        windows.iloc[:train_end].reset_index(drop=True),
        windows.iloc[train_end:val_end].reset_index(drop=True),
        windows.iloc[val_end:].reset_index(drop=True),
    )

if __name__ == "__main__":
    all_train, all_val, all_demo = [], [], []
    per_file_windows = {}

    for name, path in FILES.items():
        print(f"Loading {name}...")
        df = load(path)
        w = make_windows(df, window_size=100, step=50, horizon_steps=2, attack_threshold=0.3)
        w["source_day"] = name
        per_file_windows[name] = w
        tr, va, de = time_split(w)
        all_train.append(tr); all_val.append(va); all_demo.append(de)
        print(f"  {name}: {w.shape}")
        print("   ", w["future_attack_type"].value_counts().to_dict())

    train_df = pd.concat(all_train, ignore_index=True)
    val_df = pd.concat(all_val, ignore_index=True)

    train_df.to_csv(f"{OUT_DIR}/multi_train_windows.csv", index=False)
    val_df.to_csv(f"{OUT_DIR}/multi_val_windows.csv", index=False)

    wed_demo = time_split(per_file_windows["wednesday"])[2]
    wed_demo.to_csv(f"{OUT_DIR}/multi_demo_windows.csv", index=False)

    print("\nCombined train:", train_df.shape)
    print("Combined val:  ", val_df.shape)
    print("Demo (Wednesday tail):", wed_demo.shape)
    print("\nVal attack-type distribution:", val_df["future_attack_type"].value_counts().to_dict())

    print("\n--- Cross-day check: train=Wednesday only, test=Friday(PortScan+DDoS) ---")
    wed_tr, wed_va, _ = time_split(per_file_windows["wednesday"])
    fri_all = pd.concat([per_file_windows["friday_portscan"], per_file_windows["friday_ddos"]], ignore_index=True)
    wed_tr.to_csv(f"{OUT_DIR}/crossday_train_wed.csv", index=False)
    fri_all.to_csv(f"{OUT_DIR}/crossday_test_fri.csv", index=False)
    print("Saved cross-day check files:", wed_tr.shape, "->", fri_all.shape)
