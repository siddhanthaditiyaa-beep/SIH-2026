"""
Builds a FORECASTING dataset from NSL-KDD.

NSL-KDD gives one row per network connection (already feature-engineered:
duration, bytes, error rates, etc.) with an attack label per connection.
There's no wall-clock timestamp, but row order is sequential, so we treat
consecutive connections as arriving over time (a standard treatment for
this dataset in temporal/streaming IDS research).

We bucket connections into sliding windows (simulating short time windows
of live traffic), compute AGGREGATE traffic statistics per window (the
kind of thing you could compute in real time, with no knowledge of attack
labels), and label each window with whether an attack SURGE occurs in the
window right after it. That next-window label is what makes this a
forecasting problem rather than a detection problem: the model only ever
sees window t's raw traffic shape and has to predict window t+1's attack
state.
"""
import pandas as pd
import numpy as np
import os

DATA_DIR = "/home/claude/sih-network-forecast/data/nslkdd"
OUT_DIR = "/home/claude/sih-network-forecast/data"

COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
    "root_shell","su_attempted","num_root","num_file_creations","num_shells",
    "num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count",
    "srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
    "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label","difficulty"
]

attack_map = {}
with open(os.path.join(DATA_DIR, "Attack Types.csv"), "rb") as f:
    raw = f.read().decode("utf-8", errors="ignore")
for line in raw.replace("\r", "\n").splitlines():
    line = line.strip()
    if not line or "," not in line:
        continue
    name, cat = line.split(",")
    attack_map[name.strip()] = cat.strip()

def load(path):
    df = pd.read_csv(path, names=COLS, header=None)
    df["category"] = df["label"].map(attack_map).fillna("unknown")
    df["is_attack"] = (df["category"] != "normal").astype(int)
    df["is_network_attack"] = df["category"].isin(["dos", "probe"]).astype(int)
    return df

def make_windows(df, window_size=30, step=15, attack_threshold=0.5):
    n = len(df)
    rows = []
    i = 0
    while i + 2 * window_size <= n:
        cur = df.iloc[i : i + window_size]
        nxt = df.iloc[i + window_size : i + 2 * window_size]

        feat = {
            "conn_count": len(cur),
            "mean_duration": cur["duration"].mean(),
            "mean_src_bytes": cur["src_bytes"].mean(),
            "mean_dst_bytes": cur["dst_bytes"].mean(),
            "std_src_bytes": cur["src_bytes"].std(ddof=0),
            "zero_dst_bytes_ratio": (cur["dst_bytes"] == 0).mean(),
            "distinct_services": cur["service"].nunique(),
            "distinct_flags": cur["flag"].nunique(),
            "syn_flag_ratio": (cur["flag"] == "S0").mean(),
            "mean_serror_rate": cur["serror_rate"].mean(),
            "mean_rerror_rate": cur["rerror_rate"].mean(),
            "mean_same_srv_rate": cur["same_srv_rate"].mean(),
            "mean_diff_srv_rate": cur["diff_srv_rate"].mean(),
            "mean_count": cur["count"].mean(),
            "mean_srv_count": cur["srv_count"].mean(),
            "mean_dst_host_count": cur["dst_host_count"].mean(),
            "mean_dst_host_srv_count": cur["dst_host_srv_count"].mean(),
            "mean_dst_host_serror_rate": cur["dst_host_serror_rate"].mean(),
            "logged_in_ratio": cur["logged_in"].mean(),
            "tcp_ratio": (cur["protocol_type"] == "tcp").mean(),
            "udp_ratio": (cur["protocol_type"] == "udp").mean(),
            "icmp_ratio": (cur["protocol_type"] == "icmp").mean(),
        }
        feat["current_attack_ratio"] = cur["is_network_attack"].mean()

        next_attack_ratio = nxt["is_network_attack"].mean()
        feat["label_next_window_attack"] = int(next_attack_ratio >= attack_threshold)
        feat["next_attack_ratio"] = next_attack_ratio
        feat["next_dominant_category"] = (
            nxt.loc[nxt["is_attack"] == 1, "category"].mode().iloc[0]
            if nxt["is_attack"].sum() > 0 else "none"
        )

        rows.append(feat)
        i += step

    return pd.DataFrame(rows)

if __name__ == "__main__":
    train_raw = load(os.path.join(DATA_DIR, "KDDTrain+.txt"))
    test_raw = load(os.path.join(DATA_DIR, "KDDTest+.txt"))

    train_w = make_windows(train_raw, window_size=30, step=15, attack_threshold=0.5)
    test_w = make_windows(test_raw, window_size=30, step=15, attack_threshold=0.5)

    train_w.to_csv(os.path.join(OUT_DIR, "train_windows.csv"), index=False)
    test_w.to_csv(os.path.join(OUT_DIR, "test_windows.csv"), index=False)

    print("Train windows:", train_w.shape, "positive rate:", round(train_w["label_next_window_attack"].mean(), 3))
    print("Test windows:", test_w.shape, "positive rate:", round(test_w["label_next_window_attack"].mean(), 3))
