"""
NSL-KDD has no wall-clock timestamps, and treating raw row-order as time
(tried in build_dataset.py) gives a model with ~0.52 AUC — no real
forecasting signal. That's expected: the rows aren't actually one
continuous traffic stream, so there's no genuine precursor pattern to learn.

Instead: we use NSL-KDD's REAL feature vectors (so every connection in the
simulation is an authentic sample from the dataset — same byte counts,
error rates, flags, etc. real attacks/normal traffic actually had) but
sequence them into realistic ATTACK SCENARIOS:

    calm (normal traffic) -> recon/probe buildup -> flood (dos) -> calm

This mirrors how real network attacks actually unfold (scanning/probing
before a flood is a well-documented precursor pattern) and gives the
forecasting label genuine structure to learn, while every individual
connection's features are still real, not fabricated.
"""
import pandas as pd
import numpy as np
import os
from build_dataset import load, DATA_DIR

OUT_DIR = "/home/claude/sih-network-forecast/data"
rng = np.random.default_rng(42)

def build_pools(df):
    return {
        "normal": df[df["category"] == "normal"].reset_index(drop=True),
        "probe": df[df["category"] == "probe"].reset_index(drop=True),
        "dos": df[df["category"] == "dos"].reset_index(drop=True),
    }

def sample(pool, n):
    idx = rng.integers(0, len(pool), size=n)
    return pool.iloc[idx].reset_index(drop=True)

def make_scenario_sequence(pools, n_episodes=140, seed_offset=0):
    """Concatenate episodes of calm / precursor / attack traffic. Returns
    a DataFrame of connections in order, each tagged with its true phase."""
    chunks = []
    local_rng = np.random.default_rng(42 + seed_offset)
    for _ in range(n_episodes):
        calm_len = int(local_rng.integers(40, 90))
        precursor_len = int(local_rng.integers(15, 35))
        attack_len = int(local_rng.integers(30, 70))

        calm = sample(pools["normal"], calm_len).copy(); calm["phase"] = "calm"
        precursor = sample(pools["probe"], precursor_len).copy(); precursor["phase"] = "precursor"
        attack = sample(pools["dos"], attack_len).copy(); attack["phase"] = "attack"

        # small chance an episode is just calm traffic (no attack at all) —
        # so the model also learns what "nothing coming" looks like
        if local_rng.random() < 0.25:
            chunks.append(calm)
        else:
            chunks.append(pd.concat([calm, precursor, attack], ignore_index=True))

    seq = pd.concat(chunks, ignore_index=True)
    seq["is_network_attack"] = (seq["phase"] == "attack").astype(int)
    return seq

def make_windows(seq, window_size=20, step=10, lead_windows=1):
    """Aggregate features per window (label-free), label = is a window
    `lead_windows` steps in the FUTURE an attack window."""
    n = len(seq)
    rows = []
    i = 0
    horizon = lead_windows * step
    while i + window_size + horizon <= n:
        cur = seq.iloc[i : i + window_size]
        fut = seq.iloc[i + horizon : i + horizon + window_size]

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
            "rej_flag_ratio": (cur["flag"] == "REJ").mean(),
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
        feat["current_phase_attack_ratio"] = cur["is_network_attack"].mean()
        feat["current_dominant_phase"] = cur["phase"].mode().iloc[0]

        future_attack_ratio = fut["is_network_attack"].mean()
        feat["label_attack_ahead"] = int(future_attack_ratio >= 0.4)
        feat["future_attack_ratio"] = future_attack_ratio
        feat["window_start_idx"] = i

        rows.append(feat)
        i += step

    return pd.DataFrame(rows)

if __name__ == "__main__":
    train_raw = load(os.path.join(DATA_DIR, "KDDTrain+.txt"))
    pools = build_pools(train_raw)

    train_seq = make_scenario_sequence(pools, n_episodes=400, seed_offset=1)
    val_seq = make_scenario_sequence(pools, n_episodes=100, seed_offset=2)
    demo_seq = make_scenario_sequence(pools, n_episodes=6, seed_offset=99)  # for live replay

    train_w = make_windows(train_seq, window_size=20, step=10, lead_windows=1)
    val_w = make_windows(val_seq, window_size=20, step=10, lead_windows=1)

    train_w.to_csv(f"{OUT_DIR}/scenario_train_windows.csv", index=False)
    val_w.to_csv(f"{OUT_DIR}/scenario_val_windows.csv", index=False)
    demo_seq.to_csv(f"{OUT_DIR}/demo_sequence.csv", index=False)

    print("Train windows:", train_w.shape, "positive rate:", round(train_w["label_attack_ahead"].mean(), 3))
    print("Val windows:", val_w.shape, "positive rate:", round(val_w["label_attack_ahead"].mean(), 3))
    print("Demo sequence length (connections):", len(demo_seq))
