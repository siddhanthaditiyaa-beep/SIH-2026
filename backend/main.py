import asyncio
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = f"{BASE}/model/multiclass_model.json"
FEATURES_PATH = f"{BASE}/model/multiclass_features.json"
LABELS_PATH = f"{BASE}/model/multiclass_labels.json"
METRICS_PATH = f"{BASE}/model/multiclass_metrics.json"
CROSSDAY_METRICS_PATH = f"{BASE}/model/crossday_metrics.json"
BASELINE_PATH = f"{BASE}/model/multiclass_baseline.json"
DEMO_WINDOWS_PATH = f"{BASE}/data/demo_windows.csv"

RISK_ALERT_THRESHOLD = 0.6

FEATURE_LABELS = {
    "distinct_dst_ports": "distinct destination ports touched",
    "syn_ratio": "share of connections with SYN flag",
    "rst_ratio": "share of connections with RST flag",
    "zero_fwd_len_ratio": "share of connections with zero forward payload",
    "mean_PSH Flag Count": "average PSH flag count per connection",
    "mean_Flow Duration": "average flow duration",
    "mean_Fwd Packet Length Mean": "average forward packet length",
    "mean_Fwd Packet Length Max": "max forward packet length (avg)",
    "mean_Total Length of Fwd Packets": "average total forward bytes",
    "mean_Max Packet Length": "average max packet length",
    "std_Bwd Packet Length Mean": "variability in backward packet length",
    "mean_Destination Port": "average destination port number",
    "mean_Flow IAT Mean": "average time between packets in a flow",
    "mean_Flow Bytes/s": "average flow byte rate",
}

RECOMMENDED_ACTIONS = {
    "PortScan": "Block source IP at firewall; enable port-scan rate limiting / IDS signature alerting.",
    "DDoS": "Engage upstream DDoS mitigation / scrubbing; rate-limit or blackhole source ranges.",
    "DoS Hulk": "Enable rate-limiting on web server connections; deploy a reverse-proxy request-flood filter.",
    "DoS GoldenEye": "Apply HTTP request-rate limiting; consider a WAF rule for slow/keep-alive abuse.",
    "DoS slowloris": "Reduce server connection timeout; enable mod_reqtimeout / Slowloris-specific mitigations.",
    "DoS Slowhttptest": "Enable request timeout limits; monitor for incomplete HTTP requests held open.",
    "BENIGN": None,
}

DISPLAY_NAMES = {
    "PortScan": "Port Scan (Reconnaissance)",
    "DDoS": "DDoS Flood",
    "DoS Hulk": "DoS Flood (Hulk)",
    "DoS GoldenEye": "DoS Flood (GoldenEye)",
    "DoS slowloris": "Slow-Rate DoS (Slowloris)",
    "DoS Slowhttptest": "Slow-Rate DoS (Slowhttptest)",
}

app = FastAPI(title="Network Attack Forecasting API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = XGBClassifier()
model.load_model(MODEL_PATH)
with open(FEATURES_PATH) as f:
    FEATURES = json.load(f)
with open(LABELS_PATH) as f:
    CLASS_LABELS = json.load(f)  # index -> class name, alphabetical from LabelEncoder
with open(METRICS_PATH) as f:
    METRICS = json.load(f)
with open(CROSSDAY_METRICS_PATH) as f:
    CROSSDAY_METRICS = json.load(f)
with open(BASELINE_PATH) as f:
    BASELINE = json.load(f)

demo_df = pd.read_csv(DEMO_WINDOWS_PATH)
booster = model.get_booster()
BENIGN_IDX = CLASS_LABELS.index("BENIGN")


def readable(feat: str) -> str:
    return FEATURE_LABELS.get(feat, feat.replace("mean_", "avg ").replace("std_", "variability in "))


def explain_prediction(x_row: pd.DataFrame, predicted_class_idx: int, top_n: int = 3):
    """Per-prediction explanation using XGBoost's native contribution scores
    for the SPECIFIC predicted class, not just global importance."""
    dmat = xgb.DMatrix(x_row, feature_names=FEATURES)
    contribs = booster.predict(dmat, pred_contribs=True)
    # multi-class output shape: (n_samples, n_classes, n_features + 1)
    class_contribs = contribs[0][predicted_class_idx]
    feature_contribs = list(zip(FEATURES, class_contribs[:-1]))
    feature_contribs.sort(key=lambda t: -t[1])

    reasons = []
    for feat, contrib in feature_contribs[:top_n]:
        if contrib <= 0:
            continue
        current_val = float(x_row.iloc[0][feat])
        baseline_val = BASELINE.get(feat, 0)
        reasons.append({
            "feature": readable(feat),
            "current_value": round(current_val, 2),
            "normal_value": round(baseline_val, 2),
        })
    return reasons


@app.get("/health")
def health():
    return {"status": "ok", "windows_loaded": len(demo_df)}


@app.get("/metrics")
def metrics():
    return {
        "multiclass": METRICS,
        "crossday_generalization": CROSSDAY_METRICS,
        # kept flat for the existing frontend metrics bar
        "precision": METRICS["per_class_report"].get("weighted avg", {}).get("precision", 0),
        "recall": METRICS["per_class_report"].get("weighted avg", {}).get("recall", 0),
        "f1": METRICS["per_class_report"].get("weighted avg", {}).get("f1-score", 0),
        "roc_auc": CROSSDAY_METRICS["roc_auc"],
        "n_train": METRICS["n_train"],
        "n_val": METRICS["n_val"],
    }


@app.get("/scenario-length")
def scenario_length():
    return {"n_windows": len(demo_df), "seconds_per_step": float(demo_df["seconds_per_step"].iloc[0])}


@app.websocket("/ws/replay")
async def replay(ws: WebSocket):
    await ws.accept()
    try:
        speed = 1.0
        params = ws.query_params
        if "speed" in params:
            try:
                speed = float(params["speed"])
            except ValueError:
                speed = 1.0

        for _, row in demo_df.iterrows():
            X = pd.DataFrame([row[FEATURES].fillna(0)])
            proba = model.predict_proba(X)[0]
            predicted_idx = int(np.argmax(proba))
            predicted_class = CLASS_LABELS[predicted_idx]
            risk = float(1.0 - proba[BENIGN_IDX])  # overall "something bad" risk
            alert = risk >= RISK_ALERT_THRESHOLD and predicted_class != "BENIGN"

            attack_type = DISPLAY_NAMES.get(predicted_class, predicted_class) if alert else None
            action = RECOMMENDED_ACTIONS.get(predicted_class) if alert else None
            reasons = explain_prediction(X, predicted_idx) if alert else []

            traditional_detected = bool(row.get("current_attack_ratio", 0) >= 0.5)

            payload = {
                "t_seconds": float(row["t_seconds"]),
                "window_index": int(row.name),
                "risk_score": round(risk * 100, 1),
                "alert": bool(alert),
                "predicted_attack_type": attack_type,
                "recommended_action": action,
                "reasons": reasons,
                "current_phase": row["current_phase_label"],
                "traffic_signal": round(float(row.get("mean_Flow Duration", 0)), 2),
                "conn_count": 100,
                "distinct_dst_ports": int(row.get("distinct_dst_ports", 0)),
                "traditional_ids_detected": traditional_detected,
            }
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(0.5 / speed)

        await ws.send_text(json.dumps({"event": "replay_complete"}))
    except WebSocketDisconnect:
        pass
