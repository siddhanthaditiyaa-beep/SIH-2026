import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

DATA_DIR = "/home/claude/sih-network-forecast/data"
MODEL_DIR = "/home/claude/sih-network-forecast/model"

FEATURES = [
    "conn_count","mean_duration","mean_src_bytes","mean_dst_bytes","std_src_bytes",
    "zero_dst_bytes_ratio","distinct_services","distinct_flags","syn_flag_ratio",
    "rej_flag_ratio","mean_serror_rate","mean_rerror_rate","mean_same_srv_rate",
    "mean_diff_srv_rate","mean_count","mean_srv_count","mean_dst_host_count",
    "mean_dst_host_srv_count","mean_dst_host_serror_rate","logged_in_ratio",
    "tcp_ratio","udp_ratio","icmp_ratio",
]
LABEL = "label_attack_ahead"

def main():
    train_df = pd.read_csv(f"{DATA_DIR}/scenario_train_windows.csv")
    val_df = pd.read_csv(f"{DATA_DIR}/scenario_val_windows.csv")

    X_train = train_df[FEATURES].fillna(0)
    y_train = train_df[LABEL]
    X_val = val_df[FEATURES].fillna(0)
    y_val = val_df[LABEL]

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    val_proba = model.predict_proba(X_val)[:, 1]

    metrics = {
        "precision": round(precision_score(y_val, val_pred), 4),
        "recall": round(recall_score(y_val, val_pred), 4),
        "f1": round(f1_score(y_val, val_pred), 4),
        "roc_auc": round(roc_auc_score(y_val, val_proba), 4),
        "val_positive_rate": round(y_val.mean(), 4),
        "n_train": len(X_train),
        "n_val": len(X_val),
    }
    cm = confusion_matrix(y_val, val_pred).tolist()
    metrics["confusion_matrix"] = {"labels": ["no_attack_next", "attack_next"], "matrix": cm}

    importances = sorted(
        zip(FEATURES, model.feature_importances_.tolist()),
        key=lambda t: -t[1]
    )
    metrics["top_features"] = [{"feature": f, "importance": round(v, 4)} for f, v in importances[:8]]

    joblib.dump(model, f"{MODEL_DIR}/forecast_model.joblib")
    # Native XGBoost format — stable across xgboost versions/OSes, unlike
    # joblib/pickle which broke when loaded with a different xgboost version
    # on the user's Windows machine ("input stream corrupted").
    model.save_model(f"{MODEL_DIR}/forecast_model.json")
    with open(f"{MODEL_DIR}/feature_list.json", "w") as f:
        json.dump(FEATURES, f)
    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
