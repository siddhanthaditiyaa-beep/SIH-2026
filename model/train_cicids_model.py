import pandas as pd
import numpy as np
import json
import os
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

DATA_DIR = "/home/claude/sih-network-forecast/data"
MODEL_DIR = "/home/claude/sih-network-forecast/model"

NON_FEATURE_COLS = {
    "label_attack_ahead", "future_attack_ratio", "window_start_idx",
    "current_attack_ratio",  # derived from ground-truth labels -- not knowable live, must exclude
}
LABEL = "label_attack_ahead"

def main():
    train_df = pd.read_csv(f"{DATA_DIR}/cicids_train_windows.csv")
    val_df = pd.read_csv(f"{DATA_DIR}/cicids_val_windows.csv")

    features = [c for c in train_df.columns if c not in NON_FEATURE_COLS]

    X_train, y_train = train_df[features].fillna(0), train_df[LABEL]
    X_val, y_val = val_df[features].fillna(0), val_df[LABEL]

    model = XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.07,
        subsample=0.9,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    val_proba = model.predict_proba(X_val)[:, 1]

    metrics = {
        "dataset": "CICIDS2017 (real, chronologically time-ordered) — Friday PortScan capture",
        "split_method": "time-based (train=earliest 70%, val=next 15%, demo=final 15%) — no random shuffling, avoids leaking future into training",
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

    importances = sorted(zip(features, model.feature_importances_.tolist()), key=lambda t: -t[1])
    metrics["top_features"] = [{"feature": f, "importance": round(v, 4)} for f, v in importances[:8]]

    model.save_model(f"{MODEL_DIR}/forecast_model.json")
    with open(f"{MODEL_DIR}/feature_list.json", "w") as f:
        json.dump(features, f)
    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
