"""
Genuine generalization test: train a BINARY attack-ahead classifier using
ONLY Wednesday's traffic (DoS Hulk/GoldenEye/Slowloris/Slowhttptest), then
test it on Friday's traffic (PortScan/DDoS) -- attack types the model has
NEVER seen. If this still works reasonably, it's evidence the model learned
genuine "something bad is building up" signal, not just memorized one
attack type's specific signature.
"""
import pandas as pd
import json
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score
from xgboost import XGBClassifier

DATA_DIR = "/home/claude/sih-network-forecast/data"
MODEL_DIR = "/home/claude/sih-network-forecast/model"

NON_FEATURE_COLS = {
    "label_attack_ahead", "future_attack_ratio", "future_attack_type",
    "window_start_idx", "current_attack_ratio", "source_day",
}
LABEL = "label_attack_ahead"

def main():
    train = pd.read_csv(f"{DATA_DIR}/crossday_train_wed.csv")
    test = pd.read_csv(f"{DATA_DIR}/crossday_test_fri.csv")

    features = [c for c in train.columns if c not in NON_FEATURE_COLS]
    X_train, y_train = train[features].fillna(0), train[LABEL]
    X_test, y_test = test[features].fillna(0), test[LABEL]

    model = XGBClassifier(
        n_estimators=250, max_depth=5, learning_rate=0.07,
        subsample=0.9, colsample_bytree=0.8, eval_metric="logloss", random_state=42,
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "description": "Train on Wednesday (DoS Hulk/GoldenEye/Slowloris/Slowhttptest) ONLY, test on Friday (PortScan/DDoS) -- attack types never seen during training.",
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "test_positive_rate": round(y_test.mean(), 4),
    }
    with open(f"{MODEL_DIR}/crossday_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
