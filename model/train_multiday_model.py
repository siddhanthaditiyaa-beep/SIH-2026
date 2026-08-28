import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier

DATA_DIR = "/home/claude/sih-network-forecast/data"
MODEL_DIR = "/home/claude/sih-network-forecast/model"

NON_FEATURE_COLS = {
    "label_attack_ahead", "future_attack_ratio", "future_attack_type",
    "window_start_idx", "current_attack_ratio", "source_day",
}
LABEL = "future_attack_type"

def main():
    train_df = pd.read_csv(f"{DATA_DIR}/multi_train_windows.csv")
    val_df = pd.read_csv(f"{DATA_DIR}/multi_val_windows.csv")

    features = [c for c in train_df.columns if c not in NON_FEATURE_COLS]

    le = LabelEncoder()
    y_train = le.fit_transform(train_df[LABEL])
    # val may not contain all classes seen in train (confirmed: Wednesday's
    # attack types have no held-out examples in this particular time split --
    # documented honestly in the README) -- encode with the same encoder,
    # dropping any val rows with a label unseen at fit time (none expected,
    # but guards against a crash if the data changes).
    val_mask = val_df[LABEL].isin(le.classes_)
    y_val = le.transform(val_df.loc[val_mask, LABEL])
    X_train = train_df[features].fillna(0)
    X_val = val_df.loc[val_mask, features].fillna(0)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.07,
        subsample=0.9,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    acc = accuracy_score(y_val, val_pred)
    classes_in_val_idx = sorted(set(y_val.tolist()) | set(val_pred.tolist()))
    report = classification_report(
        y_val, val_pred,
        labels=classes_in_val_idx,
        target_names=[le.classes_[i] for i in classes_in_val_idx],
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_val, val_pred, labels=classes_in_val_idx).tolist()

    classes_in_val = sorted(val_df.loc[val_mask, LABEL].unique().tolist())
    classes_train_only = sorted(set(le.classes_) - set(classes_in_val))

    metrics = {
        "model_type": "multi-class attack-type forecaster (XGBoost)",
        "dataset": "CICIDS2017 multi-day: Wednesday (DoS Hulk/GoldenEye/Slowloris/Slowhttptest) + Friday PortScan + Friday DDoS",
        "classes": le.classes_.tolist(),
        "accuracy": round(acc, 4),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "per_class_report": report,
        "confusion_matrix": cm,
        "note": (
            "Classes present in TRAIN but with zero held-out VAL examples: "
            f"{classes_train_only}. This happens because Wednesday's chronological "
            "time-based split placed the DoS Hulk/GoldenEye/Slowloris/Slowhttptest-heavy "
            "region mostly in the training portion of that file. Val accuracy above is "
            "computed only over classes that do have held-out examples "
            f"({classes_in_val}). See crossday_metrics.json for a genuine held-out "
            "generalization check that specifically tests on a different day's data."
        ),
    }

    model.save_model(f"{MODEL_DIR}/multiclass_model.json")
    with open(f"{MODEL_DIR}/multiclass_features.json", "w") as f:
        json.dump(features, f)
    with open(f"{MODEL_DIR}/multiclass_labels.json", "w") as f:
        json.dump(le.classes_.tolist(), f)
    with open(f"{MODEL_DIR}/multiclass_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Accuracy (on classes with val coverage): {acc:.4f}")
    print("Classes:", le.classes_.tolist())
    print("Classes with NO val coverage:", classes_train_only)

if __name__ == "__main__":
    main()
