"""
DeliveryIQ Starter (Class 5 TA Sprint) - File 2 of 4: train.py
==============================================================
Run from repo root:
  python week3/day2/08_deliveryiq_starter/train.py

Splits data cleanly (60/20/20 stratified), compares baseline vs candidate models on
validation rows, and saves the winning Pipeline to `artifacts/deliveryiq_v1.joblib`.
"""

from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import SAFE_FEATURES, TARGET_COL, add_domain_features, build_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
META_PATH = ROOT / "artifacts" / "metadata.json"
FN_COST, FP_COST = 3, 1  # assumption: a missed late order hurts 3x more than a false alarm


def metrics_at(y_true, prob, cutoff: float) -> dict:
    """Confusion counts, precision, recall, F1 and business cost at one cutoff."""
    pred = (prob >= cutoff).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, pred, labels=[0, 1]).ravel())
    return {
        "cutoff": cutoff, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 2),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 2),
        "F1": round(float(f1_score(y_true, pred, zero_division=0)), 2),
        "cost": FN_COST * fn + FP_COST * fp,
    }


def train_and_save() -> pd.DataFrame:
    """Compare baseline + candidate pipelines on validation and save the best model."""
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    X = orders[SAFE_FEATURES]
    y = orders[TARGET_COL]

    # Stratified 60 / 20 / 20 split (test stays sealed until all decisions are locked).
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )

    # All models are fitted on the same train rows and compared on the same validation rows.
    candidates = [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
        ("DecisionTree(depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
        ("RandomForest(depth=4)", RandomForestClassifier(n_estimators=200, max_depth=4, random_state=42)),
    ]

    rows = []
    best_name = ""
    best_f1 = -1.0
    best_pipe = None

    for name, clf in candidates:
        pipe = build_pipeline(clf).fit(X_train, y_train)
        val_preds = pipe.predict(X_val)
        val_f1 = f1_score(y_val, val_preds, zero_division=0)
        rows.append({
            "Model": name,
            "Val Precision": round(precision_score(y_val, val_preds, zero_division=0), 2),
            "Val Recall": round(recall_score(y_val, val_preds, zero_division=0), 2),
            "Val F1": round(val_f1, 2),
        })
        if name != "DummyClassifier" and val_f1 > best_f1:
            best_f1 = val_f1
            best_name = name
            best_pipe = pipe

    assert best_pipe is not None
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)

    # Cutoff is chosen on validation only: lowest cost, then the one closest to 0.35.
    val_prob = best_pipe.predict_proba(X_val)[:, 1]
    sweep = [metrics_at(y_val, val_prob, c / 100) for c in range(20, 65, 5)]
    chosen = min(sweep, key=lambda m: (m["cost"], abs(m["cutoff"] - 0.35)))
    cutoff = chosen["cutoff"]

    # Sealed test is scored once, after model and cutoff are locked.
    test = metrics_at(y_test, best_pipe.predict_proba(X_test)[:, 1], cutoff)

    META_PATH.write_text(json.dumps(
        {"model": best_name, "cutoff": cutoff, "validation": chosen, "test": test}, indent=2
    ))
    scoreboard = pd.DataFrame(rows)
    print("=== DeliveryIQ Validation Scoreboard ===")
    print(scoreboard.to_string(index=False))
    print(f"\nSaved winner ({best_name}, val F1={best_f1:.2f}) -> {ARTIFACT_PATH}")
    print("\n=== Cutoff sweep (validation) ===")
    print(pd.DataFrame(sweep).to_string(index=False))
    print(f"\nChosen cutoff: {cutoff}\nValidation: {chosen}\nSealed test: {test}")

    errors = X_val.assign(actual=y_val, prob_late=val_prob.round(3))
    errors["warned"] = (val_prob >= cutoff).astype(int)
    print("\n=== Validation mistakes ===")
    print(errors[errors["actual"] != errors["warned"]].to_string())

    print("\n=== Subgroups (validation) ===")
    for col in ["is_rainy", "is_peak_hour"]:
        for value in [0, 1]:
            mask = (X_val[col] == value).to_numpy()
            m = metrics_at(y_val[mask], val_prob[mask], cutoff)
            print(f"{col}={value}: n={mask.sum()} late={int(y_val[mask].sum())} {m}")
    return scoreboard


if __name__ == "__main__":
    train_and_save()
