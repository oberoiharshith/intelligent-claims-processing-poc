import argparse
import os
import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

FEATURES = [
    "tier", "procedure", "diagnosis",
    "claimed_amount", "coverage_pct", "deductible", "annual_limit",
    "rule_covered"
]
TARGET = "approved"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)
    con = duckdb.connect(args.db_path)

    df = con.execute("SELECT * FROM claim_gold").fetchdf()
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=args.seed, stratify=y)

    cat = ["tier", "procedure", "diagnosis"]
    num = ["claimed_amount", "coverage_pct", "deductible", "annual_limit", "rule_covered"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
            ("num", "passthrough", num)
        ],
        remainder="drop"
    )

    # Logistic regression: interpretable baseline
    clf = LogisticRegression(max_iter=1500, n_jobs=None)

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba)
    acc = accuracy_score(y_test, pred)

    metrics = {"roc_auc": float(auc), "accuracy": float(acc), "n_test": int(len(y_test))}
    with open(os.path.join(args.model_dir, "metrics.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(metrics, f, indent=2)

    joblib.dump(pipe, os.path.join(args.model_dir, "model.joblib"))

    print("Saved model to", args.model_dir)
    print(metrics)

if __name__ == "__main__":
    main()
