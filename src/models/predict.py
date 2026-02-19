from typing import Dict, Any, Tuple
import os
import joblib

FEATURES = [
    "tier", "procedure", "diagnosis",
    "claimed_amount", "coverage_pct", "deductible", "annual_limit",
    "rule_covered"
]

def load_model(model_dir: str):
    path = os.path.join(model_dir, "model.joblib")
    return joblib.load(path)

def predict_proba(model, row: Dict[str, Any]) -> float:
    import pandas as pd
    X = pd.DataFrame([{k: row.get(k) for k in FEATURES}])
    return float(model.predict_proba(X)[:, 1][0])
