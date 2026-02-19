from typing import Dict
import json
import os

def load_training_metrics(model_dir: str) -> Dict:
    path = os.path.join(model_dir, "metrics.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
