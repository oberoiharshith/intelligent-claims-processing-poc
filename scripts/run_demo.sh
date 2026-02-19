#!/usr/bin/env bash
set -euo pipefail

python -m src.data.generate_synthetic_data --out-dir data/raw --n 2000
python -m src.data.build_gold_dataset --raw-dir data/raw --db-path data/warehouse.duckdb
python -m src.models.train --db-path data/warehouse.duckdb --model-dir artifacts/model
uvicorn src.api.app:app --reload --port 8000
