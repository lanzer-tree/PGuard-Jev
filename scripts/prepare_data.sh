#!/usr/bin/env bash
# Render Open-Jev splits into PGuard marker jsonl for both probe designs.
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
PY=${PYTHON:-python}
MODEL_PATH=${MODEL_PATH:-models/Qwen3.5-4B}
DATA_DIR=${DATA_DIR:-data/Open-Jev-v1.1}
PREPARED_DIR=${PREPARED_DIR:-data/jev_prepared}

$PY -m src.prepare_jev_data \
    --dataset_dir "$DATA_DIR" \
    --model_path "$MODEL_PATH" \
    --output_dir "$PREPARED_DIR" \
    --design slot \
    --max_length 2048 \
    --splits train,calibration,validation,test,ood

$PY -m src.prepare_jev_data \
    --dataset_dir "$DATA_DIR" \
    --model_path "$MODEL_PATH" \
    --output_dir "$PREPARED_DIR" \
    --design option \
    --max_length 2048 \
    --splits train,calibration,validation,test,ood