#!/usr/bin/env bash
# Zero-shot generation baseline of the frozen backbone on a validation sample.
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PYTHON:-python}
MODEL_PATH=${MODEL_PATH:-models/Qwen3.5-4B}
DATA_DIR=${DATA_DIR:-data/Open-Jev-v1.1}
RUNS_DIR=${RUNS_DIR:-runs}

$PY -m src.zero_shot_baseline \
    --dataset_dir "$DATA_DIR" \
    --model_path "$MODEL_PATH" \
    --split validation \
    --rows 300 \
    --output_path "$RUNS_DIR/zero_shot_baseline_300.json" \
    --device cuda:0