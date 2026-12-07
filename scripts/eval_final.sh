#!/usr/bin/env bash
# Calibrate temperature on the calibration split, then evaluate test/ood/validation.
# Usage: bash scripts/eval_final.sh <checkpoint_dir> <prepared_design_dir> <result_dir>
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PYTHON:-python}
MODEL_PATH=${MODEL_PATH:-models/Qwen3.5-4B}

CKPT=$1
DATA=$2
OUT=$3

$PY -m src.calibrate_jev \
    --checkpoint_dir "$CKPT" \
    --input_table "$DATA/calibration.jsonl" \
    --output_path "$OUT/calibration" \
    --batch_size 48 \
    --limit 0 \
    --device cuda:0 \
    --model_path "$MODEL_PATH"

$PY -m src.eval_jev \
    --checkpoint_dir "$CKPT" \
    --input_table "$DATA/test.jsonl" \
    --output_path "$OUT/test" \
    --batch_size 48 \
    --limit 0 \
    --temperature_path "$OUT/calibration/temperature.json" \
    --device cuda:0 \
    --model_path "$MODEL_PATH"

$PY -m src.eval_jev \
    --checkpoint_dir "$CKPT" \
    --input_table "$DATA/ood.jsonl" \
    --output_path "$OUT/ood" \
    --batch_size 48 \
    --limit 0 \
    --temperature_path "$OUT/calibration/temperature.json" \
    --device cuda:0 \
    --model_path "$MODEL_PATH"

$PY -m src.eval_jev \
    --checkpoint_dir "$CKPT" \
    --input_table "$DATA/validation.jsonl" \
    --output_path "$OUT/validation" \
    --batch_size 48 \
    --limit 0 \
    --temperature_path "$OUT/calibration/temperature.json" \
    --device cuda:0 \
    --model_path "$MODEL_PATH"