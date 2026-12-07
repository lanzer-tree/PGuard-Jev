#!/usr/bin/env bash
# Design experiment: per-option binary markers + shared head, listwise loss.
# Stratified 30k subset, 1 epoch.
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PYTHON:-python}
MODEL_PATH=${MODEL_PATH:-models/Qwen3.5-4B}
PREPARED_DIR=${PREPARED_DIR:-data/jev_prepared}
RUNS_DIR=${RUNS_DIR:-runs}

$PY -m src.make_subset \
    --input_table "$PREPARED_DIR/option/train.jsonl" \
    --output_table "$PREPARED_DIR/option/train_subset30k.jsonl" \
    --rows 30000 \
    --seed 42

$PY -m src.make_subset \
    --input_table "$PREPARED_DIR/option/validation.jsonl" \
    --output_table "$PREPARED_DIR/option/validation_subset6k.jsonl" \
    --rows 6000 \
    --seed 42

torchrun --standalone --nproc_per_node=1 -m src.train_jev \
    --job_name option_subset30k \
    --model_name_or_path "$MODEL_PATH" \
    --train_table "$PREPARED_DIR/option/train_subset30k.jsonl" \
    --val_table "$PREPARED_DIR/option/validation_subset6k.jsonl" \
    --output_path "$RUNS_DIR/option_subset30k" \
    --design option \
    --loss_type listwise \
    --max_length 2048 \
    --batch_size 32 \
    --epochs 1 \
    --learning_rate 5e-5 \
    --accumulation_steps 1 \
    --dropout_prob 0.1 \
    --dropout_type stable \
    --feature_layers all \
    --marker_sight 1,16 \
    --overlap_mode front \
    --max_options 16 \
    --num_workers 4 \
    --mega_batch_size 2048 \
    --eval_every_steps 200 \
    --eval_rows 6000 \
    --seed 42 \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
    --max_grad_norm 1.0 \
    --overwrite True \
    --model_name JevProbeOption