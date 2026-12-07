#!/usr/bin/env bash
# Full-data training: option design (final model). 147k rows, 2 epochs.
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
MODEL_PATH=${MODEL_PATH:-models/Qwen3.5-4B}
PREPARED_DIR=${PREPARED_DIR:-data/jev_prepared}
RUNS_DIR=${RUNS_DIR:-runs}

torchrun --standalone --nproc_per_node=1 -m src.train_jev \
    --job_name option_full \
    --model_name_or_path "$MODEL_PATH" \
    --train_table "$PREPARED_DIR/option/train.jsonl" \
    --val_table "$PREPARED_DIR/option/validation.jsonl" \
    --output_path "$RUNS_DIR/option_full" \
    --design option \
    --loss_type listwise \
    --max_length 2048 \
    --batch_size 32 \
    --epochs 2 \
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
    --eval_every_steps 1000 \
    --eval_rows 6000 \
    --seed 42 \
    --weight_decay 0.01 \
    --warmup_ratio 0.05 \
    --max_grad_norm 1.0 \
    --overwrite True \
    --model_name JevProbeOptionFull