#!/usr/bin/env bash
# OSCAR fine-tuning launcher (step 1: mock-data smoke test of the training loop).
#
# Usage:
#   bash scripts/run_finetune.sh                       # default smoke test
#   OSCAR_USE_LORA=1 bash scripts/run_finetune.sh      # LoRA fine-tune
#   OSCAR_MAX_ITERS=20 bash scripts/run_finetune.sh    # more steps
#
# This validates forward -> backward -> optimizer -> DCP checkpoint without any
# dataset. Real data is wired in step 2 behind the same `--data` switch.

set -euo pipefail

CHECKPOINT="${OSCAR_CHECKPOINT:-checkpoints}"
MAX_ITERS="${OSCAR_MAX_ITERS:-4}"
NUM_FRAMES="${OSCAR_NUM_FRAMES:-17}"
HEIGHT="${OSCAR_HEIGHT:-256}"
WIDTH="${OSCAR_WIDTH:-256}"
LR="${OSCAR_LR:-1e-5}"
SAVE_DIR="${OSCAR_SAVE_DIR:-outputs/finetune_ckpt}"

extra_args=()
if [ "${OSCAR_USE_LORA:-0}" = "1" ]; then
    extra_args+=(--use-lora --lora-rank "${OSCAR_LORA_RANK:-16}")
fi

PYTHONPATH=. \
    .venv/bin/torchrun --nproc_per_node="${OSCAR_NPROC:-1}" \
        training/train_oscar.py \
        --checkpoint "$CHECKPOINT" \
        --data mock \
        --max-iters "$MAX_ITERS" \
        --num-frames "$NUM_FRAMES" --height "$HEIGHT" --width "$WIDTH" \
        --lr "$LR" \
        --save-dir "$SAVE_DIR" \
        --log-every 1 \
        "${extra_args[@]}"

echo "[done] checkpoint written under $SAVE_DIR"
