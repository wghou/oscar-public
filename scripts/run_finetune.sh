#!/usr/bin/env bash
# OSCAR fine-tuning / reproduction launcher.
#
# Presets (OSCAR_PRESET): 'continue' (default) | 'reproduce'. See training/REPRODUCE.md.
#
# Smoke test (mock data, continue):
#   bash scripts/run_finetune.sh
#
# Real data, continue from OSCAR-2B (bundled assets have rgb.mp4):
#   OSCAR_DATA=episodes OSCAR_DATA_ROOT=checkpoints/assets \
#       OSCAR_TRAINABLE=adapter bash scripts/run_finetune.sh
#
# Author reproduction (needs Cosmos base weights + RGB-recovered dataset):
#   OSCAR_PRESET=reproduce OSCAR_CHECKPOINT=/path/to/cosmos_base_dcp \
#       OSCAR_DATA=episodes OSCAR_DATA_ROOT=/path/to/dataset_with_rgb \
#       OSCAR_NPROC=8 OSCAR_FSDP=1 OSCAR_TEXT_MODE=online \
#       OSCAR_MAX_ITERS=200000 bash scripts/run_finetune.sh
#
# Env knobs (optional): OSCAR_PRESET OSCAR_CHECKPOINT OSCAR_DATA OSCAR_DATA_ROOT
#   OSCAR_RGB_FALLBACK OSCAR_TEXT_MODE OSCAR_TRAINABLE OSCAR_EMA OSCAR_BALANCE
#   OSCAR_MAX_ITERS OSCAR_TOTAL_ITERS OSCAR_GRAD_ACCUM OSCAR_NUM_FRAMES
#   OSCAR_HEIGHT OSCAR_WIDTH OSCAR_LR OSCAR_BATCH_SIZE OSCAR_SAVE_DIR
#   OSCAR_NPROC OSCAR_FSDP OSCAR_USE_LORA

set -euo pipefail

PRESET="${OSCAR_PRESET:-continue}"
CHECKPOINT="${OSCAR_CHECKPOINT:-checkpoints}"
DATA="${OSCAR_DATA:-mock}"
DATA_ROOT="${OSCAR_DATA_ROOT:-checkpoints/assets}"
SAVE_DIR="${OSCAR_SAVE_DIR:-outputs/finetune_ckpt}"
MAX_ITERS="${OSCAR_MAX_ITERS:-4}"
GRAD_ACCUM="${OSCAR_GRAD_ACCUM:-1}"
BATCH_SIZE="${OSCAR_BATCH_SIZE:-1}"

# Args that a preset fills if left unset are only forwarded when the env var
# is provided, so the preset defaults take effect otherwise.
opt=()
[ -n "${OSCAR_CHECKPOINT:-}" ] && opt+=(--checkpoint "$CHECKPOINT") || opt+=(--checkpoint "$CHECKPOINT")
[ "$DATA" = "episodes" ] && opt+=(--data-root "$DATA_ROOT")
[ -n "${OSCAR_RGB_FALLBACK:-}" ] && opt+=(--rgb-fallback "$OSCAR_RGB_FALLBACK")
[ -n "${OSCAR_TEXT_MODE:-}" ]   && opt+=(--text-mode "$OSCAR_TEXT_MODE")
[ -n "${OSCAR_TRAINABLE:-}" ]   && opt+=(--trainable "$OSCAR_TRAINABLE")
[ -n "${OSCAR_NUM_FRAMES:-}" ]  && opt+=(--num-frames "$OSCAR_NUM_FRAMES")
[ -n "${OSCAR_HEIGHT:-}" ]      && opt+=(--height "$OSCAR_HEIGHT")
[ -n "${OSCAR_WIDTH:-}" ]       && opt+=(--width "$OSCAR_WIDTH")
[ -n "${OSCAR_LR:-}" ]          && opt+=(--lr "$OSCAR_LR")
[ -n "${OSCAR_TOTAL_ITERS:-}" ] && opt+=(--total-iters "$OSCAR_TOTAL_ITERS")
[ "${OSCAR_EMA:-0}" = "1" ]      && opt+=(--ema)
[ "${OSCAR_BALANCE:-0}" = "1" ]  && opt+=(--balance-subsets)
[ "${OSCAR_FSDP:-0}" = "1" ]     && opt+=(--enable-fsdp)
[ "${OSCAR_USE_LORA:-0}" = "1" ] && opt+=(--use-lora --lora-rank "${OSCAR_LORA_RANK:-16}")

PYTHONPATH=. PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}" \
    .venv/bin/torchrun --nproc_per_node="${OSCAR_NPROC:-1}" \
        training/train_oscar.py \
        --preset "$PRESET" \
        --data "$DATA" \
        --batch-size "$BATCH_SIZE" \
        --grad-accum "$GRAD_ACCUM" \
        --max-iters "$MAX_ITERS" \
        --save-dir "$SAVE_DIR" \
        --log-every 1 \
        "${opt[@]}"

echo "[done] checkpoint written under $SAVE_DIR"
