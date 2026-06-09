# Reproducing OSCAR's training

This describes how to use the training code to reproduce the author's training
as faithfully as the public release allows, and exactly what you must supply
yourself (the release ships an inference-only artifact, so two large inputs are
external).

## The two missing inputs you must provide

1. **Cosmos-Predict2.5-2B base weights** (the fine-tune starting point).
   The repo ships only the finished OSCAR-2B (`checkpoints/model/`), which is
   *already* a fine-tune of the base. Reproduction must start from the **base**.
   Obtain the base Cosmos-Predict2.5-2B checkpoint from NVIDIA and convert it to
   the same DCP layout (`<dir>/model/__*.distcp` + `.metadata`). Point
   `--checkpoint` at that directory.

2. **The training dataset with RGB.** The HF datasets
   (`zywu2115/OSCAR_robot` / `OSCAR_human`) ship derived artifacts only —
   skeleton overlay + caption + numeric meta, **no `rgb.mp4`**. You must recover
   per-episode RGB from each upstream source and place `rgb.mp4` next to the
   skeleton video so each episode dir has:
   `rgb.mp4` + `gripper_scenario.mp4`(or `skeleton_scenario.mp4`) + `caption.pickle`.
   (Mind the AgiBot ×2 frame-index caveat in the dataset README.)

## The `reproduce` preset

`--preset reproduce` sets author-faithful defaults (any explicit flag overrides):

| Setting | Value | Source |
|---------|-------|--------|
| init | from Cosmos base (`--checkpoint <base>`) | README |
| trainable | `all` (full 2B DiT) | README |
| text-mode | `online` (Cosmos-Reason1-7B, FULL_CONCAT) | experiment cfg |
| EMA | on (decay 0.999, trainer-side) | EMAConfig default |
| resolution | 480×640 | experiment `resolution="480"` |
| clip length | 70 frames | dataset cards + `_70f` |
| RF shift / time dist | 5 / logit-normal | experiment + model |
| CFG dropout | text 0.2, video-cond 0.2 | conditioner cfg |
| data sampling | embodiment-balanced | paper / `embodiment_equal_weights` |
| optimizer | AdamW(0.9, 0.95), wd 0.01, lr 2e-5, cosine, warmup 1000 | **assumed** |

The optimizer/LR row is **not** from the release (those configs were deleted) —
tune it to your budget. Everything above it is grounded in the shipped config /
README / dataset cards.

### EMA note

The shipped model has an FSDP-coupled `net_ema` that
`load_model_from_checkpoint` force-disables and only syncs inside `apply_fsdp`.
The trainer therefore runs its **own** EMA (`EmaTracker`, fixed decay) over the
trained params and, with `--ema-as-net` (default on), writes the EMA weights as
the deployable `net.*`. This is a faithful-enough stand-in for single-node runs;
it differs from the upstream iteration-dependent `ema_beta` schedule.

## Hardware

The paper trained on a **single GH200** (large unified memory). Full 2B + AdamW
needs ~24 GB *just* for weights+grads+optimizer state, plus activations and the
fp32 EMA shadow — so a 24 GB consumer GPU is not enough for `--trainable all`.
Options:

- multi-GPU FSDP: add `--enable-fsdp` (shards params/optimizer across ranks);
- large-memory single GPU (GH200 / H200 / B200);
- a memory-light approximation: `--trainable adapter` (trains only OSCAR's
  control/text adapters) — fits 24 GB but is NOT the author's full fine-tune.

## Command

```bash
PYTHONPATH=. PYTORCH_ALLOC_CONF=expandable_segments:True \
  .venv/bin/torchrun --nproc_per_node=<NGPU> \
    training/train_oscar.py \
      --preset reproduce \
      --checkpoint /path/to/cosmos_predict2.5_2b_base_dcp \
      --enable-fsdp \
      --data episodes --data-root /path/to/oscar_dataset_with_rgb \
      --batch-size 1 --grad-accum 8 \
      --max-iters 200000 --total-iters 200000 \
      --num-workers 8 \
      --save-dir outputs/oscar_reproduce --save-every 2000
```

(`--text-mode online` is implied by the preset and will load Cosmos-Reason1-7B;
set `COSMOS_REASON_PATH` / `WAN_VAE_PATH` to local copies for offline runs.)

## What was validated locally

Reproduction config wiring was exercised on the bundled assets with the
memory-light substitutions (`--trainable adapter`, `--text-mode random`,
small frames): preset defaults applied, embodiment-balanced sampling, cosine
LR + warmup, grad-accum, self-contained EMA, and the EMA-as-net checkpoint
round-tripping through the inference loader (0 missing keys). The full-scale
run (base init + online text + full params + full data on GH200/FSDP) requires
the two external inputs above and was not run here.
