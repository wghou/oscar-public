# OSCAR training / fine-tuning (step 1)

This directory adds a **fine-tuning entry point** to the otherwise
inference-only OSCAR release. It is purely additive — no existing file under
`worldsim/` or `inference/` was modified.

## What this provides

The public release ships everything needed to *compute the training loss*
(`Text2WorldModelRectifiedFlow.forward`, the rectified-flow scheduler, the
optimizer helper, the DCP checkpoint reader/writer). The only missing piece is
the training **loop** — `ImaginaireTrainer` is shipped as a stub. This package
supplies a small self-contained loop.

| File | Role |
|------|------|
| `train_oscar.py` | CLI entry: load model, build optimizer/scheduler, run loop |
| `trainer_lite.py` | `LiteTrainer`: forward→backward→clip→step→EMA→DCP save |
| `mock_data.py` | Synthetic batch + iterable loader (step-1 smoke test) |
| `../scripts/run_finetune.sh` | Convenience launcher |

## What gets fine-tuned

Only the **DiT backbone** (`model.net`). The VAE, the Cosmos-Reason1 text
encoder and the conditioner are frozen (the same way they are at inference).
This matches how OSCAR-2B itself was produced. Use `--use-lora` to train LoRA
adapters instead of full DiT weights (lower memory).

## Quick start (smoke test, no dataset)

```bash
bash scripts/run_finetune.sh
```

or explicitly:

```bash
PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=1 \
    training/train_oscar.py \
    --checkpoint checkpoints \
    --data mock --max-iters 4 \
    --num-frames 17 --height 256 --width 256 \
    --lr 1e-5 --save-dir outputs/finetune_ckpt
```

Expected: a few `[train] iter ... | loss ...` lines with a finite, generally
decreasing loss, then a DCP checkpoint under
`outputs/finetune_ckpt/iter_000000004/model/`.

## Verifying the checkpoint round-trips into inference

The saved layout (`iter_<N>/model/__*.distcp` + `.metadata`) is identical to the
released checkpoint, so the existing inference path can load it:

```bash
# point the inference dispatcher at the fine-tuned checkpoint
OSCAR_CHECKPOINT=outputs/finetune_ckpt/iter_000000004 \
    bash scripts/run_inference.sh agibot_465
```

(If `run_inference.sh` hard-codes `--checkpoint checkpoints`, pass the path via
`inference/inference_oscar.py --checkpoint outputs/finetune_ckpt/iter_000000004`.)

## Notes / caveats

- **Backends:** training enables grad explicitly; do not import inference's
  `setup_backends()` (it calls `torch.enable_grad(False)`).
- **Text encoder:** the smoke test runs with
  `text_encoder_config.compute_online=False` and feeds random
  `t5_text_embeddings` (shape `(B, 512, 100352)`), so the 7B Reason1 model is
  not loaded. Real training (step 2) chooses online encoding or precomputed
  embeddings.
- **VAE download:** instantiating the model still pulls the Wan2.1 VAE
  (`Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth`) via `huggingface_hub` unless
  `WAN_VAE_PATH` points to a local copy.
- **Precision:** the DiT runs in bf16 (`on_train_start`). AdamW updates bf16
  params directly; fine for a smoke test. For longer runs consider an fp32
  master-weight / mixed-precision strategy.
- **Memory:** full 2B fine-tune + AdamW states is heavy. Use `--use-lora`,
  smaller `--num-frames/--height/--width`, or `--enable-fsdp` across GPUs.

## Next steps

- Step 2: replace `MockDataLoader` with a real `OSCAREpisodeDataset` reading
  `rgb.mp4` + `gripper_scenario.mp4` + `caption.pickle`, emitting the same
  batch contract documented in `mock_data.py`.
- Step 3: cosmos3 backbone — add new net/model adapters + experiment node and
  switch via `--experiment`, keeping this loop unchanged.
