# OSCAR training / fine-tuning

This directory adds a **fine-tuning entry point** to the otherwise
inference-only OSCAR release. It is purely additive — no existing file under
`worldsim/` or `inference/` was modified.

## What this provides

The public release ships everything needed to *compute the training loss*
(`Text2WorldModelRectifiedFlow.forward`, the rectified-flow scheduler, the
optimizer helper, the DCP checkpoint reader/writer). The only missing piece is
the training **loop** — `ImaginaireTrainer` is shipped as a stub. This package
supplies a small self-contained loop plus a real dataset reader.

| File | Role |
|------|------|
| `train_oscar.py` | CLI entry: load model, pick data, build optimizer, run loop |
| `trainer_lite.py` | `LiteTrainer`: forward→backward→clip→step→EMA→DCP save; `configure_trainable` |
| `mock_data.py` | Synthetic batch + loader (step-1 smoke test) |
| `data/episode_dataset.py` | `OSCAREpisodeDataset`: reads real episode dirs |
| `../scripts/run_finetune.sh` | Convenience launcher |

## What gets fine-tuned

Only the **DiT backbone** (`model.net`). The VAE, the Cosmos-Reason1 text
encoder and the conditioner stay frozen (same as inference). Two `--trainable`
modes:

- `all` — full DiT fine-tune (≈2.06B params). Needs a large GPU: AdamW state
  alone is ~16 GB regardless of batch/resolution.
- `adapter` — freeze the backbone, train only OSCAR's added control/text
  adapter modules (`additional_x_embedder` + `crossattn_proj`, ≈103M params).
  Memory-light; fits on a 24 GB GPU. (`--use-lora` is also available but needs
  the optional `peft` package.)

## Data sources

`OSCAREpisodeDataset` reads an *episode directory* containing a skeleton video
(`gripper_scenario.mp4` / `skeleton_scenario.mp4`), `caption.pickle`, and
optionally `rgb.mp4` (the GT denoising target). Video decode reuses
`inference._core.load_video_np` (decord→cv2 fallback, cv2.INTER_LINEAR resize,
freeze-frame tail-pad), and the caption key is auto-detected
(`caption` / `text` / bare str).

| Source | rgb.mp4? | Use |
|--------|----------|-----|
| `checkpoints/assets/<case>/` (bundled, 14 cases, 480×640) | ✅ | real fine-tune signal |
| HF `zywu2115/OSCAR_robot` / `OSCAR_human` episodes | ❌ (upstream-licensed) | `--rgb-fallback skeleton` for format checks, or recover RGB from upstream |

### Downloading a tiny real subset

The HF datasets hold ~218k episodes; pull a single leaf directly (no full-tree
listing) — each episode leaf is `<subset>/<subset>/<episode>/<camera>/`:

```python
from huggingface_hub import hf_hub_download
leaf = "droid/droid/AUTOLab__failure__2023-07-07__Fri_Jul__7_09:48:37_2023/22008760"
for fn in ["caption.pickle", "episode_meta.npz", "gripper_scenario.mp4"]:
    hf_hub_download("zywu2115/OSCAR_robot", repo_type="dataset",
                    filename=f"{leaf}/{fn}", local_dir="data/oscar_tiny")
```

These episodes have **no `rgb.mp4`** — use `--rgb-fallback skeleton` (the
skeleton stands in for the GT video, enough to validate the pipeline, not a
meaningful training signal). For a real signal, recover upstream RGB and place
`rgb.mp4` next to the skeleton (mind the AgiBot ×2 frame-index caveat).

## Quick start

Step-1 smoke test (no data):
```bash
bash scripts/run_finetune.sh
```

Real data on bundled assets (has rgb.mp4 → real training signal):
```bash
OSCAR_DATA=episodes OSCAR_DATA_ROOT=checkpoints/assets \
    OSCAR_TRAINABLE=adapter bash scripts/run_finetune.sh
```

HF-downloaded episode (no rgb.mp4 → skeleton fallback, format check):
```bash
OSCAR_DATA=episodes OSCAR_DATA_ROOT=data/oscar_tiny \
    OSCAR_RGB_FALLBACK=skeleton OSCAR_TRAINABLE=adapter \
    bash scripts/run_finetune.sh
```

Expected: a few `[train] iter ... | loss ...` lines (finite loss) then a DCP
checkpoint under `<save-dir>/iter_<N>/model/`.

## Verifying the checkpoint round-trips into inference

The saved layout (`iter_<N>/model/__*.distcp` + `.metadata`) is identical to the
released checkpoint, so the existing inference loader reads it back with zero
missing/unexpected keys:

```python
load_model_from_checkpoint(
    experiment_name="cosmos2_robot_plus_human_v2_70f",
    checkpoint_path="<save-dir>/iter_<N>",
    enable_fsdp=False,
    config_file="worldsim/_src/configs/agibot_control/config.py",
    extra_overrides=["model.config.text_encoder_config.compute_online=False"],
)
```

## Notes / caveats

- **Backends:** training enables grad explicitly; do not import inference's
  `setup_backends()` (it calls `torch.enable_grad(False)`).
- **Text encoder:** `--text-mode random` injects random `t5_text_embeddings`
  (shape `(B, 512, 100352)`) so the 7B Cosmos-Reason1 encoder is not loaded —
  good for pipeline validation. `--text-mode online` encodes the real captions
  (downloads / loads the 7B model). The dataset always carries `ai_caption`.
- **VAE download:** instantiating the model pulls the Wan2.1 VAE
  (`Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth`) unless `WAN_VAE_PATH` is set.
- **Memory:** full 2B + AdamW needs ~24 GB+ just for weights+grads+optimizer
  state. On a 24 GB GPU use `--trainable adapter` (validated here) or
  `--enable-fsdp` across GPUs. `PYTORCH_ALLOC_CONF=expandable_segments:True`
  reduces fragmentation OOMs.
- **Precision:** the DiT runs in bf16; AdamW updates bf16 params directly
  (fine for short runs; consider an fp32 master-weight strategy for long runs).

## Validated

- Step 1 — mock data, full DiT (2.06B trainable), loss decreased, DCP saved,
  and the checkpoint reloaded through the inference loader (0 missing keys).
- Step 2 — real bundled assets (14 episodes, real rgb) and a HF droid episode
  (720×1280/287-frame skeleton, no rgb → fallback), both via `--trainable
  adapter` (103M params) on a 24 GB GPU.

## Next steps

- Larger real subset + `--text-mode online` for a meaningful fine-tune.
- Step 3: cosmos3 backbone — add new net/model adapters + experiment node and
  switch via `--experiment`, keeping this loop unchanged.
