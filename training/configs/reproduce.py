# SPDX-License-Identifier: Apache-2.0
"""Presets that map a fine-tuning *intent* onto concrete CLI defaults.

Two presets:

- ``continue``  : continue fine-tuning from the released OSCAR-2B weights
                  (cheap; what steps 1-2 validated).
- ``reproduce`` : reproduce the author's training as faithfully as the public
                  code permits — start from the **Cosmos-Predict2.5-2B base**,
                  full-parameter fine-tune, online Cosmos-Reason1 text encoding,
                  EMA on, 480x640 / 70-frame clips, embodiment-balanced data.

Provenance of each ``reproduce`` value:

  KNOWN (from shipped config / README / dataset cards):
    - backbone           = Cosmos-Predict2.5-2B  (README: "We finetune ...")
    - resolution         = 480x640                (experiment resolution="480")
    - clip length        = 70 frames              (dataset cards + name "_70f")
    - rectified-flow shift = 5, logit-normal time (experiment + model defaults)
    - CFG dropout        = text 0.2, video-cond 0.2 (conditioner config)
    - EMA default        = enabled, rate 0.1      (EMAConfig defaults)
    - text encoder       = Cosmos-Reason1-7B, FULL_CONCAT, compute_online

  ASSUMED (NOT in the public release; tune to your budget — the training-side
  optimizer/scheduler register fns were deleted):
    - optimizer = AdamW, betas (0.9, 0.95), wd 0.01
    - lr 2e-5, cosine decay, short warmup
    - global batch via grad-accum; the paper used a single GH200

These assumed values are reasonable diffusion-finetune defaults, not the
author's exact hyperparameters.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    init_from: str
    trainable: str
    text_mode: str
    ema: bool
    num_frames: int
    height: int
    width: int
    lr: float
    weight_decay: float
    grad_clip: float
    lr_schedule: str
    warmup_iters: int
    balance_subsets: bool
    rgb_fallback: str
    require_rgb: bool


PRESETS: dict[str, Preset] = {
    # Cheap continuation from the released OSCAR-2B checkpoint.
    "continue": Preset(
        init_from="checkpoint",
        trainable="all",
        text_mode="random",
        ema=False,
        num_frames=81,
        height=480,
        width=640,
        lr=1e-5,
        weight_decay=0.01,
        grad_clip=1.0,
        lr_schedule="constant",
        warmup_iters=0,
        balance_subsets=False,
        rgb_fallback="error",
        require_rgb=True,
    ),
    # Author-faithful reproduction (from the Cosmos base).
    "reproduce": Preset(
        init_from="checkpoint",          # point --checkpoint at the COSMOS base DCP
        trainable="all",
        text_mode="online",              # encode real captions with Cosmos-Reason1-7B
        ema=True,
        num_frames=70,
        height=480,
        width=640,
        lr=2e-5,
        weight_decay=0.01,
        grad_clip=1.0,
        lr_schedule="cosine",
        warmup_iters=1000,
        balance_subsets=True,            # equal weight per embodiment subset
        rgb_fallback="error",            # GT rgb is mandatory for a real signal
        require_rgb=True,
    ),
}
