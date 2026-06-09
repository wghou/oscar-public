# SPDX-License-Identifier: Apache-2.0
"""Synthetic data batches for smoke-testing the OSCAR training loop.

The real dataset / dataloader is step 2. For step 1 we only need a batch whose
field names, shapes and dtypes match what
``CosmosI2VControlModel.get_data_and_condition`` + the rectified-flow
``forward`` expect, so we can exercise the full
forward → loss → backward → optimizer → checkpoint path without any I/O.

Required batch contract (derived from
``worldsim/_src/predict2/models/text2world_model_rectified_flow.py::forward``
and ``ControlVideoPredictionConditioner``):

- ``video``               : (B, 3, T, H, W)  GT RGB, float in [-1, 1]
- ``hint_key``            : (B, 3, T, H, W)  skeleton overlay, float in [-1, 1]
- ``t5_text_embeddings``  : (B, L, D)        text condition (D = crossattn proj in-dim)
- ``fps``                 : (B,)             per-sample fps
- ``padding_mask``        : (B, 1, H, W)
- ``frame_valid_mask``    : (B, latent_T)    1 = real frame, 0 = padded (loss mask)
- ``is_preprocessed``     : True             tells the model video is already [-1, 1]
- ``num_frames`` / ``image_size`` : bookkeeping

``is_preprocessed=True`` makes the model skip its uint8→[-1,1] normalization and
just assert the float range, which is the same path the inference code uses.
"""
from __future__ import annotations

from typing import Iterator

import torch

# Cosmos-Reason1 FULL_CONCAT text embedding: 512 padded tokens.
DEFAULT_TEXT_LEN = 512
# 28 hidden layers x 3584 hidden size = 100352 (matches crossattn_proj_in_channels).
DEFAULT_TEXT_DIM = 100352
# Wan2.1 VAE temporal stride.
VAE_TEMPORAL_STRIDE = 4


def latent_num_frames(num_frames: int) -> int:
    """Latent temporal length for a clip of ``num_frames`` pixels frames."""
    return 1 + (num_frames - 1) // VAE_TEMPORAL_STRIDE


def make_mock_batch(
    *,
    batch_size: int = 1,
    num_frames: int = 17,
    height: int = 256,
    width: int = 256,
    text_len: int = DEFAULT_TEXT_LEN,
    text_dim: int = DEFAULT_TEXT_DIM,
    fps: float = 15.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int | None = None,
) -> dict:
    """Build a single synthetic training batch on ``device``.

    ``height`` and ``width`` must be divisible by 16 (VAE 8x downsample x DiT
    patch_spatial 2). ``num_frames`` should satisfy ``(T - 1) % 4`` patterns
    cleanly; any value works but values matching ``4k + 1`` avoid tail padding.
    """
    if seed is not None:
        torch.manual_seed(seed)
    assert height % 16 == 0 and width % 16 == 0, "height/width must be divisible by 16"

    B, T, H, W = batch_size, num_frames, height, width
    lat_t = latent_num_frames(T)

    # GT video and skeleton overlay, already in [-1, 1] (is_preprocessed=True).
    video = torch.rand(B, 3, T, H, W, device=device, dtype=dtype) * 2.0 - 1.0
    hint = torch.rand(B, 3, T, H, W, device=device, dtype=dtype) * 2.0 - 1.0

    batch = {
        "video": video,
        "hint_key": hint,
        "t5_text_embeddings": torch.randn(B, text_len, text_dim, device=device, dtype=dtype),
        "fps": torch.full((B,), float(fps), device=device, dtype=torch.float32),
        "padding_mask": torch.zeros(B, 1, H, W, device=device, dtype=torch.float32),
        "frame_valid_mask": torch.ones(B, lat_t, device=device, dtype=torch.float32),
        "is_preprocessed": True,
        "num_frames": T,
        "image_size": torch.tensor([[H, W]] * B, device=device, dtype=torch.float32),
    }
    return batch


class MockDataLoader:
    """Yields ``num_iters`` independent synthetic batches.

    Mirrors the minimal iterable interface the lite trainer needs. A fresh
    batch is generated per step so the optimizer sees varied inputs (otherwise
    the loss would memorize a single sample immediately).
    """

    def __init__(self, num_iters: int, **batch_kwargs):
        self.num_iters = num_iters
        self.batch_kwargs = batch_kwargs

    def __len__(self) -> int:
        return self.num_iters

    def __iter__(self) -> Iterator[dict]:
        # Infinite stream: the trainer controls how many steps to take
        # (max_iters x grad_accum). A fresh batch per step avoids memorizing
        # a single sample.
        while True:
            yield make_mock_batch(**self.batch_kwargs)
