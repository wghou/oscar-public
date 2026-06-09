#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""OSCAR fine-tuning entry point (step 1: additive training loop).

Reuses the shipped model definition and rectified-flow training loss; supplies
the training *loop* the public release omitted. For step 1 the dataloader is
synthetic (``--data mock``) so the full forward/backward/optimizer/checkpoint
path can be validated without any dataset. Step 2 will add a real dataset
behind the same ``--data`` switch.

Example (single GPU smoke test, fine-tune from the released OSCAR-2B weights):

    PYTHONPATH=. HF_HUB_OFFLINE=0 \
    .venv/bin/torchrun --nproc_per_node=1 \
        training/train_oscar.py \
        --checkpoint checkpoints \
        --data mock --max-iters 4 \
        --num-frames 17 --height 256 --width 256 \
        --lr 1e-5 --save-dir outputs/finetune_ckpt

The resulting DCP checkpoint under ``outputs/finetune_ckpt/iter_<N>`` is
loadable by the existing inference path, e.g.:

    bash scripts/run_inference.sh agibot_465   # after pointing --checkpoint at it
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

import worldsim._ext.imaginaire.utils.distributed  # noqa: F401
from worldsim._ext.imaginaire.utils import log
from worldsim._ext.common.utils.optim_instantiate import get_base_optimizer
from worldsim._src.utils.model_loader import load_model_from_checkpoint

from training.mock_data import MockDataLoader, DEFAULT_TEXT_DIM, DEFAULT_TEXT_LEN
from training.trainer_lite import LiteTrainer, LiteTrainConfig, build_lr_lambda


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OSCAR fine-tuning entry")
    p.add_argument("--checkpoint", type=str, default="checkpoints",
                   help="DCP dir to initialize weights from (fine-tune). Has a 'model/' subdir.")
    p.add_argument("--experiment", type=str, default="cosmos2_robot_plus_human_v2_70f")
    p.add_argument("--config-file", type=str,
                   default="worldsim/_src/configs/agibot_control/config.py")
    p.add_argument("--init-from", choices=["checkpoint", "scratch"], default="checkpoint")
    p.add_argument("--enable-fsdp", action="store_true")

    # data
    p.add_argument("--data", choices=["mock"], default="mock",
                   help="Step 1 ships only the mock loader; real data arrives in step 2.")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-frames", type=int, default=17)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=256)

    # optim
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-iters", type=int, default=4)
    p.add_argument("--warmup-iters", type=int, default=0)

    # lora (opt-in; default is full fine-tune of the DiT)
    p.add_argument("--use-lora", action="store_true",
                   help="Fine-tune with LoRA adapters instead of full DiT params.")
    p.add_argument("--lora-rank", type=int, default=16)

    # io / misc
    p.add_argument("--save-dir", type=str, default="outputs/finetune_ckpt")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def setup_backends_for_training() -> None:
    """Deterministic-ish backends WITHOUT disabling grad (unlike inference)."""
    torch.backends.cuda.preferred_linalg_library(backend="cusolver")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_grad_enabled(True)


def build_overrides(args: argparse.Namespace) -> list[str]:
    """Training-time config overrides applied on top of the shipped experiment.

    All additive: we reuse the existing experiment node and only flip the
    fields that matter for fine-tuning. ``compute_online=False`` avoids loading
    the 7B Cosmos-Reason1 text encoder during the smoke test (the mock loader
    supplies ``t5_text_embeddings`` directly).
    """
    ov = [
        "model.config.ema.enabled=False",
        "model.config.text_encoder_config.compute_online=False",
    ]
    if args.use_lora:
        ov += [
            "model.config.use_lora=True",
            f"model.config.lora_rank={args.lora_rank}",
            f"model.config.lora_alpha={args.lora_rank}",
        ]
    return ov


def build_dataloader(args: argparse.Namespace, model) -> object:
    if args.data == "mock":
        text_dim = getattr(model.net, "crossattn_proj_in_channels", DEFAULT_TEXT_DIM)
        return MockDataLoader(
            num_iters=args.max_iters,
            batch_size=args.batch_size,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            text_len=DEFAULT_TEXT_LEN,
            text_dim=text_dim,
            device="cuda",
            dtype=model.tensor_kwargs.get("dtype", torch.bfloat16),
            seed=args.seed,
        )
    raise ValueError(f"unknown data source: {args.data}")


def main() -> int:
    args = parse_args()
    setup_backends_for_training()

    worldsim._ext.imaginaire.utils.distributed.init()
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    log.info(f"world_size: {world_size}")

    # chdir to repo root so the relative config path resolves to a dotted module
    # (same requirement as inference/inference_oscar.py).
    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)

    if args.init_from == "scratch":
        raise NotImplementedError(
            "scratch init is not part of step 1; fine-tune from --checkpoint instead."
        )

    model, _ = load_model_from_checkpoint(
        experiment_name=args.experiment,
        checkpoint_path=args.checkpoint,
        enable_fsdp=args.enable_fsdp,
        config_file=args.config_file,
        extra_overrides=build_overrides(args),
    )

    # Optimizer over the DiT's trainable params only (VAE / text encoder /
    # conditioner stay frozen). get_base_optimizer does decay/no-decay grouping.
    optimizer = get_base_optimizer(
        model.net,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optim_type="adamw",
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(args.warmup_iters)
    )

    dataloader = build_dataloader(args, model)

    cfg = LiteTrainConfig(
        max_iters=args.max_iters,
        grad_clip=args.grad_clip,
        log_every=args.log_every,
        save_every=args.save_every,
        save_dir=args.save_dir,
        warmup_iters=args.warmup_iters,
    )
    LiteTrainer(model, optimizer, scheduler, dataloader, cfg).fit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
