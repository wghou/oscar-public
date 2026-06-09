#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""OSCAR fine-tuning / reproduction entry point.

Two intents, selected with ``--preset``:

- ``continue``  : continue fine-tuning from the released OSCAR-2B weights
                  (cheap; what the earlier smoke tests validated).
- ``reproduce`` : reproduce the author's training as faithfully as the public
                  code allows — start from the **Cosmos-Predict2.5-2B base**,
                  full-parameter fine-tune, online Cosmos-Reason1 text encoding,
                  EMA on, 480x640 / 70-frame clips, embodiment-balanced data.
                  See ``training/REPRODUCE.md`` for the full recipe and the
                  external assets you must supply (base weights + RGB-recovered
                  dataset).

A preset only sets *defaults*; any value you pass explicitly on the CLI wins.

Reuses the shipped model + rectified-flow loss; supplies the training loop the
public release omitted. Saved checkpoints use the released DCP layout and are
loadable by the existing inference path.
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
from training.data import OSCAREpisodeDataset, EpisodeDataLoader
from training.configs.reproduce import PRESETS
from training.trainer_lite import (
    LiteTrainer,
    LiteTrainConfig,
    build_lr_lambda,
    configure_trainable,
)

# Fields a preset fills in when the user leaves them unset (default None).
_PRESET_FIELDS = (
    "init_from", "trainable", "text_mode", "ema", "num_frames", "height", "width",
    "lr", "weight_decay", "grad_clip", "lr_schedule", "warmup_iters",
    "balance_subsets", "rgb_fallback",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OSCAR fine-tuning / reproduction entry")
    p.add_argument("--preset", choices=list(PRESETS), default="continue",
                   help="'continue' = fine-tune from released OSCAR-2B; "
                        "'reproduce' = author-faithful training from the Cosmos base.")

    # model / init
    p.add_argument("--checkpoint", type=str, default="checkpoints",
                   help="DCP dir to init weights from. For --preset reproduce this MUST be "
                        "the Cosmos-Predict2.5-2B base, NOT the released OSCAR-2B.")
    p.add_argument("--experiment", type=str, default="cosmos2_robot_plus_human_v2_70f")
    p.add_argument("--config-file", type=str,
                   default="worldsim/_src/configs/agibot_control/config.py")
    p.add_argument("--init-from", choices=["checkpoint", "scratch"], default=None,
                   help="'checkpoint' loads --checkpoint; 'scratch' random-inits the DiT.")
    p.add_argument("--enable-fsdp", action="store_true",
                   help="Shard the model with FSDP across GPUs (needed for full 2B training).")

    # data
    p.add_argument("--data", choices=["mock", "episodes"], default="mock",
                   help="'mock' = synthetic smoke test; 'episodes' = real OSCAR episode dirs.")
    p.add_argument("--data-root", type=str, default="checkpoints/assets",
                   help="Root scanned recursively for episode dirs (when --data episodes).")
    p.add_argument("--rgb-fallback", choices=["error", "skeleton"], default=None,
                   help="Episode without rgb.mp4: 'error' (require GT) or 'skeleton' (stand-in).")
    p.add_argument("--balance-subsets", action=argparse.BooleanOptionalAction, default=None,
                   help="Sample every embodiment subset with equal probability.")
    p.add_argument("--text-mode", choices=["online", "random"], default=None,
                   help="'online' encodes captions with Cosmos-Reason1-7B; "
                        "'random' injects random text embeddings (lightweight).")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)

    # optim
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--grad-accum", type=int, default=1, help="Micro-batches per optimizer step.")
    p.add_argument("--max-iters", type=int, default=4, help="Number of optimizer steps.")
    p.add_argument("--total-iters", type=int, default=0,
                   help="Cosine horizon (defaults to --max-iters).")
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default=None)
    p.add_argument("--warmup-iters", type=int, default=None)

    # ema
    p.add_argument("--ema", action=argparse.BooleanOptionalAction, default=None,
                   help="Maintain an EMA copy of the trained params during training.")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--ema-as-net", action=argparse.BooleanOptionalAction, default=True,
                   help="Save EMA (not raw) weights as the deployable net.* (when --ema).")

    # parameter selection
    p.add_argument("--trainable", choices=["all", "adapter"], default=None,
                   help="'all' = full DiT; 'adapter' = only OSCAR control/text adapter modules.")
    p.add_argument("--use-lora", action="store_true",
                   help="LoRA fine-tune instead of full params (requires peft).")
    p.add_argument("--lora-rank", type=int, default=16)

    # io / misc
    p.add_argument("--save-dir", type=str, default="outputs/finetune_ckpt")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def apply_preset(args: argparse.Namespace) -> argparse.Namespace:
    """Fill any preset-controlled field the user left unset (None)."""
    preset = PRESETS[args.preset]
    for f in _PRESET_FIELDS:
        if getattr(args, f) is None:
            setattr(args, f, getattr(preset, f))
    # Faithfulness guard rails for reproduction.
    if args.preset == "reproduce":
        if args.init_from == "checkpoint" and Path(args.checkpoint).name in ("checkpoints", ""):
            log.warning(
                "[reproduce] --checkpoint points at the default release dir. Author "
                "reproduction must start from the Cosmos-Predict2.5-2B BASE weights, "
                "not the released OSCAR-2B. Point --checkpoint at the base DCP."
            )
        if args.data == "episodes" and args.rgb_fallback == "skeleton":
            log.warning(
                "[reproduce] rgb_fallback='skeleton' gives no real training signal; "
                "recover upstream RGB so each episode has rgb.mp4."
            )
    return args


def setup_backends_for_training() -> None:
    """Deterministic-ish backends WITHOUT disabling grad (unlike inference)."""
    torch.backends.cuda.preferred_linalg_library(backend="cusolver")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_grad_enabled(True)


def build_overrides(args: argparse.Namespace) -> list[str]:
    """Training-time config overrides on top of the shipped experiment node."""
    ov = [
        # The model's built-in net_ema is FSDP-coupled and the loader force-
        # disables it; we run a self-contained EMA in the trainer instead.
        "model.config.ema.enabled=False",
    ]
    if args.text_mode == "online":
        ov.append("model.config.text_encoder_config.compute_online=True")
    else:
        ov.append("model.config.text_encoder_config.compute_online=False")
    if args.use_lora:
        ov += [
            "model.config.use_lora=True",
            f"model.config.lora_rank={args.lora_rank}",
            f"model.config.lora_alpha={args.lora_rank}",
        ]
    return ov


class _RandomTextInjector:
    """Add random ``t5_text_embeddings`` per batch (for --text-mode random)."""

    def __init__(self, base_iter, text_dim: int, text_len: int, seed: int = 0):
        self.base_iter = base_iter
        self.text_dim = text_dim
        self.text_len = text_len
        self._g = torch.Generator().manual_seed(seed)

    def __iter__(self):
        for batch in self.base_iter:
            B = len(batch["ai_caption"]) if "ai_caption" in batch else batch["video"].shape[0]
            batch["t5_text_embeddings"] = torch.randn(
                B, self.text_len, self.text_dim, generator=self._g
            )
            yield batch


def build_dataloader(args: argparse.Namespace, model) -> object:
    text_dim = getattr(model.net, "crossattn_proj_in_channels", DEFAULT_TEXT_DIM)
    if args.data == "mock":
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
    if args.data == "episodes":
        dataset = OSCAREpisodeDataset(
            args.data_root,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            rgb_fallback=args.rgb_fallback,
            deterministic=False,
            seed=args.seed,
        )
        log.info(f"[data] {len(dataset)} episodes under {args.data_root}")
        loader = EpisodeDataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            balance_subsets=bool(args.balance_subsets),
        )
        if args.text_mode == "random":
            return _RandomTextInjector(loader, text_dim, DEFAULT_TEXT_LEN, seed=args.seed)
        return loader
    raise ValueError(f"unknown data source: {args.data}")


def instantiate_model_scratch(args: argparse.Namespace):
    """Build the model WITHOUT loading any DCP weights (random-init DiT).

    Mirrors ``load_model_from_checkpoint`` minus the ``dcp.load``. Only the DiT
    is randomized; the Wan2.1 VAE and Cosmos-Reason1 text encoder remain their
    pretrained, frozen selves.
    """
    import importlib

    from worldsim._ext.imaginaire.lazy_config import instantiate
    from worldsim._ext.imaginaire.utils import misc
    from worldsim._ext.imaginaire.utils.config_helper import get_config_module, override

    config = importlib.import_module(get_config_module(args.config_file)).make_config()
    overrides = ["--", f"experiment={args.experiment}"] + build_overrides(args)
    config = override(config, overrides)
    config.validate()
    config.freeze()

    misc.set_random_seed(seed=args.seed, by_rank=True)
    torch.backends.cudnn.deterministic = config.trainer.cudnn.deterministic
    torch.backends.cudnn.benchmark = config.trainer.cudnn.benchmark
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True

    if not args.enable_fsdp:
        config.model.config.fsdp_shard_size = 1

    with misc.timer("instantiate model (scratch / random DiT init)"):
        model = instantiate(config.model).cuda()
        model.on_train_start()
    log.info("[init] DiT initialized from scratch (no DCP weights loaded)")
    return model, config


def main() -> int:
    args = apply_preset(parse_args())
    setup_backends_for_training()

    worldsim._ext.imaginaire.utils.distributed.init()
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    log.info(f"world_size: {world_size} | preset={args.preset}")

    # chdir to repo root so the relative config path resolves to a dotted module.
    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)

    if args.init_from == "scratch":
        model, _ = instantiate_model_scratch(args)
    else:
        model, _ = load_model_from_checkpoint(
            experiment_name=args.experiment,
            checkpoint_path=args.checkpoint,
            enable_fsdp=args.enable_fsdp,
            config_file=args.config_file,
            extra_overrides=build_overrides(args),
        )

    # Configure which params train (VAE / text encoder / conditioner always
    # frozen); get_base_optimizer then filters to requires_grad params.
    n_trainable = configure_trainable(model.net, args.trainable)
    log.info(f"[train] trainable mode='{args.trainable}' -> {n_trainable:,} params")
    optimizer = get_base_optimizer(
        model.net,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optim_type="adamw",
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    total_iters = args.total_iters or args.max_iters
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(args.warmup_iters, args.lr_schedule, total_iters),
    )

    dataloader = build_dataloader(args, model)

    cfg = LiteTrainConfig(
        max_iters=args.max_iters,
        grad_accum=args.grad_accum,
        grad_clip=args.grad_clip,
        log_every=args.log_every,
        save_every=args.save_every,
        save_dir=args.save_dir,
        warmup_iters=args.warmup_iters,
        lr_schedule=args.lr_schedule,
        total_iters=total_iters,
        ema=bool(args.ema),
        ema_decay=args.ema_decay,
        ema_as_net=bool(args.ema_as_net),
    )
    LiteTrainer(model, optimizer, scheduler, dataloader, cfg).fit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
