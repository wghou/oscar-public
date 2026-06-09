# SPDX-License-Identifier: Apache-2.0
"""A small, self-contained training loop for OSCAR fine-tuning.

The public release ships ``ImaginaireTrainer`` as a stub, so instead of
reconstructing the full upstream trainer (callbacks, multi-parallelism,
async checkpointing, ...) this module provides just enough loop to fine-tune
on a single node:

    forward (rectified-flow loss) -> backward -> grad-clip -> optimizer.step
    -> scheduler.step -> EMA update (optional) -> periodic DCP checkpoint

It reuses the model's own ``training_step`` (which calls ``forward``), its
``on_before_zero_grad`` hook (EMA), and the shipped ``ModelWrapper`` +
``torch.distributed.checkpoint`` so saved checkpoints are loadable by the
existing inference path (``load_model_from_checkpoint``).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemWriter
from torch.nn.utils.clip_grad import clip_grad_norm_

from worldsim._ext.imaginaire.utils import log, misc
from worldsim._src.checkpointer.dcp import ModelWrapper


@dataclass
class LiteTrainConfig:
    max_iters: int = 4
    grad_clip: float = 1.0
    log_every: int = 1
    save_every: int = 0  # 0 => only a final save
    save_dir: str = "outputs/finetune_ckpt"
    warmup_iters: int = 0
    keys_for_loss_log: tuple = field(default_factory=lambda: ("edm_loss",))


def _is_rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def build_lr_lambda(warmup_iters: int):
    """Linear warmup then constant. Returns a callable for ``LambdaLR``."""

    def lr_lambda(step: int) -> float:
        if warmup_iters > 0 and step < warmup_iters:
            return float(step + 1) / float(warmup_iters)
        return 1.0

    return lr_lambda


def save_dcp_checkpoint(model: torch.nn.Module, out_dir: str, iteration: int) -> str:
    """Save model weights as a DCP shard tree under ``<out_dir>/iter_<N>/model``.

    Layout matches the shipped release (``model/__*.distcp`` + ``.metadata``),
    so the result is directly loadable via
    ``load_model_from_checkpoint(checkpoint_path="<out_dir>/iter_<N>")`` and by
    ``scripts/run_inference.sh`` (which appends ``model`` internally).
    """
    ckpt_root = Path(out_dir) / f"iter_{iteration:09d}"
    model_dir = ckpt_root / "model"
    if _is_rank0():
        model_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    # Symmetric with model_loader.load_model_from_checkpoint: it builds
    # ModelWrapper(model).state_dict() and dcp.load()s into it.
    state_dict = ModelWrapper(model).state_dict()
    writer = FileSystemWriter(str(model_dir))
    dcp.save(state_dict, storage_writer=writer)

    # Mirror the release convention of a latest-checkpoint pointer.
    if _is_rank0():
        (Path(out_dir) / "latest_checkpoint.txt").write_text(ckpt_root.name + "\n")
    log.info(f"[ckpt] saved DCP checkpoint -> {model_dir}")
    return str(ckpt_root)


class LiteTrainer:
    """Minimal single-node fine-tuning loop."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        dataloader,
        cfg: LiteTrainConfig,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.dataloader = dataloader
        self.cfg = cfg

    def fit(self) -> None:
        cfg = self.cfg
        model = self.model

        # Training must run with grad enabled. Inference's setup_backends()
        # globally disables grad, so we explicitly (re)enable it here.
        torch.set_grad_enabled(True)
        model.net.train()
        model.net.requires_grad_(True)

        trainable = sum(p.numel() for p in model.net.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.net.parameters())
        log.info(f"[train] trainable params: {trainable:,} / {total:,}")

        it = 0
        t0 = time.monotonic()
        for batch in self.dataloader:
            if it >= cfg.max_iters:
                break

            # Cast/move every floating tensor to the model's device+dtype, the
            # same normalization inference applies (run_inference does exactly
            # this). Without it, float32 mask tensors mismatch the bf16 net.
            batch = misc.to(batch, **model.tensor_kwargs)
            out, loss = model.training_step(batch, it)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = clip_grad_norm_(
                [p for p in model.net.parameters() if p.requires_grad], cfg.grad_clip
            )
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            # EMA update hook (no-op when ema.enabled is False).
            model.on_before_zero_grad(self.optimizer, self.scheduler, it)

            if it % cfg.log_every == 0 and _is_rank0():
                lr = self.optimizer.param_groups[0]["lr"]
                extra = " ".join(
                    f"{k}={out[k].detach().float().item():.4f}"
                    for k in cfg.keys_for_loss_log
                    if k in out and torch.is_tensor(out[k])
                )
                log.info(
                    f"[train] iter {it:>6d} | loss {loss.item():.4f} | {extra} "
                    f"| lr {lr:.2e} | gnorm {float(grad_norm):.3f}"
                )

            if cfg.save_every and it > 0 and it % cfg.save_every == 0:
                save_dcp_checkpoint(model, cfg.save_dir, it)

            it += 1

        # Final save.
        save_dcp_checkpoint(model, cfg.save_dir, it)
        dt = time.monotonic() - t0
        log.info(f"[train] finished {it} iters in {dt:.1f}s")
