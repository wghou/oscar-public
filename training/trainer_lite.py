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

import math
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
    max_iters: int = 4               # number of OPTIMIZER steps
    grad_accum: int = 1              # micro-batches per optimizer step
    grad_clip: float = 1.0
    log_every: int = 1
    save_every: int = 0              # 0 => only a final save
    save_dir: str = "outputs/finetune_ckpt"
    warmup_iters: int = 0
    lr_schedule: str = "constant"    # "constant" | "cosine"
    total_iters: int = 0             # cosine horizon (defaults to max_iters)
    ema: bool = False                # maintain a self-contained EMA of trained params
    ema_decay: float = 0.999
    ema_as_net: bool = True          # save EMA (not raw) weights as the deployable net
    keys_for_loss_log: tuple = field(default_factory=lambda: ("edm_loss",))


def _is_rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def build_lr_lambda(
    warmup_iters: int, schedule: str = "constant", total_iters: int = 0
):
    """LR multiplier callable for ``LambdaLR``.

    - ``constant`` : linear warmup then 1.0.
    - ``cosine``   : linear warmup then cosine decay to 0 over ``total_iters``.
    """

    def lr_lambda(step: int) -> float:
        if warmup_iters > 0 and step < warmup_iters:
            return float(step + 1) / float(warmup_iters)
        if schedule == "cosine" and total_iters > warmup_iters:
            progress = (step - warmup_iters) / float(total_iters - warmup_iters)
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0

    return lr_lambda


# Modules introduced by OSCAR on top of the Cosmos backbone: the skeleton-latent
# patch-embed and the long text-embedding projection. Training just these is a
# cheap, memory-light fine-tune that still adapts the control + text pathways.
ADAPTER_PARAM_PATTERNS = ("additional_x_embedder", "crossattn_proj")


def configure_trainable(
    net: torch.nn.Module,
    mode: str = "all",
    adapter_patterns: tuple = ADAPTER_PARAM_PATTERNS,
) -> int:
    """Set ``requires_grad`` on ``net`` according to ``mode``.

    - ``all``     : full fine-tune (every DiT param trainable).
    - ``adapter`` : freeze the backbone, train only params whose name contains
                    one of ``adapter_patterns`` (OSCAR's control/text adapters).

    Returns the number of trainable parameters.
    """
    if mode == "all":
        net.requires_grad_(True)
    elif mode == "adapter":
        net.requires_grad_(False)
        for name, p in net.named_parameters():
            if any(pat in name for pat in adapter_patterns):
                p.requires_grad_(True)
    else:
        raise ValueError(f"unknown trainable mode: {mode}")

    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if trainable == 0:
        raise RuntimeError(
            f"trainable mode '{mode}' selected no parameters "
            f"(patterns={adapter_patterns})"
        )
    return trainable


class EmaTracker:
    """Self-contained exponential moving average over a set of parameters.

    Independent of the model's built-in ``net_ema`` (which the shipped code
    only syncs inside the FSDP ``apply_fsdp`` path and which
    ``load_model_from_checkpoint`` force-disables). Keeps an fp32 shadow on the
    params' device; ``swap_in``/``swap_out`` let us save EMA weights through the
    normal model state dict.

    Note: this uses a fixed decay, which differs from the shipped FSDP EMA's
    iteration-dependent ``ema_beta`` schedule. It is a faithful-enough stand-in
    for single-node training; document the difference if exact parity matters.
    """

    def __init__(self, named_params, decay: float):
        self.decay = decay
        self._names = [n for n, _ in named_params]
        self._params = [p for _, p in named_params]
        self.shadow = [p.detach().clone().float() for p in self._params]
        self._backup = None

    @torch.no_grad()
    def update(self) -> None:
        d = self.decay
        for s, p in zip(self.shadow, self._params):
            s.mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def swap_in(self) -> None:
        """Write EMA weights into the live params (keep a backup)."""
        self._backup = [p.detach().clone() for p in self._params]
        for p, s in zip(self._params, self.shadow):
            p.data.copy_(s.to(p.dtype))

    @torch.no_grad()
    def swap_out(self) -> None:
        """Restore the live params saved by ``swap_in``."""
        if self._backup is None:
            return
        for p, b in zip(self._params, self._backup):
            p.data.copy_(b)
        self._backup = None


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
        # NOTE: requires_grad is configured by the caller (configure_trainable)
        # so partial / adapter fine-tunes are respected here.

        trainable_named = [(n, p) for n, p in model.net.named_parameters() if p.requires_grad]
        trainable_params = [p for _, p in trainable_named]
        n_train = sum(p.numel() for p in trainable_params)
        n_total = sum(p.numel() for p in model.net.parameters())

        ema = EmaTracker(trainable_named, cfg.ema_decay) if cfg.ema else None
        log.info(
            f"[train] trainable {n_train:,}/{n_total:,} | grad_accum {cfg.grad_accum} "
            f"| ema {'on(decay=%.4f)' % cfg.ema_decay if ema else 'off'}"
        )

        data_iter = iter(self.dataloader)
        t0 = time.monotonic()

        for it in range(cfg.max_iters):
            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(cfg.grad_accum):
                batch = next(data_iter)
                batch = misc.to(batch, **model.tensor_kwargs)
                _, loss = model.training_step(batch, it)
                (loss / cfg.grad_accum).backward()
                accum_loss += loss.item() / cfg.grad_accum

            grad_norm = clip_grad_norm_(trainable_params, cfg.grad_clip)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            if ema is not None:
                ema.update()

            if it % cfg.log_every == 0 and _is_rank0():
                lr = self.optimizer.param_groups[0]["lr"]
                log.info(
                    f"[train] iter {it:>6d} | loss {accum_loss:.4f} "
                    f"| lr {lr:.2e} | gnorm {float(grad_norm):.3f}"
                )

            if cfg.save_every and it > 0 and it % cfg.save_every == 0:
                self._save(it, ema)

        self._save(cfg.max_iters, ema)
        dt = time.monotonic() - t0
        log.info(f"[train] finished {cfg.max_iters} optimizer steps in {dt:.1f}s")

    def _save(self, it: int, ema) -> None:
        """Save a checkpoint, optionally substituting EMA weights as net.*."""
        if ema is not None and self.cfg.ema_as_net:
            ema.swap_in()
            try:
                save_dcp_checkpoint(self.model, self.cfg.save_dir, it)
            finally:
                ema.swap_out()
        else:
            save_dcp_checkpoint(self.model, self.cfg.save_dir, it)
