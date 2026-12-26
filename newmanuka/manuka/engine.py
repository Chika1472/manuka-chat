"""Optimization, evaluation and epoch-boundary resume for all three experiments."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from .artifacts import atomic_path
from .config import TrainConfig
from .data import Batch
from .model import GPTScratch


def language_model_loss(
    model: GPTScratch,
    batch: Batch,
    label_smoothing: float = 0,
    chunk_size: int = 0,
) -> torch.Tensor:
    # All padding is on the right. Causal attention keeps it invisible to any
    # supervised token, so there is no per-layer B x T x T padding mask.
    active, _ = model.forward_features(batch.inputs, positions=batch.positions)

    return target_loss(model, active, batch, label_smoothing, chunk_size)


def target_loss(
    model: GPTScratch,
    active: torch.Tensor,
    batch: Batch,
    label_smoothing: float,
    chunk_size: int,
) -> torch.Tensor:
    """Project the supervised hidden states, optionally in memory-bounded chunks."""

    def loss_sum(features, targets, weights):
        losses = F.cross_entropy(
            model.head(features),
            targets,
            reduction="sum" if weights is None else "none",
            label_smoothing=label_smoothing,
        )
        return losses if weights is None else (losses * weights).sum()

    count = batch.targets.numel()
    divisor = count if batch.weights is None else 1
    if not chunk_size or count <= chunk_size:
        return loss_sum(active, batch.targets, batch.weights) / divisor

    # Recompute only the linear head + CE on backward. Retaining the logits
    # for every chunk until backward would defeat the memory bound.
    total = active.new_zeros((), dtype=torch.float32)
    for start in range(0, count, chunk_size):
        chunk = slice(start, start + chunk_size)
        weights = None if batch.weights is None else batch.weights[chunk]
        args = active[chunk], batch.targets[chunk], weights
        if torch.is_grad_enabled():
            value = checkpoint(loss_sum, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            value = loss_sum(*args)
        total = total + value
    return total / divisor


def make_schedule(optimizer, config: TrainConfig, total_steps: int):
    warmup = max(25, int(config.warmup_fraction * total_steps))
    floor = config.min_lr / config.base_lr

    def multiplier(step: int) -> float:
        if step < warmup:
            return max(floor, (step + 1) / warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return floor + (1 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier), warmup


class Trainer:
    def __init__(
        self,
        model: GPTScratch,
        config: TrainConfig,
        steps_per_epoch: int,
        *,
        parameter_groups: list[dict] | None = None,
        loss_fn=language_model_loss,
    ) -> None:
        self.model = model
        self.config = config
        self.device = model.tok_emb.weight.device
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
        use_scaler = cuda and self.dtype == torch.float16
        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        else:  # PyTorch 2.2
            self.scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
        self.optimizer = torch.optim.AdamW(
            model.parameters() if parameter_groups is None else parameter_groups,
            lr=config.base_lr,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
            fused=cuda,
        )
        total_steps = config.epochs * steps_per_epoch
        self.scheduler, self.warmup = make_schedule(self.optimizer, config, total_steps)
        self.loss_fn = torch.compile(loss_fn) if config.use_compile else loss_fn
        self.epoch = 0
        self.best = float("inf")
        self.last_val_loss = float("inf")
        self.bad_epochs = 0

    def _loss(self, batch: Batch) -> torch.Tensor:
        batch = batch.to(self.device)
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
            return self.loss_fn(self.model, batch, self.config.label_smoothing, self.config.loss_chunk_size)

    def train_epoch(self, loader: DataLoader) -> None:
        self.model.train()
        loader.sampler.generator.manual_seed(self.config.seed + self.epoch)
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        logged_batches = 0
        for group in loader:
            for batch in group:
                loss = self._loss(batch)
                self.scaler.scale(loss / len(group)).backward()
                total += loss.detach()
            logged_batches += len(group)

            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler.get_scale() < scale:  # fp16 overflow skipped the update
                continue
            self.scheduler.step()
            step = self.scheduler.last_epoch
            if step % 100 == 0:
                lr = self.scheduler.get_last_lr()[0]
                print(f"step {step:,} | loss {total.item() / logged_batches:.4f} | lr {lr:.2e}")
                total.zero_()
                logged_batches = 0

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        total = torch.zeros((), device=self.device, dtype=torch.float64)
        tokens = 0
        for i, batch in enumerate(loader, 1):
            count = batch.targets.numel()
            total += self._loss(batch).double() * count
            tokens += count
            if i == self.config.eval_max_batches:
                break
        return total.item() / tokens

    def run_epoch(self, train: DataLoader, val: DataLoader) -> bool:
        start = time.perf_counter()
        self.train_epoch(train)
        score = self.evaluate(val)
        self.epoch += 1
        print(f"[epoch {self.epoch}] val_loss={score:.4f} | {(time.perf_counter() - start) / 60:.1f} min")
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite validation loss at epoch {self.epoch}")
        self.last_val_loss = score
        if score < self.best:
            self.best, self.bad_epochs = score, 0
            return True
        self.bad_epochs += 1
        return False

    def save_checkpoint(self, path: Path) -> None:
        state = {
            "epoch": self.epoch,
            "best": self.best,
            "bad_epochs": self.bad_epochs,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
        }
        save_torch(state, path)

    def resume(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        self.epoch = state["epoch"]
        self.best = state.get("best", self.best)
        self.bad_epochs = state.get("bad_epochs", 0)
        random.setstate(state["python_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if self.device.type == "cuda" and state.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        print(f"Resumed {path} after epoch {self.epoch}, best validation loss {self.best:.4f}")


def save_torch(state: dict, path: Path) -> None:
    with atomic_path(path) as tmp:
        torch.save(state, tmp)
