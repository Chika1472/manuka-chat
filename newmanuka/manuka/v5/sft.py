"""Response-only SFT with optional reconstruction and dev-constrained selection."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import torch

from ..artifacts import save_json
from ..config import TrainConfig
from ..engine import Trainer, save_torch
from ..v3.prepare import sha256
from ..v4.batching import make_sft_loaders
from ..v4.sft_objective import SFTObjective
from .model import ManukaV5
from .parameters import configure_training
from .validation import load_split, load_style


def _best(history: list[dict]) -> dict:
    return min((row for row in history if row["eligible"]), key=lambda row: row["score"])


def _resume_history(log: Path, trainer: Trainer, max_dev_drift: float) -> list[dict]:
    history = json.loads(log.read_text(encoding="utf-8"))[: trainer.epoch + 1]
    if not history or len(history) != trainer.epoch + 1:
        raise ValueError("Incomplete SFT history")
    # The initial dev loss sets the budget for both SFT and preference tuning.
    # Do not let a changed log silently relax the cap on a resumed run.
    limit = history[0]["dev_nll"] + max_dev_drift
    for epoch, row in enumerate(history):
        score = (row["dev_nll"] + row["style_nll"]) / 2
        if (
            row["epoch"] != epoch
            or not math.isfinite(score)
            or row["score"] != score
            or row["eligible"] != (row["dev_nll"] <= limit)
        ):
            raise ValueError("Inconsistent SFT evaluation history")
    best = _best(history)
    if (
        best["score"] != trainer.best
        or trainer.epoch - best["epoch"] != trainer.bad_epochs
        or sum(row["optimizer_steps"] for row in history) != trainer.scheduler.last_epoch
    ):
        raise ValueError("SFT history and optimizer checkpoint disagree")
    return history


def run_sft(
    model: ManukaV5,
    prepared: Path,
    output: Path,
    *,
    settings: TrainConfig,
    mode: str,
    gate_lr: float,
    reverse_weight: float,
    max_dev_drift: float,
    reader_lr: float | None = None,
    resume: bool = False,
) -> dict:
    """Restore the best eligible epoch in place, including the initial model.

    The caller verifies the base checkpoint. Epoch-boundary resume also requires
    the same training settings, loop and prepared replay/style splits.
    """
    if not math.isfinite(max_dev_drift) or max_dev_drift < 0:
        raise ValueError("Maximum dev drift must be finite and nonnegative")
    if settings.label_smoothing:
        raise ValueError("SFT requires label_smoothing=0")
    if output.exists() and (not output.is_dir() or (not resume and any(output.iterdir()))):
        raise FileExistsError(f"Choose an empty SFT directory or resume: {output}")
    files = {name: prepared / f"{name}.jsonl.gz" for name in ("train", "dev", "style_dev")}
    plan = {
        "splits": {name: sha256(path) for name, path in files.items()},
        "loop": asdict(model.loop_config),
        "settings": asdict(settings),
        "mode": mode,
        "gate_lr": gate_lr,
        "reverse_weight": reverse_weight,
        "max_dev_drift": max_dev_drift,
    }
    if model.read_rank:
        plan["read_rank"] = model.read_rank
    if reader_lr is not None:
        plan["reader_lr"] = reader_lr
    if getattr(model, "centered_read", False):
        plan["centered_read"] = True
    last, log, inputs = output / "last.pt", output / "history.json", output / "inputs.json"
    if resume and output.exists() and any(output.iterdir()):
        if not inputs.is_file() or json.loads(inputs.read_text(encoding="utf-8")) != plan:
            raise ValueError("SFT resume requires unchanged settings and prepared data")
        if not last.exists() and log.exists() and len(json.loads(log.read_text(encoding="utf-8"))) > 1:
            raise ValueError("Missing SFT optimizer checkpoint")

    objective = SFTObjective(reverse_weight=reverse_weight)
    training, dev = make_sft_loaders(
        load_split(prepared, model, "train"),
        load_split(prepared, model, "dev"),
        settings,
        pin_memory=model.tok_emb.weight.is_cuda,
        reverse_weight=reverse_weight,
    )
    style = load_style(prepared, model, settings.batch_size)
    groups = configure_training(model, mode=mode, lr=settings.base_lr, gate_lr=gate_lr, reader_lr=reader_lr)
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    model.gradient_checkpointing = settings.gradient_checkpointing
    trainer = Trainer(model, settings, len(training), parameter_groups=groups, loss_fn=objective)
    # Only trainable parameters can differ between epochs. This keeps snapshots
    # small for gate-only and tail tuning and stores tied weights just once.
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}

    def evaluate(steps=0):
        original, supplemental = trainer.evaluate(dev), trainer.evaluate(style)
        score = (original + supplemental) / 2
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite SFT evaluation")
        eligible = not history or original <= history[0]["dev_nll"] + max_dev_drift
        row = dict(
            epoch=trainer.epoch,
            optimizer_steps=steps,
            skipped_steps=len(training) - steps if trainer.epoch else 0,
            dev_nll=original,
            style_nll=supplemental,
            score=score,
            eligible=eligible,
        )
        if eligible and score < trainer.best:
            trainer.best, trainer.bad_epochs = score, 0
            snapshot = output / f"best-{trainer.epoch}.pt"
            save_torch({name: p.detach() for name, p in trainable.items()}, snapshot)
            row["sha256"] = sha256(snapshot)
        else:
            trainer.bad_epochs += 1
        history.append(row)
        print(json.dumps(row), flush=True)
        # Commit the last optimizer state after the snapshot and log. If interrupted,
        # resume ignores any log entry newer than the committed epoch.
        save_json(log, history)
        trainer.save_checkpoint(last)

    if resume and last.exists():
        trainer.resume(last)
        history = _resume_history(log, trainer, max_dev_drift)
    else:
        output.mkdir(parents=True, exist_ok=True)
        save_json(inputs, plan)
        history = []
        evaluate()
    while trainer.epoch < settings.epochs and trainer.bad_epochs < settings.patience:
        # Trainer advances its scheduler only on successful optimizer updates.
        # Report fp16 overflows separately from the number of batches attempted.
        before = trainer.scheduler.last_epoch
        trainer.train_epoch(training)
        trainer.epoch += 1
        evaluate(trainer.scheduler.last_epoch - before)

    selected = _best(history)
    snapshot = output / f"best-{selected['epoch']}.pt"
    if not snapshot.is_file() or sha256(snapshot) != selected.get("sha256"):
        raise ValueError("Selected SFT weights are missing or modified")
    weights = torch.load(snapshot, map_location="cpu", weights_only=True)
    if weights.keys() != trainable.keys():
        raise ValueError("Selected SFT weights do not match trainable parameters")
    with torch.no_grad():
        for name, param in trainable.items():
            param.copy_(weights[name])
    model.eval()
    return {
        "selected": selected,
        "history": history,
        "trainable_parameters": sum(p.numel() for p in trainable.values()),
    }
