"""Short preference tuning with selection on independent dialogue validation."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from ..artifacts import save_json
from ..engine import save_torch
from .model import ManukaV5
from .parameters import configure_training
from .preference import PairedPreferenceObjective, PreferenceObjective
from .preferences import Preference


def _fingerprint(tensors, pairs=()):
    """Hash named tensors in order, optionally including the preference rows."""
    digest = hashlib.sha256()
    for name, tensor in tensors:
        digest.update(repr((name, tensor.shape, tensor.dtype)).encode())
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy())
    for pair in pairs:
        digest.update(repr(pair).encode())
    return digest.hexdigest()


@torch.no_grad()
def _restore(params, state):
    if state.keys() != params.keys() or any(
        state[k].shape != p.shape or state[k].dtype != p.dtype for k, p in params.items()
    ):
        raise ValueError("Incompatible trainable parameters in preference checkpoint")
    for name, p in params.items():
        p.copy_(state[name])


def _check_selection(history, best, epochs):
    if (
        not 1 <= len(history) <= epochs + 1
        or [row["epoch"] for row in history] != list(range(len(history)))
        or not history[0]["eligible"]
        or any(
            not math.isfinite(row["score"]) if row["eligible"] else row["score"] is not None
            for row in history
        )
    ):
        raise ValueError("Invalid preference epoch history")
    selected = min((row for row in history if row["eligible"]), key=lambda row: row["score"])
    if (
        selected["epoch"] != best["epoch"]
        or selected["score"] != best["score"]
        or best.get("sha256") != _fingerprint(best["weights"].items())
    ):
        raise ValueError("Preference history and selected weights disagree")


@torch.no_grad()
def _metrics(model, objective, pairs, specials, batch_size):
    # Diagnostics on training pairs. Only the independent validation callback
    # is allowed to select weights, even when pair accuracy reaches 100%.
    totals = model.head.weight.new_zeros(3, dtype=torch.float32)
    for start in range(0, len(pairs), batch_size):
        chosen, rejected = objective.scores(model, pairs[start : start + batch_size], specials)
        totals += torch.stack((-chosen.sum(), -rejected.sum(), (chosen > rejected).sum()))
    chosen_nll, rejected_nll, wins = (totals / len(pairs)).tolist()
    if not math.isfinite(chosen_nll) or not math.isfinite(rejected_nll):
        raise FloatingPointError("Non-finite preference likelihood")
    return dict(
        chosen_nll=chosen_nll,
        rejected_nll=rejected_nll,
        margin=rejected_nll - chosen_nll,
        pair_accuracy=wins,
    )


def run_preference(
    model: ManukaV5,
    pairs: Sequence[Preference],
    specials: dict,
    output: Path,
    *,
    objective: PreferenceObjective,
    mode: str,
    lr: float,
    gate_lr: float,
    epochs: int,
    batch_size: int,
    seed: int,
    validate: Callable[[ManukaV5], float],
    reader_lr: float | None = None,
    resume: bool = False,
) -> dict:
    """Restore the best eligible epoch in place, including the initial SFT model.

    A lower validation score wins. Return +inf to disqualify a drifted epoch.
    Resume from the same input SFT model and validation split. Only trainable
    weights and optimizer state need to be saved at epoch boundaries. Keep
    the same device and precision for numerical reproducibility.
    """
    if not pairs or any(type(n) is not int or n < 1 for n in (epochs, batch_size)):
        raise ValueError("Expected preference pairs and positive integer epochs and batch_size")
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    paired = isinstance(objective, PairedPreferenceObjective)
    if paired:
        if batch_size % 2:
            raise ValueError("Paired preferences require an even batch_size")
        objective.validate_pairs(pairs)
    last = output / "last.pt"
    if output.exists() and (not output.is_dir() or (not resume and any(output.iterdir()))):
        raise FileExistsError(f"Choose an empty preference directory or resume: {output}")
    if resume and (output / "history.json").exists() and not last.exists():
        raise ValueError("Missing preference checkpoint for existing history")
    groups = configure_training(model, mode=mode, lr=lr, gate_lr=gate_lr, reader_lr=reader_lr)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    use_bf16 = model.head.weight.is_cuda and torch.cuda.is_bf16_supported()
    inputs = dict(
        source=_fingerprint((*model.named_parameters(), *model.named_buffers()), pairs),
        architecture=asdict(model.architecture),
        matching_layer=model.matching.layer,
        loop=asdict(model.loop_config),
        dropout=model.drop.p,
        specials=specials,
        objective=asdict(objective),
        mode=mode,
        lr=lr,
        gate_lr=gate_lr,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
    )
    if reader_lr is not None:
        inputs["reader_lr"] = reader_lr
    if getattr(model, "centered_read", False):
        inputs["centered_read"] = True
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best = None
    if resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["inputs"] != inputs:
            raise ValueError("Preference resume requires unchanged model, pairs and settings")
        history, best = state["history"], state["best"]
        _check_selection(history, best, epochs)
        # After a completed stage only the selected snapshot is needed.
        if len(history) <= epochs:
            _restore(params, state["current"])
            optimizer.load_state_dict(state["optimizer"])
        del state

    for epoch in range(len(history), epochs + 1):
        steps = 0
        if epoch:
            # Per-epoch seeds reproduce dropout and pair order after interruption.
            torch.manual_seed(seed + epoch)
            rng = random.Random(seed + epoch)
            if paired:
                # Each adjacent pair of rows describes opposite choices for the
                # same two replies. Keep both prompts in the same optimizer step.
                starts = list(range(0, len(pairs), 2))
                rng.shuffle(starts)
                order = [pairs[j] for i in starts for j in (i, i + 1)]
            else:
                order = list(pairs)
                rng.shuffle(order)
            model.train()
            for start in range(0, len(order), batch_size):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss = objective(model, order[start : start + batch_size], specials)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite preference objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
            optimizer.zero_grad(set_to_none=True)

        model.eval()
        with torch.no_grad():
            score = float(validate(model))
        model.eval()
        if not math.isfinite(score) and not (epoch and score == math.inf):
            raise FloatingPointError("Expected finite preference validation or +inf after baseline")
        eligible = math.isfinite(score)
        metrics = _metrics(model, objective, pairs, specials, batch_size)
        if eligible and (best is None or score < best["score"]):
            # Preserve tied parameters and release GPU memory for the next step.
            weights = {k: p.detach().to("cpu", copy=True) for k, p in params.items()}
            best = dict(score=score, epoch=epoch, weights=weights, sha256=_fingerprint(weights.items()))
        entry = dict(
            epoch=epoch,
            optimizer_steps=steps,
            score=score if eligible else None,
            eligible=eligible,
            **metrics,
        )
        history.append(entry)
        # Let torch.save share the snapshot instead of copying a second decoder
        # into every improving checkpoint, including the initial baseline.
        current = best["weights"] if best["epoch"] == epoch else {k: p.detach() for k, p in params.items()}
        save_torch(
            dict(
                inputs=inputs,
                history=history,
                best=best,
                current=current,
                optimizer=optimizer.state_dict(),
            ),
            last,
        )

    _restore(params, best["weights"])
    model.eval()
    save_json(output / "history.json", history)
    return {
        "selected": history[best["epoch"]],
        "history": history,
        "pairs": len(pairs),
        "trainable_parameters": sum(p.numel() for p in params.values()),
    }
