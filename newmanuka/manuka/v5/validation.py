"""Replay and whole-intent validation shared across the two post-training stages."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..data import TokenRows, load_rows
from ..v4.sft_objective import SFTObjective
from .model import ManukaV5


def load_split(prepared: Path, model: ManukaV5, name: str) -> TokenRows:
    if name not in ("train", "dev", "style_dev"):
        raise ValueError("Expected a prepared train, dev or style_dev split")
    return load_rows(
        prepared / f"{name}.jsonl.gz",
        "sft",
        max_len=model.max_len,
        vocab_size=model.tok_emb.num_embeddings,
        pad_id=model.pad,
    )


def _loader(prepared, model, name, batch_size):
    rows = load_split(prepared, model, name)
    return DataLoader(
        range(len(rows)),
        batch_size=batch_size,
        collate_fn=rows.batch,
        generator=torch.Generator(),
        pin_memory=model.tok_emb.weight.is_cuda,
    )


def load_style(prepared: Path, model: ManukaV5, batch_size: int) -> DataLoader:
    return _loader(prepared, model, "style_dev", batch_size)


def _nll(model, loader, chunk_size):
    # Match Trainer.evaluate precision and token weighting without creating
    # another optimizer or retaining its training state during alignment.
    device = model.tok_emb.weight.device
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    objective = SFTObjective(reverse_weight=0)
    total = torch.zeros((), device=device, dtype=torch.float64)
    tokens = 0
    for batch in loader:
        count = batch.targets.numel()
        with torch.autocast("cuda", dtype=dtype, enabled=cuda):
            loss = objective(model, batch.to(device), 0, chunk_size)
        total += loss.double() * count
        tokens += count
    value = total.item() / tokens
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite validation NLL")
    return value


def make_validator(
    model: ManukaV5,
    prepared: Path,
    *,
    batch_size: int,
    max_dev_nll: float,
    chunk_size: int,
) -> Callable[[ManukaV5], float]:
    """Accept a candidate by replay budget, then weight the two split NLLs equally."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(chunk_size) is not int or chunk_size < 0:
        raise ValueError("chunk_size must be a nonnegative integer")
    if not math.isfinite(max_dev_nll) or max_dev_nll < 0:
        raise ValueError("max_dev_nll must be finite and nonnegative")
    dev = _loader(prepared, model, "dev", batch_size)
    style = load_style(prepared, model, batch_size)

    @torch.no_grad()
    def validate(candidate: ManukaV5) -> float:
        training = candidate.training
        candidate.eval()
        try:
            original = _nll(candidate, dev, chunk_size)
            if original > max_dev_nll:
                return math.inf
            return (original + _nll(candidate, style, chunk_size)) / 2
        finally:
            candidate.train(training)

    return validate
