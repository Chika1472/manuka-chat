"""Length-bucketed optimizer updates with one denominator for all supervised tokens."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader

from ..config import TrainConfig
from ..data import Batch, TokenRows, make_loaders


class BidirectionalBatch(NamedTuple):
    lm: Batch
    reverse: Batch

    def to(self, device: torch.device) -> BidirectionalBatch:
        return BidirectionalBatch(self.lm.to(device), self.reverse.to(device))


def _token_step(rows: TokenRows, config: TrainConfig, indices: torch.Tensor) -> list[Batch]:
    # The shared collator regroups only within this update, and only if the
    # rounded widths save padding after accounting for the short final batch.
    batches = rows.training_step(indices, config)
    # Trainer divides each loss by the actual number of microbatches. Cancel
    # that factor so every supervised token contributes equally to the update.
    weight = len(batches) / sum(batch.targets.numel() for batch in batches)
    for i, batch in enumerate(batches):
        if batch.weights is None:
            weights = torch.full_like(batch.targets, weight, dtype=torch.float32)
            batches[i] = batch._replace(weights=weights)
        else:
            # Reuse the collator's freshly allocated per-target weight buffer.
            batch.weights.fill_(weight)
    return batches


def _reverse_rows(rows: TokenRows) -> TokenRows:
    """Swap the two content spans once, retaining each row's BOS, SEP and EOS."""
    source = rows.tokens.numpy()
    swapped = source.copy()
    layout = rows.layout.clone()
    for start, labels, length, count in rows.layout.tolist():
        sep = length - count
        if start != labels or sep < 2 or count < 2:
            raise ValueError("Expected a masked question and a nonempty response ending in EOS")
        original = source[start : start + length + 1]
        reverse = swapped[start : start + length + 1]
        reverse[1:count] = original[sep + 1 : -1]
        reverse[count] = original[sep]
        reverse[count + 1 : -1] = original[1:sep]
    layout[:, 3] = layout[:, 2] - layout[:, 3]
    return replace(
        rows, tokens=torch.from_numpy(swapped), layout=layout, target_count=int(layout[:, 3].sum())
    )


def _sft_step(
    train: TokenRows, reverse: TokenRows, config: TrainConfig, indices: torch.Tensor
) -> list[BidirectionalBatch]:
    # Both layouts keep the same lengths, so stable bucketing gives identical
    # row order and widths while each direction gets its own target count.
    forward = _token_step(train, config, indices)
    backward = _token_step(reverse, config, indices)
    return [BidirectionalBatch(a, b) for a, b in zip(forward, backward, strict=True)]


def _loaders(train, dev, config, pin_memory, step):
    training, validation = make_loaders(
        train,
        config,
        pin_memory=pin_memory,
        validation=dev,
        train_step=step,
    )
    # Direct iteration starts at epoch zero. Trainer resets this on each epoch.
    training.sampler.generator.manual_seed(config.seed)
    return training, validation


def make_token_loaders(
    train: TokenRows, dev: TokenRows, config: TrainConfig, *, pin_memory: bool
) -> tuple[DataLoader, DataLoader]:
    """Yield shuffled, token-weighted training updates and ordinary dev batches."""
    return _loaders(train, dev, config, pin_memory, partial(_token_step, train, config))


def make_sft_loaders(
    train: TokenRows,
    dev: TokenRows,
    config: TrainConfig,
    *,
    pin_memory: bool,
    reverse_weight: float = 0.2,
) -> tuple[DataLoader, DataLoader]:
    """Add reverse training examples only when reconstruction contributes to loss."""
    if not math.isfinite(reverse_weight) or reverse_weight < 0:
        raise ValueError("reverse_weight must be finite and nonnegative")
    if not reverse_weight:
        return make_token_loaders(train, dev, config, pin_memory=pin_memory)
    step = partial(_sft_step, train, _reverse_rows(train), config)
    return _loaders(train, dev, config, pin_memory, step)
