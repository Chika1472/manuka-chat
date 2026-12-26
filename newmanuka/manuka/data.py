"""Read the existing gzipped JSONL files once and batch variable-length examples."""

from __future__ import annotations

import gzip
import math
import random
from array import array
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .artifacts import read_line
from .config import TrainConfig
from .corpus import IGNORE, PRETRAIN_KINDS, SFT_KIND


class Batch(NamedTuple):
    inputs: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor | None = None

    def to(self, device: torch.device) -> Batch:
        return Batch(*(t.to(device, non_blocking=True) if t is not None else None for t in self))


@dataclass
class TokenRows:
    """Each layout row stores input start, label start, shifted length and target count."""

    tokens: torch.Tensor
    layout: torch.Tensor
    max_len: int
    pad_id: int
    kind_counts: Counter
    pair_counts: Counter
    token_count: int
    target_count: int
    longest: int

    def __len__(self) -> int:
        return len(self.layout)

    def batch(self, indices: list[int]) -> Batch:
        return self._collate(self.layout.numpy()[indices])

    def training_step(self, indices: torch.Tensor, config: TrainConfig) -> list[Batch]:
        """Only regroup examples within the same optimizer update."""
        rows = self.layout.numpy()[indices.numpy()]
        size = config.batch_size
        starts = range(0, len(rows), size)
        if config.group_by_length and len(rows) > size:
            widths = np.minimum(self.max_len, (rows[:, 2] + 7) // 8 * 8)
            order = widths.argsort(kind="stable")
            # A partial last group can make sorting more expensive than the original order.
            saved = np.maximum.reduceat(widths, starts) - np.maximum.reduceat(widths[order], starts)
            sizes = np.minimum(size, len(rows) - np.asarray(starts))
            if saved @ sizes > 0:
                # Keep the per-token denominator of each original microbatch.
                counts = np.add.reduceat(rows[:, 3], starts)
                weights = np.reciprocal(counts.astype(np.float32))[order // size]
                rows = rows[order]
                return [self._collate(rows[i : i + size], weights[i : i + size]) for i in starts]
        return [self._collate(rows[i : i + size]) for i in starts]

    def _collate(self, layout: np.ndarray, weights: np.ndarray | None = None) -> Batch:
        """Right-pad inputs, shift labels once and keep only supervised positions."""
        # Keep PyTorch storage for worker sharing, and use zero-copy NumPy
        # views for the small, irregular gathers on the CPU.
        starts, label_starts, lengths, counts = layout.T
        width = min(self.max_len, (int(lengths.max()) + 7) // 8 * 8)
        steps = np.arange(width + 1, dtype=lengths.dtype)
        tokens = self.tokens.numpy()
        offsets = np.minimum(steps, lengths[:, None])
        window = tokens[starts[:, None] + offsets]
        columns = steps[:-1]
        padding = columns >= lengths[:, None]
        inputs = window[:, :-1].astype(np.int64)
        inputs[padding] = self.pad_id
        labels = window[:, 1:]
        first = lengths - counts
        custom = starts != label_starts
        if custom.any():
            # Explicit targets can have holes or differ from the input IDs.
            labels[custom] = tokens[label_starts[custom, None] + offsets[custom, 1:]]
            first[custom] = 0
        keep = (columns >= first[:, None]) & ~padding & (labels != IGNORE)
        positions = np.flatnonzero(keep)
        targets = labels.ravel()[positions].astype(np.int64)
        token_weights = None if weights is None else torch.from_numpy(weights[positions // width])
        return Batch(
            torch.from_numpy(inputs), torch.from_numpy(positions), torch.from_numpy(targets), token_weights
        )


def load_rows(path: Path, phase: str, *, max_len: int, vocab_size: int, pad_id: int) -> TokenRows:
    """Use contiguous signed integers. Both published vocabularies fit in int16."""
    values = array("h" if vocab_size <= 32768 else "i")
    layout = array("i")
    kinds, pairs = Counter(), Counter()
    token_count = target_count = longest = 0

    with gzip.open(path, "rb") as stream:
        for line_no, line in enumerate(stream, 1):
            row = read_line(line)
            kind = row.get("kind", SFT_KIND if phase == "sft" else "unknown")
            if phase == "pretrain" and kind not in PRETRAIN_KINDS:
                continue
            if phase == "sft" and kind != SFT_KIND:
                continue
            ids = row["input_ids"]
            labels = row.get("labels", ids) if phase == "pretrain" else row["labels"]
            if len(ids) != len(labels):
                raise ValueError(f"{path}:{line_no} input_ids/labels length mismatch")
            if len(ids) > max_len:
                ids, labels = ids[:max_len], labels[:max_len]
            if len(ids) < 2:
                continue

            if min(ids) < 0 or max(ids) >= vocab_size:
                raise ValueError(f"{path}:{line_no} invalid input token")
            n_targets = len(ids) - 1
            shared = labels is ids or labels == ids
            if not shared:
                if any(t != IGNORE and not 0 <= t < vocab_size for t in labels):
                    raise ValueError(f"{path}:{line_no} invalid label")
                n_targets -= labels.count(IGNORE) - int(labels[0] == IGNORE)
                if not n_targets:
                    continue
                shared = labels[-n_targets:] == ids[-n_targets:]

            # Input IDs already contain the answer for both LM and prompt/response pairs.
            start = label_start = len(values)
            values.fromlist(ids)
            if not shared:
                label_start = len(values)
                values.fromlist(labels)
            if layout.typecode == "i" and len(values) > 2**31 - 1:
                layout = array("q", layout)
            layout.extend((start, label_start, len(ids) - 1, n_targets))
            kinds[kind] += 1
            if phase == "sft":
                pairs[row.get("pair_kind", "")] += 1
            token_count += len(ids)
            target_count += n_targets
            longest = max(longest, len(ids))

    if not layout:
        raise ValueError(f"No usable {phase} examples in {path}")
    dtype = torch.int16 if values.typecode == "h" else torch.int32
    return TokenRows(
        torch.frombuffer(values, dtype=dtype),
        torch.frombuffer(layout, dtype=torch.int32 if layout.typecode == "i" else torch.int64).view(-1, 4),
        max_len,
        pad_id,
        kinds,
        pairs,
        token_count,
        target_count,
        longest,
    )


class _ShuffledSteps(Sampler):
    """Index the training split in tensors without millions of Python ints."""

    def __init__(self, count: int, step_size: int):
        self.count = count
        self.step_size = step_size
        self.generator = torch.Generator()

    def __len__(self) -> int:
        return math.ceil(self.count / self.step_size)

    def __iter__(self):
        order = torch.randperm(self.count, dtype=torch.int32, generator=self.generator)
        for start in range(0, self.count, self.step_size):
            yield order[start : start + self.step_size]


def make_loaders(
    rows: TokenRows,
    config: TrainConfig,
    *,
    pin_memory: bool,
    validation: TokenRows | None = None,
    train_step=None,
) -> tuple[DataLoader, DataLoader]:
    if validation is None:
        if len(rows) < 2:
            raise ValueError("Training and validation require at least two usable examples")
        # Keep the seeded split for recipes without a separate validation file.
        indices = array("i", range(len(rows)))
        random.Random(config.seed).shuffle(indices)
        n_val = max(1, int(len(rows) * config.val_fraction))
        train = torch.frombuffer(indices, dtype=torch.int32)[n_val:]
        validation, val = rows, indices[:n_val]
    else:
        train = torch.arange(len(rows), dtype=torch.int32)
        val = range(len(validation))
    options = {
        "num_workers": config.workers,
        "persistent_workers": config.workers > 0,
        "pin_memory": pin_memory,
    }
    # Worker creation must not advance the model's dropout or sampling RNG on resume.
    sampler = _ShuffledSteps(len(train), config.batch_size * config.accum)
    return (
        DataLoader(
            train,
            sampler=sampler,
            batch_size=None,
            collate_fn=train_step or partial(rows.training_step, config=config),
            generator=torch.Generator(),
            **options,
        ),
        DataLoader(
            val, batch_size=config.batch_size, collate_fn=validation.batch, generator=torch.Generator(), **options
        ),
    )
