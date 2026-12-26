"""In-batch question/response matching alongside the next-token objective."""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from ..data import Batch, TokenRows
from ..engine import language_model_loss, target_loss
from .model import ManukaV3


class MatchingBatch(NamedTuple):
    lm: Batch
    reverse: Batch
    ignore: torch.Tensor

    def to(self, device: torch.device):
        return MatchingBatch(
            self.lm.to(device),
            self.reverse.to(device),
            self.ignore.to(device, non_blocking=True),
        )


class MatchingBatches:
    """Collate each update using the existing compact token store and sampler."""

    def __init__(self, rows: TokenRows, batch_size: int, special: dict):
        if batch_size < 2:
            raise ValueError("Matching requires at least two pairs per batch")
        self.rows, self.batch_size = rows, batch_size
        tokens = rows.tokens.numpy()
        reversed_tokens = tokens.copy()
        layout = rows.layout.clone()
        layout[:, 3] = layout[:, 2] - layout[:, 3]
        questions, answers = {}, {}
        self.keys = np.empty((len(rows), 2), dtype=np.int64)
        for i, (start, labels, length, count) in enumerate(rows.layout.tolist()):
            seq = tokens[start : start + length + 1]
            sep = length - count
            if (
                start != labels
                or sep < 2
                or count < 2
                or seq[0] != special["BOS"]
                or seq[sep] != special["SEP"]
                or seq[-1] != special["EOS"]
            ):
                raise ValueError("Expected a masked BOS question SEP and a response ending in EOS")
            # Swap the two spans once. Both layouts retain BOS, SEP and EOS,
            # and use the same supervised-position gather as ordinary SFT.
            reverse = reversed_tokens[start : start + length + 1]
            reverse[1:count] = seq[sep + 1 : -1]
            reverse[count] = special["SEP"]
            reverse[count + 1 : -1] = seq[1:sep]
            q = questions.setdefault(seq[1:sep].tobytes(), len(questions))
            a = answers.setdefault(seq[sep + 1 : -1].tobytes(), len(answers))
            self.keys[i] = q, a
        self.reverse = replace(
            rows,
            tokens=torch.from_numpy(reversed_tokens),
            layout=layout,
            target_count=int(layout[:, 3].sum()),
        )
        # Record every known positive, including pairs outside the current batch.
        self.keys[:, 0] *= len(answers)
        self.known = np.sort(self.keys.sum(axis=1))

    def __call__(self, indices: torch.Tensor) -> list[MatchingBatch]:
        return [self.batch(ids.numpy()) for ids in indices.split(self.batch_size)]

    def batch(self, ids: np.ndarray) -> MatchingBatch:
        q, a = self.keys[ids].T
        candidates = q[:, None] + a[None, :]
        locations = np.searchsorted(self.known, candidates)
        ignore = self.known.take(locations, mode="clip") == candidates
        np.fill_diagonal(ignore, False)

        return MatchingBatch(self.rows.batch(ids), self.reverse.batch(ids), torch.from_numpy(ignore))


def matching_loss(
    model,
    batch: MatchingBatch | Batch,
    smoothing,
    chunk_size,
    *,
    weight: float,
    reverse_weight: float = 0.2,
):
    """Use both directions for training, and only forward token NLL for validation."""
    if isinstance(batch, Batch):
        return language_model_loss(model, batch, smoothing, chunk_size)
    forward, reverse, ignore = batch
    x = torch.cat((forward.inputs, reverse.inputs))
    positions = torch.cat((forward.positions, reverse.positions + forward.inputs.numel()))
    hidden, embeddings = model.pair_features(x, positions, reverse_start=len(forward.inputs))
    boundary = forward.targets.numel()
    nll = target_loss(model, hidden[:boundary], forward, smoothing, chunk_size)
    reconstruction = target_loss(model, hidden[boundary:], reverse, smoothing, chunk_size)
    questions, answers = embeddings.chunk(2)
    return (
        nll + reverse_weight * reconstruction + weight * contrastive_loss(model, questions, answers, ignore)
    )


def contrastive_loss(model: ManukaV3, questions, answers, ignore):
    similarity = (questions @ answers.T).float() * model.matching.scale
    similarity = similarity.masked_fill(ignore, -torch.inf)
    labels = torch.arange(len(questions), device=questions.device)
    return 0.5 * (F.cross_entropy(similarity, labels) + F.cross_entropy(similarity.T, labels))
