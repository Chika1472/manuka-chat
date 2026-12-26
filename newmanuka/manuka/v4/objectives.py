"""Next-token pretraining with an optional training-only second-token predictor."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..corpus import IGNORE
from ..data import Batch
from ..model import GPTScratch
from .loss import linear_ce


class _SecondTokenHead(nn.Module):
    """Start with the decoder's own hidden state and learn a low-rank residual."""

    def __init__(self, width: int):
        super().__init__()
        rank = max(1, min(128, width // 4))
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.up(F.silu(self.down(hidden)))


def _eligible(model, batch: Batch) -> torch.Tensor:
    """Return offsets into active states, which the collator emits in row-major order."""
    # Defaults match the corpus tokenizer for bare GPTScratch checkpoints.
    bos, eos, pad = getattr(model, "bos", 1), getattr(model, "eos", 3), getattr(model, "pad", 0)
    positions = batch.positions
    tokens = batch.inputs.flatten().index_select(0, positions)
    adjacent = (positions[1:] == positions[:-1] + 1) & (positions[1:] % batch.inputs.size(1) != 0)

    def interior(ids):
        return (ids != pad) & (ids != bos) & (ids != eos)

    # Explicit labels can differ from inputs. Neither may hide a boundary
    # between the two steps. BOS may start a pair and EOS may finish one.
    valid = (
        adjacent
        & (tokens[:-1] != pad)
        & (tokens[:-1] != eos)
        & interior(tokens[1:])
        & interior(batch.targets[:-1])
        & (batch.targets[:-1] != IGNORE)
        & (batch.targets[1:] != IGNORE)
        & (batch.targets[1:] != bos)
        & (batch.targets[1:] != pad)
    )
    return valid.nonzero(as_tuple=True)[0]


class PretrainObjective:
    """Construct before Trainer so mtp_head participates in optimization and resume.

    Omit the mtp_head.* parameters when exporting a standalone decoder. Both
    predictions use the same causal pass and the decoder's vocabulary weight.
    """

    def __init__(self, model: GPTScratch, *, mtp_weight: float = 0.1):
        if not math.isfinite(mtp_weight) or mtp_weight < 0:
            raise ValueError("mtp_weight must be finite and nonnegative")
        self.mtp_weight = mtp_weight
        if mtp_weight and not hasattr(model, "mtp_head"):
            weight = model.head.weight
            model.mtp_head = _SecondTokenHead(weight.size(1)).to(weight).train(model.training)

    def __call__(
        self, model: GPTScratch, batch: Batch, smoothing: float = 0, chunk_size: int = 1024
    ) -> torch.Tensor:
        if smoothing != 0:
            raise ValueError("Pretraining requires zero label smoothing")
        if not batch.targets.numel():
            raise ValueError("Pretraining needs at least one supervised token")
        hidden, _ = model.forward_features(batch.inputs, positions=batch.positions)
        weight = model.head.weight
        # Explicit weights already account for unequal microbatches in an optimizer
        # step. Otherwise share the primary token denominator across both losses.
        weights = batch.weights
        if weights is None:
            count = batch.targets.ne(IGNORE).sum().clamp_min(1)
            weights = count.reciprocal().expand_as(batch.targets)
        targets = batch.targets
        if model.training and self.mtp_weight:
            source = _eligible(model, batch)
            if source.numel():
                following = source + 1
                second = model.mtp_head(hidden.index_select(0, source))
                # One projection loss lets both horizons share a vocabulary gradient buffer.
                hidden = torch.cat((hidden, second))
                targets = torch.cat((targets, targets.index_select(0, following)))
                weights = torch.cat((weights, self.mtp_weight * weights.index_select(0, following)))
        return linear_ce(hidden, weight, targets, chunk_size=chunk_size, weights=weights)
