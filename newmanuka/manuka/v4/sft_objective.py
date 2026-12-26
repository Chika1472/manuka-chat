"""Response SFT with optional reconstruction of the original prompt."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..data import Batch
from ..v3.model import ManukaV3
from .batching import BidirectionalBatch
from .loss import linear_ce


def _token_weights(batch: Batch) -> torch.Tensor:
    # The collator supplies one denominator per direction across the whole
    # update. For standalone unweighted batches, use that direction's mean.
    if batch.weights is not None:
        return batch.weights
    return torch.full_like(batch.targets, 1 / batch.targets.numel(), dtype=torch.float32)


@dataclass(frozen=True)
class SFTObjective:
    """Train both causal directions while keeping ordinary validation forward-only."""

    reverse_weight: float = 0.2

    def __post_init__(self):
        if not math.isfinite(self.reverse_weight) or self.reverse_weight < 0:
            raise ValueError("reverse_weight must be finite and non-negative")

    def __call__(
        self,
        model: ManukaV3,
        batch: Batch | BidirectionalBatch,
        smoothing: float,
        chunk_size: int,
    ) -> torch.Tensor:
        if smoothing:
            raise ValueError("Calibrated SFT requires unsmoothed labels")
        lm = batch if isinstance(batch, Batch) else batch.lm
        if not lm.targets.numel():
            raise ValueError("SFT requires supervised response tokens")
        if isinstance(batch, Batch) or self.reverse_weight == 0:
            features, _ = model.forward_features(lm.inputs, positions=lm.positions)
            return linear_ce(
                features, model.head.weight, lm.targets, chunk_size=chunk_size, weights=lm.weights
            )

        reverse = batch.reverse
        if reverse.inputs.shape != lm.inputs.shape or not reverse.targets.numel():
            raise ValueError("Expected matching forward and reverse batch shapes with supervised tokens")
        inputs = torch.cat((lm.inputs, reverse.inputs))
        positions = torch.cat((lm.positions, reverse.positions + lm.inputs.numel()))
        hidden, _, _ = model._decode(inputs, reverse_start=len(lm.inputs), pool=False)
        features = model.ln_f(hidden.flatten(0, 1).index_select(0, positions))
        # Combine the two weighted sums in one projection to share the vocabulary
        # gradient buffer, even when prompt and response token counts differ.
        targets = torch.cat((lm.targets, reverse.targets))
        weights = torch.cat((_token_weights(lm), self.reverse_weight * _token_weights(reverse)))
        return linear_ce(features, model.head.weight, targets, chunk_size=chunk_size, weights=weights)
