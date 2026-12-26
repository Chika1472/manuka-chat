"""Supervise the first token that distinguishes two candidate replies."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import ManukaV5
from .preference import PairedPreferenceObjective
from .preferences import Preference


def _branch_positions(pairs: Sequence[Preference]) -> list[int]:
    """Indices into the response-only states, with one EOS target per row."""
    positions = []
    offset = 0
    for pair in pairs:
        common = 0
        for a, b in zip(pair.chosen, pair.rejected, strict=False):
            if a != b:
                break
            common += 1
        # A strict prefix branches at its EOS versus the next longer token.
        other = offset + len(pair.chosen) + 1
        positions.extend((offset + common, other + common))
        offset = other + len(pair.rejected) + 1
    return positions


@dataclass(frozen=True)
class BranchObjective(PairedPreferenceObjective):
    """Add per-prompt and reversed-pair ranking at the first divergent token."""

    branch_weight: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        w = self.branch_weight
        if type(w) not in (int, float) or not math.isfinite(w) or w <= 0:
            raise ValueError("branch_weight must be finite and positive")

    def scores_with_gaps(
        self, model: ManukaV5, pairs: Sequence[Preference], specials: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return both mean log probabilities and raw per-prompt branch logit gaps."""
        self.validate_pairs(pairs)
        chosen, rejected, hidden, ids = self._scores_with_states(
            model, pairs, specials, retain=_branch_positions(pairs)
        )
        # Both rows have the same causal prefix here. Average their dropout
        # realizations so the two token scores use exactly the same state.
        states = hidden.to(chosen.dtype).view(len(pairs), 2, -1)
        # The log-softmax normalizer cancels. Gather just two projection rows
        # per prompt instead of materializing another vocabulary-sized matrix.
        vectors = model.head.weight.index_select(0, ids).to(chosen.dtype).view_as(states)
        gaps = (states.mean(dim=1) * (vectors[:, 0] - vectors[:, 1])).sum(dim=-1)
        return chosen, rejected, gaps

    def __call__(self, model: ManukaV5, pairs: Sequence[Preference], specials: dict) -> torch.Tensor:
        chosen, rejected, gaps = self.scores_with_gaps(model, pairs, specials)
        single = F.softplus(self.margin - self.beta * gaps).mean()
        paired = F.softplus(self.margin - self.beta * gaps.view(-1, 2).mean(dim=1)).mean()
        return self._paired_loss(chosen, rejected) + self.branch_weight * (single + paired) / 2
