"""Reference-free SimPO with a chosen-response likelihood anchor."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .loss import sequence_logps
from .model import ManukaV5
from .preferences import Preference, validate_pairs


@dataclass(frozen=True)
class PreferenceObjective:
    """Average over pairs, normalizing each reply separately, including EOS.

    The margin is in reward units, after multiplying the log-probability gap
    by beta. Setting sft_weight to zero recovers the plain SimPO objective.
    """

    beta: float = 2.0
    margin: float = 0.5
    sft_weight: float = 0.2
    chunk_size: int = 256

    def __post_init__(self):
        for name in ("beta", "margin", "sft_weight"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.beta == 0:
            raise ValueError("beta must be positive")
        if type(self.chunk_size) is not int or self.chunk_size < 0:
            raise ValueError("chunk_size must be a non-negative integer")

    def scores(
        self, model: ManukaV5, pairs: Sequence[Preference], specials: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return differentiable [batch] chosen and rejected mean log probabilities."""
        chosen, rejected, _, _ = self._scores_with_states(model, pairs, specials)
        return chosen, rejected

    def _scores_with_states(self, model, pairs, specials, *, retain: Sequence[int] = ()):
        """Optionally gather selected predictors and labels from the same decoder pass."""
        if not pairs:
            raise ValueError("Expected at least one preference pair")
        bos, sep, eos, pad = (specials[k] for k in ("BOS", "SEP", "EOS", "PAD"))
        weight = model.head.weight
        vocab = weight.size(0)
        reserved = set(specials.values())
        if (
            (bos, sep, pad) != (model.bos, model.sep, model.pad)
            or eos != getattr(model, "eos", eos)
            or len(reserved) != len(specials)
            or any(type(t) is not int or not 0 <= t < vocab for t in reserved)
        ):
            raise ValueError("Invalid special tokens for the decoder")

        # Keep each pair adjacent. Right padding cannot affect real tokens in
        # a causal decoder, so SDPA can use its native causal mask.
        width = max(len(p.prompt) + max(len(p.chosen), len(p.rejected)) + 2 for p in pairs)
        if width + 1 > model.max_len:
            raise ValueError("Preference including EOS exceeds max_len")
        n = 2 * len(pairs)
        inputs = np.full((n, width), pad, dtype=np.int64)
        predict = np.zeros((n, width), dtype=bool)
        targets = []
        for i, pair in enumerate(pairs):
            if pair.chosen == pair.rejected:
                raise ValueError("Chosen and rejected replies must differ")
            for side in (pair.prompt, pair.chosen, pair.rejected):
                if not side or any(type(t) is not int or not 0 <= t < vocab or t in reserved for t in side):
                    raise ValueError("Expected non-empty content tokens only")
            prefix = (bos, *pair.prompt, sep)
            for row, reply in enumerate((pair.chosen, pair.rejected), start=2 * i):
                end = len(prefix) + len(reply)
                inputs[row, :end] = (*prefix, *reply)
                # SEP predicts the first reply token. The last token predicts EOS.
                predict[row, len(prefix) - 1 : end] = True
                targets.extend((*reply, eos))

        # Stage one transfer before decoding. Copying targets or counts after
        # the forward pass would otherwise synchronize the accelerator.
        packed = np.concatenate(
            (inputs.ravel(), np.flatnonzero(predict), targets, predict.sum(1), np.asarray(retain, dtype=np.int64))
        )
        tokens, positions, labels, counts, indices = torch.as_tensor(packed, device=weight.device).split(
            (inputs.size, len(targets), len(targets), n, len(retain))
        )
        hidden, _ = model.forward_features(tokens.view(n, width), positions=positions)
        totals = sequence_logps(
            hidden,
            weight,
            labels,
            positions // width,
            n,
            chunk_size=self.chunk_size,
        )
        means = totals / counts
        if len(retain):
            hidden = hidden.index_select(0, indices)
            labels = labels.index_select(0, indices)
        return means[::2], means[1::2], hidden, labels

    def _loss(self, chosen, rejected):
        gap = self.beta * (chosen - rejected)
        return (F.softplus(self.margin - gap) - self.sft_weight * chosen).mean()

    def __call__(self, model: ManukaV5, pairs: Sequence[Preference], specials: dict) -> torch.Tensor:
        return self._loss(*self.scores(model, pairs, specials))


@dataclass(frozen=True)
class PairedPreferenceObjective(PreferenceObjective):
    """Reward a change in preference when the correct answer switches.

    The same two answers are scored under both prompts. A fixed advantage
    for one answer cancels in the paired margin, while the original losses
    continue to supervise the absolute preference and chosen likelihood.
    """

    contrast_weight: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        w = self.contrast_weight
        if type(w) not in (int, float) or not math.isfinite(w) or w <= 0:
            raise ValueError("contrast_weight must be finite and positive")

    validate_pairs = staticmethod(validate_pairs)

    def _paired_loss(self, chosen, rejected):
        contrast = (chosen - rejected).reshape(-1, 2).mean(dim=1)
        paired = F.softplus(self.margin - self.beta * contrast).mean()
        return self._loss(chosen, rejected) + self.contrast_weight * paired

    def __call__(self, model: ManukaV5, pairs: Sequence[Preference], specials: dict) -> torch.Tensor:
        self.validate_pairs(pairs)
        return self._paired_loss(*self.scores(model, pairs, specials))
