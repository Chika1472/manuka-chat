"""Fit a shared retrieval adapter on cached, frozen question and answer vectors."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class PosttrainConfig:
    epochs: int = 5
    batch_size: int = 256
    lr: float = 0.002
    scale: float = 20.0
    residual_weight: float = 0.5

    def __post_init__(self):
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 2:
            raise ValueError("batch_size must be at least two")
        if not all(math.isfinite(x) and x > 0 for x in (self.lr, self.scale)):
            raise ValueError("lr and scale must be finite and positive")
        if not math.isfinite(self.residual_weight) or self.residual_weight < 0:
            raise ValueError("residual_weight must be finite and non-negative")


class _KnownPairs:
    """Index the full training set without materializing an N by N mask."""

    def __init__(self, question_ids: Tensor, answer_ids: Tensor):
        # Compact both vocabularies before packing even sparse or negative IDs.
        questions, q = torch.unique(question_ids, return_inverse=True)
        answers, a = torch.unique(answer_ids, return_inverse=True)
        self.q, self.a = q * len(answers), a
        self.keys = torch.unique(self.q + self.a, sorted=True)
        if len(self.keys) == len(questions) * len(answers):
            raise ValueError("The training set contains no negative pairs")

    def ignore(self, indices: Tensor) -> Tensor:
        candidates = self.q[indices, None] + self.a[indices][None, :]
        pos = torch.searchsorted(self.keys, candidates).clamp_max_(len(self.keys) - 1)
        return self.keys[pos].eq(candidates).fill_diagonal_(False)


def _batches(labels: Tensor, batch_size: int):
    """Interleave a random pass with a pass grouped by shuffled category."""
    device = labels.device
    categories, codes = torch.unique(labels, return_inverse=True)
    priority = torch.randperm(len(categories), device=device)[codes]
    random = torch.randperm(len(labels), device=device)
    grouped = torch.randperm(len(labels), device=device)
    grouped = grouped[priority[grouped].argsort(stable=True)]
    # A final singleton contributes no negatives. Include it in the preceding batch.
    for start in range(0, len(labels), batch_size):
        end = start + batch_size
        if end == len(labels) - 1:
            end += 1
        yield random[start:end]
        yield grouped[start:end]
        if end >= len(labels):
            break


def fit_adapter(
    adapter: nn.Module,
    questions: Tensor,
    answers: Tensor,
    labels: Tensor,
    question_ids: Tensor,
    answer_ids: Tensor,
    *,
    config: PosttrainConfig = PosttrainConfig(),
    seed: int = 42,
    on_epoch: Callable[[int, dict], None] | None = None,
) -> list[dict]:
    """Train on unit embeddings. The callback may add validation metrics to each entry."""
    if questions.ndim != 2 or answers.shape != questions.shape or questions.size(1) < 1:
        raise ValueError("Expected matching [N, D] question and answer tensors")
    n, device = len(questions), questions.device
    if n < 2:
        raise ValueError("Contrastive training requires at least two pairs")
    groups = (labels, question_ids, answer_ids)
    if any(t.device != device for t in (answers, *groups)):
        raise ValueError("All cached tensors must be on the same device")
    integer_types = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    if any(ids.shape != (n,) or ids.dtype not in integer_types for ids in groups):
        raise ValueError("Expected integer [N] labels, question_ids and answer_ids")
    for vectors in (questions, answers):
        if not vectors.is_floating_point() or not torch.isfinite(vectors).all():
            raise ValueError("Embeddings must be finite floating-point tensors")
    questions, answers = questions.detach(), answers.detach()
    positives = _KnownPairs(question_ids, answer_ids)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=config.lr)
    history = []
    torch.manual_seed(seed)
    for epoch in range(1, config.epochs + 1):
        adapter.train()
        totals = torch.zeros(2, device=device)
        for step, indices in enumerate(_batches(labels, config.batch_size), 1):
            base = torch.cat((questions[indices], answers[indices]))
            adapted = adapter(base).float()
            q, a = adapted.chunk(2)
            scores = (q @ a.T) * config.scale
            scores = scores.masked_fill(positives.ignore(indices), -torch.inf)
            target = torch.arange(len(indices), device=device)
            contrast = 0.5 * (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target))
            # Squared chord distance is 2 * (1 - cosine) regardless of embedding width.
            residual = (adapted - base.float()).square().sum(dim=-1).mean()
            loss = contrast + config.residual_weight * residual
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += torch.stack((contrast.detach(), residual.detach())) * len(indices)

        adapter.eval()
        contrastive_loss, residual_mse = (totals / (2 * n)).tolist()
        mean_loss = contrastive_loss + config.residual_weight * residual_mse
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"Non-finite adapter loss at epoch {epoch}")
        entry = dict(
            epoch=epoch,
            steps=step,
            loss=mean_loss,
            contrastive_loss=contrastive_loss,
            residual_mse=residual_mse,
        )
        history.append(entry)
        if on_epoch is not None:
            on_epoch(epoch, entry)
    return history
