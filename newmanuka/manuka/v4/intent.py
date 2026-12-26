"""CPU kernel ridge classification with training-only leave-one-out calibration."""

from __future__ import annotations

from itertools import product

import torch
import torch.nn.functional as F
from torch import Tensor

_WEIGHTS = (0.25, 0.45, 0.65, 0.85)
_RIDGE = 0.1
_TARGET = 0.90
# These are regression scores, not probabilities. A query must have both
# positive evidence for an intent and separation from the next contender.
_SCORES = (0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8)
_MARGINS = (0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def _check_kernels(semantic: Tensor, lexical: Tensor, n: int):
    if semantic.ndim == 0 or semantic.size(-1) != n or lexical.shape != semantic.shape:
        raise ValueError("Expected matching kernel rows with one column per training prompt")
    for x in (semantic, lexical):
        if (
            x.device.type != "cpu"
            or x.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected finite float32 or float64 CPU kernels")


def _solve(kernel: Tensor, targets: Tensor, ridge: float) -> tuple[Tensor, Tensor]:
    """Get all held-out predictions from one factorization of K + ridge I."""
    system = kernel.clone()
    system.diagonal().add_(ridge)
    factor, info = torch.linalg.cholesky_ex(system)
    if info.item():
        raise ValueError("Expected positive semidefinite Gram matrices")
    inverse = torch.cholesky_inverse(factor)
    alpha = inverse @ targets
    # Block elimination gives y_i - f_{-i}(x_i) = alpha_i / inverse_ii.
    return alpha, targets - alpha / inverse.diagonal()[:, None]


def _top_two(scores: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    values, indices = scores.topk(2, dim=-1)
    return indices[..., 0], values[..., 0], values[..., 0] - values[..., 1]


def _thresholds(loo: Tensor, labels: Tensor) -> tuple[float, float, int, float]:
    indices, score, margin = _top_two(loo)
    correct = indices.eq(labels)
    # With no supported examples, require the strongest evidence at inference.
    best = (_SCORES[-1], _MARGINS[-1], 0, 0.0)
    best_key = (False, -1, -1)
    for floor, gap in product(_SCORES, _MARGINS):
        accepted = (score >= floor) & (margin >= gap)
        count = int(accepted.sum())
        if not count:
            continue
        precision = int((accepted & correct).sum()) / count
        # Maximize coverage at the target. If unreachable, favor precision.
        key = (True, count, precision) if precision >= _TARGET else (False, precision, count)
        if key > best_key:
            best_key = key
            best = floor, gap, count, precision
    return best


@torch.no_grad()
def fit_intents(semantic: Tensor, lexical: Tensor, labels: Tensor) -> tuple[dict, dict]:
    """Fit on two training Gram matrices with zero-based contiguous class IDs."""
    if labels.ndim != 1 or labels.dtype != torch.long or labels.device.type != "cpu":
        raise ValueError("Expected a CPU vector of long labels")
    n = len(labels)
    classes = labels.unique()
    if len(classes) < 2 or not torch.equal(classes, torch.arange(len(classes))):
        raise ValueError("Expected at least two contiguous classes starting at zero")
    _check_kernels(semantic, lexical, n)
    if semantic.shape != (n, n) or not all(torch.allclose(x, x.T, atol=1e-6) for x in (semantic, lexical)):
        raise ValueError("Expected symmetric [N, N] training Gram matrices")

    semantic, lexical = semantic.double(), lexical.double()
    targets = F.one_hot(labels, len(classes)).double()
    grid = []
    best_key = (-1, -1)
    for weight in _WEIGHTS:
        kernel = torch.lerp(lexical, semantic, weight)
        alpha, loo = _solve(kernel, targets, _RIDGE)
        accuracy = int(loo.argmax(dim=1).eq(labels).sum()) / n
        grid.append({"semantic_weight": weight, "loo_accuracy": accuracy})
        key = (accuracy, -abs(weight - 0.5))
        if key > best_key:
            best_key = key
            selected = weight, alpha.float(), loo

    weight, alpha, loo = selected
    floor, gap, count, precision = _thresholds(loo, labels)
    settings = {"semantic_weight": weight, "ridge": _RIDGE, "min_score": floor, "min_margin": gap}
    metrics = {
        **settings,
        "samples": n,
        "classes": len(classes),
        "loo_accuracy": best_key[0],
        "loo_precision": precision,
        "loo_coverage": count / n,
        "loo_accepted": count,
        "precision_target": _TARGET,
        "grid": grid,
    }
    return {"alpha": alpha, **settings}, metrics


@torch.no_grad()
def score_intents(state: dict, semantic: Tensor, lexical: Tensor) -> tuple[Tensor, Tensor]:
    """Return the best class and whether to use it for each [..., N] query."""
    alpha = state["alpha"]
    _check_kernels(semantic, lexical, len(alpha))
    kernel = torch.lerp(lexical.float(), semantic.float(), state["semantic_weight"])
    indices, score, margin = _top_two(kernel @ alpha)
    return indices, (score >= state["min_score"]) & (margin >= state["min_margin"])
