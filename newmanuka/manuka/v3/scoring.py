"""Use identical token-level scores for held-out evaluation and response selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..corpus import batches
from ..model import GPTScratch
from .model import ManukaV3
from .prepare import normalize

Pair = tuple[tuple[int, ...], tuple[int, ...]]


def character_f1(left: str, right: str) -> float:
    """Character ROUGE-L F1 ignoring punctuation, width and case."""
    left, right = normalize(left), normalize(right)
    if not left or not right:
        return 0.0
    previous = [0] * (len(right) + 1)
    for x in left:
        row = [0]
        for j, y in enumerate(right):
            row.append(previous[j] + 1 if x == y else max(row[-1], previous[j + 1]))
        previous = row
    return 2 * previous[-1] / (len(left) + len(right))


def _score_batch(
    model: GPTScratch, group: list[Pair], pad: int, *, embed: bool, reverse_start: int | None, memory=None
):
    width = max(len(q) + len(a) for q, a in group)
    if width > model.max_len:
        raise ValueError("A dialogue exceeds the model context")
    tokens = np.full((len(group), width), pad, dtype=np.int64)
    answer = np.zeros_like(tokens, dtype=bool)
    for i, (q, a) in enumerate(group):
        end = len(q) + len(a)
        if not q or not a:
            raise ValueError("A dialogue needs a prefix and a response")
        tokens[i, :end] = q + a
        answer[i, len(q) : end] = True

    device = model.head.weight.device
    # The representation at index t - 1 predicts token t (including the final EOS).
    positions = torch.as_tensor(np.flatnonzero(answer) - 1, device=device)
    x = torch.as_tensor(tokens, device=device)
    if embed:
        h, embedding = model.pair_features(x, positions, reverse_start=reverse_start)
    else:
        h, _ = model.forward_features(x, positions=positions)
    targets = torch.as_tensor(tokens[answer], device=device)
    stats = []
    # The memory was fitted only on question -> answer targets.
    remaining = int(answer[:reverse_start].sum()) if memory is not None else 0
    # Bound peak memory on long responses without changing the per-response reduction.
    for hidden, gold in zip(h.split(1024), targets.split(1024), strict=True):
        logits = model.head(hidden).float()
        if remaining:
            size = min(remaining, len(hidden))
            logits[:size] = memory(hidden[:size], logits[:size])
            remaining -= size
        ce = F.cross_entropy(logits, gold, reduction="none")
        stats.append(torch.stack((ce, logits.argmax(1).eq(gold)), dim=1))
    values = torch.cat(stats).cpu().numpy().astype(np.float64)
    lengths = answer.sum(axis=1)
    starts = lengths.cumsum() - lengths
    totals = np.add.reduceat(values, starts, axis=0)
    result = totals[:, 0], lengths, totals[:, 1]
    return (*result, embedding.cpu().numpy()) if embed else result


@torch.inference_mode()
def score_pairs(
    model: GPTScratch,
    pairs: Sequence[Pair],
    specials: dict,
    *,
    batch_size: int = 64,
    rank: bool = True,
    memory=None,
) -> dict[str, np.ndarray]:
    """Inputs contain BOS+question+SEP and answer+EOS. Larger ranking scores win."""
    if not pairs or batch_size < 1:
        raise ValueError("Expected at least one pair and a positive batch size")
    if model.training:
        raise ValueError("Call model.eval() before scoring")

    embed = rank and isinstance(model, ManukaV3)

    bos, sep, eos = (specials[k] for k in ("BOS", "SEP", "EOS"))
    count = len(pairs)
    inputs = list(pairs)

    def add_priors(items):
        # A fixed prompt or response can occur many times in a candidate set.
        # Score each unique target against the empty source exactly once.
        start = len(inputs)
        unique = {}
        indices = [unique.setdefault(a, start + len(unique)) for a in items]
        inputs.extend(((bos, sep), target) for target in unique)
        return indices

    if rank:
        answer_prior = add_priors(a for _, a in pairs)
    split = len(inputs)
    if embed:
        inputs.extend(((bos, *a[:-1], sep), (*q[1:-1], eos)) for q, a in pairs)
        question_prior = add_priors((*q[1:-1], eos) for q, _ in pairs)

    # A short set of generated candidates, reversals and priors fits in one forward pass.
    stats = []
    for i, group in enumerate(batches(inputs, batch_size)):
        start = max(0, split - i * batch_size)
        stats.append(
            _score_batch(
                model,
                group,
                specials["PAD"],
                embed=embed,
                reverse_start=start if start < len(group) else None,
                memory=memory,
            )
        )
    loss, lengths, hits, *vectors = (np.concatenate(parts) for parts in zip(*stats, strict=True))
    forward = slice(0, count)
    result = {"loss": loss[forward], "tokens": lengths[forward], "hits": hits[forward]}
    if rank:
        delta = loss[answer_prior] - loss[forward]
        result["likelihood"] = -loss[forward] / lengths[forward]
        result["pmi"] = delta / lengths[forward]
        result["normalized"] = delta / lengths[forward] ** 0.75
        if embed:
            cfg = model.matching
            reverse = slice(split, split + count)
            result["similarity"] = (vectors[0][forward] * vectors[0][reverse]).sum(1) * cfg.scale
            result["reverse"] = (loss[question_prior] - loss[reverse]) / np.sqrt(lengths[reverse])
            result["combined"] = (
                delta / np.sqrt(lengths[forward])
                + cfg.reverse_weight * result["reverse"]
                + cfg.weight * result["similarity"]
            )
    return result
