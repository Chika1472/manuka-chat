"""Score unique, length-bucketed dialogues for evaluation and response selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..corpus import batches
from ..model import GPTScratch
from ..v3.scoring import Pair, character_f1
from ..v3.scoring import score_pairs as previous_score_pairs
from .model import ManukaV4
from .ranking import combine

__all__ = ["Pair", "character_f1", "score_pairs"]


def _token_stats(model, hidden, targets, memory):
    # Keep the vocabulary projection bounded even for batches of long answers.
    for h, gold in zip(hidden.split(1024), targets.split(1024), strict=True):
        logits = model.head(h).float()
        if hasattr(memory, "stats"):
            loss, hits = memory.stats(h, logits, gold)
        else:
            if memory is not None:
                logits = memory(h, logits)
            loss = F.cross_entropy(logits, gold, reduction="none")
            hits = logits.argmax(1).eq(gold)
        yield torch.stack((loss, hits), dim=1)


def _score_batch(model, group, pad, rank, memory):
    width = max(len(q) + len(a) for q, a, _ in group)
    if width > model.max_len:
        raise ValueError("A dialogue exceeds the model context")
    tokens = np.full((len(group), width), pad, dtype=np.int64)
    predict = np.zeros((len(group), width - 1), dtype=bool)
    for i, (q, a, _) in enumerate(group):
        end = len(q) + len(a)
        tokens[i, :end] = q + a
        predict[i, len(q) - 1 : end - 1] = True

    # EOS is a target, never a predictor. Skip one decoder position per row.
    device = model.head.weight.device
    x = torch.as_tensor(tokens[:, :-1], device=device)
    positions = torch.as_tensor(np.flatnonzero(predict), device=device)
    targets = torch.as_tensor(tokens[:, 1:][predict], device=device)
    forward_rows = sum(not reverse for _, _, reverse in group)
    if rank:
        split = forward_rows if forward_rows < len(group) else None
        h, vectors = model.pair_features(x, positions, reverse_start=split)
    else:
        h, _ = model.forward_features(x, positions=positions)

    lengths = predict.sum(axis=1)
    # Only the forward conditionals and their priors use answer-token memory.
    boundary = int(lengths[:forward_rows].sum()) if memory is not None else 0
    stats = []
    if boundary:
        stats.extend(_token_stats(model, h[:boundary], targets[:boundary], memory))
    if boundary < len(h):
        stats.extend(_token_stats(model, h[boundary:], targets[boundary:], None))
    values = torch.cat(stats).cpu().numpy().astype(np.float64)
    totals = np.add.reduceat(values, lengths.cumsum() - lengths, axis=0)
    return totals[:, 0], lengths, totals[:, 1], vectors.cpu().numpy() if rank else None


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
    """Score BOS+question+SEP and answer+EOS pairs, preserving order and repeats."""
    if not isinstance(model, ManukaV4):
        return previous_score_pairs(model, pairs, specials, batch_size=batch_size, rank=rank, memory=memory)
    if not pairs or batch_size < 1:
        raise ValueError("Expected at least one pair and a positive batch size")
    if model.training:
        raise ValueError("Call model.eval() before scoring")
    if any(not q or not a for q, a in pairs):
        raise ValueError("A dialogue needs a prefix and a response")

    # Identical tokens can carry different roles in the two directions.
    index = {}

    def register(q, a, reverse=False):
        return index.setdefault((q, a, reverse), len(index))

    forward = [register(q, a) for q, a in pairs]
    if rank:
        bos, sep, eos = (specials[k] for k in ("BOS", "SEP", "EOS"))
        answer_prior = [register((bos, sep), a) for _, a in pairs]
        reverse = [register((bos, *a[:-1], sep), (*q[1:-1], eos), True) for q, a in pairs]
        question_prior = [register((bos, sep), (*q[1:-1], eos), True) for q, _ in pairs]

    rows = list(index)
    loss = np.empty(len(rows))
    lengths = np.empty(len(rows), dtype=np.int64)
    hits = np.empty(len(rows))
    if rank:
        vectors = np.empty((len(rows), model.matching.dimension), dtype=np.float32)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + len(rows[i][1]))
    for ids in batches(order, batch_size):
        # Keep one decoder call for small candidate sets, with reverse rows last.
        ids.sort(key=lambda i: rows[i][2])
        group = [rows[i] for i in ids]
        loss[ids], lengths[ids], hits[ids], embedding = _score_batch(
            model, group, specials["PAD"], rank, memory
        )
        if rank:
            vectors[ids] = embedding

    result = {"loss": loss[forward], "tokens": lengths[forward], "hits": hits[forward]}
    if rank:
        delta = loss[answer_prior] - result["loss"]
        result["likelihood"] = -result["loss"] / result["tokens"]
        result["pmi"] = delta / result["tokens"]
        result["normalized"] = delta / result["tokens"] ** 0.75
        result["forward"] = delta / np.sqrt(result["tokens"])
        result["reverse"] = (loss[question_prior] - loss[reverse]) / np.sqrt(lengths[reverse])
        result["similarity"] = (vectors[forward] * vectors[reverse]).sum(1) * model.matching.scale
        result["combined"] = combine(
            model.ranking,
            result["forward"],
            result["reverse"],
            result["similarity"],
            pairs,
            character_table=getattr(model, "character_table", None),
        )
    return result
