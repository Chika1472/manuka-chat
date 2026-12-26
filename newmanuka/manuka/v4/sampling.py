"""Top-k and nucleus sampling for independent reply candidates."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _draw(probs: torch.Tensor, uniforms: torch.Tensor, top_p: float) -> torch.Tensor:
    """Draw from a prefix of each row, already sorted if nucleus filtering is on."""
    cdf = probs.cumsum(-1)
    mass = cdf[:, -1:]
    if 0 < top_p < 1:
        # v3 excludes the token crossing top_p, but always keeps the first.
        count = (cdf <= top_p).sum(-1, keepdim=True).clamp_min_(1)
        mass = cdf.gather(1, count - 1)
    return torch.searchsorted(cdf, uniforms * mass, right=True)


def _dense(logits: torch.Tensor, uniforms: torch.Tensor, top_p: float) -> list[int]:
    probs = logits.softmax(-1)
    if 0 < top_p < 1:
        probs, order = probs.sort(dim=-1, descending=True)
        return order.gather(1, _draw(probs, uniforms, top_p)).flatten().tolist()
    return _draw(probs, uniforms, top_p).flatten().tolist()


def sample_filtered(
    logits: torch.Tensor,
    generators: Sequence[torch.Generator | None],
    *,
    top_k: int,
    top_p: float,
) -> list[int]:
    """Sample masked, temperature-scaled rows with at least one finite logit each."""
    batch, width = logits.shape
    if len(generators) != batch:
        raise ValueError("Expected one generator per candidate")
    if all(rng is None for rng in generators):
        uniforms = torch.rand((batch, 1), device=logits.device)
    else:
        uniforms = torch.stack([torch.rand(1, device=logits.device, generator=rng) for rng in generators])

    k, p = int(top_k or 0), float(top_p)
    if not 0 < k < width:
        return _dense(logits, uniforms, p)

    # One extra score detects ties at the threshold. v3 keeps every such token.
    values, ids = logits.topk(k + 1, dim=-1)
    probs = values[:, :k].softmax(-1)
    tied = (values[:, k - 1] == values[:, k]) & (values[:, k] > -torch.inf)
    if 0 < p < 1:
        # A full probability sort can break nucleus ties differently than topk.
        tied |= ((probs[:, 1:] == probs[:, :-1]) & (probs[:, 1:] > 0)).any(1)

    # Transfer flags with the selected IDs to avoid an extra device sync per step.
    chosen = ids.gather(1, _draw(probs, uniforms, p)).flatten().masked_fill_(tied, -1).tolist()
    if -1 in chosen:
        rows = [i for i, token in enumerate(chosen) if token == -1]
        scores = logits[rows]
        scores.masked_fill_(scores < values[rows, k - 1 : k], -torch.inf)
        for i, token in zip(rows, _dense(scores, uniforms[rows], p), strict=True):
            chosen[i] = token
    return chosen
