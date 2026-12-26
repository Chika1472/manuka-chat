"""Encode prefixes for frozen v3 adapter inputs and v4 intent matching."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from ..corpus import IGNORE
from ..model import _attention_context
from ..v3.model import ManukaV3


class Embeddings(NamedTuple):
    questions: torch.Tensor
    answers: torch.Tensor
    labels: torch.Tensor
    question_ids: torch.Tensor
    answer_ids: torch.Tensor


def _unit_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mean = (h * mask.unsqueeze(-1)).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True)
    return F.normalize(mean, dim=1)


def _encode(
    model: ManukaV3,
    texts: dict[tuple[int, ...], int],
    role: int,
    batch_size: int,
    *,
    intent: bool = False,
    intermediate_layer: int | None = None,
):
    """Encode each distinct text once, with similarly sized prefixes in each batch."""
    device = model.roles.device
    width = model.matching.dimension
    if intent:
        width += model.tok_emb.embedding_dim * (1 if intermediate_layer is None else 2)
    vectors = torch.empty((len(texts), width), dtype=torch.float32, device=device)
    ordered = sorted(texts, key=len)
    indices = torch.tensor([texts[text] for text in ordered], device=device)
    for start in range(0, len(ordered), batch_size):
        group = ordered[start : start + batch_size]
        tokens = np.full((len(group), 1 + len(group[-1])), model.pad, dtype=np.int64)
        tokens[:, 0] = model.bos
        for i, text in enumerate(group):
            tokens[i, 1 : 1 + len(text)] = text
        x = torch.as_tensor(tokens, device=device)
        # Causality keeps right padding out of real tokens. Before SEP the role
        # is constant, including at BOS, in each direction of v3.pair_features.
        context = _attention_context(model.rope_freqs, None, 0, x.size(1))
        h = model.emb_norm(model.tok_emb(x)) + model.roles[0, role]
        mask = x.ne(model.bos) & x.ne(model.pad)
        intermediate = None
        for layer in range(1, model.matching.layer + 1):
            h, _ = model.blocks[layer - 1](h, context)
            h = h + model.roles[layer, role]
            if layer == intermediate_layer:
                # Reduce immediately so we only retain one vector per prompt.
                intermediate = _unit_mean(h, mask)
        if intent:
            # Each unit component contributes equally to the joint cosine.
            features = [model._pool(h, mask), _unit_mean(h, mask)]
            if intermediate is not None:
                features.append(intermediate)
            pooled = F.normalize(torch.cat(features, dim=1), dim=1)
        else:
            # A v4 subclass can already have an adapter attached. Cache its input.
            pooled = ManukaV3._pool(model, h, mask)
        vectors.index_copy_(0, indices[start : start + batch_size], pooled)
    return vectors


@torch.inference_mode(False)
@torch.no_grad()
def intent_vectors(
    model: ManukaV3,
    prompts: list[tuple[int, ...]],
    *,
    batch_size: int = 128,
    intermediate_layer: int | None = None,
) -> torch.Tensor:
    """Combine the projection, matching-layer mean and optional earlier mean as CPU float32 unit rows."""
    if model.training:
        raise ValueError("Call model.eval() before encoding prompts")
    if not prompts or batch_size < 1:
        raise ValueError("Expected at least one prompt and a positive batch size")
    if intermediate_layer is not None and (
        type(intermediate_layer) is not int or not 1 <= intermediate_layer < model.matching.layer
    ):
        raise ValueError("intermediate_layer must be a positive integer below the matching layer")
    unique = {}
    indices = []
    reserved = {model.bos, model.sep, model.pad}
    for prompt in prompts:
        if not prompt or len(prompt) >= model.max_len:
            raise ValueError("A non-empty prompt must fit the model context with BOS")
        if any(t in reserved or not 0 <= t < model.tok_emb.num_embeddings for t in prompt):
            raise ValueError("Expected content tokens only")
        indices.append(unique.setdefault(prompt, len(unique)))
    vectors = _encode(model, unique, 0, batch_size, intent=True, intermediate_layer=intermediate_layer).cpu()
    return vectors if len(unique) == len(prompts) else vectors[indices]


@torch.inference_mode(False)
@torch.no_grad()
def extract_embeddings(
    model: ManukaV3, rows: list[dict], specials: dict, *, batch_size: int = 128
) -> Embeddings:
    """Return row-aligned v3 features and split-local, first-occurrence group IDs.

    Use ordinary detached tensors so the trainable adapter can save them for backward.
    """
    if model.training:
        raise ValueError("Call model.eval() before extracting embeddings")
    if not rows or batch_size < 1:
        raise ValueError("Expected at least one pair and a positive batch size")
    bos, sep, eos, pad = (specials[k] for k in ("BOS", "SEP", "EOS", "PAD"))
    if (bos, sep, pad) != (model.bos, model.sep, model.pad):
        raise ValueError("Special tokens disagree with the model")

    questions, answers, categories = {}, {}, {}
    labels, question_ids, answer_ids = [], [], []
    for row in rows:
        ids = row["input_ids"]
        if len(ids) > model.max_len:
            raise ValueError("A dialogue exceeds the model context")
        if (
            len(ids) < 5
            or ids[0] != bos
            or ids[-1] != eos
            or ids.count(sep) != 1
            or bos in ids[1:]
            or eos in ids[:-1]
            or pad in ids
        ):
            raise ValueError("Expected BOS question SEP answer EOS")
        split = ids.index(sep) + 1
        if split < 3 or split >= len(ids) - 1 or row["labels"] != [IGNORE] * split + ids[split:]:
            raise ValueError("Expected a masked question and a non-empty response")
        q, a = tuple(ids[1 : split - 1]), tuple(ids[split:-1])
        question_ids.append(questions.setdefault(q, len(questions)))
        answer_ids.append(answers.setdefault(a, len(answers)))
        labels.append(categories.setdefault(row["pair_kind"], len(categories)))

    label, qid, aid = torch.tensor([labels, question_ids, answer_ids], device=model.roles.device)
    return Embeddings(
        _encode(model, questions, 0, batch_size).index_select(0, qid),
        _encode(model, answers, 2, batch_size).index_select(0, aid),
        label,
        qid,
        aid,
    )
