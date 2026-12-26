"""Choose a decoder and training-memory mixture on the development split only."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..corpus import IGNORE, batches
from ..model import GPTScratch
from ..v3.memory import TokenMemory

_TEMPERATURES = (1.0, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 1.025, 1.05, 1.075, 1.1, 1.15, 1.2, 1.3)
_SCALES = (12.0, 15.0, 18.0, 21.0, 24.0, 30.0, 36.0)
_WEIGHTS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.24, 0.28, 0.32, 0.36, 0.4, 0.45, 0.5, 0.6)
_BLOCK_ELEMENTS = 10_240_000


def _features(model, group, specials):
    width = max(len(row["input_ids"]) for row in group)
    if width > model.max_len:
        raise ValueError("A dialogue exceeds the model context")
    tokens = np.full((len(group), width), specials["PAD"], dtype=np.int64)
    predict = np.zeros((len(group), width - 1), dtype=bool)
    for i, row in enumerate(group):
        ids = row["input_ids"]
        start = ids.index(specials["SEP"]) + 1
        if start == len(ids) or row["labels"] != [IGNORE] * start + ids[start:]:
            raise ValueError("Expected a masked prompt followed by a complete response")
        tokens[i, : len(ids)] = ids
        # SEP predicts the first answer token, the last answer token predicts EOS.
        predict[i, start - 1 : len(ids) - 1] = True
    device = model.head.weight.device
    positions = torch.as_tensor(np.flatnonzero(predict), device=device)
    targets = torch.as_tensor(tokens[:, 1:][predict], device=device)
    h, _ = model.forward_features(torch.as_tensor(tokens[:, :-1], device=device), positions=positions)
    return h, targets


def _decoder_probabilities(logits, gold):
    # Reuse one vocabulary-sized workspace regardless of grid size.
    scratch = torch.empty_like(logits)
    probabilities = []
    for temperature in _TEMPERATURES:
        torch.div(logits, temperature, out=scratch)
        torch.softmax(scratch, dim=1, out=scratch)
        probabilities.append(scratch.gather(1, gold[:, None]).squeeze(1))
    return torch.stack(probabilities)


def _memory_probabilities(memory, hidden, gold, scales):
    query = F.normalize((hidden.float() - memory.center) @ memory.projection, dim=-1)
    scores = (query.to(memory.keys.dtype) @ memory.keys.T).float()
    other = memory.values != gold[:, None]
    scratch = torch.empty_like(scores)
    probabilities = []
    for scale in scales:
        torch.mul(scores, scale, out=scratch)
        torch.softmax(scratch, dim=1, out=scratch)
        # Normalize over all keys first, then sum duplicate votes for the target.
        probabilities.append(scratch.masked_fill_(other, 0).sum(1))
    return torch.stack(probabilities)


@torch.inference_mode()
def calibrate_memory(
    model: GPTScratch, memory: TokenMemory, rows: list[dict], specials: dict, *, batch_size: int = 64
) -> dict:
    """Minimize response-token NLL on dev. Keep the test split untouched.

    The source memory stays fixed. Its scale and weight with decoder temperature
    1.0 occupy the first grid cell so exact ties retain the original v3 mixture.
    """
    if model.training:
        raise ValueError("Call model.eval() before calibration")
    if not rows or batch_size < 1:
        raise ValueError("Expected a non-empty development split and positive batch size")
    device = model.head.weight.device
    scales = tuple(dict.fromkeys((float(memory.scale), *_SCALES)))
    weights = tuple(dict.fromkeys((float(memory.weight), *_WEIGHTS)))
    blend = torch.tensor(weights, device=device, dtype=torch.float32)[None, None, :, None]
    loss = torch.zeros((len(_TEMPERATURES), len(scales), len(weights)), device=device, dtype=torch.float64)
    count = 0
    width = max(len(memory.values), model.head.weight.size(0))
    chunk = min(1024, max(1, _BLOCK_ELEMENTS // width))
    for group in batches(sorted(rows, key=lambda row: len(row["input_ids"])), batch_size):
        hidden, targets = _features(model, group, specials)
        count += len(targets)
        for h, gold in zip(hidden.split(chunk), targets.split(chunk), strict=True):
            decoder = _decoder_probabilities(model.head(h).float(), gold)
            retrieved = _memory_probabilities(memory, h, gold, scales)
            # Only the target probabilities enter the temperature x scale x weight grid.
            p = torch.lerp(decoder[:, None, None, :], retrieved[None, :, None, :], blend)
            loss -= p.clamp_min_(1e-38).log_().sum(-1, dtype=torch.float64)

    nll = (loss / count).cpu().numpy()
    if not np.isfinite(nll).all():
        raise FloatingPointError("Non-finite development NLL")
    t, s, w = np.unravel_index(nll.argmin(), nll.shape)
    return {
        "mixture": {"scale": scales[s], "weight": weights[w], "temperature": _TEMPERATURES[t]},
        "nll": float(nll[t, s, w]),
        "baseline_nll": float(nll[0, 0, 0]),
        "tokens": count,
    }
