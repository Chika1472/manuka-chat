"""Measure prompt effects at SEP and at the first differing answer token.

Both positions compare the same two alternative tokens. At SEP we also
measure the actual first answer token, which can be shared by both answers.
The probe teacher-forces only their common token prefix and never samples.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import islice
from pathlib import Path
from statistics import fmean, median
from typing import NamedTuple

import numpy as np
import torch

from benchmarks.v5_sensitivity import DEFAULT_DATA, _pairs, _read_cases, _summary
from manuka.artifacts import save_json
from manuka.v3.prepare import sha256
from manuka.v5.checkpoint import load_model
from manuka.v5.data import checkpoint_tokenizer

TOP_K, TOP_P, TEMPERATURE = 60, 0.88, 0.72


class _Probe(NamedTuple):
    case: dict
    prompts: tuple
    prefix: tuple
    targets: tuple
    first: tuple
    answer_tokens: dict


def _inputs(cases, tokenizer, cfg):
    # The sensitivity scorer already checks control tokens, distinctness and
    # context size. EOS makes the split well-defined for strict prefixes.
    pairs = iter(_pairs(cases, tokenizer, cfg))
    for case in cases:
        (qa, a), (_, b), (qb, _), _ = islice(pairs, 4)
        split = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        yield _Probe(
            case, (qa, qb), a[:split], (a[split], b[split]), (a[0], b[0]), {"a": len(a), "b": len(b)}
        )


def _filter(z):
    """Approximate v4 sampling support. Keep ties at k and exclude the p-crossing token."""
    k = min(TOP_K, len(z))
    top = np.flatnonzero(z >= np.partition(z, -k)[-k])
    order = top[np.argsort(-z[top], kind="stable")]
    mass = np.exp((z[order] - z[order[0]]) / TEMPERATURE)
    count = max(1, int(np.count_nonzero((mass / mass.sum()).cumsum() <= TOP_P)))
    return top, order[:count]


def _distribution(z, targets, tokenizer):
    # FP32 model logits, FP64 reductions for small changes between prompts.
    z = z.astype(np.float64)
    if not np.isfinite(z).all():
        raise FloatingPointError("Non-finite probe logits")
    centered = z - z.max()
    logp = centered - math.log(np.exp(centered).sum())
    top, kept = _filter(z)
    winner = int(kept[0])
    info = {
        "top1_id": winner,
        "top1_piece": tokenizer.id_to_piece(winner),
        "kept_count": len(kept),
    }
    for name, token in targets.items():
        info[name] = {
            "id": token,
            "piece": tokenizer.id_to_piece(token),
            "logit": float(z[token]),
            "logp": float(logp[token]),
            "rank": int(np.count_nonzero(z > z[token])) + 1,
            "top_k": token in top,
            "kept": token in kept,
        }
    return info, logp


def _position(logits, targets, tokenizer, first=None):
    options = dict(zip("ab", targets, strict=True))
    a, p = _distribution(logits[0], dict(options, first=first[0]) if first else options, tokenizer)
    b, q = _distribution(logits[1], dict(options, first=first[1]) if first else options, tokenizer)
    js = 0.0
    if not np.array_equal(p, q):
        mixture = np.logaddexp(p, q) - math.log(2)
        js = max(0.0, float((np.exp(p) * (p - mixture) + np.exp(q) * (q - mixture)).sum()) / 2)
    # The two token log probabilities within each prompt share a log normalizer.
    da = a["a"]["logit"] - a["b"]["logit"]
    db = b["a"]["logit"] - b["b"]["logit"]
    return {
        "prompt_a": a,
        "prompt_b": b,
        "margin_a": da,
        "margin_b": -db,
        "both_correct": da > 0 and db < 0,
        "change": da - db,
        "static_bias": (da + db) / 2,
        "abs_static_bias": abs(da + db) / 2,
        "js_divergence": js,
        "js_distance": math.sqrt(js),
        "same_top1": a["top1_id"] == b["top1_id"],
    }


def _ranks(tokens):
    return {
        "tokens": len(tokens),
        "mean_logp": fmean(t["logp"] for t in tokens),
        "median_rank": median(t["rank"] for t in tokens),
        "mean_rank": fmean(t["rank"] for t in tokens),
        "top_k": sum(t["top_k"] for t in tokens),
        "kept": sum(t["kept"] for t in tokens),
        "kept_rate": fmean(t["kept"] for t in tokens),
    }


def _stats(positions):
    correct = [(x["prompt_a"]["a"], x["prompt_b"]["b"]) for x in positions]
    return {
        **_summary(positions),
        "correct_tokens": _ranks([t for pair in correct for t in pair]),
        "both_kept": sum(a["kept"] and b["kept"] for a, b in correct),
        "positive_without_both": sum(x["change"] > 0 and not x["both_correct"] for x in positions),
        "mean_abs_change": fmean(abs(x["change"]) for x in positions),
        "mean_abs_static_bias": fmean(x["abs_static_bias"] for x in positions),
        "mean_js_distance": fmean(x["js_distance"] for x in positions),
        "same_top1": sum(x["same_top1"] for x in positions),
    }


def _aggregate(rows):
    return {
        "cases": len(rows),
        "shared_first_token": sum(bool(row["prefix_ids"]) for row in rows),
        "branch": _stats([row["branch"] for row in rows]),
        "sep": _stats([row["sep"] for row in rows]),
        "actual_first_tokens": _ranks(
            [row["sep"][side]["first"] for row in rows for side in ("prompt_a", "prompt_b")]
        ),
    }


@torch.inference_mode()
def _logits(net, batch, *, all_prefixes=False):
    """Gather SEP and branch, optionally every intervening common-prefix position.

    The default array is [case, prompt, position, vocabulary]. With all_prefixes
    return one [2, common_length + 1, vocabulary] array per case in input order.
    """
    width = max(len(q) + len(item.prefix) for item in batch for q in item.prompts)
    tokens = np.full((2 * len(batch), width), net.pad, dtype=np.int64)
    indices = []
    for i, item in enumerate(batch):
        for row, q in enumerate(item.prompts, start=2 * i):
            end = len(q) + len(item.prefix)
            tokens[row, :end] = q + item.prefix
            start, stop = row * width + len(q) - 1, row * width + end
            indices.extend(range(start, stop) if all_prefixes else (start, stop - 1))
    device = net.head.weight.device
    with torch.autocast(device.type, enabled=False):
        h, _ = net.forward_features(
            torch.as_tensor(tokens, device=device), positions=torch.tensor(indices, device=device)
        )
        if not all_prefixes:
            return net.head(h).reshape(len(batch), 2, 2, -1).cpu().numpy()
        sizes = [2 * (len(item.prefix) + 1) for item in batch]
        return [
            net.head(part).reshape(2, size // 2, -1).cpu().numpy()
            for part, size in zip(h.split(sizes), sizes, strict=True)
        ]


def measure(net, sp, cfg, cases, batch_size=8):
    """Probe an already loaded FP32 eval decoder without changing its parameters or mode."""
    if net.training or net.head.weight.dtype != torch.float32:
        raise ValueError("Call net.float().eval() before probing")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive case batch size")
    cases = list(cases)
    if not cases:
        raise ValueError("Expected at least one sensitivity case")
    inputs = list(_inputs(cases, sp, cfg))
    rows, groups = [], defaultdict(list)
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size]
        for item, z in zip(batch, _logits(net, batch), strict=True):
            row = {
                "id": item.case["id"],
                "category": item.case["category"],
                "prefix_ids": item.prefix,
                "prefix_pieces": [sp.id_to_piece(t) for t in item.prefix],
                "answer_tokens": item.answer_tokens,
                "sep": _position(z[:, 0], item.targets, sp, item.first),
                "branch": _position(z[:, 1], item.targets, sp),
            }
            rows.append(row)
            groups[row["category"]].append(row)
    return {
        "overall": _aggregate(rows),
        "by_category": {k: _aggregate(g) for k, g in groups.items()},
        "rows": rows,
    }


def _measure(directory, cases, device, batch_size):
    net, cfg = load_model(directory, device=device)
    if cfg["model_type"] != "manuka_v5":
        raise ValueError("Expected a v5 checkpoint")
    sp = checkpoint_tokenizer(directory, cfg)
    return {
        "path": str(directory),
        "model_sha256": cfg["training"]["model_sha256"],
        "config_sha256": sha256(directory / "config.json"),
        "tokenizer_sha256": sha256(directory / cfg["tokenizer_model"]),
        "loop": cfg["loop"],
        "read_rank": net.read_rank,
        **measure(net.float().eval(), sp, cfg, cases, batch_size),
    }


def benchmark(models, *, data=DEFAULT_DATA, device="cpu", batch_size=8):
    if not models or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected models and a positive case batch size")
    cases, digest = _read_cases(data)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        results = [_measure(path, cases, device, batch_size) for path in models]
    finally:
        torch.set_float32_matmul_precision(precision)
    if len({m["tokenizer_sha256"] for m in results}) != 1:
        raise ValueError("Token comparisons require identical tokenizers")
    return {
        "data": str(data),
        "data_sha256": digest,
        "device": device,
        "torch": str(torch.__version__),
        "batch_size": batch_size,
        "dtype": "float32",
        "retrieval": False,
        "positions": "Same divergent tokens at SEP and after shared prefix (branch). EOS can diverge.",
        "score": "FP32 raw logits, FP64 unfiltered log probabilities in nats. "
        "Rank = 1 + number of larger logits. Answer token counts include EOS.",
        "effects": "d = logit(A) - logit(B). change = d_a - d_b, static_bias = (d_a + d_b)/2.",
        "js_distance": "Square root of equal-weight Jensen-Shannon divergence in nats, full vocabulary.",
        "filter": {
            "top_k": TOP_K,
            "top_p": TOP_P,
            "temperature": TEMPERATURE,
            "approximation": "FP64 single-step support; boundary decisions can differ from FP32. "
            "No masks, penalties or retrieval. Stable token-ID "
            "order for ties. Exclude the top-p crossing token except the first.",
        },
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--batch-size", type=int, default=8, help="Cases per batch, two prompts each")
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    if output.resolve() == args["data"].resolve() or any(
        output.resolve().parent == path.resolve() for path in args["models"]
    ):
        parser.error("Keep reports separate from model and data files")
    report = benchmark(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    for model in report["models"]:
        print(model["path"], json.dumps(model["overall"]))


if __name__ == "__main__":
    main()
