"""Trace sensitivity to paired prompts at SEP and just before the answers diverge.

    python -m benchmarks.v5_trace MODEL --device cuda --output trace.json

The two alternatives are the first different answer tokens, including EOS
when one answer ends earlier. At SEP these are probe tokens, not necessarily
the next tokens. Only the last stage at the branch is a decoder prediction.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from manuka.artifacts import save_json
from manuka.v3.prepare import sha256
from manuka.v5.checkpoint import load_model
from manuka.v5.data import checkpoint_tokenizer

from .v5_sensitivity import DEFAULT_DATA, _pairs, _read_cases


def _prefixes(case, tokenizer, cfg):
    # Reuse the sensitivity benchmark's validation and exact token boundaries.
    (qa, a), (_, b), (qb, _), _ = _pairs([case], tokenizer, cfg)
    cut = next(i for i, (left, right) in enumerate(zip(a, b)) if left != right)
    return (qa, qb), a[:cut], (a[cut], b[cut])


def _states(net, x, positions):
    """Keep two residual vectors per row per stage, using the real decoder.

    A block output hook would miss the subsequent role offset and loop gate.
    The next module's input includes both, with separate boundaries for the
    question reader and v4 prompt attention, if present.
    """
    rows = torch.arange(len(x), device=x.device)[:, None]
    blocks = {block: i for i, block in enumerate(net.blocks, 1)}
    visits = Counter()
    names, states = ["embedding"], []

    def tap(module, inputs):
        states.append(inputs[0][rows, positions])
        if module in blocks:
            layer = blocks[module]
            visits[layer] += 1
            names.append(f"block_{layer:02d}_pass_{visits[layer]}")
        else:
            names.append("reader" if module is net.reader else "prompt_attention")

    with ExitStack() as stack:
        for module in (*net.blocks, net.reader, net.prompt_attention):
            if module is not None:
                stack.enter_context(module.register_forward_pre_hook(tap))
        h, _, _ = net._decode(x)
    states.append(h[rows, positions])
    if sum(visits.values()) != net.effective_depth or len(set(names)) != len(states):
        raise RuntimeError("Unexpected decoder execution order")
    return names, torch.stack(states)


@torch.inference_mode()
def _trace_batch(net, cfg, tokenizer, cases):
    tokens, positions, targets, rows = [], [], [], []
    for case in cases:
        prompts, shared, choices = _prefixes(case, tokenizer, cfg)
        targets.append(choices)
        for prompt in prompts:
            tokens.append(torch.tensor(prompt + shared))
            positions.append([len(prompt) - 1, len(prompt) + len(shared) - 1])
        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "prompt_lengths": [len(p) - 2 for p in prompts],
                "shared_prefix_length": len(shared),
                "target_ids": list(choices),
                "target_pieces": [tokenizer.id_to_piece(t) for t in choices],
            }
        )

    device = net.head.weight.device
    # Causality excludes trailing padding; neither divergent token is provided.
    x = pad_sequence(tokens, batch_first=True, padding_value=net.pad).to(device)
    names, states = _states(net, x, torch.tensor(positions, device=device))
    # [stage, case, prompt A/B, position SEP/branch, channel]. Project only
    # the two relevant head rows instead of retaining full vocabulary logits.
    states = states.unflatten(1, (len(cases), 2))
    weights = net.head.weight[torch.tensor(targets, device=device)]
    logits = torch.einsum("lnqpd,ntd->lnqpt", net.ln_f(states), weights).cpu().double()
    a, b = states.cpu().double().unbind(2)
    margin_a = logits[:, :, 0, :, 0] - logits[:, :, 0, :, 1]
    margin_b = logits[:, :, 1, :, 1] - logits[:, :, 1, :, 0]
    values = torch.stack(
        (
            F.cosine_similarity(a, b, dim=-1).clamp(-1, 1),
            torch.linalg.vector_norm(a - b, dim=-1),
            margin_a,
            margin_b,
            margin_a + margin_b,
        ),
        dim=-1,
    )
    if not values.isfinite().all():
        raise FloatingPointError("Non-finite activation or logit in trace")
    fields = ("cosine", "l2", "margin_a", "margin_b", "change")
    for row, layers in zip(rows, values.transpose(0, 1).tolist(), strict=True):
        row["layers"] = {
            name: {"sep": dict(zip(fields, sep)), "branch": dict(zip(fields, branch))}
            for name, (sep, branch) in zip(names, layers, strict=True)
        }
    return rows


def _summarize(values):
    n = len(values)
    return {
        **{f"mean_{key}": math.fsum(v[key] for v in values) / n for key in values[0]},
        "mean_abs_change": math.fsum(abs(v["change"]) for v in values) / n,
        "positive_changes": sum(v["change"] > 0 for v in values),
        "zero_changes": sum(v["change"] == 0 for v in values),
        "both_preferred": sum(v["margin_a"] > 0 and v["margin_b"] > 0 for v in values),
    }


def _summary(rows):
    return {
        "cases": len(rows),
        "shared_prefix_cases": sum(row["shared_prefix_length"] > 0 for row in rows),
        "same_length_prompts": sum(len(set(row["prompt_lengths"])) == 1 for row in rows),
        "layers": {
            name: {
                point: _summarize([row["layers"][name][point] for row in rows])
                for point in ("sep", "branch")
            }
            for name in rows[0]["layers"]
        },
    }


def benchmark(model: Path, *, data=DEFAULT_DATA, device="cpu", batch_size=8):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must count at least one pair of prompts")
    cases, digest = _read_cases(data)
    net, cfg = load_model(model, device=device)
    if cfg["model_type"] != "manuka_v5":
        raise ValueError("Expected an exported v5 checkpoint")
    tokenizer = checkpoint_tokenizer(model, cfg)
    net.float().eval()
    rows = []
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.autocast(device_type=device, enabled=False):
            for start in range(0, len(cases), batch_size):
                rows.extend(_trace_batch(net, cfg, tokenizer, cases[start : start + batch_size]))
    finally:
        torch.set_float32_matmul_precision(precision)
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    shared = [row for row in rows if row["shared_prefix_length"]]
    return {
        "model": str(model),
        "model_sha256": cfg["training"]["model_sha256"],
        "config_sha256": sha256(model / "config.json"),
        "tokenizer_sha256": sha256(model / cfg["tokenizer_model"]),
        "data": str(data),
        "data_sha256": digest,
        "device": device,
        "torch": str(torch.__version__),
        "batch_size": batch_size,
        "dtype": "float32",
        "retrieval": False,
        "loop": cfg["loop"],
        "read_rank": net.read_rank,
        "centered_read": cfg.get("centered_read", False),
        "prompt_rank": net.prompt_rank,
        "positions": "sep = SEP; branch = final common answer token, or SEP for an empty prefix.",
        "states": "Before ln_f, after role offsets and any span-end gate. Zero-vector cosine uses zero.",
        "lens": "ln_f then tied head at the two divergent tokens. SEP can probe future tokens.",
        "change": "margin_a + margin_b = (A-B | prompt_a) - (A-B | prompt_b), in logits.",
        "both_preferred": "Both strict two-token margins positive. Not full-answer accuracy.",
        "overall": _summary(rows),
        "by_category": {key: _summary(group) for key, group in groups.items()},
        "shared_prefix_only": _summary(shared) if shared else None,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8, help="Pairs of prompts per forward")
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    if output.resolve() == args["data"].resolve() or output.resolve().is_relative_to(
        args["model"].resolve()
    ):
        parser.error("Choose a separate output outside the checkpoint and input data")
    report = benchmark(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    layers = report["overall"]["layers"]
    print(json.dumps({"cases": report["overall"]["cases"], "final": layers[next(reversed(layers))]}))


if __name__ == "__main__":
    main()
