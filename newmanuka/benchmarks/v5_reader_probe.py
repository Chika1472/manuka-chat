"""Probe the question reader at the first differing answer token on v5_sensitivity.

Run python -m benchmarks.v5_reader_probe MODEL [MODEL ...] --device cuda --output report.json.
Only the answer prefix common to both alternatives enters the decoder.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean

import torch
from torch.nn.utils.rnn import pad_sequence

from manuka.artifacts import save_json
from manuka.v3.prepare import sha256
from manuka.v5.checkpoint import load_model
from manuka.v5.data import checkpoint_tokenizer

from .v5_sensitivity import DEFAULT_DATA, _pairs, _read_cases


def _edits(a, b):
    """Return the changed token positions on each side of a minimum edit path."""
    if b < a:  # Resolve ties identically after exchanging A and B.
        return _edits(b, a)[::-1]
    costs = [list(range(len(b) + 1))]
    for i, left in enumerate(a, 1):
        row = [i]
        for j, right in enumerate(b, 1):
            row.append(min(costs[-1][j - 1] + (left != right), costs[-1][j] + 1, row[-1] + 1))
        costs.append(row)
    x, y = [], []
    i, j = len(a), len(b)
    while i or j:
        if i and j and a[i - 1] == b[j - 1]:
            i, j = i - 1, j - 1
        elif i and j and costs[i][j] == costs[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
            x.append(i)
            y.append(j)
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
            x.append(i)
        else:
            j -= 1
            y.append(j)
    return x[::-1], y[::-1]


def _examples(cases, sp, cfg):
    pairs = iter(_pairs(cases, sp, cfg))
    for case in cases:
        (a, left), (_, right), (b, _), _ = [next(pairs) for _ in range(4)]
        # Both alternatives end in EOS, so even a strict prefix has a fork.
        fork = next(i for i, (x, y) in enumerate(zip(left, right)) if x != y)
        changed = _edits(a[1:-1], b[1:-1])
        yield {
            "id": case["id"],
            "category": case["category"],
            "shared_tokens": fork,
            "targets": [left[fork], right[fork]],
            "prompts": (a + left[:fork], b + left[:fork]),
            "changed": changed,
        }


def _trace(net, examples, split_delta):
    """Run the real reader, zero its output, then zero only its queries for uniform attention."""
    reader = net.reader
    device = net.head.weight.device
    seqs = [torch.tensor(p) for e in examples for p in e["prompts"]]
    x = pad_sequence(seqs, batch_first=True, padding_value=net.pad).to(device)
    positions = torch.tensor([i * x.size(1) + len(s) - 1 for i, s in enumerate(seqs)], device=device)
    targets = torch.tensor([e["targets"] for e in examples], device=device).repeat_interleave(2, 0)
    saved = {}

    def select(tensor):
        return tensor.flatten(0, 1).index_select(0, positions)

    def capture(module, inputs, output):
        if module is reader:
            saved["hidden"] = select(inputs[0])
            saved["keys"], saved["values"], saved["valid"] = output[1:]
        elif module is reader.query_gate:
            saved["qg"] = select(output)
        else:
            saved["delta"] = select(output)

    def margins():
        h, _ = net.forward_features(x, positions=positions)
        logits = net.head(h).gather(1, targets)
        # Use A versus B for both prompts. Positive change favours the matching pair.
        return (logits[:, 0] - logits[:, 1]).view(-1, 2).double().cpu()

    def uniform(module, inputs, output):
        q, gate = output.chunk(2, -1)
        return torch.cat((torch.zeros_like(q), gate), -1)

    with ExitStack() as stack:
        for module in (reader, reader.query_gate, reader.out):
            stack.enter_context(module.register_forward_hook(capture))
        on = margins()
    with reader.out.register_forward_hook(lambda module, args, out: torch.zeros_like(out)):
        muted = margins()
    with reader.query_gate.register_forward_hook(uniform):
        flat = margins()
    scores = {"on": on, "muted": muted, "uniform": flat}
    if split_delta:
        # Align the two SEP positions and each common answer token, including
        # the earlier states that feed the tail's causal attention. No padding
        # or question token participates, even when prompt lengths differ.
        aligned = torch.tensor(
            [
                [(2 * i + j) * x.size(1) + len(e["prompts"][j]) - offset - 1 for j in (0, 1)]
                for i, e in enumerate(examples)
                for offset in range(e["shared_tokens"] + 1)
            ],
            device=device,
        )

        def component(module, inputs, output):
            all_tokens = output.flatten(0, 1)
            pairs = all_tokens[aligned]
            common = pairs.mean(1, keepdim=True)
            part = common.expand_as(pairs) if mode == "common" else pairs - common
            update = torch.zeros_like(all_tokens)
            update.index_copy_(0, aligned.flatten(), part.flatten(0, 1))
            return update.view_as(output)

        for mode in ("common", "differential"):
            with reader.out.register_forward_hook(component):
                scores[mode] = margins()
    return {k: v.cpu() for k, v in saved.items()}, scores


def _rms(x):
    return x.square().mean(-1).sqrt()


def _cosine(a, b):
    norm = a.norm() * b.norm()
    return float((a @ b / norm).clamp(-1, 1)) if norm else None


def _diagnostics(saved, weight, *, centered=False):
    """Explicit float64 softmax cross-checked against the actual SDPA output projection."""
    valid = saved["valid"]
    if not valid.any(-1).all():
        raise ValueError("A reader probe requires nonempty questions")
    q, gate = saved["qg"].double().chunk(2, -1)
    keys, values = saved["keys"].double(), saved["values"].double()
    q = q.view(*keys.shape[:2], 1, keys.size(-1))
    count = valid.sum(-1)
    flat = valid.double()[:, None, :] / count[:, None, None]
    if centered:
        # The cache retains raw K/V. Reconstruct the per-head normalization
        # and subtract the question mean only when multiple tokens exist.
        q = q / (q.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        keys = keys / (keys.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        mean = (flat.unsqueeze(-1) * values).sum(2, keepdim=True)
        values = values - mean.masked_fill(count[:, None, None, None] == 1, 0)
    scores = (q * keys).sum(-1) / math.sqrt(keys.size(-1))
    p = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
    gates = gate.sigmoid()
    entropy = -torch.special.xlogy(p, p).sum(-1)

    def project(probs):
        read = (probs.unsqueeze(-1) * values).sum(2).flatten(1)
        return (read * gates) @ weight.T

    delta = saved["delta"].double()
    error = (project(p) - delta).abs().max().item()
    return p, entropy, count, gates, delta, project(flat), error


def _side(p, entropy, count, changed):
    n = int(count)
    # Indices are relative to the question. The decoder input also contains BOS.
    mass = p[:, [i + 1 for i in changed]].sum(-1)
    return {
        "tokens": n,
        "changed": changed,
        "mass": mass.tolist(),
        "uniform_mass": len(changed) / n,
        "entropy_nats": entropy.tolist(),
        "entropy_normalized": (entropy / math.log(n)).tolist() if n > 1 else None,
    }


def _mean(values):
    keep = [x for x in values if x is not None]
    return fmean(keep) if keep else None


def _gate_stats(gate):
    lo, mid, hi = gate.quantile(torch.tensor([0.05, 0.5, 0.95], dtype=gate.dtype)).tolist()
    return {
        "mean": gate.mean().item(),
        "std": gate.std(unbiased=False).item(),
        "p05": lo,
        "p50": mid,
        "p95": hi,
        "saturated_fraction": ((gate < 0.1) | (gate > 0.9)).double().mean().item(),
    }


def _summary(rows):
    sides = [r[key] for r in rows for key in ("a", "b")]
    heads = len(sides[0]["mass"])

    def attention(h=None):
        def value(side, key):
            x = side[key]
            return None if x is None else (fmean(x) if h is None else x[h])

        changed = [s for s in sides if s["changed"]]
        mass = _mean(value(s, "mass") for s in sides)
        baseline = fmean(s["uniform_mass"] for s in sides)
        return {
            "entropy_nats": _mean(value(s, "entropy_nats") for s in sides),
            "entropy_normalized": _mean(value(s, "entropy_normalized") for s in sides),
            "changed_mass": mass,
            "uniform_mass": baseline,
            "mass_excess": mass - baseline,
            "mass_ratio": mass / baseline if baseline else None,
            "sides_with_edits": len(changed),
            "above_uniform": sum(value(s, "mass") > s["uniform_mass"] + 1e-12 for s in changed),
        }

    metrics = (
        "delta_cosine",
        "common_rms",
        "differential_rms",
        "difference_energy_fraction",
        "delta_rms",
        "hidden_rms",
        "uniform_differential_rms",
        "delta_minus_uniform_rms",
        "gate_difference_rms",
        "on_change",
        "muted_change",
        "uniform_change",
        "on_minus_muted",
        "on_minus_uniform",
    )
    modes = ("on", "muted", "uniform")
    if "common_margins" in rows[0]:
        modes += ("common", "differential")
        metrics += ("common_minus_muted", "differential_minus_muted", "on_minus_common", "interaction")

    def signs(key):
        return [(x > 0) - (x < 0) for r in rows for x in r[key + "_margins"]]

    original = signs("on")
    return {
        "pairs": len(rows),
        "attention": attention(),
        "heads": [attention(h) for h in range(heads)],
        "means": {k: _mean(r[k] for r in rows) for k in metrics},
        "defined_cosine_pairs": sum(r["delta_cosine"] is not None for r in rows),
        "both_correct": {key: sum(r[key + "_both"] for r in rows) for key in modes},
        "question_wins": {key: signs(key).count(1) for key in modes},
        "decision_changes_vs_on": {
            key: sum(x != y for x, y in zip(original, signs(key), strict=True)) for key in modes[1:]
        },
        "positive_on_minus_muted": sum(r["on_minus_muted"] > 0 for r in rows),
        "positive_on_minus_uniform": sum(r["on_minus_uniform"] > 0 for r in rows),
    }


@torch.inference_mode()
def probe(net, examples, *, split_delta=False):
    if net.reader is None or net.training or not examples:
        raise ValueError("Expected an eval-mode question reader and nonempty examples")
    saved, margins = _trace(net, examples, split_delta)
    p, entropy, counts, gates, delta, flat, error = _diagnostics(
        saved, net.reader.out.weight.cpu().double(), centered=net.centered_read
    )
    rows, groups = [], defaultdict(list)
    for i, example in enumerate(examples):
        start, end = 2 * i, 2 * i + 1
        a, b = delta[start], delta[end]
        common, diff = _rms((a + b) / 2).item(), _rms((a - b) / 2).item()
        energy = common**2 + diff**2
        r = {k: example[k] for k in ("id", "category", "shared_tokens", "targets")}
        for j, label, changed in zip((start, end), "ab", example["changed"], strict=True):
            r[label] = _side(p[j], entropy[j], counts[j], changed)
        r.update(
            delta_cosine=_cosine(a, b),
            common_rms=common,
            differential_rms=diff,
            difference_energy_fraction=diff**2 / energy if energy else None,
            delta_rms=math.sqrt(energy),
            hidden_rms=_rms(saved["hidden"][start : end + 1].double().flatten()).item(),
            uniform_differential_rms=_rms((flat[start] - flat[end]) / 2).item(),
            delta_minus_uniform_rms=_rms((delta[start : end + 1] - flat[start : end + 1]).flatten()).item(),
            gate_difference_rms=_rms(gates[start] - gates[end]).item(),
        )
        for key, scores in margins.items():
            left, right = scores[i].tolist()
            r[key + "_margins"] = [left, -right]
            r[key + "_change"] = left - right
            r[key + "_both"] = left > 0 and right < 0
        for key in ("muted", "uniform"):
            r["on_minus_" + key] = r["on_change"] - r[key + "_change"]
        if split_delta:
            r["common_minus_muted"] = r["common_change"] - r["muted_change"]
            r["differential_minus_muted"] = r["differential_change"] - r["muted_change"]
            r["on_minus_common"] = r["on_change"] - r["common_change"]
            r["interaction"] = r["on_minus_common"] - r["differential_minus_muted"]
        groups[r["category"]].append(r)
        rows.append(r)
    result = {
        "centered_read": net.centered_read,
        "max_delta_reconstruction_error": error,
        "gates": _gate_stats(gates),
        "overall": _summary(rows),
        "by_category": {k: _summary(v) for k, v in groups.items()},
        "rows": rows,
    }
    json.dumps(result, allow_nan=False)
    return result


def _measure(path, cases, device, split_delta):
    net, cfg = load_model(path, device=device)
    if cfg["model_type"] != "manuka_v5" or not net.read_rank:
        raise ValueError(f"Expected an exported v5 model with a question reader at {path}")
    examples = list(_examples(cases, checkpoint_tokenizer(path, cfg), cfg))
    with torch.autocast(device_type=device, enabled=False):
        result = probe(net.float().eval(), examples, split_delta=split_delta)
    return {
        "path": str(path),
        "model_sha256": cfg["training"]["model_sha256"],
        "config_sha256": sha256(path / "config.json"),
        "tokenizer_sha256": sha256(path / cfg["tokenizer_model"]),
        "read_rank": net.read_rank,
        "loop": cfg["loop"],
        **result,
    }


def benchmark(models, *, device="cpu", split_delta=False):
    if not models:
        raise ValueError("Expected at least one model")
    cases, digest = _read_cases(DEFAULT_DATA)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        results = [_measure(path, cases, device, split_delta) for path in models]
    finally:
        torch.set_float32_matmul_precision(previous)
    if len({r["tokenizer_sha256"] for r in results}) != 1:
        raise ValueError("Comparisons require the same tokenizer")
    return {
        "data": str(DEFAULT_DATA),
        "data_sha256": digest,
        "device": device,
        "torch": str(torch.__version__),
        "dtype": "float32 decoder, float64 diagnostic reconstruction",
        "position": "Last token of BOS + question + SEP + common answer prefix, before first mismatch",
        "attention": "Mean over sides and heads. Entropy divided by ln(question tokens) excludes singletons.",
        "edits": "Zero-based token indices on a minimum Levenshtein path. No edited token means zero mass.",
        "gates": "Sigmoid over all sides and channels. Saturation means below 0.1 or above 0.9.",
        "components": "Common=(deltaA+deltaB)/2, differential=(deltaA-deltaB)/2. Null for undefined ratios.",
        "change": "Sum of matching minus crossed logits at the first differing token. Strict wins only.",
        "controls": "Muted zeros reader output, uniform zeros queries only, at all positions. No retrieval.",
        "centered": "Per-head Q/K RMS normalization. Uniform attention cancels centered values except for singletons.",
        "split_delta": split_delta,
        "intervention": (
            "Optional pairwise controls share both prompts' activations at SEP and each common answer token. "
            "These are diagnostic interventions, never standalone predictions. "
            "Interaction = (on - common) - (differential - muted)."
        ),
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--split-delta", action="store_true", help="Probe pairwise common and differential updates separately"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix != ".json" or any(output.is_relative_to(p.resolve()) for p in args.models):
        parser.error("Choose a separate .json report outside model directories")
    report = benchmark(args.models, device=args.device, split_delta=args.split_delta)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    for result in report["models"]:
        print(result["path"], json.dumps(result["overall"]["means"]))


if __name__ == "__main__":
    main()
