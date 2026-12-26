"""Time v4 decoder packing and memory scoring on identical, seeded inputs.

The decoder measurements include the vocabulary head. Memory is timed separately
on the same cached batch outputs. Synthetic hit ratios measure implementation
agreement only and have no interpretation as model accuracy.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F

from manuka.artifacts import save_json
from manuka.v3.memory import TokenMemory as ReferenceMemory
from manuka.v3.model import ManukaV3
from manuka.v3.prepare import sha256
from manuka.v4.memory import TokenMemory, load_memory
from manuka.v4.model import ManukaV4, model_from_config


def _time_pair(reference, optimized, *, device, warmup, iterations):
    """Alternate order to balance drift. Include dispatch and wait for GPU completion."""
    samples = {"reference": [], "optimized": []}
    runs = (("reference", reference), ("optimized", optimized))
    for i in range(warmup + iterations):
        for name, run in runs if i % 2 == 0 else reversed(runs):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter_ns()
            run()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= warmup:
                samples[name].append(elapsed)
    times = {}
    for name, values in samples.items():
        median, p90 = np.quantile(values, [0.5, 0.9]).tolist()
        times[name] = {"median_ms": median, "p90_ms": p90}
    times["speedup"] = times["reference"]["median_ms"] / times["optimized"]["median_ms"]
    times["optimized_faster_fraction"] = float(np.mean(np.less(samples["optimized"], samples["reference"])))
    return times


def _error(left, right):
    error = (left - right).abs().max().item()
    if not math.isfinite(error):
        raise ValueError("Non-finite benchmark output")
    return error


def _decoder_case(reference, packed, tokens, timing, *, past=None, positions=None, use_cache=True):
    def step(model):
        hidden, cache = model.forward_features(tokens, past_kv=past, positions=positions, use_cache=use_cache)
        return hidden, model.head(hidden if positions is not None else hidden[:, -1]), cache

    baseline, optimized = partial(step, reference), partial(step, packed)
    h, logits, cache = baseline()
    other_h, other_logits, other_cache = optimized()
    case = {
        "input_shape": list(tokens.shape),
        "cached_tokens": past.layers[0][0].size(-2) if past else 0,
        "projected_tokens": len(logits),
        "max_abs_hidden_error": _error(h, other_h),
        "max_abs_logit_error": _error(logits, other_logits),
        "top1_mismatches": logits.argmax(1).ne(other_logits.argmax(1)).sum().item(),
    }
    if use_cache:
        case["max_abs_cache_error"] = max(
            _error(a, b)
            for pair, other in zip(cache.layers, other_cache.layers, strict=True)
            for a, b in zip(pair, other, strict=True)
        )
    case.update(_time_pair(baseline, optimized, **timing))
    return case, (h, logits, cache)


def _memory_case(memory, hidden, logits, gold, timing):
    # Remove calibration from both sides. Only the scoring implementation changes.
    args = dict(memory.state_dict(), scale=memory.scale, weight=memory.weight)
    reference = ReferenceMemory(**args).eval()
    optimized = TokenMemory(**args, temperature=1.0).eval()
    # Alternate known hits with seeded misses. Generate targets outside the timing loop
    # on exactly the same query shape used below to avoid changing reduction order.
    predicted = reference(hidden, logits).argmax(1)
    gold = torch.where(gold.eq(predicted), (gold + 1) % logits.size(1), gold)
    gold[::2] = predicted[::2]

    def full():
        scores = reference(hidden, logits)
        return F.cross_entropy(scores, gold, reduction="none"), scores.argmax(1).eq(gold)

    stats = partial(optimized.stats, hidden, logits, gold)
    loss, hits = full()
    other_loss, other_hits = stats()
    reference_ratio = hits.sum().item() / len(hits)
    optimized_ratio = other_hits.sum().item() / len(other_hits)
    return {
        "temperature": 1.0,
        "synthetic_targets": "Alternating reference top-1 tokens and seeded misses",
        "queries": len(gold),
        "key_shape": list(memory.keys.shape),
        "key_dtype": str(memory.keys.dtype),
        "max_abs_nll_error": _error(loss, other_loss),
        "reference_hit_ratio": reference_ratio,
        "optimized_hit_ratio": optimized_ratio,
        "hit_ratio_delta": optimized_ratio - reference_ratio,
        "hit_mismatches": hits.ne(other_hits).sum().item(),
        **_time_pair(full, stats, **timing),
    }


@torch.inference_mode()
def benchmark(directory: Path, device: str, *, warmup=10, iterations=50, seed=42):
    if min(warmup, iterations) < 1:
        raise ValueError("Warmup and measured iterations must both be positive")
    device = torch.device(device)
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != ManukaV4.model_type or cfg["max_len"] < 4:
        raise ValueError("Expected a v4 checkpoint with at least four context positions")
    reference = model_from_config(cfg)
    reference.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    reference.to(device).eval()
    ManukaV3.enable_fast_inference(reference)
    packed = copy.deepcopy(reference)
    packed.enable_fast_inference()
    memory = load_memory(directory, device)
    timing = dict(device=device, warmup=warmup, iterations=iterations)
    rng = torch.Generator().manual_seed(seed)

    def tokens(rows, length):
        return torch.randint(5, cfg["vocab_size"], (rows, length), generator=rng).to(device)

    cases = {}
    early, late = min(32, reference.max_len // 2), reference.max_len - 1
    prompt = tokens(1, early)
    prompt[:, 0], prompt[:, -1] = reference.bos, reference.sep
    last = torch.tensor([early - 1], device=device)
    cases["prefill"], (_, _, prefix) = _decoder_case(reference, packed, prompt, timing, positions=last)
    for candidates in (1, 4):
        cache = prefix.expand_candidates(candidates)
        continuation = tokens(candidates, late - early)
        # Use the same immutable reference cache for both paths on every repetition.
        cases[f"decode_early_{candidates}"], _ = _decoder_case(
            reference, packed, continuation[:, :1], timing, past=cache
        )
        _, cache = reference.forward_features(continuation, past_kv=cache, use_cache=True)
        cases[f"decode_late_{candidates}"], _ = _decoder_case(
            reference, packed, tokens(candidates, 1), timing, past=cache
        )

    # An SFT-shaped forward pass with the head applied only to supervised positions.
    width = min(32, reference.max_len)
    batch = tokens(32, width)
    batch[:, 0], batch[:, width // 2] = reference.bos, reference.sep
    positions = torch.arange(batch.numel(), device=device).view_as(batch)[:, width // 2 :].flatten()
    cases["batch"], (hidden, logits, _) = _decoder_case(
        reference, packed, batch, timing, positions=positions, use_cache=False
    )
    if memory is not None:
        gold = tokens(len(hidden), 1).flatten()
        cases["memory_stats"] = _memory_case(memory, hidden, logits, gold, timing)

    return {
        "environment": {
            "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "threads": torch.get_num_threads(),
            "model_dtype": str(reference.head.weight.dtype),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "native_rms_norm": device.type == "cuda" and hasattr(F, "rms_norm"),
        },
        "method": {
            "decoder": "Same v4 weights and v3 norm settings, unpacked vs packed, including vocabulary head",
            "memory": "v3 forward + cross-entropy + argmax vs v4 stats at unit temperature",
            "timing": "Alternating paired wall times with CUDA synchronization on GPU",
            "speedup": "Reference median divided by optimized median",
        },
        "config_sha256": sha256(directory / "config.json"),
        "model_sha256": sha256(directory / "model.pt"),
        "memory_sha256": sha256(directory / "memory.pt") if memory is not None else None,
        "shapes": {key: cfg[key] for key in ("vocab_size", "d_model", "n_layers", "n_heads", "max_len")},
        "seed": seed,
        "warmup": warmup,
        "iterations": iterations,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    report = benchmark(
        args.model, args.device, warmup=args.warmup, iterations=args.iterations, seed=args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
