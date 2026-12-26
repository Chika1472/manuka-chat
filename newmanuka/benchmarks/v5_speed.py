"""Measure v5 packing and recurrence separately on seeded synthetic tokens.

Run python -m benchmarks.v5_speed for a tiny CPU check, or add
--base <v4-or-v5-directory> --device cuda for checkpoint timings.
With a v4 checkpoint, add --include-v4 to also time the original v4 decoder.
All variants include the last-token vocabulary head and return a fresh KV
cache. Timings exclude sampling, retrieval, input creation and model packing.
The one-pass control retains any question reader, including its centering mode.
Cache sizes count logical output tensor bytes, not peak allocator usage.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from manuka.artifacts import save_json
from manuka.config import ModelConfig
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v3.prepare import sha256
from manuka.v4.model import ManukaV4
from manuka.v4.prompt import PromptCache
from manuka.v5.model import ManukaV5
from manuka.v5.reading import ReadCache


def _models(base, device, *, include_v4=False):
    if include_v4 and base is None:
        raise ValueError("--include-v4 requires a v4 checkpoint via --base")
    if base is None:
        cfg = {
            # Match the v4 checkpoint's equal query and KV head counts.
            **asdict(ModelConfig(128, 32, 4, 4, 4, max_len=64)),
            "model_type": "manuka_v4",
            "matching": asdict(MatchingConfig(layer=1, dimension=16)),
            "special_tokens": {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4},
            "prompt_rank": 8,
        }
        eager = ManukaV5.from_config(cfg)
        # Exercise an active recurrent path even before training.
        with torch.no_grad():
            eager.loop_gates.fill_(0.25)
            eager.prompt_attention.out.weight.normal_(std=0.02)
    else:
        from manuka.v5.checkpoint import load_model

        eager, cfg = load_model(base, device="cpu")

    if include_v4 and (cfg["model_type"] != ManukaV4.model_type or eager.read_rank):
        raise ValueError("--include-v4 requires a v4 checkpoint via --base")

    # Plain and centered readers have identical state shapes. Preserve the live
    # mode at the same span exit even when the source predates the reader.
    shared = {k: v for k, v in eager.state_dict().items() if k != "loop_gates"}
    once = {**asdict(eager.loop_config), "passes": 1}
    single = ManukaV5.from_config(
        {
            **cfg,
            "model_type": ManukaV5.model_type,
            "loop": once,
            "read_rank": eager.read_rank,
            "centered_read": eager.centered_read,
        }
    )
    single.load_state_dict({**shared, "loop_gates": eager.loop_gates.detach()[:0]}, strict=True)
    single.to(device).eval().enable_fast_inference()
    if include_v4:
        original = ManukaV4.from_config(cfg)
        original.load_state_dict(shared, strict=True)
        original.to(device).eval().enable_fast_inference()
    del shared
    eager.to(device).eval()
    ManukaV3.enable_fast_inference(eager)  # Same native RMSNorm setting on every path.
    previous, packed = copy.deepcopy(eager), copy.deepcopy(eager)
    ManukaV4.enable_fast_inference(previous)
    packed.enable_fast_inference()
    models = {"eager": eager, "v4_packed": previous, "v5_packed": packed, "one_pass": single}
    if include_v4:
        models["original_v4"] = original
    return models, cfg


def _time(runs, device, warmup, iterations):
    """Rotate the order to spread out drift and synchronize each GPU invocation."""
    samples = {key: [] for key in runs}
    order = list(runs)
    for i in range(warmup + iterations):
        for key in order:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter_ns()
            runs[key]()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= warmup:
                samples[key].append(elapsed)
        order.append(order.pop(0))
    times = {}
    for key, values in samples.items():
        median, p90 = np.quantile(values, [0.5, 0.9]).tolist()
        times[key] = {
            "median_ms": median,
            "p90_ms": p90,
            "mad_ms": float(np.median(np.abs(np.asarray(values) - median))),
        }
    return times, samples


def _error(a, b):
    if a.shape != b.shape:
        raise ValueError("Inconsistent benchmark output shapes")
    delta = (a - b).abs().amax().item()
    if not np.isfinite(delta):
        raise FloatingPointError("Non-finite benchmark output")
    return delta


def _auxiliary(cache):
    """A v5 reader can wrap a v4 prompt cache. Keep both sets of K/V distinct."""
    parts = {}
    if isinstance(cache, ReadCache):
        parts["reader"] = cache
        cache = cache.decoder
    if isinstance(cache, PromptCache):
        parts["prompt"] = cache
    return parts


def _auxiliary_stats(case, caches):
    parts = {key: _auxiliary(cache) for key, cache in caches.items()}
    reference = parts["eager"]
    if any(part.keys() != reference.keys() for part in parts.values()):
        raise ValueError("Inconsistent prompt or reader caches across paths")
    for name, expected in reference.items():
        case[f"output_{name}_kv_bytes"] = {
            key: part[name].keys.nbytes + part[name].values.nbytes for key, part in parts.items()
        }
        case[f"output_{name}_mask_bytes"] = {
            key: part[name].valid.nbytes for key, part in parts.items()
        }
        for key, parity in case["parity_vs_eager"].items():
            actual = parts[key][name]
            if expected.valid.shape != actual.valid.shape:
                raise ValueError(f"Inconsistent {name} cache mask shapes")
            parity[f"max_abs_{name}_kv_error"] = max(
                _error(expected.keys, actual.keys), _error(expected.values, actual.values)
            )
            parity[f"{name}_mask_mismatches"] = expected.valid.ne(actual.valid).sum().item()


@torch.inference_mode()
def _case(models, tokens, timing, prefix=None):
    # Reuse each implementation's own immutable prefix. The one-pass cache has
    # fewer slots, and packing errors in prefill should carry over to decode.
    past = {k: prefix[k].expand_candidates(len(tokens)) if prefix else None for k in models}
    last = torch.arange(1, len(tokens) + 1, device=tokens.device) * tokens.size(1) - 1

    def step(key):
        model = models[key]
        h, cache = model.forward_features(tokens, positions=last, use_cache=True, past_kv=past[key])
        return model.head(h), cache

    runs = {key: lambda k=key: step(k) for key in models}
    logits, caches = {}, {}
    for key, run in runs.items():
        logits[key], caches[key] = run()
    times, samples = _time(runs, **timing)
    packed_ms = times["v5_packed"]["median_ms"]
    parity = {}
    for key in ("v4_packed", "v5_packed"):
        parity[key] = {
            "max_abs_logit_error": _error(logits["eager"], logits[key]),
            "top1_mismatches": logits["eager"].argmax(1).ne(logits[key].argmax(1)).sum().item(),
            "max_abs_kv_error": max(
                _error(a, b)
                for pair, other in zip(caches["eager"].layers, caches[key].layers, strict=True)
                for a, b in zip(pair, other, strict=True)
            ),
        }
    case = {
        "input_shape": list(tokens.shape),
        "cached_tokens": past["eager"].layers[0][0].size(-2) if prefix else 0,
        "output_kv_bytes": {
            k: sum(t.nbytes for pair in cache.layers for t in pair)
            for k, cache in caches.items()
        },
        "times": times,
        "speedup_vs_eager": times["eager"]["median_ms"] / packed_ms,
        "speedup_vs_v4_packed": times["v4_packed"]["median_ms"] / packed_ms,
        "faster_fraction_vs_v4_packed": float(np.mean(np.less(samples["v5_packed"], samples["v4_packed"]))),
        "loop_cost_ratio": packed_ms / times["one_pass"]["median_ms"],
        "parity_vs_eager": parity,
        "loop_max_abs_logit_delta": _error(logits["one_pass"], logits["v5_packed"]),
    }
    _auxiliary_stats(case, caches)
    if "original_v4" in models:
        baseline = logits["original_v4"]
        case.update(
            speedup_vs_original_v4=times["original_v4"]["median_ms"] / packed_ms,
            faster_fraction_vs_original_v4=float(
                np.mean(np.less(samples["v5_packed"], samples["original_v4"]))
            ),
            max_abs_logit_delta_vs_original_v4=_error(baseline, logits["v5_packed"]),
            top1_mismatches_vs_original_v4=baseline.argmax(1).ne(logits["v5_packed"].argmax(1)).sum().item(),
        )
    return case, caches


def benchmark(
    base: Path | None = None, device: str = "cpu", *, warmup=3, iterations=12, seed=42, include_v4=False
):
    if min(warmup, iterations) < 1:
        raise ValueError("Warmup and measured iterations must both be positive")
    device = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        models, cfg = _models(base, device, include_v4=include_v4)
    net = models["eager"]
    length = min(32, net.max_len - 1)
    if length < 3:
        raise ValueError("Expected room for BOS, prompt, SEP and one new token")
    reserved = set(cfg["special_tokens"].values())
    vocab = torch.tensor([i for i in range(cfg["vocab_size"]) if i not in reserved])
    if not len(vocab):
        raise ValueError("Expected content tokens in vocabulary")
    rng = torch.Generator().manual_seed(seed)
    prompt = vocab[torch.randint(len(vocab), (1, length), generator=rng)]
    prompt[:, 0], prompt[:, -1] = net.bos, net.sep
    tokens = vocab[torch.randint(len(vocab), (4, 1), generator=rng)].to(device)
    timing = dict(device=device, warmup=warmup, iterations=iterations)
    cases = {}
    cases["prefill"], prefix = _case(models, prompt.to(device), timing)
    for n in (1, 4):
        cases[f"decode_{n}"], _ = _case(models, tokens[:n], timing, prefix)

    report = {
        "environment": {
            "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "threads": torch.get_num_threads(),
            "dtype": str(net.head.weight.dtype),
            "matmul_precision": torch.get_float32_matmul_precision(),
        },
        "method": {
            "inputs": "Seeded synthetic tokens, last-token head, cache enabled, no sampling or retrieval",
            "timing": "eval + inference_mode, rotating order, synchronized on CUDA, warmup discarded",
            "mad_ms": "Median absolute deviation from median latency",
            "faster_fraction_vs_v4_packed": "Fraction of rounds with a lower v5 packed latency",
            "speedup": "Baseline median / v5 packed median",
            "v4_packed": "v4 kernels on the v5 decoder with the same loop and optional question reader",
            "one_pass": "Packed v5 with the same weights and reader mode, omitting extra loop passes",
            "loop_cost_ratio": "v5 packed median / v5 packed one-pass median",
            "output_kv_bytes": "Decoder self-attention K and V only, excluding prompt and reader caches",
            "auxiliary_cache_bytes": (
                "Optional prompt and reader K/V and valid masks are reported separately. "
                "Logical tensor sizes include masked slots and may share storage."
            ),
        },
        "source": cfg["model_type"] if base else "synthetic",
        "model_sha256": sha256(base / "model.pt") if base else None,
        "config_sha256": sha256(base / "config.json") if base else None,
        "shape": {
            "vocab_size": cfg["vocab_size"],
            "d_model": cfg["d_model"],
            "n_heads": cfg["n_heads"],
            "n_kv_heads": net.blocks[0].attn.n_kv_heads,
            "prompt_rank": net.prompt_rank,
            "read_rank": net.read_rank,
            "centered_read": net.centered_read,
        },
        "loop": asdict(net.loop_config),
        "gate_max_abs": net.loop_gates.detach().tanh().abs().max().item() if net.loop_gates.numel() else 0,
        "layers": net.n_layers,
        "effective_depth": net.effective_depth,
        "seed": seed,
        "warmup": warmup,
        "iterations": iterations,
        "cases": cases,
    }
    if include_v4:
        report["method"]["original_v4"] = "Original packed v4 decoder without recurrence or a v5 reader"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="v4/v5 checkpoint directory, defaults to a tiny fixture")
    parser.add_argument("--include-v4", action="store_true", help="Also time the original packed v4 base")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1, help="CPU thread count")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    report = benchmark(
        args.base,
        args.device,
        warmup=args.warmup,
        iterations=args.iterations,
        seed=args.seed,
        include_v4=args.include_v4,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
