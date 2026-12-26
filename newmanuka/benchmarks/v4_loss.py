"""Compare dense and chunked vocabulary projection + mean CE, forward and backward.

Run from the repository root, e.g. python -m benchmarks.v4_loss --device cuda
--amp --output docs/v4/loss-amp.json. No optimizer or data loading is timed.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F

from manuka.artifacts import save_json
from manuka.v4.loss import linear_ce


def _measure(step, inputs, device, warmup, iterations):
    # Keep both paths on exactly the same leaves. Release previous gradients before
    # resetting the peak so a retained result cannot inflate the other path's usage.
    paths = ("reference", "optimized")
    samples = {k: [] for k in paths}
    peaks = {k: [] for k in paths}
    extra = {k: [] for k in paths}
    cuda = device.type == "cuda"
    for i in range(warmup + iterations):
        for name in paths if i % 2 == 0 else reversed(paths):
            for tensor in inputs:
                tensor.grad = None
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                initial = torch.cuda.memory_allocated(device)
            start = perf_counter_ns()
            step(name)
            if cuda:
                torch.cuda.synchronize(device)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= warmup:
                samples[name].append(elapsed)
                if cuda:
                    peak = torch.cuda.max_memory_allocated(device)
                    peaks[name].append(peak)
                    extra[name].append(peak - initial)
    results = {}
    for name in paths:
        median, p90 = np.quantile(samples[name], [0.5, 0.9]).tolist()
        results[name] = {
            "median_ms": median,
            "p90_ms": p90,
            "peak_allocated_bytes": max(peaks[name], default=None),
            "peak_extra_bytes": max(extra[name], default=None),
        }
    results["speedup"] = results["reference"]["median_ms"] / results["optimized"]["median_ms"]
    return results


def _parity(step, inputs, scale):
    # Keep reference gradients on the host only during this untimed comparison.
    def snapshot(name):
        for tensor in inputs:
            tensor.grad = None
        loss = step(name).item()
        grads = [tensor.grad.detach().cpu() / scale for tensor in inputs]
        return loss, grads

    expected, reference = snapshot("reference")
    actual, optimized = snapshot("optimized")
    errors = {
        "reference_loss": expected,
        "optimized_loss": actual,
        "abs_loss_error": abs(expected - actual),
    }
    for name, ref, opt in zip(("hidden", "weight"), reference, optimized, strict=True):
        delta = opt - ref
        errors[f"{name}_grad_max_abs_error"] = delta.abs().max().item()
        errors[f"{name}_grad_relative_l2_error"] = delta.norm().item() / max(ref.norm().item(), 1e-30)
    if not all(math.isfinite(value) for value in errors.values()):
        raise FloatingPointError("Non-finite loss or gradients")
    return errors


def benchmark(
    device: str,
    *,
    tokens: int = 4096,
    dim: int = 640,
    vocab: int = 32000,
    chunk_size: int = 1024,
    amp: bool = False,
    warmup: int = 5,
    iterations: int = 20,
    seed: int = 42,
) -> dict:
    if min(tokens, dim, chunk_size, warmup, iterations) < 1 or vocab < 2:
        raise ValueError("Expected positive sizes and iteration counts, and at least two vocabulary entries")
    device = torch.device(device)
    cuda = device.type == "cuda"
    dtype = torch.bfloat16
    if amp and cuda and not torch.cuda.is_bf16_supported():
        dtype = torch.float16
    # Fixed upstream scaling protects small FP16 gradients, as in mixed-precision training.
    scale = 1024.0 if amp and dtype == torch.float16 else 1.0
    upstream = torch.tensor(scale, device=device, dtype=torch.float32)
    rng = torch.Generator().manual_seed(seed)
    options = dict(generator=rng, device="cpu", dtype=torch.float32)
    hidden = torch.randn(tokens, dim, **options).to(device).requires_grad_()
    weight = torch.randn(vocab, dim, **options).mul_(0.02).to(device).requires_grad_()
    targets = torch.randint(vocab, (tokens,), generator=rng, device="cpu").to(device)

    def step(name):
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            if name == "reference":
                loss = F.cross_entropy(F.linear(hidden, weight), targets)
            else:
                loss = linear_ce(hidden, weight, targets, chunk_size=chunk_size)
        loss.backward(upstream)
        return loss.detach()

    inputs = (hidden, weight)
    times = _measure(step, inputs, device, warmup, iterations)
    parity = _parity(step, inputs, scale)
    return {
        "environment": {
            "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if cuda else platform.processor(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "threads": torch.get_num_threads(),
            "matmul_precision": torch.get_float32_matmul_precision(),
        },
        "method": {
            "reference": "F.linear followed by mean cross-entropy",
            "optimized": "Chunked linear_ce on the same inputs and targets",
            "timing": "Alternating forward + backward wall times, synchronized on CUDA, no optimizer",
            "speedup": "Reference median divided by optimized median",
            "peak_extra_bytes": "Maximum allocation above the live inputs and other pre-step allocations",
        },
        "shapes": {"tokens": tokens, "dim": dim, "vocab": vocab, "chunk_size": chunk_size},
        "input_dtype": str(hidden.dtype),
        "autocast_dtype": str(dtype) if amp else None,
        "loss_scale": scale,
        "seed": seed,
        "warmup": warmup,
        "iterations": iterations,
        "parity": parity,
        **times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--dim", type=int, default=640)
    parser.add_argument("--vocab", type=int, default=32000)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--amp", action="store_true", help="Autocast to BF16 or FP16 on older CUDA devices")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output, threads = args.output, args.threads
    del args.output, args.threads
    if args.device == "cpu":
        torch.set_num_threads(threads)
    report = benchmark(**vars(args))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
