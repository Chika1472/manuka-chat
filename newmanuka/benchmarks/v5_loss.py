"""Microbenchmark the v5 preference projection with synthetic reply tokens.

python -m benchmarks.v5_loss --device cuda --amp --output loss.json
Add --train-head for the full fine-tuning path. No model or optimizer is loaded.
For a CPU check, pass --device cpu --tokens 23 --pairs 4 --dim 8 --vocab 32
--chunk-size 5 --iterations 2. CUDA peaks count PyTorch allocations only.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.v4_loss import _measure
from manuka.artifacts import save_json
from manuka.v5.loss import sequence_logps


def _parity(step, inputs, scale):
    # Validate every sequence, since averaging could hide errors of opposite sign.
    def snapshot(name):
        for leaf in inputs.values():
            leaf.grad = None
        totals, loss = step(name)
        grads = {k: x.grad.detach().cpu() / scale for k, x in inputs.items()}
        return totals.cpu(), loss.item(), grads

    expected, ref_loss, ref_grads = snapshot("reference")
    actual, opt_loss, opt_grads = snapshot("optimized")
    result = {
        "reference_loss": ref_loss,
        "optimized_loss": opt_loss,
        "abs_loss_error": abs(ref_loss - opt_loss),
        "sequence_logps_max_abs_error": (expected - actual).abs().max().item(),
    }
    for name, ref in ref_grads.items():
        delta = opt_grads[name] - ref
        result[f"{name}_grad_max_abs_error"] = delta.abs().max().item()
        result[f"{name}_grad_relative_l2_error"] = delta.norm().item() / max(ref.norm().item(), 1e-30)
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError("Non-finite preference scores or gradients")
    return result


def benchmark(
    device: str,
    *,
    tokens: int = 512,
    pairs: int = 8,
    dim: int = 640,
    vocab: int = 32000,
    chunk_size: int = 128,
    train_head: bool = False,
    amp: bool = False,
    warmup: int = 3,
    iterations: int = 8,
    seed: int = 42,
) -> dict:
    if min(dim, chunk_size, pairs, iterations) < 1 or warmup < 0 or vocab < 2 or tokens < 2 * pairs:
        raise ValueError("Expected positive dimensions, vocab >= 2 and at least two tokens per pair")
    if max(tokens * vocab, tokens * dim, dim * vocab) > 64 * 1024**2:
        raise ValueError("Microbenchmark supports at most 64 Mi elements per dense matrix")
    device = torch.device(device)
    cuda = device.type == "cuda"
    dtype = torch.float16 if amp and cuda and not torch.cuda.is_bf16_supported() else torch.bfloat16
    scale = 1024.0 if dtype == torch.float16 else 1.0
    upstream = torch.tensor(scale, device=device, dtype=torch.float32)
    rng = torch.Generator().manual_seed(seed)
    options = dict(generator=rng, device="cpu")
    hidden = torch.randn(tokens, dim, dtype=torch.float32, **options).to(device).requires_grad_()
    weight = torch.randn(vocab, dim, dtype=torch.float32, **options).mul_(0.02).to(device)
    weight.requires_grad_(train_head)
    targets = torch.randint(vocab, (tokens,), **options).to(device)
    # Preserve the alternating chosen/rejected order, with unequal response lengths.
    n = 2 * pairs
    lengths = torch.bincount(torch.randint(n, (tokens - n,), **options), minlength=n) + 1
    rows = torch.arange(n, device="cpu").repeat_interleave(lengths).to(device)
    lengths = lengths.to(device)
    inputs = {"hidden": hidden}
    if train_head:
        inputs["weight"] = weight

    def step(name):
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            if name == "reference":
                logps = -F.cross_entropy(F.linear(hidden, weight).float(), targets, reduction="none")
                totals = logps.new_zeros(n).index_add_(0, rows, logps)
            else:
                totals = sequence_logps(hidden, weight, targets, rows, n, chunk_size=chunk_size)
            # SimPO + chosen NLL, including both signs of the upstream gradient.
            means = totals / lengths
            chosen, rejected = means[::2], means[1::2]
            loss = (F.softplus(0.5 - 2.0 * (chosen - rejected)) - 0.2 * chosen).mean()
        loss.backward(upstream)
        return totals.detach(), loss.detach()

    times = _measure(step, tuple(inputs.values()), device, warmup, iterations)
    parity = _parity(step, inputs, scale)
    return {
        "environment": {
            "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if cuda else platform.processor(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "threads": torch.get_num_threads(),
            "matmul_precision": torch.get_float32_matmul_precision(),
        },
        "method": {
            "reference": "Full projection, unreduced CE, per-response sum",
            "optimized": "Chunked sequence_logps",
            "timing": "Alternating forward + backward including SimPO and chosen NLL, CUDA synchronized",
            "speedup": "Reference median / optimized median",
            "peak_extra_bytes": "Peak PyTorch allocation above live inputs, including gradients, CUDA only",
        },
        "shapes": {"tokens": tokens, "pairs": pairs, "dim": dim, "vocab": vocab, "chunk_size": chunk_size},
        "train_head": train_head,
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
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--dim", type=int, default=640)
    parser.add_argument("--vocab", type=int, default=32000)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--train-head", action="store_true", help="Also compute the vocabulary gradient")
    parser.add_argument("--amp", action="store_true", help="Use BF16 or FP16 on older CUDA devices")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args())
    path = args.pop("output")
    report = benchmark(**args)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
