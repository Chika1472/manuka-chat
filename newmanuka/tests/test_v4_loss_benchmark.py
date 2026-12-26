"""Exercise the loss benchmark with tiny tensors and simulated CUDA counters."""

import json
import sys

import pytest
import torch

from benchmarks import v4_loss


@pytest.mark.parametrize("amp", (False, True))
def test_cpu_loss_report(tmp_path, monkeypatch, amp):
    path = tmp_path / "metrics" / "loss.json"
    argv = [
        "v4_loss",
        "--device",
        "cpu",
        "--threads",
        "1",
        "--tokens",
        "13",
        "--dim",
        "8",
        "--vocab",
        "32",
        "--chunk-size",
        "5",
        "--warmup",
        "1",
        "--iterations",
        "2",
        "--output",
        str(path),
    ]
    if amp:
        argv.append("--amp")
    monkeypatch.setattr(sys, "argv", argv)
    previous = torch.get_num_threads()
    try:
        v4_loss.main()
    finally:
        torch.set_num_threads(previous)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["shapes"] == {"tokens": 13, "dim": 8, "vocab": 32, "chunk_size": 5}
    assert report["input_dtype"] == "torch.float32"
    assert report["autocast_dtype"] == ("torch.bfloat16" if amp else None)
    assert report["speedup"] > 0
    for name in ("reference", "optimized"):
        result = report[name]
        assert result["p90_ms"] >= result["median_ms"] > 0
        assert result["peak_allocated_bytes"] is None
        assert result["peak_extra_bytes"] is None
    check = report["parity"]
    assert check["abs_loss_error"] < (0.01 if amp else 1e-6)
    for name in ("hidden", "weight"):
        assert check[f"{name}_grad_relative_l2_error"] < (0.02 if amp else 1e-5)
        assert check[f"{name}_grad_max_abs_error"] < (0.01 if amp else 1e-6)


def test_peak_memory_excludes_warmup_and_stale_grads(monkeypatch):
    events = []
    leaf = torch.tensor(1.0, requires_grad=True)
    peaks = iter([9900, 9800, 2000, 4100, 4000, 1900])
    ticks = iter([0, 80, 80, 150, 150, 151, 151, 153, 153, 159, 159, 162])

    def reset(device):
        assert leaf.grad is None
        assert device == torch.device("cuda")
        events.append("reset")

    def step(name):
        nonlocal peak
        leaf.grad = torch.ones_like(leaf)
        peak = next(peaks)
        events.append(name)

    peak = 0
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 1000)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: peak)
    monkeypatch.setattr(v4_loss, "perf_counter_ns", lambda: next(ticks) * 1_000_000)
    result = v4_loss._measure(step, (leaf,), torch.device("cuda"), warmup=1, iterations=2)
    order = ["reference", "optimized", "optimized", "reference", "reference", "optimized"]
    assert events == [event for name in order for event in ("sync", "reset", name, "sync")]
    assert result["reference"]["peak_allocated_bytes"] == 4100
    assert result["reference"]["peak_extra_bytes"] == 3100
    assert result["optimized"]["peak_allocated_bytes"] == 2000
    assert result["optimized"]["peak_extra_bytes"] == 1000
    assert result["speedup"] == 2


def test_incomplete_gradients_do_not_silently_pass(monkeypatch):
    # A numerically correct value with a bad backward must be visible in the report.
    def wrong_backward(hidden, weight, targets, *, chunk_size):
        value = torch.nn.functional.cross_entropy(torch.nn.functional.linear(hidden, weight), targets)
        return value.detach() + 0 * value

    monkeypatch.setattr(v4_loss, "linear_ce", wrong_backward)
    result = v4_loss.benchmark("cpu", tokens=7, dim=4, vocab=9, chunk_size=3, warmup=1, iterations=1)
    assert result["parity"]["abs_loss_error"] == 0
    assert result["parity"]["weight_grad_relative_l2_error"] == 1
    assert result["parity"]["hidden_grad_relative_l2_error"] == 1
