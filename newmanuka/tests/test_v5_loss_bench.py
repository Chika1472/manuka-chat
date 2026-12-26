"""CPU-only smoke tests for the preference projection benchmark."""

import json
import sys

import pytest
import torch

from benchmarks import v5_loss


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("train_head", [False, True])
def test_report_matches_dense_projection(tmp_path, monkeypatch, capsys, amp, train_head):
    path = tmp_path / "metrics" / "loss.json"
    args = [
        "v5_loss",
        "--device",
        "cpu",
        "--tokens",
        "23",
        "--pairs",
        "4",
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
        args.append("--amp")
    if train_head:
        args.append("--train-head")
    monkeypatch.setattr(sys, "argv", args)
    state = torch.get_rng_state()
    v5_loss.main()
    assert torch.equal(torch.get_rng_state(), state)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out)
    assert report["shapes"] == {"tokens": 23, "pairs": 4, "dim": 8, "vocab": 32, "chunk_size": 5}
    assert report["train_head"] is train_head
    assert report["input_dtype"] == "torch.float32"
    assert report["autocast_dtype"] == ("torch.bfloat16" if amp else None)
    assert report["speedup"] > 0
    for name in ("reference", "optimized"):
        assert report[name]["p90_ms"] >= report[name]["median_ms"] > 0
        assert report[name]["peak_extra_bytes"] is None
        assert report[name]["peak_allocated_bytes"] is None
    check = report["parity"]
    assert check["abs_loss_error"] < (1e-3 if amp else 1e-5)
    assert check["sequence_logps_max_abs_error"] < (1e-3 if amp else 1e-5)
    assert ("weight_grad_relative_l2_error" in check) is train_head
    for key in ["hidden", "weight"] if train_head else ["hidden"]:
        assert check[f"{key}_grad_relative_l2_error"] < (0.015 if amp else 1e-5)


def test_benchmark_detects_backward_only_regression(monkeypatch):
    original = v5_loss.sequence_logps

    def wrong_gradient(*args, **kwargs):
        value = original(*args, **kwargs)
        return value.detach() + 0 * value

    monkeypatch.setattr(v5_loss, "sequence_logps", wrong_gradient)
    report = v5_loss.benchmark(
        "cpu", tokens=7, pairs=2, dim=4, vocab=9, chunk_size=3, train_head=True, warmup=0, iterations=1
    )
    check = report["parity"]
    assert check["sequence_logps_max_abs_error"] < 1e-5
    assert check["hidden_grad_relative_l2_error"] == 1
    assert check["weight_grad_relative_l2_error"] == 1


def test_per_reply_errors_are_visible_when_loss_does_not_change(monkeypatch):
    original = v5_loss.sequence_logps

    def offset_pair_scores(hidden, weight, targets, rows, n, **kwargs):
        totals = original(hidden, weight, targets, rows, n, **kwargs)
        # Equal offsets on both sides of one pair cancel in the preference gap.
        # Opposite offsets on the next pair cancel in the mean chosen NLL.
        return totals + torch.bincount(rows) * totals.new_tensor([1, 1, -1, -1])

    monkeypatch.setattr(v5_loss, "sequence_logps", offset_pair_scores)
    check = v5_loss.benchmark("cpu", tokens=7, pairs=2, dim=4, vocab=9, chunk_size=3, warmup=0, iterations=1)[
        "parity"
    ]
    assert check["abs_loss_error"] < 1e-5
    assert check["sequence_logps_max_abs_error"] >= 1


def test_nonfinite_scores_are_rejected(monkeypatch):
    original = v5_loss.sequence_logps

    def broken(*args, **kwargs):
        return original(*args, **kwargs) * torch.nan

    monkeypatch.setattr(v5_loss, "sequence_logps", broken)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        v5_loss.benchmark("cpu", tokens=7, pairs=2, dim=4, vocab=9, warmup=0, iterations=1)


@pytest.mark.parametrize("options", [{"pairs": 2, "tokens": 3}, {"chunk_size": 0}, {"tokens": 1 << 22}])
def test_invalid_microbenchmark_options(options):
    with pytest.raises(ValueError):
        v5_loss.benchmark("cpu", **options)
