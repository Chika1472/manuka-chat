"""Exercise paired timing, cached decode and memory parity on a tiny CPU model."""

import json
import sys
from dataclasses import asdict

import pytest
import torch

from benchmarks import v4_speed
from manuka.config import ModelConfig
from manuka.model import CausalSelfAttention, RMSNorm, SwiGLU
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import manifest_id, sha256
from manuka.v4.model import model_from_config


def test_timing_alternates_and_discards_warmup(monkeypatch):
    order = []
    ticks = iter([0, 80, 80, 150, 150, 151, 151, 153, 153, 159, 159, 162])
    monkeypatch.setattr(v4_speed, "perf_counter_ns", lambda: next(ticks) * 1_000_000)
    result = v4_speed._time_pair(
        lambda: order.append("a"),
        lambda: order.append("b"),
        device=torch.device("cpu"),
        warmup=1,
        iterations=2,
    )
    assert "".join(order) == "abbaab"
    assert result["reference"] == pytest.approx({"median_ms": 4, "p90_ms": 5.6})
    assert result["optimized"] == pytest.approx({"median_ms": 2, "p90_ms": 2.8})
    assert result["speedup"] == 2
    assert result["optimized_faster_fraction"] == 1


def test_cuda_timing_synchronizes_each_invocation(monkeypatch):
    events = []

    def tick():
        events.append("t")
        return len(events) * 1_000_000

    def synchronize(device):
        assert str(device) == "cuda:2"
        events.append("s")

    monkeypatch.setattr(v4_speed, "perf_counter_ns", tick)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    v4_speed._time_pair(
        lambda: events.append("a"),
        lambda: events.append("b"),
        device=torch.device("cuda:2"),
        warmup=1,
        iterations=2,
    )
    assert "".join(events) == "".join(f"st{run}st" for run in "abbaab")


def test_equal_hit_ratios_cannot_hide_per_token_disagreement(monkeypatch):
    memory = v4_speed.TokenMemory(torch.zeros(2), torch.eye(2), torch.eye(2), torch.arange(2))
    stats = v4_speed.TokenMemory.stats

    def invert_hits(*args):
        loss, hits = stats(*args)
        return loss, ~hits

    monkeypatch.setattr(v4_speed.TokenMemory, "stats", invert_hits)
    case = v4_speed._memory_case(
        memory,
        torch.eye(2),
        torch.eye(2),
        torch.arange(2),
        dict(device=torch.device("cpu"), warmup=1, iterations=2),
    )
    assert case["reference_hit_ratio"] == case["optimized_hit_ratio"] == 0.5
    assert case["hit_ratio_delta"] == 0
    assert case["hit_mismatches"] == 2


def test_tiny_cpu_benchmark(tmp_path, monkeypatch):
    run_case = v4_speed._decoder_case

    def check_setup(reference, packed, *args, **kwargs):
        assert torch.is_inference_mode_enabled()
        for model in (reference, packed):
            assert not model.training
            assert all(m.native_inference for m in model.modules() if isinstance(m, RMSNorm))
        assert type(reference.blocks[0].attn) is CausalSelfAttention
        assert type(reference.blocks[0].mlp) is SwiGLU
        assert type(packed.blocks[0].attn) is not CausalSelfAttention
        assert type(packed.blocks[0].mlp) is not SwiGLU
        torch.testing.assert_close(reference.state_dict(), packed.state_dict(), rtol=0, atol=0)
        return run_case(reference, packed, *args, **kwargs)

    monkeypatch.setattr(v4_speed, "_decoder_case", check_setup)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = {
        **asdict(ModelConfig(32, 16, 1, 4, 2, max_len=8)),
        "model_type": "manuka_v4",
        "matching": asdict(MatchingConfig(layer=1, dimension=8)),
        "special_tokens": {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    torch.save(model_from_config(cfg).state_dict(), tmp_path / "model.pt")
    memory = {
        "model_sha256": sha256(tmp_path / "model.pt"),
        "manifest_sha256": manifest_id(tmp_path),
        "mixture": {"weight": 0.2, "scale": 12.0, "temperature": 1.3},
        "state": {
            "center": torch.zeros(16),
            "projection": torch.eye(16, 8),
            "keys": torch.eye(8),
            "values": torch.arange(8),
        },
    }
    torch.save(memory, tmp_path / "memory.pt")
    output = tmp_path / "results" / "speed.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v4_speed",
            str(tmp_path),
            "--device",
            "cpu",
            "--threads",
            "1",
            "--warmup",
            "1",
            "--iterations",
            "2",
            "--output",
            str(output),
        ],
    )
    previous = torch.get_num_threads()
    try:
        v4_speed.main()
    finally:
        torch.set_num_threads(previous)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["model_sha256"] == memory["model_sha256"]
    assert report["memory_sha256"] == sha256(tmp_path / "memory.pt")
    assert not report["environment"]["native_rms_norm"]
    cases = report["cases"]
    assert cases["prefill"]["projected_tokens"] == 1
    assert cases["batch"]["projected_tokens"] == cases["memory_stats"]["queries"] == 128
    for candidates in (1, 4):
        for stage, length in (("early", 4), ("late", 7)):
            case = cases[f"decode_{stage}_{candidates}"]
            assert case["input_shape"] == [candidates, 1]
            assert case["cached_tokens"] == length
            assert case["max_abs_cache_error"] < 1e-5
    for name, case in cases.items():
        assert case["speedup"] > 0
        if name == "memory_stats":
            assert case["temperature"] == 1.0
            assert case["reference_hit_ratio"] == case["optimized_hit_ratio"] == 0.5
            assert case["hit_ratio_delta"] == 0
            assert case["hit_mismatches"] == 0
            assert case["max_abs_nll_error"] < 1e-5
        else:
            assert case["max_abs_logit_error"] < 1e-5
            assert case["max_abs_hidden_error"] < 1e-5
