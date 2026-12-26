"""Cold CPU checks for v5 loop and packed-kernel comparisons."""

import json
import sys
from dataclasses import asdict
from unittest.mock import Mock

import pytest
import torch

from benchmarks import v5_speed
from manuka.artifacts import save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens
from manuka.v3.prepare import sha256
from manuka.v4.model import ManukaV4
from manuka.v4.prompt import PromptCache
from manuka.v5.centered import CenteredReader
from manuka.v5.checkpoint import export_model, load_model
from manuka.v5.loop import LoopConfig
from manuka.v5.reading import ReadCache


def test_rotating_synchronized_timings_drop_warmup(monkeypatch):
    events = []
    ticks = iter([0, 70, 70, 140, 140, 141, 141, 143, 143, 151, 151, 156])

    def tick():
        events.append("t")
        return next(ticks) * 1_000_000

    def sync(device):
        assert str(device) == "cuda:2"
        events.append("s")

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(v5_speed, "perf_counter_ns", tick)
    runs = {"a": lambda: events.append("a"), "b": lambda: events.append("b")}
    times, samples = v5_speed._time(runs, torch.device("cuda:2"), warmup=1, iterations=2)
    assert "".join(events) == "".join(f"st{k}st" for k in "abbaab")
    assert samples == {"a": [2, 8], "b": [1, 5]}
    assert times["a"] == pytest.approx({"median_ms": 5, "p90_ms": 7.4, "mad_ms": 3})
    assert times["b"] == pytest.approx({"median_ms": 3, "p90_ms": 4.6, "mad_ms": 2})


def test_tiny_cli_compares_same_weights_and_independent_caches(tmp_path, monkeypatch):
    output = tmp_path / "results" / "speed.json"
    monkeypatch.setattr(
        sys, "argv", ["v5_speed", "--warmup", "1", "--iterations", "2", "--output", str(output)]
    )
    make_models = v5_speed._models
    calls = {}

    def track(key, forward):
        calls[key] = []

        def record(*args, **kwargs):
            assert torch.is_inference_mode_enabled()
            past = kwargs["past_kv"]
            hidden, cache = forward(*args, **kwargs)
            if past is None:
                calls[key].append(cache.layers[0][0].data_ptr())
            else:
                # Every decode must extend the prefill cache created by its own model.
                assert past.layers[0][0].data_ptr() == calls[key][0]
                calls[key].append(None)
            return hidden, cache

        return record

    def check_models(base, device, **kwargs):
        models, cfg = make_models(base, device, **kwargs)
        shared = models["eager"].state_dict()
        seen = set()
        for key, model in models.items():
            assert not model.training
            assert model.ln_f.native_inference
            pointers = {p.untyped_storage().data_ptr() for p in model.parameters() if p.numel()}
            assert seen.isdisjoint(pointers)
            seen.update(pointers)
            monkeypatch.setattr(model, "forward_features", track(key, model.forward_features))
            expected = dict(shared)
            if key == "one_pass":
                expected["loop_gates"] = shared["loop_gates"][:0]
            torch.testing.assert_close(model.state_dict(), expected, atol=0, rtol=0)
        return models, cfg

    monkeypatch.setattr(v5_speed, "_models", check_models)
    threads = torch.get_num_threads()
    before = torch.get_rng_state()
    try:
        v5_speed.main()
    finally:
        torch.set_num_threads(threads)
    assert torch.equal(before, torch.get_rng_state())
    assert len({history[0] for history in calls.values()}) == 4
    # One parity call, one warmup and two timed samples per case per path.
    assert all(len(history) == 3 * 4 for history in calls.values())
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["environment"]["device"] == "cpu"
    assert report["source"] == "synthetic"
    assert report["shape"]["centered_read"] is False
    assert report["shape"]["n_heads"] == report["shape"]["n_kv_heads"]
    assert report["effective_depth"] == 6 and report["layers"] == 4
    assert report["gate_max_abs"] > 0
    cases = report["cases"]
    assert cases["prefill"]["input_shape"] == [1, 32]
    assert cases["prefill"]["cached_tokens"] == 0
    for n in (1, 4):
        assert cases[f"decode_{n}"]["input_shape"] == [n, 1]
        assert cases[f"decode_{n}"]["cached_tokens"] == 32
    for case in cases.values():
        assert "original_v4" not in case["times"]
        assert "output_reader_kv_bytes" not in case
        assert set(case["output_prompt_kv_bytes"]) == set(case["times"])
        kv = case["output_kv_bytes"]
        assert kv["v5_packed"] == kv["v4_packed"] == kv["eager"] == kv["one_pass"] * 1.5
        assert case["loop_max_abs_logit_delta"] > 0
        for parity in case["parity_vs_eager"].values():
            assert parity["max_abs_logit_error"] < 1e-5
            assert parity["max_abs_kv_error"] < 1e-5
        times = case["times"]
        packed = times["v5_packed"]["median_ms"]
        assert case["speedup_vs_v4_packed"] == times["v4_packed"]["median_ms"] / packed
        assert case["speedup_vs_eager"] == times["eager"]["median_ms"] / packed
        assert case["loop_cost_ratio"] == packed / times["one_pass"]["median_ms"]
        assert case["faster_fraction_vs_v4_packed"] in (0, 0.5, 1)


def test_eval_no_grad_and_inference_mode_agree_on_cached_logits():
    models, _ = v5_speed._models(None, torch.device("cpu"))
    net = models["v5_packed"]
    prompt = torch.tensor([[1, 7, 9, 2]])

    def decode():
        _, prefix = net(prompt, use_cache=True)
        return net(torch.tensor([[17]]), past_kv=prefix, use_cache=True)

    with torch.enable_grad():
        ordinary = decode()
        assert ordinary[0].requires_grad
    with torch.no_grad():
        no_grad = decode()
        assert not no_grad[0].requires_grad
    with torch.inference_mode():
        fast = decode()
        torch.testing.assert_close(fast, no_grad)
        torch.testing.assert_close(fast, ordinary)


@pytest.fixture
def tiny_v4(tmp_path, request, monkeypatch):
    # Only vocabulary metadata is needed for synthetic IDs. Exercise the real
    # checkpoint and manifest paths without fitting a tokenizer in a speed test.
    sp = Mock()
    sp.pad_id.return_value, sp.bos_id.return_value, sp.piece_to_id.return_value = 0, 1, 2
    sp.eos_id.return_value, sp.unk_id.return_value, sp.get_piece_size.return_value = 3, 4, 32
    monkeypatch.setattr("manuka.v5.data.spm.SentencePieceProcessor", lambda *, model_proto: sp)
    base = tmp_path / "v4"
    base.mkdir()
    (base / "tiny.model").write_bytes(b"synthetic vocabulary")
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 3, 4, 2, max_len=8)),
        "model_type": "manuka_v4",
        "matching": {"layer": 1, "dimension": 8},
        "prompt_rank": getattr(request, "param", 0),
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
    }
    save_json(base / "config.json", cfg)
    save_json(base / "manifest.json", {"max_len": 8, "tokenizer_sha256": sha256(base / "tiny.model")})
    torch.save(ManukaV4.from_config(cfg).state_dict(), base / "model.pt")
    return base


def test_checkpoint_benchmark_preserves_cold_and_trained_gates(tmp_path, tiny_v4):
    base = tiny_v4
    cold = v5_speed.benchmark(base, warmup=1, iterations=1, include_v4=True)
    assert cold["gate_max_abs"] == 0
    assert cold["shape"]["n_kv_heads"] == 2
    assert "original_v4" in cold["method"]
    for case in cold["cases"].values():
        assert "output_reader_kv_bytes" not in case and "output_prompt_kv_bytes" not in case
        assert case["loop_max_abs_logit_delta"] == 0
        assert case["max_abs_logit_delta_vs_original_v4"] < 1e-5
        assert case["output_kv_bytes"]["original_v4"] == case["output_kv_bytes"]["one_pass"]
        times = case["times"]
        ratio = times["original_v4"]["median_ms"] / times["v5_packed"]["median_ms"]
        assert case["speedup_vs_original_v4"] == ratio

    # Simulate a checkpoint with nonzero gates and a non-default repeated span.
    model, cfg = load_model(base, loop=LoopConfig(3, 3, 3))
    with torch.no_grad():
        model.loop_gates.fill_(0.5)
    output = tmp_path / "v5"
    export_model(model, cfg, base, output, training={"pilot": True})
    report = v5_speed.benchmark(output, warmup=1, iterations=1)
    assert report["source"] == "manuka_v5"
    assert report["model_sha256"] == sha256(output / "model.pt")
    assert report["loop"] == asdict(model.loop_config)
    assert report["gate_max_abs"] == pytest.approx(0.462117)
    assert report["cases"]["decode_4"]["cached_tokens"] == 7
    with pytest.raises(ValueError, match="requires a v4 checkpoint"):
        v5_speed.benchmark(output, include_v4=True)


@pytest.mark.parametrize(
    "tiny_v4,centered,passes", [(0, False, 3), (0, True, 1), (4, True, 3)], indirect=["tiny_v4"]
)
def test_reader_checkpoint_preserves_weights_in_one_pass_control(tmp_path, tiny_v4, centered, passes):
    model, cfg = load_model(tiny_v4, loop=LoopConfig(2, 2, passes), read_rank=8, centered_read=centered)
    # With zero loop gates, a nonzero reader must affect both paths identically.
    with torch.no_grad():
        model.reader.out.weight.normal_(std=0.2)
        if model.prompt_attention is not None:
            model.prompt_attention.out.weight.normal_(std=0.2)
    output = tmp_path / "reader"
    export_model(model, cfg, tiny_v4, output, training={"pilot": True})
    models, _ = v5_speed._models(output, torch.device("cpu"))
    assert set(models) == {"eager", "v4_packed", "v5_packed", "one_pass"}
    for key, variant in models.items():
        assert variant.centered_read is centered
        assert isinstance(variant.reader, CenteredReader) is centered
        expected = model.state_dict()
        if key == "one_pass":
            assert variant.loop_config == LoopConfig(2, 2, 1)
            expected["loop_gates"] = expected["loop_gates"][:0]
        torch.testing.assert_close(variant.state_dict(), expected, rtol=0, atol=0)

    report = v5_speed.benchmark(output, warmup=1, iterations=1)
    assert report["shape"]["read_rank"] == 8
    assert report["shape"]["centered_read"] is centered
    assert "original_v4" not in report["method"]
    for case in report["cases"].values():
        batch, length = case["input_shape"]
        slots = batch * (length + case["cached_tokens"])
        for key, variant in models.items():
            # Two K/V tensors, two KV heads of width four, float32.
            assert case["output_kv_bytes"][key] == 2 * slots * 2 * 4 * 4 * variant.effective_depth
            assert case["output_reader_kv_bytes"][key] == 2 * slots * 8 * 4
            assert case["output_reader_mask_bytes"][key] == slots
            if model.prompt_rank:
                assert case["output_prompt_kv_bytes"][key] == 2 * slots * model.prompt_rank * 4
                assert case["output_prompt_mask_bytes"][key] == slots
            else:
                assert "output_prompt_kv_bytes" not in case
        for parity in case["parity_vs_eager"].values():
            assert parity["max_abs_reader_kv_error"] < 1e-5
            assert parity["reader_mask_mismatches"] == 0
            if model.prompt_rank:
                assert parity["max_abs_prompt_kv_error"] < 1e-5
                assert parity["prompt_mask_mismatches"] == 0
        assert case["loop_max_abs_logit_delta"] == 0
        assert "speedup_vs_original_v4" not in case
        assert case["parity_vs_eager"]["v5_packed"]["max_abs_logit_error"] < 1e-5
    with pytest.raises(ValueError, match="requires a v4 checkpoint"):
        v5_speed.benchmark(output, include_v4=True)


def test_one_pass_inherits_centered_reader_added_during_migration(tiny_v4, monkeypatch):
    # The loader deliberately returns the unmodified v4 config alongside the
    # upgraded live model. Even a strict state load cannot detect a mode swap.
    upgraded, source = load_model(tiny_v4, read_rank=8, centered_read=True)
    assert "read_rank" not in source and "centered_read" not in source
    monkeypatch.setattr("manuka.v5.checkpoint.load_model", lambda base, device: (upgraded, source))
    models, _ = v5_speed._models(tiny_v4, torch.device("cpu"))
    assert all(isinstance(model.reader, CenteredReader) for model in models.values())
    assert models["one_pass"].loop_config.passes == 1
    with pytest.raises(ValueError, match="requires a v4 checkpoint"):
        v5_speed._models(tiny_v4, torch.device("cpu"), include_v4=True)


def test_nested_caches_report_distinct_errors_and_logical_sizes():
    mask = torch.tensor([[False, True, False]])
    prompt = PromptCache([], mask[:, :1], torch.ones(1, 3, 3), torch.zeros(1, 3, 3), mask)
    kv = torch.zeros(1, 4, 3, 2, dtype=torch.float16)
    ref = ReadCache(prompt, kv, kv.clone(), mask)
    changed = ref._replace(
        decoder=prompt._replace(keys=prompt.keys + 0.5),
        values=ref.values - 2,
        valid=mask.roll(1, dims=1),
    )
    parity = {}
    case = {"parity_vs_eager": {"v5_packed": parity}}
    v5_speed._auxiliary_stats(case, {"eager": ref, "v5_packed": changed})
    assert case["output_reader_kv_bytes"]["eager"] == 2 * 3 * 8 * 2
    assert case["output_prompt_kv_bytes"]["eager"] == 2 * 3 * 3 * 4
    assert parity["max_abs_reader_kv_error"] == 2
    assert parity["max_abs_prompt_kv_error"] == 0.5
    assert parity["reader_mask_mismatches"] == 2
    assert parity["prompt_mask_mismatches"] == 0

    with pytest.raises(ValueError, match="Inconsistent prompt or reader caches"):
        v5_speed._auxiliary_stats(case, {"eager": ref, "v5_packed": prompt})
    # Do not silently broadcast a faulty singleton mask or key across tokens.
    with pytest.raises(ValueError, match="mask shapes"):
        v5_speed._auxiliary_stats(case, {"eager": ref, "v5_packed": ref._replace(valid=mask[:, :1])})
    with pytest.raises(ValueError, match="output shapes"):
        v5_speed._auxiliary_stats(case, {"eager": ref, "v5_packed": ref._replace(keys=kv[:, :, :1])})


def test_invalid_timing_or_nonfinite_outputs_fail():
    with pytest.raises(ValueError, match="positive"):
        v5_speed.benchmark(iterations=0)
    with pytest.raises(ValueError, match="requires a v4 checkpoint"):
        v5_speed.benchmark(include_v4=True)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        v5_speed._error(torch.zeros(1), torch.full((1,), torch.nan))
