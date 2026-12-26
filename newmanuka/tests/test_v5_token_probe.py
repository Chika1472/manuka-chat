"""CPU-only token diagnostics with synthetic token IDs and a tiny random decoder."""

import json
import math
import sys

import numpy as np
import pytest
import torch

from benchmarks import v5_token_probe as probe
from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import sha256
from manuka.v5.model import ManukaV5


class _Pieces:
    """Inputs are space-separated content token IDs."""

    def encode(self, texts, **kwargs):
        return [list(map(int, text.split())) for text in texts]

    def id_to_piece(self, token):
        return f"t{token}"


def test_js_distance_and_pairwise_margins():
    z = np.log([[0.75, 0.25], [0.25, 0.75]])
    row = probe._position(z, (0, 1), _Pieces())
    expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert row["js_divergence"] == pytest.approx(expected)
    assert row["js_distance"] == pytest.approx(math.sqrt(expected))
    assert row["both_correct"] and not row["same_top1"]
    assert row["static_bias"] == 0
    assert row["change"] == pytest.approx(2 * math.log(3))
    assert row["prompt_a"]["a"]["logp"] == pytest.approx(math.log(0.75))
    assert row["prompt_a"]["b"]["rank"] == 2


def test_positive_movement_without_correct_switch_and_exact_ties():
    bias = probe._position(np.array([[3, 0], [1, 0]]), (0, 1), _Pieces())
    assert bias["static_bias"] == bias["change"] == 2
    assert not bias["both_correct"] and bias["same_top1"]
    tie = probe._position(np.zeros((2, 5)), (0, 1), _Pieces())
    assert tie["js_distance"] == tie["change"] == 0
    assert tie["prompt_a"]["a"]["rank"] == tie["prompt_b"]["b"]["rank"] == 1
    stats = probe._stats([bias, tie])
    assert stats["positive_without_both"] == 1 and stats["both_correct"] == 0
    assert stats["questions"] == dict(total=4, wins=1, ties=2, losses=1, win_rate=0.25)
    assert stats["same_top1"] == 2 and stats["mean_abs_static_bias"] == 1
    with pytest.raises(FloatingPointError):
        probe._position(np.array([[1, 0], [0, np.nan]]), (0, 1), _Pieces())


def test_counterbalancing_and_logit_offsets_preserve_the_prompt_effect():
    z = np.array([[3, 1, 5, 0], [1, 2, 4, 0]], dtype=np.float32)
    original = probe._position(z, (0, 1), _Pieces())
    swapped = probe._position(z[::-1], (1, 0), _Pieces())
    assert swapped["static_bias"] == -original["static_bias"]
    assert swapped["change"] == original["change"] == 3
    assert swapped["both_correct"] and original["both_correct"]
    assert swapped["js_distance"] == pytest.approx(original["js_distance"])
    # A prompt-dependent vocabulary-wide offset changes raw logits, never the preference.
    shifted = probe._position(z + np.array([[1000], [-1000]]), (0, 1), _Pieces())
    for metric in ("change", "static_bias", "same_top1", "js_distance"):
        assert shifted[metric] == original[metric]
    reversed_labels = probe._position(z, (1, 0), _Pieces())
    assert reversed_labels["change"] == -original["change"]
    assert not reversed_labels["both_correct"]


def test_filter_keeps_threshold_ties_but_excludes_top_p_crossing():
    top, kept = probe._filter(np.zeros(65))
    assert top.tolist() == list(range(65))
    assert kept.tolist() == list(range(57))
    top, kept = probe._filter(-np.arange(70, dtype=float))
    assert top.tolist() == list(range(60))
    # Under T=.72 the top token takes ~75%; adding the second exceeds 88%.
    assert kept.tolist() == [0]
    assert probe._filter(np.array([1000.0, -1000.0]))[1].tolist() == [0]


@pytest.fixture
def toy(tmp_path, monkeypatch):
    cases = [
        ("x", "color", "5 6", "7 8 9", "10 11", "10 11 12"),
        ("y", "color", "13", "14", "15 16", "17 18"),
        ("z", "time", "19 20", "21", "22 23 24", "22 25"),
    ]
    keys = ("id", "category", "prompt_a", "prompt_b", "answer_a", "answer_b")
    source = tmp_path / "toy.jsonl"
    source.write_text("".join(json.dumps(dict(zip(keys, row))) + "\n" for row in cases))
    special = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(101)
        net = ManukaV5(
            ModelConfig(80, 16, 3, 4, 2, max_len=32),
            MatchingConfig(layer=1, dimension=8),
            specials=special,
            prompt_rank=4,
            read_rank=4,
        ).eval()
        net.loop_gates.fill_(0.3)
        net.reader.out.weight.normal_(std=0.1)
    cfg = {
        "special_tokens": special,
        "model_type": "manuka_v5",
        "max_len": net.max_len,
        "loop": {"start": 2, "end": 3, "passes": 2},
        "tokenizer_model": "toy.model",
        "training": {"model_sha256": "synthetic"},
    }
    model = tmp_path / "toy"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(cfg))
    (model / "toy.model").write_bytes(b"synthetic")
    monkeypatch.setattr(probe, "load_model", lambda path, device: (net, cfg))
    monkeypatch.setattr(probe, "checkpoint_tokenizer", lambda *_: _Pieces())
    return model, source, net


@torch.inference_mode()
def test_batched_cli_matches_unpadded_oracle_at_both_positions(toy, tmp_path, monkeypatch):
    model, source, net = toy
    output = tmp_path / "report" / "probe.json"
    argv = ["v5_token_probe", str(model), str(model), "--data", str(source), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [*argv, "--batch-size", "2", "--output", str(output)])
    before = torch.get_float32_matmul_precision()
    probe.main()
    assert torch.get_float32_matmul_precision() == before
    report = json.loads(output.read_text())
    assert not report["retrieval"] and report["data_sha256"] == sha256(source)
    result, duplicate = report["models"]
    assert result == duplicate and result["read_rank"] == 4
    assert result["by_category"]["color"]["cases"] == 2
    assert result["overall"]["shared_first_token"] == 2
    assert result["overall"]["actual_first_tokens"]["tokens"] == 6
    x, y, z = result["rows"]
    assert x["prefix_ids"] == [10, 11] and x["answer_tokens"] == {"a": 3, "b": 4}
    assert x["sep"]["prompt_b"]["first"]["id"] == 10
    assert x["branch"]["prompt_a"]["a"]["id"] == net.eos
    assert x["branch"]["prompt_b"]["b"]["id"] == 12
    assert y["prefix_ids"] == [] and z["prefix_ids"] == [22]
    assert y["branch"]["change"] == y["sep"]["change"]
    for side, prompt in (("prompt_a", [5, 6]), ("prompt_b", [7, 8, 9])):
        for name, prefix in (("sep", []), ("branch", [10, 11])):
            tokens = torch.tensor([[net.bos, *prompt, net.sep, *prefix]])
            logits = net(tokens)[0, -1].double()
            for key, idx in (("a", net.eos), ("b", 12)):
                info = x[name][side][key]
                assert info["logit"] == pytest.approx(float(logits[idx]), abs=2e-6)
                assert info["logp"] == pytest.approx(float(logits.log_softmax(0)[idx]), abs=2e-6)
                assert info["rank"] == int((logits > logits[idx]).sum()) + 1


def test_bad_case_rejected_without_changing_precision(toy):
    model, source, _ = toy
    row = json.loads(source.read_text().splitlines()[0])
    row["answer_b"] = row["answer_a"]
    source.write_text(json.dumps(row))
    before = torch.get_float32_matmul_precision()
    with pytest.raises(ValueError, match="differ"):
        probe.benchmark([model], data=source)
    assert torch.get_float32_matmul_precision() == before


@torch.inference_mode()
def test_all_prefixes_matches_causal_oracle_and_preserves_empty_prefix(toy):
    directory, source, net = toy
    cfg = json.loads((directory / "config.json").read_text())
    cases, _ = probe._read_cases(source)
    inputs = list(probe._inputs(cases, _Pieces(), cfg))
    dense = probe._logits(net, inputs, all_prefixes=True)
    ends = probe._logits(net, inputs)
    assert [x.shape for x in dense] == [(2, 3, 80), (2, 1, 80), (2, 2, 80)]
    for i, item in enumerate(inputs):
        np.testing.assert_allclose(dense[i][:, [0, -1]], ends[i], atol=2e-6)
        for side, prompt in enumerate(item.prompts):
            for t in range(len(item.prefix) + 1):
                x = torch.tensor([prompt + item.prefix[:t]])
                np.testing.assert_allclose(dense[i][side, t], net(x)[0, -1].numpy(), atol=2e-6)


def test_loaded_decoder_measure_ignores_answer_suffix_and_never_mutates_model(toy):
    directory, source, net = toy
    cfg = json.loads((directory / "config.json").read_text())
    cases, _ = probe._read_cases(source)
    snapshot = {name: p.detach().clone() for name, p in net.named_parameters()}
    result = probe.measure(net, _Pieces(), cfg, cases)
    assert result.keys() == {"overall", "by_category", "rows"}
    cases[-1]["answer_b"] = "22 25 26 27"
    extra = probe.measure(net, _Pieces(), cfg, iter(cases))
    assert result["overall"] == extra["overall"]
    assert result["rows"][-1]["branch"] == extra["rows"][-1]["branch"]
    assert not net.training and all(torch.equal(snapshot[k], p) for k, p in net.named_parameters())
    with pytest.raises(ValueError, match="at least one"):
        probe.measure(net, _Pieces(), cfg, [])
    with pytest.raises(ValueError, match="positive"):
        probe.measure(net, _Pieces(), cfg, cases, batch_size=0)
    with pytest.raises(ValueError, match="eval"):
        probe.measure(net.train(), _Pieces(), cfg, cases)
    assert net.training
