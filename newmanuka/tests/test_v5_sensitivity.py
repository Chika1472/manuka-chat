"""Synthetic CPU cases only. Check the four teacher-forced scores independently."""

import json
import math
import sys
from dataclasses import asdict

import pytest
import torch

from benchmarks.v5_sensitivity import _pairs, _read_cases, _result, _summary, benchmark, main
from manuka.artifacts import save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.prepare import sha256
from manuka.v5.checkpoint import export_model
from manuka.v5.model import ManukaV5


def _case(uid="one", category="quantity"):
    return dict(
        id=uid,
        category=category,
        prompt_a="두 개에 하나 더",
        prompt_b="두 개에서 하나 빼",
        answer_a="세 개예요.",
        answer_b="하나만 남아요.",
    )


@pytest.fixture
def toy(tmp_path):
    cases = [
        _case(),
        dict(_case("two", "color"), prompt_a="파란 눈", prompt_b="흰 눈", answer_a="파랑", answer_b="하양"),
        dict(_case("three"), prompt_a="두 개", prompt_b="한 개", answer_a="둘", answer_b="하나"),
    ]
    data = tmp_path / "cases.jsonl"
    data.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    base = tmp_path / "base"
    base.mkdir()
    sp = train_tokenizer(data, base / "toy", 384)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 3, 4, 2, max_len=64)),
        "model_type": "manuka_v4",
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "toy.model",
        "matching": {"layer": 1, "dimension": 8},
        "adapter": {"rank": 4},
        "prompt_rank": 4,
    }
    save_json(base / "config.json", cfg)
    save_json(base / "manifest.json", {"max_len": 64, "tokenizer_sha256": sha256(base / "toy.model")})
    first, uniform = tmp_path / "first", tmp_path / "uniform"
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(39)
        net = ManukaV5.from_config(cfg).eval()
        net.loop_gates.fill_(0.4)
        export_model(net, cfg, base, first, training={"phase": "cold"})
        tied = ManukaV5.from_config(cfg)
        tied.head.weight.zero_()
        export_model(tied, cfg, base, uniform, training={"phase": "cold"})
    # A lookup of either artifact would fail immediately.
    (first / "memory.pt").write_bytes(b"unused")
    (first / "dialogue.pt").write_bytes(b"unused")
    return data, cases, first, uniform, net, sp, cfg


@torch.inference_mode()
def test_cli_matches_single_sequence_oracle_and_uniform_ties(toy, tmp_path, monkeypatch):
    data, cases, first, uniform, net, sp, cfg = toy
    output = tmp_path / "report" / "sensitivity.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v5_sensitivity",
            str(first),
            str(uniform),
            "--data",
            str(data),
            "--output",
            str(output),
            "--device",
            "cpu",
            "--batch-size",
            "3",
        ],
    )
    before = torch.get_float32_matmul_precision()
    main()
    assert torch.get_float32_matmul_precision() == before
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["data_sha256"] == sha256(data)
    assert report["dtype"] == "float32" and not report["retrieval"]
    result, tied = report["models"]
    assert result["model_sha256"] == sha256(first / "model.pt")
    assert result["config_sha256"] == sha256(first / "config.json")
    assert result["tokenizer_sha256"] == sha256(first / "toy.model")
    assert result["overall"]["cases"] == 3
    assert result["by_category"]["quantity"]["cases"] == 2
    assert result["by_category"]["color"]["questions"]["total"] == 2
    special = cfg["special_tokens"]
    for case, row in zip(cases, result["rows"], strict=True):
        assert row["id"] == case["id"]
        for x in "ab":
            prefix = [special["BOS"], *sp.encode(case["prompt_" + x]), special["SEP"]]
            for y in "ab":
                reply = [*sp.encode(case["answer_" + y]), special["EOS"]]
                tokens = torch.tensor([prefix + reply[:-1]])
                logits = net(tokens)[0, len(prefix) - 1 :].log_softmax(-1)
                expected = logits[torch.arange(len(reply)), reply].mean().item()
                assert row[x + y] == pytest.approx(expected, abs=2e-6)
        assert row["change"] == (row["aa"] - row["ab"]) - (row["ba"] - row["bb"])
    assert tied["overall"]["questions"] == dict(total=6, wins=0, ties=6, losses=0, win_rate=0)
    assert tied["overall"]["zero_changes"] == 3 and tied["overall"]["both_correct"] == 0
    assert tied["rows"][0]["aa"] == pytest.approx(-math.log(sp.get_piece_size()))
    assert tied["rows"][0]["outcome_a"] == tied["rows"][0]["outcome_b"] == "tie"


def test_movement_and_absolute_answer_preference_are_distinct():
    results = [
        _result(_case(), (-1, -2, -2, -1)),  # both correct, change +2
        _result(_case(), (-1, -3, -1, -2)),  # always prefers a, change +1
        _result(_case(), (-1, -1, -1, -2)),  # a tie and a loss, change -1
        _result(_case(), (-2, -1, -2, -1)),  # always prefers b, change 0
    ]
    summary = _summary(results)
    assert results[0]["both_correct"] and not results[1]["both_correct"]
    assert results[1]["outcome_a"] == "win" and results[1]["outcome_b"] == "loss"
    assert summary["questions"] == dict(total=8, wins=4, ties=1, losses=3, win_rate=0.5)
    assert summary["prompt_a"]["ties"] == 1 and summary["prompt_b"]["ties"] == 0
    assert summary["both_correct"] == 1 and summary["both_correct_rate"] == 0.25
    assert summary["positive_changes"] == 2
    assert summary["zero_changes"] == summary["negative_changes"] == 1
    assert summary["mean_change"] == 0.5
    with pytest.raises(FloatingPointError):
        _result(_case(), (-1, float("nan"), -3, -4))


def test_reader_ablation_preserves_trained_source_and_other_parameters(toy, tmp_path):
    data, _, first, _, _, _, _ = toy
    from manuka.v5.checkpoint import load_model

    net, cfg = load_model(first, read_rank=8)
    with torch.no_grad():
        net.reader.out.weight.fill_(0.3)
        net.reader.out.weight[::2].neg_()
    active = tmp_path / "active"
    export_model(net, cfg, first, active, training={"phase": "cold"})
    digest = sha256(active / "model.pt")
    baseline, result = benchmark([first, active], data=data, ablate_reader=True)["models"]
    assert "reader_muted" not in baseline and result["read_rank"] == 8
    assert result["rows"] != result["reader_muted"]["rows"]
    assert result["reader_muted"]["rows"] == baseline["rows"]
    assert sha256(active / "model.pt") == digest


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "{",
        '{"id":"x","id":"x"}',
        "[]",
        "{}",
        json.dumps(dict(_case(), prompt_b=" ")),
        json.dumps(dict(_case(), category=1)),
        json.dumps(dict(_case(), extra="unexpected")),
        json.dumps(_case()) + "\n" + json.dumps(_case(" one ")),
    ],
)
def test_invalid_cases_are_rejected_before_scoring(tmp_path, bad):
    data = tmp_path / "cases.jsonl"
    data.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        _read_cases(data)


def test_encoding_rejects_collisions_and_overflow(toy):
    data, cases, first, _, _, sp, cfg = toy
    for field in ("prompt", "answer"):
        case = dict(cases[0])
        case[field + "_b"] = "  " + case[field + "_a"]
        with pytest.raises(ValueError, match="differ"):
            list(_pairs([case], sp, cfg))
    with pytest.raises(ValueError, match="max_len"):
        list(_pairs(cases, sp, {**cfg, "max_len": 4}))
    with pytest.raises(ValueError, match="batch_size"):
        benchmark([first], data=data, device="cpu", batch_size=0)


def test_cli_keeps_report_separate_from_inputs(tmp_path, monkeypatch):
    model, data = tmp_path / "model", tmp_path / "input.jsonl"
    for target in (model / "config.json", data):
        argv = ["v5_sensitivity", str(model), "--data", str(data), "--output", str(target)]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            main()
