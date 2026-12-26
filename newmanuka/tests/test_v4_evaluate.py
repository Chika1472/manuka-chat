"""Check v4 scoring parity, shared candidates, provenance and paired intervals on CPU."""

import json
import shutil
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from benchmarks.v4 import answer_groups, benchmark, paired_deltas, scores_by_label
from benchmarks.v4 import main as benchmark_main
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.evaluate import evaluate as evaluate_v3
from manuka.v3.prepare import manifest_id, prepare, sha256
from manuka.v4.evaluate import candidate_sets, evaluate, main, summarize
from manuka.v4.model import ManukaV4, model_from_config


@pytest.fixture
def checkpoints(tmp_path):
    base, model, data = (tmp_path / name for name in ("v3", "v4", "data"))
    base.mkdir()
    model.mkdir()
    source = tmp_path / "pairs.csv"
    source.write_text("Q,A,label\n" + "".join(f"Question {i},Answer {i},0\n" for i in range(60)))
    sp = train_tokenizer(source, base / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 1, 4, 2, max_len=48)),
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
        "matching": {"layer": 1, "dimension": 8},
        "model_type": "manuka_v3",
    }
    (base / "config.json").write_text(json.dumps(cfg))
    prepare(source, base, data)
    shutil.copyfile(base / "tiny.model", model / "tiny.model")
    v3 = model_from_config(cfg)
    cfg.update(model_type="manuka_v4", adapter={"rank": 4}, ranking={"lexical": 2.0})
    (model / "config.json").write_text(json.dumps(cfg))
    v4 = model_from_config(cfg)
    v4.load_v3(v3.state_dict())
    state = dict(
        center=torch.zeros(16), projection=torch.eye(16), keys=torch.eye(16), values=torch.arange(16)
    )
    for path, net in ((base, v3), (model, v4)):
        shutil.copyfile(data / "manifest.json", path / "manifest.json")
        torch.save(net.state_dict(), path / "model.pt")
        mixture = {"weight": 0.2, "scale": 18.0}
        if path == model:
            mixture["temperature"] = 1.1
        torch.save(
            dict(
                model_sha256=sha256(path / "model.pt"),
                manifest_sha256=manifest_id(data),
                state=state,
                mixture=mixture,
            ),
            path / "memory.pt",
        )
    return model, base, data


def test_group_order_follows_scored_references_across_categories():
    rows = [
        {"input_ids": [1, q, 2, a, 3], "labels": [-100] * 3 + [a, 3], "pair_kind": kind}
        for q, a, kind in [(5, 9, "b"), (6, 9, "a"), (7, 10, "b"), (8, 11, "a")]
    ]
    candidates = candidate_sets(rows, {"SEP": 2}, 32, 2, 73)
    assert candidates["answers"][::2] == candidates["prompts"][::2]
    assert answer_groups(candidates["answers"], 2).tolist() == [0, 1, 0, 2]
    scores = {
        "tokens": np.array([1, 3, 1, 2]),
        "hits": np.array([1, 2, 0, 1]),
        "loss": np.array([1, 7, 1, 2]),
        "answers_combined": np.array([1, 0.5, 0, 0]),
        "prompts_combined": np.array([0, 1, 1, 1]),
    }
    labels = scores_by_label(rows, {"v4": scores})
    assert labels["b"]["v4"] == {
        "pairs": 2,
        "response_tokens": 4,
        "token_hits": 3,
        "token_accuracy": 0.75,
        "nll": 2,
        "answers_combined": 0.75,
        "answers_hits": 1.5,
        "prompts_combined": 0.5,
        "prompts_hits": 1,
    }
    assert labels["a"]["v4"]["nll"] == 1
    assert labels["a"]["v4"]["prompts_hits"] == 2


def test_paired_intervals_use_both_combined_scores_and_whole_answer_clusters():
    groups = np.array([42, 42, 17])
    base = dict(
        tokens=np.array([1, 1, 2]),
        loss=np.array([1, 2, 3]),
        hits=np.array([0, 1, 1]),
        answers_normalized=np.zeros(3),
        prompts_normalized=np.ones(3),
        answers_combined=np.array([0, 1, 0]),
        prompts_combined=np.array([1, 0.5, 0]),
    )
    model = dict(
        tokens=base["tokens"],
        loss=np.array([2, 1, 1]),
        hits=np.array([1, 0, 1]),
        answers_combined=np.array([1, 0, 1]),
        prompts_combined=base["prompts_combined"],
    )
    report = paired_deltas(base, model, groups)
    assert report["answer_clusters"] == 2
    assert report["nll"] == {"difference": -0.5, "ci95": [-1, 0]}
    assert report["token_accuracy"] == report["prompts"] == {"difference": 0, "ci95": [0, 0]}
    assert report["answers"] == {"difference": 1 / 3, "ci95": [0, 1]}
    with pytest.raises(ValueError, match="references"):
        paired_deltas(base, model, groups[:2])
    with pytest.raises(ValueError, match="references"):
        paired_deltas(base, {**model, "tokens": np.ones(3)}, groups)


def test_paired_cli_matches_v3_and_v4_evaluators(checkpoints, tmp_path, monkeypatch):
    model, base, data = checkpoints
    monkeypatch.setattr(ManukaV4, "enable_fast_inference", lambda _: pytest.fail("Use FP32 evaluation"))
    output = tmp_path / "reports" / "dev.json"
    args = [str(model), "--data", str(data), "--device", "cpu", "--seed", "8", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", ["benchmarks.v4", *args, "--base", str(base)])
    benchmark_main()
    report = json.loads(output.read_text())
    assert report["manifest_sha256"] == manifest_id(data)
    assert report["split_sha256"] == sha256(data / "dev.jsonl.gz")
    for version, directory in (("v3", base), ("v4", model)):
        for field, filename in (("model", "model.pt"), ("config", "config.json"), ("memory", "memory.pt")):
            assert report[f"{field}_sha256"][version] == sha256(directory / filename)
    for suffix in ("", "_memory"):
        v3 = summarize(evaluate_v3(base, data, "dev", "cpu", seed=8, use_memory=bool(suffix)))
        v4 = summarize(evaluate(model, data, "dev", "cpu", seed=8, use_memory=bool(suffix)))
        assert report["scores"]["v3" + suffix] == v3
        assert report["scores"]["v4" + suffix] == v4
        for version in ("v3", "v4"):
            label = report["by_label"]["0"][version + suffix]
            total = report["scores"][version + suffix]
            for key in (
                "pairs",
                "response_tokens",
                "nll",
                "token_accuracy",
                "answers_combined",
                "prompts_combined",
            ):
                assert label[key] == total[key]
        delta = report["paired_v4_minus_v3"]["v4" + suffix]
        for direction in ("answers", "prompts"):
            key = direction + "_combined"
            assert delta[direction]["difference"] == pytest.approx(v4[key] - v3[key])
    monkeypatch.setattr(sys, "argv", ["manuka.v4.evaluate", *args, "--split", "test", "--choices", "1"])
    main()
    nll = json.loads(output.read_text())
    assert nll["split"] == "test" and nll["memory"] and "answers_combined" not in nll


def test_provenance_checked_before_comparison_even_without_memory(checkpoints):
    model, base, data = checkpoints
    report = benchmark(model, base, data, choices=1, device="cpu", use_memory=False)
    assert report["memory_sha256"] == {}
    assert set(report["paired_v4_minus_v3"]["v4"]) == {"answer_clusters", "nll", "token_accuracy"}
    (model / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        evaluate(model, data, "test", "cpu", use_memory=False)
    shutil.copyfile(data / "manifest.json", model / "manifest.json")
    (base / "tiny.model").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Tokenizer"):
        benchmark(model, base, data, device="cpu", use_memory=False)


def test_missing_memory_requires_explicit_raw_comparison(checkpoints):
    model, base, data = checkpoints
    (model / "memory.pt").rename(model / "memory.saved")
    with pytest.raises(ValueError, match="--no-memory"):
        benchmark(model, base, data, device="cpu")
    (base / "memory.pt").rename(base / "memory.saved")
    config = model / "config.json"
    cfg = json.loads(config.read_text())
    cfg["training"] = {"calibration": {"memory": {"weight": 0.2}}}
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="--no-memory"):
        benchmark(model, base, data, device="cpu")
    raw = benchmark(model, base, data, device="cpu", choices=1, use_memory=False)
    assert set(raw["scores"]) == {"v3", "v4"}
    assert "answers_hits" not in raw["by_label"]["0"]["v4"]
