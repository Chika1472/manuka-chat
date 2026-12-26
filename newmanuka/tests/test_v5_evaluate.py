"""Cold v4/v5 comparisons using tiny checkpoints and a dev-only directory."""

import gzip
import json
import shutil
import sys
from dataclasses import asdict

import pytest
import torch

from manuka.artifacts import save_json, write_line
from manuka.config import ModelConfig
from manuka.corpus import SFT_KIND, encode_pairs, special_tokens, train_tokenizer
from manuka.v3.prepare import manifest_id, sha256
from manuka.v4.evaluate import candidate_sets, summarize
from manuka.v4.evaluate import evaluate as evaluate_v4
from manuka.v4.model import ManukaV4
from manuka.v5.checkpoint import export_model, load_model
from manuka.v5.evaluate import _sample, evaluate, main
from manuka.v5.loop import LoopConfig


@pytest.fixture
def dev(tmp_path):
    base, data = tmp_path / "v4", tmp_path / "prepared"
    base.mkdir()
    data.mkdir()
    source = tmp_path / "tiny.txt"
    source.write_text("질문 답변 0123456789\n", encoding="utf-8")
    sp = train_tokenizer(source, base / "tiny", 320)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 3, 4, 2, max_len=64)),
        "model_type": "manuka_v4",
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
        "matching": {"layer": 1, "dimension": 8},
        "adapter": {"rank": 4},
        "ranking": {"character": 1.0},
        "training": {"calibration": {"split": "dev"}},
        "prompt_rank": 4,
    }
    pairs = [
        dict(prompt=f"질문 {i}", response=f"답변 {i}", pair_kind=str(i % 2), kind=SFT_KIND) for i in range(10)
    ]
    rows = [row for _, row in encode_pairs(pairs, sp, cfg["special_tokens"], cfg["max_len"])]
    path = data / "dev.jsonl.gz"
    with gzip.open(path, "wb") as stream:
        for row in rows:
            write_line(stream, row)
    manifest = {
        "tokenizer_sha256": sha256(base / cfg["tokenizer_model"]),
        "max_len": cfg["max_len"],
        "splits": {"dev": {"file_sha256": sha256(path), "pairs": len(rows)}},
    }
    save_json(data / "manifest.json", manifest)
    shutil.copyfile(data / "manifest.json", base / "manifest.json")
    save_json(base / "config.json", cfg)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        torch.save(ManukaV4.from_config(cfg).state_dict(), base / "model.pt")
    return base, data


def _export(base, gate=0.0, passes=2):
    model = base.parent / "v5"
    net, cfg = load_model(base, loop=LoopConfig(2, 3, passes))
    with torch.no_grad():
        net.loop_gates.fill_(gate)
    export_model(net, cfg, base, model, training={"phase": "cold"})
    return model


def test_subset_keeps_whole_contrasts_and_all_known_positives():
    rows = [
        {"input_ids": [1, q, 2, a, 3], "labels": [-100] * 3 + [a, 3], "pair_kind": "x"}
        for q, a in [(5, 9), (5, 10), (6, 11), (7, 12), (8, 13)]
    ]
    full = candidate_sets(rows, {"SEP": 2}, 32, 3, 73)
    subset = _sample(full, 3, 3, 73)
    assert subset["answers"][::3] == subset["prompts"][::3]
    assert _sample(full, 3, 1, 73)["answers"] == subset["answers"][:3]
    assert _sample(full, 3, 50, 73) == full
    for direction, pairs in subset.items():
        assert len(pairs) == 9
        for i in range(0, len(pairs), 3):
            j = full[direction].index(pairs[i])
            assert pairs[i : i + 3] == full[direction][j : j + 3]
            assert set(pairs[i + 1 : i + 3]).isdisjoint(full[direction][::3])


@pytest.mark.parametrize("passes", [1, 2])
def test_cli_zero_gate_matches_v4_on_paired_dev_only(dev, tmp_path, monkeypatch, passes):
    base, data = dev
    if passes == 1:
        base = base.rename(tmp_path / "실험 결과")
    model = _export(base, passes=passes)
    output = tmp_path / "reports" / "dev.json"
    args = [str(model), "--base", str(base), "--data", str(data), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", ["evaluate", *args, "--limit", "3", "--output", str(output)])
    main()
    report = json.loads(output.read_text())
    assert report["split"] == "dev" and not report["memory"]
    assert report["manifest_sha256"] == manifest_id(data)
    assert report["split_sha256"] == sha256(data / "dev.jsonl.gz")
    assert report["tokenizer_sha256"] == sha256(base / "tiny.model")
    assert report["loop"] == {"start": 2, "end": 3, "passes": passes}
    assert report["v4_calibration_split"] == "dev"
    assert report["ranking"]["v4"] == report["ranking"]["v5"]
    assert report["scores"]["v4"] == report["scores"]["v5"]
    assert report["scores"]["v5"]["pairs"] == 3
    assert {"answers_combined", "prompts_combined", "nll", "token_accuracy"} <= report["v5_minus_v4"].keys()
    assert not any(report["v5_minus_v4"].values())
    monkeypatch.setattr(sys, "argv", ["evaluate", *args, "--split", "test"])
    with pytest.raises(SystemExit):
        main()


def test_active_gate_response_only_matches_original_evaluator(dev):
    base, data = dev
    model = _export(base, gate=0.5)
    report = evaluate(model, base, data, device="cpu", choices=1)
    expected = summarize(evaluate_v4(base, data, "dev", "cpu", choices=1, use_memory=False))
    assert report["scores"]["v4"] == expected
    assert report["scores"]["v5"]["nll"] != expected["nll"]
    assert report["v5_minus_v4"]["nll"] == report["scores"]["v5"]["nll"] - expected["nll"]
    assert "answers_combined" not in report["scores"]["v5"]


def test_ranking_settings_are_frozen_and_never_change_raw_likelihood(dev):
    base, data = dev
    model = _export(base, passes=1)
    # Only the ranker's weights change. Both decoders retain the exact same parameters.
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    cfg["ranking"] = {"reverse": 0.0, "similarity": 0.0, "lexical": 4.0}
    save_json(base / "config.json", cfg)
    ranked = evaluate(model, base, data, device="cpu", limit=3)
    raw = evaluate(model, base, data, device="cpu", limit=3, choices=1)
    assert ranked["ranking"]["v4"] != ranked["ranking"]["v5"]
    assert raw["ranking"] == {}
    assert ranked["references_sha256"] == raw["references_sha256"]
    assert ranked["candidates_sha256"] != raw["candidates_sha256"]
    assert ranked["scores"]["v4"]["nll"] == ranked["scores"]["v5"]["nll"]
    assert ranked["scores"]["v4"]["nll"] == pytest.approx(raw["scores"]["v4"]["nll"])


def test_memory_requires_both_and_uses_bound_artifacts(dev):
    base, data = dev
    model = _export(base, passes=1)
    for directory in (base, model):
        state = dict(
            center=torch.zeros(16), projection=torch.eye(16), keys=torch.eye(16), values=torch.arange(16)
        )
        artifact = dict(
            model_sha256=sha256(directory / "model.pt"),
            manifest_sha256=manifest_id(data),
            state=state,
            mixture={"weight": 0.2, "scale": 18.0, "temperature": 1.1},
        )
        if directory == model:
            cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
            artifact["decoder_sha256"] = cfg["training"]["decoder_sha256"]
        torch.save(artifact, directory / "memory.pt")
        if directory == base:
            with pytest.raises(ValueError, match="memory.pt"):
                evaluate(model, base, data, device="cpu", use_memory=True)
    raw = evaluate(model, base, data, device="cpu", limit=1)
    both = evaluate(model, base, data, device="cpu", limit=1, use_memory=True)
    assert both["memory_sha256"]["v5"] == sha256(model / "memory.pt")
    assert both["memory_mixture"]["v5"] == both["memory_mixture"]["v4"] == artifact["mixture"]
    assert not raw["memory_sha256"] and not raw["memory_mixture"]
    assert raw["candidates_sha256"] == both["candidates_sha256"]
    assert raw["scores"]["v5"]["nll"] != both["scores"]["v5"]["nll"]
    assert both["scores"]["v4"] == both["scores"]["v5"]


def test_reject_mixed_manifests_and_invalid_arguments(dev):
    base, data = dev
    model = _export(base)
    for key in ("limit", "batch_size", "choices"):
        with pytest.raises(ValueError, match="positive"):
            evaluate(model, base, data, device="cpu", **{key: 0})
    with pytest.raises(ValueError, match="v4"):
        evaluate(base, model, data, device="cpu")
    save_json(model / "manifest.json", {})
    with pytest.raises(ValueError, match="manifest"):
        evaluate(model, base, data, device="cpu")
