"""Synthetic tokens and tiny CPU decoders only. No training or real checkpoint."""

import json
import sys
from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

from benchmarks import v5_trace
from manuka.config import ModelConfig
from manuka.v5.branch import BranchObjective
from manuka.v5.model import ManukaV5
from manuka.v5.preferences import Preference


class Tokens:
    def encode(self, texts, **kwargs):
        return [list(map(int, text.split())) for text in texts]

    def id_to_piece(self, token):
        return f"piece{token}"


CASES = [
    dict(id="a", category="x", prompt_a="5 6", prompt_b="5 7 6", answer_a="8 9 10 7", answer_b="8 9 11"),
    dict(id="b", category="y", prompt_a="8", prompt_b="9", answer_a="5", answer_b="6"),
    dict(id="c", category="x", prompt_a="9 10 11", prompt_b="5", answer_a="8", answer_b="8 12"),
]


def _model(passes=2, *, heads=True, centered=False):
    cfg = {
        **asdict(ModelConfig(32, 16, 4, 4, 2, max_len=24)),
        "model_type": "manuka_v5",
        "special_tokens": {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4},
        "matching": {"layer": 1, "dimension": 8},
        "loop": {"start": 2, "end": 3, "passes": passes},
        "read_rank": 8 if heads else 0,
        "centered_read": centered,
        "prompt_rank": 4 if heads else 0,
        "tokenizer_model": "tiny.model",
        "training": {"model_sha256": "fixture"},
    }
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(26)
        net = ManukaV5.from_config(cfg).eval()
        net.roles.normal_(std=0.1)
        net.loop_gates.normal_(std=0.4)
        if heads:
            net.reader.out.weight.normal_(std=0.2)
            net.prompt_attention.out.weight.normal_(std=0.2)
    return net, cfg


@pytest.mark.parametrize(
    "passes,heads,centered", [(1, False, False), (2, True, False), (3, False, False), (2, True, True)]
)
@torch.inference_mode()
def test_trace_matches_separate_full_vocab_forwards(passes, heads, centered):
    net, cfg = _model(passes, heads=heads, centered=centered)
    rows = v5_trace._trace_batch(net, cfg, Tokens(), CASES)
    assert [row["shared_prefix_length"] for row in rows] == [2, 0, 1]
    assert [row["target_ids"] for row in rows] == [[10, 11], [5, 6], [3, 12]]
    assert rows[2]["target_pieces"] == ["piece3", "piece12"]
    levels = ["embedding", "block_01_pass_1"]
    for i in range(1, passes + 1):
        levels.extend((f"block_02_pass_{i}", f"block_03_pass_{i}"))
    levels.extend(["reader", "block_04_pass_1", "prompt_attention"] if heads else ["block_04_pass_1"])
    for row, case, shared in zip(rows, CASES, ([8, 9], [], [8]), strict=True):
        assert list(row["layers"]) == levels
        for point, suffix in (("sep", []), ("branch", shared)):
            embedding = row["layers"]["embedding"][point]
            assert embedding["l2"] == 0 and embedding["change"] == 0
            assert embedding["cosine"] == pytest.approx(1)
            logits, vectors = [], []
            for side in ("prompt_a", "prompt_b"):
                x = torch.tensor([[1, *map(int, case[side].split()), 2, *suffix]])
                logits.append(net(x)[0, -1, row["target_ids"]])
                vectors.append(net._decode(x)[0][0, -1])
            actual = row["layers"][levels[-1]][point]
            ma, mb = logits[0][0] - logits[0][1], logits[1][1] - logits[1][0]
            expected = dict(
                margin_a=float(ma),
                margin_b=float(mb),
                change=float(ma + mb),
                l2=float((vectors[0] - vectors[1]).norm()),
                cosine=float(F.cosine_similarity(*vectors, dim=0)),
            )
            assert actual == pytest.approx(expected, abs=2e-6)


def test_swapping_answers_reverses_contrast_without_changing_the_residuals():
    net, cfg = _model()
    case = CASES[0]
    swap = dict(case, answer_a=case["answer_b"], answer_b=case["answer_a"])
    original, swapped = v5_trace._trace_batch(net, cfg, Tokens(), [case, swap])
    for name, layer in original["layers"].items():
        for point, values in layer.items():
            other = swapped["layers"][name][point]
            for key in ("cosine", "l2"):
                assert values[key] == pytest.approx(other[key], abs=1e-6)
            for key in ("margin_a", "margin_b", "change"):
                assert values[key] == pytest.approx(-other[key], abs=1e-6)


@torch.no_grad()
def test_prefix_only_lens_matches_the_teacher_forced_branch_objective():
    net, cfg = _model(centered=True)
    pairs = []
    for case in CASES:
        qa, qb, a, b = (
            tuple(map(int, case[key].split()))
            for key in ("prompt_a", "prompt_b", "answer_a", "answer_b")
        )
        pairs.extend((Preference(qa, a, b), Preference(qb, b, a)))
    _, _, gaps = BranchObjective(chunk_size=3).scores_with_gaps(net, pairs, cfg["special_tokens"])
    rows = v5_trace._trace_batch(net, cfg, Tokens(), CASES)
    for row, (gap_a, gap_b) in zip(rows, gaps.view(-1, 2).tolist(), strict=True):
        branch = row["layers"]["prompt_attention"]["branch"]
        assert branch["margin_a"] == pytest.approx(gap_a, abs=2e-6)
        assert branch["margin_b"] == pytest.approx(gap_b, abs=2e-6)


@torch.inference_mode()
def test_neutral_loop_records_post_gate_and_no_future_answer():
    net, cfg = _model()
    net.loop_gates.zero_()
    seen = []
    with net.tok_emb.register_forward_pre_hook(lambda m, args: seen.extend(args[0].tolist())):
        row = v5_trace._trace_batch(net, cfg, Tokens(), CASES[:1])[0]
    assert seen == [[1, 5, 6, 2, 8, 9, 0], [1, 5, 7, 6, 2, 8, 9]]
    layers = row["layers"]
    assert layers["block_03_pass_1"] == layers["block_03_pass_2"]
    assert layers["reader"] != layers["block_03_pass_2"]
    assert layers["prompt_attention"] != layers["block_04_pass_1"]


def test_cli_group_means_and_hook_cleanup(tmp_path, monkeypatch):
    net, cfg = _model()
    source, data, output = tmp_path / "source", tmp_path / "inputs.jsonl", tmp_path / "report.json"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(cfg))
    (source / "tiny.model").write_bytes(b"synthetic")
    data.write_text("".join(json.dumps(c) + "\n" for c in CASES))
    monkeypatch.setattr(v5_trace, "load_model", lambda *a, **kw: (net, cfg))
    monkeypatch.setattr(v5_trace, "checkpoint_tokenizer", lambda *a: Tokens())
    argv = ["trace", str(source), "--data", str(data), "--batch-size", "2", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    precision = torch.get_float32_matmul_precision()
    v5_trace.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["overall"]["cases"] == 3
    assert report["overall"]["same_length_prompts"] == 1
    assert report["shared_prefix_only"]["cases"] == report["by_category"]["x"]["cases"] == 2
    assert report["by_category"]["y"]["cases"] == 1
    branch = [r["layers"]["reader"]["branch"] for r in report["rows"]]
    summary = report["overall"]["layers"]["reader"]["branch"]
    assert summary["mean_change"] == pytest.approx(sum(r["change"] for r in branch) / 3)
    assert summary["both_preferred"] == sum(r["margin_a"] > 0 and r["margin_b"] > 0 for r in branch)
    assert summary["positive_changes"] == sum(r["change"] > 0 for r in branch)

    def fail(*args, **kwargs):
        raise RuntimeError("stop the trace")

    monkeypatch.setattr(net.blocks[1], "forward", fail)
    with pytest.raises(RuntimeError, match="stop the trace"):
        v5_trace.main()
    assert torch.get_float32_matmul_precision() == precision
    assert all(not m._forward_pre_hooks for m in net.modules())


def test_protect_sources_and_reject_empty_batches(tmp_path, monkeypatch):
    model, data = tmp_path / "source", tmp_path / "cases.jsonl"
    with pytest.raises(ValueError, match="batch_size"):
        v5_trace.benchmark(model, batch_size=0)
    for output in (model / "model.pt", data):
        argv = ["trace", str(model), "--data", str(data), "--output", str(output)]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            v5_trace.main()
