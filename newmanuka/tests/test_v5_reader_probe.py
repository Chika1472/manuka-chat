"""Check reader diagnostics against analytic attention and independent CPU forwards."""

import copy
import json
import math
import sys

import pytest
import torch

from benchmarks import v5_reader_probe as probe
from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.model import ManukaV5

SPECIALS = {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4}
CFG = {"special_tokens": SPECIALS, "max_len": 32}
CASES = [
    dict(id="x", category="edit", prompt_a="a", prompt_b="b", answer_a="x", answer_b="y"),
    dict(id="y", category="insert", prompt_a="c", prompt_b="d", answer_a="z", answer_b="w"),
]


class ToyTokenizer:
    def encode(self, texts, **kwargs):
        ids = {
            "a": [6, 7, 8, 9],
            "b": [6, 12, 8, 11],
            "c": [6],
            "d": [6, 7],
            "x": [14, 15],
            "y": [14, 15, 16],
            "z": [17, 18],
            "w": [19, 18],
        }
        return [ids[t] for t in texts]


def _model(rank, centered=False):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(303)
        net = ManukaV5(
            ModelConfig(32, 64, 4, 4, 2, max_len=32, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
            prompt_rank=8,
            read_rank=rank,
            centered_read=centered,
        ).eval()
        net.loop_gates.normal_(std=0.2)
        net.prompt_attention.out.weight.normal_(std=0.1)
        if rank:
            net.reader.out.weight.normal_(std=0.2)
        return net


@pytest.fixture
def examples():
    return list(probe._examples(CASES, ToyTokenizer(), CFG))


def test_first_differing_answer_can_be_eos_and_unequal_edits_are_aligned(examples):
    first, second = examples
    assert first["targets"] == [3, 16]
    assert first["prompts"][0] == (1, 6, 7, 8, 9, 2, 14, 15)
    assert first["changed"] == ([1, 3], [1, 3])
    assert second["targets"] == [17, 19]
    assert second["prompts"] == ((1, 6, 2), (1, 6, 7, 2))
    assert second["changed"] == ([], [1])
    # Inserting a token must not mark the unchanged suffix as different.
    assert probe._edits((5, 6, 7, 8), (5, 6, 10, 7, 8)) == ([], [2])
    assert probe._edits((5, 6, 10, 7, 8), (5, 6, 7, 8)) == ([2], [])


def test_masked_analytic_heads_exclude_bos_sep_and_answer():
    # Attention odds 1:3 on the two question tokens. Invalid entries would
    # dominate the score if any of the BOS, SEP or answer masks were omitted.
    saved = {
        "valid": torch.tensor([[False, True, True, False, False]]),
        "qg": torch.tensor([[1.0] * 4 + [0.0] * 4]),
        "keys": torch.tensor([1000.0, 0, math.log(3), 1000, 1000]).view(1, 1, 5, 1).expand(1, 4, 5, 1),
        "values": torch.tensor([1000.0, 1, 5, 1000, 1000]).view(1, 1, 5, 1).expand(1, 4, 5, 1),
        "delta": torch.full((1, 4), 2.0),
    }
    p, entropy, n, gate, _, flat, err = probe._diagnostics(saved, torch.eye(4).double())
    side = probe._side(p[0], entropy[0], n[0], [1])
    assert side["mass"] == pytest.approx([0.75] * 4)
    assert side["uniform_mass"] == 0.5
    h = -0.25 * math.log(0.25) - 0.75 * math.log(0.75)
    assert side["entropy_nats"] == pytest.approx([h] * 4)
    assert side["entropy_normalized"] == pytest.approx([h / math.log(2)] * 4)
    assert (gate == 0.5).all() and (flat == 1.5).all() and err < 1e-7


def test_centered_mask_mean_singleton_and_rms_are_reconstructed():
    # With raw values 1 and 5 the centered values are -2 and +2. Unit-RMS
    # attention on opposite keys has expected gated output tanh(score).
    score = 6 / math.sqrt((4 + 1e-6) * (9 + 1e-6))
    expected = math.tanh(score)
    saved = {
        "valid": torch.tensor([[False, True, True], [False, True, False]]),
        "qg": torch.tensor([[2.0] * 4 + [0.0] * 4] * 2),
        "keys": torch.tensor([0.0, -3, 3]).view(1, 1, 3, 1).expand(2, 4, 3, 1),
        "values": torch.tensor([0.0, 1, 5]).view(1, 1, 3, 1).expand(2, 4, 3, 1),
        "delta": torch.tensor([[expected] * 4, [0.5] * 4], dtype=torch.float64),
    }
    p, _, _, _, _, flat, err = probe._diagnostics(saved, torch.eye(4).double(), centered=True)
    assert p[0, 0, 2] == pytest.approx(1 / (1 + math.exp(-2 * score)))
    assert (flat[0] == 0).all() and (flat[1] == 0.5).all()
    assert err < 1e-12


@pytest.mark.parametrize("rank", [16, 64])
@pytest.mark.parametrize("centered", [False, True])
@torch.no_grad()
def test_fork_logits_match_unpadded_model_copies_and_leave_weights_intact(rank, centered, examples):
    net = _model(rank, centered)
    before = copy.deepcopy(net.state_dict())
    result = probe.probe(net, examples)
    torch.testing.assert_close(before, net.state_dict(), atol=0, rtol=0)
    assert result["max_delta_reconstruction_error"] < 2e-6
    assert result["centered_read"] == centered
    if centered:
        assert result["rows"][0]["uniform_differential_rms"] < 1e-12
        assert result["rows"][0]["uniform_margins"] == pytest.approx(
            result["rows"][0]["muted_margins"], abs=2e-6
        )
        assert result["rows"][1]["uniform_differential_rms"] > 0
    assert result["overall"]["attention"]["sides_with_edits"] == 3
    assert result["rows"][1]["a"]["entropy_normalized"] is None
    assert result["rows"][1]["a"]["mass"] == [0] * 4
    assert 0 < result["gates"]["p05"] < result["gates"]["p95"] < 1
    muted, uniform = copy.deepcopy(net), copy.deepcopy(net)
    muted.reader.out.weight.zero_()
    uniform.reader.query_gate.weight[:rank].zero_()
    for e, r in zip(examples, result["rows"], strict=True):
        for name, model in (("on", net), ("muted", muted), ("uniform", uniform)):
            logits = [model(torch.tensor([p]))[0, -1] for p in e["prompts"]]
            a, b = e["targets"]
            margins = [float(logits[0][a] - logits[0][b]), float(logits[1][b] - logits[1][a])]
            assert r[name + "_margins"] == pytest.approx(margins, abs=2e-6)
            assert r[name + "_change"] == pytest.approx(sum(margins), abs=4e-6)
        # Independently capture residuals from unpadded single-example decodes.
        updates = []
        with net.reader.register_forward_hook(lambda m, args, out: updates.append((out[0] - args[0])[0, -1])):
            for p in e["prompts"]:
                net(torch.tensor([p]))
        a, b = updates
        assert r["common_rms"] == pytest.approx(float((a + b).square().mean().sqrt()) / 2, abs=1e-6)
        assert r["differential_rms"] == pytest.approx(float((a - b).square().mean().sqrt()) / 2, abs=1e-6)
        assert r["delta_cosine"] == pytest.approx(float(torch.cosine_similarity(a, b, dim=0)), abs=2e-6)


@torch.no_grad()
def test_uniform_attention_and_zero_delta_are_distinct(examples):
    net = _model(16)
    net.reader.query_gate.weight.zero_()
    active = probe.probe(net, examples)
    attn = active["overall"]["attention"]
    assert attn["entropy_normalized"] == pytest.approx(1)
    assert attn["changed_mass"] == attn["uniform_mass"]
    assert active["gates"]["mean"] == 0.5
    assert active["overall"]["means"]["on_minus_uniform"] == 0
    assert active["overall"]["means"]["differential_rms"] > 0
    net.reader.out.weight.zero_()
    zero = probe.probe(net, examples)
    assert zero["overall"]["means"]["delta_cosine"] is None
    assert zero["overall"]["means"]["difference_energy_fraction"] is None
    assert zero["overall"]["means"]["on_minus_muted"] == 0
    json.dumps(zero, allow_nan=False)


@torch.no_grad()
@pytest.mark.parametrize("centered", [False, True])
def test_split_update_controls_match_independently_aligned_prompts(examples, centered):
    net = _model(16, centered)
    result = probe.probe(net, examples, split_delta=True)
    assert set(result["overall"]["both_correct"]) == {"on", "muted", "uniform", "common", "differential"}
    for e, r in zip(examples, result["rows"], strict=True):
        tokens = [torch.tensor([p]) for p in e["prompts"]]
        steps = e["shared_tokens"] + 1
        updates = []
        with net.reader.out.register_forward_hook(lambda m, args, out: updates.append(out[:, -steps:])):
            for x in tokens:
                net(x)
        a, b = e["targets"]
        common = (updates[0] + updates[1]) / 2
        for key in ("common", "differential"):
            expected = []
            for row, x in enumerate(tokens):

                def insert(module, inputs, output):
                    patch = torch.zeros_like(output)
                    patch[:, -steps:] = common if key == "common" else updates[row] - common
                    return patch

                with net.reader.out.register_forward_hook(insert):
                    z = net(x)[0, -1]
                expected.append(float(z[a] - z[b]) * (1 if row == 0 else -1))
            assert r[key + "_margins"] == pytest.approx(expected, abs=2e-6)
        assert r["on_minus_muted"] == pytest.approx(
            r["common_minus_muted"] + r["differential_minus_muted"] + r["interaction"]
        )


def test_ablation_hooks_clean_up_even_on_failure(examples, monkeypatch):
    net = _model(16)
    original = net.forward_features
    calls = 0

    def fail_uniform(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("Interrupted")
        return original(*args, **kwargs)

    monkeypatch.setattr(net, "forward_features", fail_uniform)
    with pytest.raises(RuntimeError, match="Interrupted"):
        probe.probe(net, examples)
    assert all(not mod._forward_hooks for mod in net.reader.modules())
    with pytest.raises(ValueError, match="reader"):
        probe.probe(_model(0), examples)


def test_cli_compares_models_without_real_weights_or_external_data(tmp_path, monkeypatch):
    cases = tmp_path / "synthetic.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES), encoding="utf-8")
    monkeypatch.setattr(probe, "DEFAULT_DATA", cases)
    monkeypatch.setattr(probe, "checkpoint_tokenizer", lambda path, cfg: ToyTokenizer())
    cfg = dict(CFG, model_type="manuka_v5", training={"model_sha256": "toy"}, tokenizer_model="toy", loop={})
    monkeypatch.setattr(probe, "load_model", lambda path, device: (_model(int(path.name)), cfg))
    folders = [tmp_path / str(rank) for rank in (64, 16)]
    for folder in folders:
        folder.mkdir()
        (folder / "toy").write_bytes(b"same")
        (folder / "config.json").write_text("{}", encoding="utf-8")
    dest = tmp_path / "run" / "probe.json"
    monkeypatch.setattr(
        sys, "argv", ["probe", *map(str, folders), "--device", "cpu", "--split-delta", "--output", str(dest)]
    )
    precision = torch.get_float32_matmul_precision()
    probe.main()
    report = json.loads(dest.read_text(encoding="utf-8"))
    assert [m["read_rank"] for m in report["models"]] == [64, 16]
    assert report["split_delta"]
    assert report["models"][0]["overall"]["pairs"] == 2
    (folders[0] / "toy").write_bytes(b"other")
    with pytest.raises(ValueError, match="same tokenizer"):
        probe.benchmark(folders)
    assert torch.get_float32_matmul_precision() == precision
