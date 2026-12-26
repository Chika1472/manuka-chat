"""Exercise the loop comparison on a tiny CPU decoder with real split manifests."""

import gzip
import json
import sys
from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

from benchmarks import v5_loop
from manuka.artifacts import copy_artifact, save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.prepare import prepare, sha256
from manuka.v4.model import ManukaV4
from manuka.v5.model import ManukaV5


@pytest.fixture
def tiny(tmp_path):
    source = tmp_path / "pairs.csv"
    source.write_text(
        "Q,A,label\n" + "".join(f"질문 {i},대답 {i}{' 그래요' * (i % 3)},0\n" for i in range(50)),
        encoding="utf-8",
    )
    base, data = tmp_path / "v4", tmp_path / "data"
    base.mkdir()
    sp = train_tokenizer(source, base / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 3, 4, 2, max_len=48, dropout=0.2)),
        "model_type": "manuka_v4",
        "matching": {"layer": 1, "dimension": 8},
        "adapter": {"rank": 4},
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
    }
    save_json(base / "config.json", cfg)
    torch.manual_seed(82)
    net = ManukaV4.from_config(cfg).eval()
    torch.save(net.state_dict(), base / "model.pt")
    prepare(source, base, data)
    copy_artifact(data / "manifest.json", base)
    (data / "test.jsonl.gz").unlink()
    return base, data, net


def test_cold_cli_reads_only_dev_and_scores_answer_plus_eos(tiny, capsys, monkeypatch):
    base, data, net = tiny
    base = base.rename(base.parent / "실험 결과")
    (data / "train.jsonl.gz").unlink()
    args = ["v5_loop", "--base", str(base), "--data", str(data), "--dev-pairs", "5", "--batch-size", "3"]
    monkeypatch.setattr(sys, "argv", args)
    v5_loop.main()
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "cold"
    assert report["span"] == [2, 3]
    assert report["train_pairs_per_pilot"] == 0
    total = count = 0
    with gzip.open(data / "dev.jsonl.gz", "rb") as rows, torch.no_grad():
        for row in map(json.loads, rows):
            ids = row["input_ids"]
            start = ids.index(net.sep)
            logits = net(torch.tensor([ids[:-1]]))[0, start:]
            targets = torch.tensor(ids[start + 1 :])
            total += F.cross_entropy(logits, targets, reduction="sum").item()
            count += len(targets)
    assert report["dev_response_tokens"] == count
    assert report["v4"]["dev_nll"] == pytest.approx(total / count, abs=1e-6)
    for run in report["v5"]:
        assert run["steps"] == 0 and run["delta_vs_v4"] == 0
        assert run["cold_max_token_nll_error"] == 0
        assert run["gate_mean_abs_by_repeat"] == [0.0] * (run["passes"] - 1)


def test_pilot_updates_only_repeat_gates_and_is_reproducible(tiny, monkeypatch):
    base, data, _ = tiny
    original = {file: sha256(file) for file in base.parent.glob("*/*") if file.is_file()}
    update = v5_loop._update

    def checked(model, batches, lr):
        frozen = {k: p.detach().clone() for k, p in model.named_parameters() if k != "loop_gates"}
        result = update(model, batches, lr)
        assert not model.training
        assert all(torch.equal(model.get_parameter(k), p) for k, p in frozen.items())
        return result

    monkeypatch.setattr(v5_loop, "_update", checked)
    options = dict(dev_pairs=5, steps=2, batch_size=2, seed=10)
    report = v5_loop.benchmark(base, data, **options)
    assert report == v5_loop.benchmark(base, data, **options)
    assert report["mode"] == "gates_only_pilot"
    assert report["train_pairs_per_pilot"] == 4
    assert [run["executed_blocks"] for run in report["v5"]] == [3, 5, 7]
    for i, run in enumerate(report["v5"]):
        assert run["gate_parameters"] == run["parameters"] - report["v4"]["parameters"] == i * 16
        assert run["cold_dev_nll"] == report["v4"]["dev_nll"]
        assert run["steps"] == (2 if i else 0)
        if i:
            assert min(run["gate_grad_norms"]) > 0
            assert min(run["gate_mean_abs_by_repeat"]) > 0
    assert original == {file: sha256(file) for file in base.parent.glob("*/*") if file.is_file()}


def test_half_rate_controls_first_order_gate_update(tiny):
    base, data, original = tiny
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    train = v5_loop._sample(data / "train.jsonl.gz", cfg, 2, 2, 43, "cpu")

    def first_step(passes, lr):
        loop = {"start": 2, "end": 3, "passes": passes}
        net = ManukaV5.from_config({**cfg, "loop": loop}).eval()
        net.load_v4(original.state_dict())
        (norm,) = v5_loop._update(net, train, lr)
        return norm, net.loop_gates.detach()

    # With zero gates and dropout off, repeat gradients start identical. Half
    # the learning rate matches the sum of the initial per-channel updates.
    norm2, gates2 = first_step(2, 0.001)
    norm3, gates3 = first_step(3, 0.0005)
    assert 0 < norm3 < 1  # No clipping in this fixture.
    assert norm3 == pytest.approx(2**0.5 * norm2)
    torch.testing.assert_close(gates3, gates2.expand_as(gates3) / 2, atol=1e-8, rtol=1e-5)


@pytest.mark.parametrize("passes,packed", [(2, False), (3, True)])
def test_updated_gates_preserve_autoregressive_response_nll(tiny, passes, packed):
    base, data, original = tiny
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    cfg["loop"] = {"start": 2, "end": 3, "passes": passes}
    net = ManukaV5.from_config(cfg).eval()
    net.load_v4(original.state_dict())
    train = v5_loop._sample(data / "train.jsonl.gz", cfg, 4, 2, 81, "cpu")
    dev = v5_loop._sample(data / "dev.jsonl.gz", cfg, 2, 2, 80, "cpu")
    v5_loop._update(net, train, 0.02)
    assert net.loop_gates.detach().abs().sum(dim=1).gt(0).all()
    full = v5_loop._dev_token_nll(net, dev)
    assert not torch.equal(full, v5_loop._dev_token_nll(original, dev))
    if packed:
        net.enable_fast_inference()

    # Prefill through SEP, then feed only the previous gold token. Include the
    # very last EOS loss, even for shorter answers with trailing right padding.
    cached = []
    batch = dev[0]
    with torch.inference_mode():
        for i, row in enumerate(batch.inputs):
            labels = batch.targets[batch.positions // row.numel() == i]
            assert labels[-1] == net.eos
            end = row.tolist().index(net.sep) + 1
            logits, cache = net(row[None, :end], use_cache=True)
            cached.append(F.cross_entropy(logits[:, -1], labels[:1]))
            for j in range(1, len(labels)):
                logits, cache = net(labels[j - 1].view(1, 1), past_kv=cache, use_cache=True)
                cached.append(F.cross_entropy(logits[:, -1], labels[j : j + 1]))
    torch.testing.assert_close(torch.stack(cached).double(), full, atol=2e-6, rtol=0)


def test_opposite_cold_errors_cannot_cancel(tiny, monkeypatch):
    base, data, _ = tiny
    values = iter((torch.tensor([1.0, 2.0]), torch.tensor([2.0, 1.0])))
    monkeypatch.setattr(v5_loop, "_dev_token_nll", lambda *_: next(values))
    with pytest.raises(AssertionError, match="token NLL"):
        v5_loop.benchmark(base, data, dev_pairs=2)


@pytest.mark.parametrize("opts", [{"steps": -1}, {"steps": 9}, {"batch_size": 9}, {"dev_pairs": 65}])
def test_pilot_budget_is_bounded_before_loading(tmp_path, opts):
    with pytest.raises(ValueError, match="Pilot limits"):
        v5_loop.benchmark(tmp_path, **opts)
