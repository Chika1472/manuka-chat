"""Cold checks on train-only, recurrent token memory and dev calibration."""

import gzip
import json
import shutil
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from manuka.artifacts import save_json, write_line
from manuka.config import ModelConfig
from manuka.corpus import SFT_KIND, special_tokens, train_tokenizer
from manuka.v3.prepare import manifest_id, sha256
from manuka.v4.model import ManukaV4
from manuka.v5.checkpoint import export_model, load_model
from manuka.v5.memory import _verify_live, build_memory, calibrate_memory, load_memory
from manuka.v5.model import ManukaV5


def _row(i):
    prompt = [1, 5 + i] + [98] * ((i * 7) % 9) + [2]
    answer = [100 + i] + [199] * (i % 4) + [3]
    return dict(
        input_ids=prompt + answer, labels=[-100] * len(prompt) + answer, pair_kind="tiny", kind=SFT_KIND
    )


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("recurrent")
    base, data, out = (root / name for name in ("v4", "data", "v5"))
    base.mkdir()
    data.mkdir()
    corpus = root / "corpus.txt"
    corpus.write_text("작은 예시로 메모리를 확인해요.\n", encoding="utf-8")
    sp = train_tokenizer(corpus, base / "tiny", 320)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 4, 4, 2, max_len=32, dropout=0)),
        "model_type": "manuka_v4",
        "matching": {"layer": 1, "dimension": 8},
        "adapter": {"rank": 4},
        "prompt_rank": 4,
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
    }
    save_json(base / "config.json", cfg)
    rows = [_row(i) for i in range(69)]  # Uneven lengths and a partial final batch.
    path = data / "train.jsonl.gz"
    with gzip.open(path, "wb") as stream:
        for row in rows:
            write_line(stream, row)
    train = dict(file_sha256=sha256(path), pairs=len(rows), tokens=sum(len(r["input_ids"]) for r in rows))
    manifest = dict(tokenizer_sha256=sha256(base / "tiny.model"), max_len=32, splits={"train": train})
    for directory in (base, data):
        save_json(directory / "manifest.json", manifest)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(41)
        torch.save(ManukaV4.from_config(cfg).state_dict(), base / "model.pt")
        model, cfg = load_model(base)
        model.loop_gates.fill_(0.65)
        model.prompt_attention.out.weight.normal_(std=0.1)
        export_model(model, cfg, base, out, training={"phase": "cold"})
    return out, data, model.eval(), rows


@pytest.fixture
def folder(source, tmp_path):
    return shutil.copytree(source[0], tmp_path / "v5")


@pytest.mark.parametrize("capacity", [25, 500])
@torch.inference_mode()
def test_sampled_keys_use_looped_states_and_only_response_targets(source, folder, capacity):
    _, data, model, rows = source
    assert load_memory(folder, "cpu") is None
    path = build_memory(folder, data, capacity=capacity, dimension=6, seed=53, device="cpu")
    assert path == folder / "memory.pt"
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert raw["manifest_sha256"] == manifest_id(data)
    assert raw["model_sha256"] == sha256(folder / "model.pt")
    memory = load_memory(folder, "cpu")
    assert not memory.training and memory.keys.dtype == torch.float32
    assert memory.temperature == 1

    # Independently reproduce v4's corpus-order sample and permutation.
    targets = [(i, j - 1, v) for i, r in enumerate(rows) for j, v in enumerate(r["labels"]) if v >= 0]
    rng = np.random.default_rng(53)
    mask = np.zeros(len(targets), dtype=bool)
    mask[rng.choice(len(targets), min(capacity, len(targets)), replace=False)] = True
    chosen = [targets[i] for i in rng.permutation(np.flatnonzero(mask))]
    assert memory.values.tolist() == [v for _, _, v in chosen]
    assert 3 in memory.values
    states = {
        i: model.forward_features(torch.tensor([rows[i]["input_ids"][:-1]]))[0][0]
        for i in {i for i, _, _ in chosen}
    }
    hidden = torch.stack([states[i][pos] for i, pos, _ in chosen])
    torch.testing.assert_close(memory.center, hidden.mean(0))
    expected = F.normalize((hidden - memory.center) @ memory.projection, dim=1)
    torch.testing.assert_close(memory.keys, expected, atol=5e-4, rtol=0)
    with pytest.raises(FileExistsError):
        build_memory(folder, data, device="cpu")


@torch.inference_mode()
def test_dev_calibration_preserves_keys_and_binds_exported_artifact(folder, source):
    _, data, model, _ = source
    path = build_memory(folder, data, capacity=28, dimension=4, device="cpu")
    initial = load_memory(folder, "cpu")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    dev = [_row(i) for i in range(72, 76)]
    report = calibrate_memory(folder, model, dev, cfg["special_tokens"], batch_size=2)
    assert report["artifact_sha256"] == sha256(path)
    assert report["nll"] <= report["baseline_nll"]
    save_json(folder / "config.json", {**cfg, "memory": report})
    memory = load_memory(folder, "cpu")
    torch.testing.assert_close(initial.state_dict(), memory.state_dict(), atol=0, rtol=0)
    losses = []
    for row in dev:
        ids = row["input_ids"]
        start = ids.index(model.sep)
        h = model.forward_features(torch.tensor([ids[:-1]]))[0][0, start:]
        losses.append(memory.stats(h, model.head(h), torch.tensor(ids[start + 1 :]))[0])
    assert report["tokens"] == len(torch.cat(losses))
    assert report["nll"] == pytest.approx(torch.cat(losses).mean().item(), abs=2e-6)
    altered = {**report, "mixture": {**report["mixture"], "temperature": 2.0}}
    save_json(folder / "config.json", {**cfg, "memory": altered})
    with pytest.raises(ValueError, match="mixture"):
        load_memory(folder, "cpu")
    save_json(folder / "config.json", {**cfg, "memory": report})
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="artifact"):
        load_memory(folder, "cpu")
    path.unlink()
    with pytest.raises(ValueError, match="artifact"):
        load_memory(folder, "cpu")


def test_reusing_live_decoder_matches_a_reload_and_rejects_drift(folder, source, tmp_path, monkeypatch):
    _, data, model, _ = source
    folder = folder.rename(tmp_path / "검증 모델")  # Exercise Windows mmap paths as well.
    other = shutil.copytree(folder, tmp_path / "reference")
    options = dict(capacity=17, dimension=6, seed=9, device="cpu")
    build_memory(other, data, **options)
    changed, cfg = load_model(folder)
    with torch.no_grad():
        changed.loop_gates.zero_()

    def unexpected_reload(*args, **kwargs):
        pytest.fail("An in-memory export does not require a second decoder")

    monkeypatch.setattr("manuka.v5.memory.load_model", unexpected_reload)
    with pytest.raises(ValueError, match="weights"):
        build_memory(folder, data, model=changed, **options)
    with pytest.raises(ValueError, match="FP32"):
        build_memory(folder, data, model=changed.half(), **options)
    changed.float()
    assert not (folder / "memory.pt").exists()
    path = build_memory(folder, data, model=model, **options)
    live = load_memory(folder, "cpu")
    reference = load_memory(other, "cpu")
    torch.testing.assert_close(live.state_dict(), reference.state_dict(), atol=0, rtol=0)
    before = sha256(path)
    with pytest.raises(ValueError, match="weights"):
        calibrate_memory(folder, changed, [_row(77)], cfg["special_tokens"])
    assert sha256(path) == before


@pytest.mark.parametrize("centered", [False, True])
def test_memory_checks_reader_semantics_even_when_weights_are_identical(tmp_path, centered):
    cfg = {
        **asdict(ModelConfig(32, 16, 3, 4, 2, max_len=16, dropout=0)),
        "model_type": "manuka_v5",
        "matching": {"layer": 1, "dimension": 8},
        "special_tokens": {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4},
        "loop": {"start": 2, "end": 3, "passes": 2},
        "read_rank": 8,
        "centered_read": centered,
    }
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(12)
        live = ManukaV5.from_config(cfg).eval()
        live.reader.out.weight.normal_(std=0.2)
        other = ManukaV5.from_config({**cfg, "centered_read": not centered}).eval()
        other.load_state_dict(live.state_dict())
        ids = torch.tensor([[1, 7, 8, 2, 9]])
        assert not torch.allclose(live(ids)[:, -1], other(ids)[:, -1])
    torch.save(live.state_dict(), tmp_path / "model.pt")
    _verify_live(tmp_path, cfg, live)
    with pytest.raises(ValueError, match="reader"):
        _verify_live(tmp_path, cfg, other)
    live.reader = other.reader
    with pytest.raises(ValueError, match="reader"):
        _verify_live(tmp_path, cfg, live)


@pytest.mark.parametrize("change", ["loop", "weights", "manifest", "tokenizer", "values", "mixture"])
def test_reject_stale_or_invalid_memory(folder, source, change):
    path = build_memory(folder, source[1], capacity=5, dimension=3, device="cpu")
    if change == "loop":
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        cfg["loop"].update(start=3, end=4)  # Same effective depth, different states.
        save_json(folder / "config.json", cfg)
    elif change == "weights":
        (folder / "model.pt").write_bytes(b"different weights")
    elif change == "manifest":
        save_json(folder / "manifest.json", {})
    elif change == "tokenizer":
        (folder / "tiny.model").write_bytes(b"different tokenizer")
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if change == "values":
            raw["state"]["values"][0] = 10_000
        else:
            raw["mixture"]["temperature"] = float("nan")
        torch.save(raw, path)
    with pytest.raises(ValueError):
        load_memory(folder, "cpu")
