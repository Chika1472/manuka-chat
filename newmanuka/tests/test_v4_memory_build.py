"""Rebuild a tiny training-only memory after changing decoder weights."""

import gzip
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.corpus import SFT_KIND
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import manifest_id, sha256
from manuka.v4.memory import build_memory, load_memory
from manuka.v4.model import model_from_config


def checkpoint(tmp_path, kind="manuka_v3"):
    folder, data = tmp_path / "decoder", tmp_path / "data"
    folder.mkdir()
    data.mkdir()
    cfg = {
        **asdict(ModelConfig(192, 16, 1, 4, 2, max_len=32, dropout=0.0)),
        "model_type": kind,
        "matching": asdict(MatchingConfig(layer=1, dimension=8)),
        "special_tokens": {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4},
        "tokenizer_model": "tiny.model",
    }
    if kind == "manuka_v4_decoder":
        cfg["prompt_rank"] = 4
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(52)
        model = model_from_config(cfg).eval()
        if kind == "manuka_v4_decoder":
            # A stale v3 backbone must not produce these same keys.
            model.prompt_attention.out.weight.normal_(std=0.2)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tokenizer = folder / cfg["tokenizer_model"]
    tokenizer.write_bytes(b"tiny tokenizer")

    # A partial final batch, interleaved lengths and several targets per row.
    rows = []
    path = data / "train.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i in range(71):
            prompt = [1, 5 + i] + [80] * ((i * 7) % 16) + [2]
            answer = [100 + i] + [175] * (i % 4) + [3]
            ids, labels = prompt + answer, [-100] * len(prompt) + answer
            rows.append((ids, labels))
            print(json.dumps({"input_ids": ids, "labels": labels, "kind": SFT_KIND}), file=f)
    # No development or test split exists in this fixture.
    manifest = {
        "tokenizer_sha256": sha256(tokenizer),
        "max_len": cfg["max_len"],
        "splits": {"train": {"file_sha256": sha256(path)}},
    }
    for root in (data, folder):
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder, data, model, rows


@pytest.mark.parametrize("kind,capacity", [("manuka_v3", 500), ("manuka_v4_decoder", 23)])
@torch.inference_mode()
def test_rebuild_matches_seeded_v3_targets_and_unpadded_features(tmp_path, monkeypatch, kind, capacity):
    folder, data, model, rows = checkpoint(tmp_path, kind)
    # Independently reproduce v3's sample mask and final permutation.
    targets = [(i, t - 1, v) for i, (_, labels) in enumerate(rows) for t, v in enumerate(labels) if v >= 0]
    rng = np.random.default_rng(304)
    mask = np.zeros(len(targets), dtype=bool)
    mask[rng.choice(len(targets), min(capacity, len(targets)), replace=False)] = True
    chosen = [targets[i] for i in rng.permutation(np.flatnonzero(mask))]
    active = sorted({i for i, _, _ in chosen}, key=lambda i: (len(rows[i][0]), i))
    processed = []
    forward = type(model).forward_features

    def record(self, inputs, *, positions):
        processed.extend((inputs[:, 1] - 5).tolist())
        return forward(self, inputs, positions=positions)

    with monkeypatch.context() as m:
        m.setattr(type(model), "forward_features", record)
        path = build_memory(folder, data, capacity=capacity, dimension=6, seed=304, device="cpu")
    assert processed == active
    assert path == folder / "memory.pt"
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert raw["seed"] == 304 and raw["model_sha256"] == sha256(folder / "model.pt")
    assert raw["manifest_sha256"] == manifest_id(data)
    assert raw["mixture"] == {"scale": 18.0, "weight": 0.28}
    memory = load_memory(folder, "cpu")
    assert memory.values.tolist() == [v for _, _, v in chosen]
    assert 3 in memory.values
    assert memory.keys.shape == (len(chosen), 6)
    states = {i: model.forward_features(torch.tensor([rows[i][0][:-1]]))[0][0] for i in active}
    hidden = torch.stack([states[i][pos] for i, pos, _ in chosen])
    torch.testing.assert_close(memory.center, hidden.mean(0), atol=2e-6, rtol=1e-5)
    expected = F.normalize((hidden - memory.center) @ memory.projection, dim=1)
    torch.testing.assert_close(memory.keys, expected, atol=5e-4, rtol=0)

    with pytest.raises(FileExistsError):
        build_memory(folder, data, device="cpu")
    (folder / "model.pt").write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="weights"):
        load_memory(folder, "cpu")


@pytest.mark.parametrize(
    "file,match",
    [("manifest.json", "training data"), ("tiny.model", "Tokenizer"), ("train.jsonl.gz", "manifest")],
)
def test_rebuild_requires_original_manifest_split_and_tokenizer(tmp_path, file, match):
    folder, data, _, _ = checkpoint(tmp_path)
    root = data if file == "train.jsonl.gz" else folder
    (root / file).write_bytes(b"{}")
    with pytest.raises(ValueError, match=match):
        build_memory(folder, data, device="cpu")
    assert not (folder / "memory.pt").exists()


@pytest.mark.parametrize("options", [{"capacity": 0}, {"dimension": 0}])
def test_rebuild_rejects_nonpositive_sizes(tmp_path, options):
    with pytest.raises(ValueError, match="positive"):
        build_memory(tmp_path, tmp_path, device="cpu", **options)
