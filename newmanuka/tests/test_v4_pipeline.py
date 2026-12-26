"""Exercise v4 adaptation and export entirely on a small, local CPU checkpoint."""

import gzip
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from manuka.artifacts import copy_artifact, save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.evaluate import accuracy, contrasts
from manuka.v3.evaluate import evaluate as evaluate_v3
from manuka.v3.memory import build_memory
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v3.prepare import prepare, sha256
from manuka.v4.evaluate import evaluate
from manuka.v4.memory import load_memory
from manuka.v4.model import ManukaV4, model_from_config
from manuka.v4.scoring import score_pairs
from manuka.v4.train import train


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def v3_source(tmp_path):
    source = tmp_path / "pairs.csv"
    source.write_text(
        "Q,A,label\n" + "".join(f"질문 {i},대답 {i}입니다.,0\n" for i in range(55)),
        encoding="utf-8",
    )
    base, data = tmp_path / "v3", tmp_path / "data"
    base.mkdir()
    sp = train_tokenizer(source, base / "tiny", 512)
    arch = ModelConfig(sp.get_piece_size(), 16, 2, 4, 2, max_len=32, dropout=0)
    cfg = {
        **asdict(arch),
        "model_type": "manuka_v3",
        "matching": asdict(MatchingConfig(layer=1, dimension=16)),
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
    }
    save_json(base / "config.json", cfg)
    torch.manual_seed(17)
    torch.save(ManukaV3.from_config(cfg).state_dict(), base / "model.pt")
    prepare(source, base, data)
    copy_artifact(data / "manifest.json", base)
    # Keep the original manifest, but make it impossible to train or calibrate on test.
    (data / "test.jsonl.gz").unlink()
    build_memory(base, data, dimension=8, device="cpu")
    return base, data


def adapt(output, base, data):
    return train(
        output, base=base, data=data, device="cpu", epochs=2, seed=42, rank=8, batch_size=8, choices=4
    )


def test_v4_export_preserves_decoder_and_scores_dev_in_both_directions(v3_source, tmp_path):
    base, data = v3_source
    original = {p.name: sha256(p) for p in base.iterdir()}
    output = tmp_path / "v4"
    run = adapt(output, base, data)
    with pytest.raises(FileExistsError):
        adapt(output, base, data)
    assert {p.name: sha256(p) for p in base.iterdir()} == original

    cfg = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "manuka_v4" and cfg["adapter"]["rank"] == 8
    assert cfg["training"] == run == json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run["base_sha256"] == original["model.pt"]
    assert run["base_memory_sha256"] == original["memory.pt"]
    assert sha256(output / cfg["tokenizer_model"]) == original["tiny.model"]
    assert [entry["epoch"] for entry in run["history"]] == [0, 1, 2]
    assert run["best_epoch"] == np.argmin([entry["dev_similarity_nll"] for entry in run["history"]])
    model = model_from_config(cfg).eval()
    assert isinstance(model, ManukaV4)
    assert asdict(model.ranking) == cfg["ranking"]
    model.load_state_dict(torch.load(output / "model.pt", map_location="cpu", weights_only=True))
    state = model.state_dict()
    for name, value in torch.load(base / "model.pt", map_location="cpu", weights_only=True).items():
        assert torch.equal(state[name], value), name
    assert run["trainable_parameters"] == sum(p.numel() for p in model.adapter.parameters())
    # Epoch zero is a valid fallback if training fails to improve dev similarity.
    assert bool(model.adapter.up.weight.count_nonzero()) == (run["best_epoch"] > 0)
    memory = load_memory(output, "cpu")
    assert memory is not None
    torch.testing.assert_close(memory.state_dict(), load_memory(base, "cpu").state_dict(), atol=0, rtol=0)

    prior = evaluate_v3(base, data, "dev", "cpu", choices=1, use_memory=False)
    raw = evaluate(output, data, "dev", "cpu", choices=1, use_memory=False)
    np.testing.assert_allclose(raw["loss"], prior["loss"], atol=2e-5)
    scores = evaluate(output, data, "dev", "cpu", choices=4, seed=73)
    assert run["calibration"]["split"] == "dev"
    calibration = run["calibration"]["memory"]
    assert calibration["tokens"] == scores["tokens"].sum()
    assert calibration["nll"] <= calibration["baseline_nll"]
    assert scores["loss"].sum() / calibration["tokens"] == pytest.approx(calibration["nll"], abs=2e-6)
    with gzip.open(data / "dev.jsonl.gz", "rb") as stream:
        rows = list(map(json.loads, stream))
    special = cfg["special_tokens"]
    for direction in ("answers", "prompts"):
        pairs = list(
            contrasts(rows, special["SEP"], 4, 73, model.max_len, vary_answers=direction == "answers")
        )
        direct = score_pairs(model, pairs, special, memory=memory)
        assert np.isfinite(direct["combined"]).all()
        np.testing.assert_array_equal(scores[f"{direction}_combined"], accuracy(direct["combined"], 4))
        np.testing.assert_allclose(scores["loss"], direct["loss"][::4], atol=2e-5)


@pytest.mark.parametrize("field", ["model_sha256", "manifest_sha256"])
def test_v4_rejects_mismatched_source_memory(v3_source, tmp_path, field):
    base, data = v3_source
    path = base / "memory.pt"
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    artifact[field] = "0" * 64
    torch.save(artifact, path)
    output = tmp_path / "v4"
    with pytest.raises(ValueError, match="(?i)memory"):
        adapt(output, base, data)
    assert not (output / "model.pt").exists()


def test_v4_requires_source_memory(v3_source, tmp_path):
    base, data = v3_source
    (base / "memory.pt").unlink()
    with pytest.raises(FileNotFoundError, match="memory"):
        adapt(tmp_path / "v4", base, data)
