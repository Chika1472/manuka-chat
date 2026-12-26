"""Small CPU continued-pretraining runs, including recovery at the epoch boundary."""

import json
import sys
from dataclasses import asdict, replace

import pytest
import torch

from manuka.artifacts import copy_artifact, save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.data import load_rows
from manuka.engine import Trainer, language_model_loss
from manuka.v3.model import ManukaV3
from manuka.v3.prepare import prepare, sha256
from manuka.v4.data import load_source
from manuka.v4.pretrain import DEFAULT_TRAIN, main, pretrain


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def recipe(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    docs = tmp_path / "documents.jsonl"
    docs.write_text(
        "".join(
            json.dumps({"text": f"산책 기록 {i} 오늘도 강가를 걸었다."}, ensure_ascii=False) + "\n"
            for i in range(40)
        ),
        encoding="utf-8",
    )
    sp = train_tokenizer(docs, base / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 1, 4, 2, max_len=32, dropout=0.1)),
        "model_type": "manuka_v3",
        "matching": {"layer": 1, "dimension": 8},
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
        "generation": {"candidate_count": 4},
    }
    save_json(base / "config.json", cfg)
    torch.manual_seed(27)
    net = ManukaV3.from_config(cfg)
    with torch.no_grad():
        net.roles.normal_(std=0.05)
    torch.save(net.state_dict(), base / "model.pt")
    (base / "memory.pt").write_bytes(b"never reuse the old key vectors")
    pairs = tmp_path / "original.csv"
    pairs.write_text("Q,A,label\n" + "".join(f"강가{i},산책{i},0\n" for i in range(30)), encoding="utf-8")
    prepare(pairs, base, tmp_path / "replay")
    copy_artifact(tmp_path / "replay" / "manifest.json", base)
    settings = replace(
        DEFAULT_TRAIN,
        batch_size=4,
        accum=2,
        epochs=2,
        val_fraction=0.25,
        base_lr=0.002,
        min_lr=0.0002,
        gradient_checkpointing=True,
        loss_chunk_size=17,
    )
    return dict(base=base, source=docs, config=settings, device="cpu")


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_pretrain_export_and_interrupted_resume_match_exactly(recipe, tmp_path, monkeypatch):
    base = recipe["base"]
    original = {p.name: sha256(p) for p in base.iterdir()}
    full, interrupted = tmp_path / "full", tmp_path / "interrupted"
    expected = pretrain(full, **recipe)
    save = Trainer.save_checkpoint

    def interrupt(self, path):
        save(self, path)
        if self.epoch == 2:
            raise InterruptedError("simulated interruption before committing epoch 2")

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            pretrain(interrupted, **recipe)
    assert not (interrupted / "model").exists()
    actual = pretrain(interrupted, **recipe, resume=True)
    assert expected["history"] == actual["history"]
    assert actual["best_epoch"] > 0 and actual["best_val_loss"] == min(
        x["dev_nll"] for x in actual["history"]
    )
    checkpoint = _load(interrupted / "checkpoint-2.pt")
    assert any(k.startswith("mtp_head.") for k in checkpoint["model"])
    for key in ("model", "optimizer", "scheduler", "torch_rng_state"):
        torch.testing.assert_close(checkpoint[key], _load(full / "checkpoint-2.pt")[key], rtol=0, atol=0)

    export = interrupted / "model"
    cfg, _, _ = load_source(export, tmp_path / "replay")
    assert cfg["training"] == actual
    assert cfg["generation"]["candidate_count"] == 4
    assert not (export / "memory.pt").exists()
    assert sha256(export / "model.pt") == actual["model_sha256"]
    for name in ("tiny.model", "manifest.json"):
        assert sha256(export / name) == original[name]
    model = ManukaV3.from_config(cfg).eval()
    weights = _load(export / "model.pt")
    model.load_state_dict(weights, strict=True)
    before = _load(base / "model.pt")
    for key in before:
        if key == "roles" or key.startswith("projection."):
            assert torch.equal(weights[key], before[key])
    assert not torch.equal(weights["tok_emb.weight"], before["tok_emb.weight"])
    assert model.head.weight is model.tok_emb.weight
    assert {p.name: sha256(p) for p in base.iterdir()} == original

    dev = load_rows(
        interrupted / "corpus" / "dev.jsonl.gz",
        "pretrain",
        max_len=cfg["max_len"],
        vocab_size=cfg["vocab_size"],
        pad_id=cfg["special_tokens"]["PAD"],
    )
    with torch.no_grad():
        nll = language_model_loss(model, dev.batch(list(range(len(dev)))))
    assert nll.item() == pytest.approx(actual["best_val_loss"], abs=2e-6)


def test_resume_binds_inputs_splits_checkpoint_and_export(recipe, tmp_path):
    out = tmp_path / "out"
    recipe["config"] = replace(recipe["config"], epochs=1)
    run = pretrain(out, **recipe)
    with pytest.raises(FileExistsError):
        pretrain(out, **recipe)
    for change in ({"config": replace(recipe["config"], accum=1)}, {"mtp_weight": 0}):
        with pytest.raises(ValueError, match="Resume"):
            pretrain(out, resume=True, **{**recipe, **change})
    for file in (
        recipe["source"],
        recipe["base"] / "model.pt",
        recipe["base"] / "config.json",
        recipe["base"] / "manifest.json",
        recipe["base"] / "tiny.model",
        out / "corpus" / "manifest.json",
        out / "corpus" / "train.jsonl.gz",
        out / "corpus" / "dev.jsonl.gz",
        out / "checkpoint-1.pt",
        out / "model" / "model.pt",
    ):
        original = file.read_bytes()
        if file.suffix == ".json":
            save_json(file, {**json.loads(original), "changed": True})
        else:
            file.write_bytes(original + b"changed")
        with pytest.raises(ValueError):
            pretrain(out, resume=True, **recipe)
        file.write_bytes(original)
    assert pretrain(out, resume=True, **recipe) == run


def test_invalid_inputs_do_not_consume_the_run_directory(recipe, tmp_path):
    out = tmp_path / "new"
    weights = recipe["base"] / "model.pt"
    state = _load(weights)
    torch.save({**state, "head.weight": state["head.weight"] + 1}, weights)
    with pytest.raises(ValueError, match="tied"):
        pretrain(out, **recipe)
    torch.save(state, weights)
    # A single document cannot be split into independent train and dev examples.
    source = recipe["source"]
    original = source.read_bytes()
    source.write_bytes(original.splitlines()[0])
    with pytest.raises(ValueError, match="Empty"):
        pretrain(out, **recipe)
    source.write_bytes(original)
    pretrain(out, **recipe)
    assert (out / "model" / "model.pt").is_file()


def test_cli_zero_auxiliary_keeps_baseline_when_dev_regresses(recipe, tmp_path, monkeypatch):
    output = tmp_path / "run"
    scores = iter((2.0, 2.1))
    monkeypatch.setattr(Trainer, "evaluate", lambda self, dev: next(scores))
    argv = [
        "pretrain",
        str(output),
        "--source",
        str(recipe["source"]),
        "--base",
        str(recipe["base"]),
        "--device",
        "cpu",
        "--epochs",
        "3",
        "--batch-size",
        "8",
        "--accum",
        "8",
        "--dev-fraction",
        "0.25",
        "--patience",
        "1",
        "--mtp-weight",
        "0",
        "--gradient-checkpointing",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    main()
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run["best_epoch"] == 0 and len(run["history"]) == 2
    assert sha256(output / "model" / "model.pt") == sha256(recipe["base"] / "model.pt")
    assert not any(key.startswith("mtp_head.") for key in _load(output / "checkpoint-1.pt")["model"])
