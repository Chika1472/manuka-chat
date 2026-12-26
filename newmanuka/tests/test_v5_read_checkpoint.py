"""Upgrade the original v4/v5 formats without weakening their loading checks."""

import hashlib
import json
import shutil
import sys
from dataclasses import asdict

import pytest
import torch

from manuka.artifacts import save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import manifest_id, sha256
from manuka.v4.model import AdapterConfig, ManukaV4
from manuka.v4.ranking import RankingConfig
from manuka.v5.checkpoint import export_model, load_model, main


def _config(folder):
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("reader")
    corpus = root / "corpus.txt"
    corpus.write_text("오늘 점심은 뭘 먹을까요?\n", encoding="utf-8")
    v4, v5 = root / "v4", root / "v5"
    v4.mkdir()
    sp = train_tokenizer(corpus, v4 / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 4, 4, 2, max_len=32, dropout=0)),
        "model_type": "manuka_v4",
        "matching": asdict(MatchingConfig(layer=1, dimension=8)),
        "adapter": asdict(AdapterConfig(rank=4, dropout=0)),
        "ranking": asdict(RankingConfig()),
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
        "prompt_rank": 4,
    }
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(7)
        model = ManukaV4.from_config(cfg)
        model.prompt_attention.out.weight.normal_(std=0.1)
        state = model.state_dict()
    save_json(v4 / "config.json", cfg)
    save_json(v4 / "manifest.json", {"tokenizer_sha256": sha256(v4 / "tiny.model"), "max_len": 32})
    torch.save(state, v4 / "model.pt")

    # Reproduce the pre-reader format independently of the current exporter.
    shutil.copytree(v4, v5)
    torch.save({**state, "loop_gates": torch.linspace(-0.3, 0.3, 16)[None]}, v5 / "model.pt")
    cfg.update(model_type="manuka_v5", loop={"start": 2, "end": 3, "passes": 2})
    decoder = {k: v for k, v in cfg.items() if k != "tokenizer_model"}
    cfg["training"] = {
        "decoder_sha256": hashlib.sha256(json.dumps(decoder, sort_keys=True).encode()).hexdigest(),
        "model_sha256": sha256(v5 / "model.pt"),
        "manifest_sha256": manifest_id(v5),
    }
    save_json(v5 / "config.json", cfg)
    return {"v4": v4, "v5": v5}


@pytest.mark.parametrize("version", ["v4", "v5"])
@torch.no_grad()
def test_new_reader_preserves_logits_and_restores_nonzero_branch(sources, tmp_path, version):
    base = sources[version]
    original, cfg = load_model(base)
    model, source = load_model(base, read_rank=8, gradient_checkpointing=True)
    assert source == cfg == _config(base) and model.gradient_checkpointing
    assert model.read_rank == 8 and model.prompt_rank == 4
    prior = {k: v for k, v in model.state_dict().items() if not k.startswith("reader.")}
    torch.testing.assert_close(prior, original.state_dict(), atol=0, rtol=0)
    x = torch.tensor([[1, 6, 7, 2, 9], [1, 8, 2, 7, 6]])
    baseline = original(x)
    torch.testing.assert_close(model(x), baseline, atol=0, rtol=0)
    model.reader.out.weight.normal_(std=0.2)
    expected = model(x)
    assert not torch.allclose(expected, baseline)

    output = tmp_path / "reader"
    saved = export_model(model, source, base, output, training={"pilot": True})
    assert saved["read_rank"] == 8
    for rank in (None, 8):
        restored, metadata = load_model(output, read_rank=rank)
        assert restored.head.weight is restored.tok_emb.weight
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(restored(x), expected, atol=0, rtol=0)
    copy = tmp_path / "reexport"
    export_model(restored, metadata, output, copy, training={"pilot": True})
    torch.testing.assert_close(load_model(copy)[0](x), expected, atol=0, rtol=0)
    for override in (0, 4, 16):
        with pytest.raises(ValueError, match="read_rank"):
            load_model(copy, read_rank=override)


def test_disabled_reader_keeps_legacy_format(sources, tmp_path):
    base = sources["v5"]
    model, cfg = load_model(base, read_rank=0)
    assert model.reader is None
    saved = export_model(model, cfg, base, tmp_path, training={"pilot": True})
    assert "read_rank" not in saved
    assert saved["training"]["decoder_sha256"] == cfg["training"]["decoder_sha256"]
    save_json(tmp_path / "config.json", {**saved, "read_rank": 0})
    assert load_model(tmp_path)[0].reader is None


@pytest.mark.parametrize("rank", [-4, 1, 6, False, 4.0, "8"])
def test_invalid_read_rank_is_rejected_before_migration(sources, rank):
    with pytest.raises(ValueError, match="read_rank"):
        load_model(sources["v4"], read_rank=rank)


def test_v4_cannot_declare_existing_reader_weights(sources, tmp_path):
    shutil.copytree(sources["v4"], tmp_path, dirs_exist_ok=True)
    cfg = _config(tmp_path)
    save_json(tmp_path / "config.json", {**cfg, "read_rank": 8})
    with pytest.raises(ValueError, match="read_rank"):
        load_model(tmp_path, read_rank=8)
    save_json(tmp_path / "config.json", cfg)
    path = tmp_path / "model.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["reader.out.weight"] = torch.zeros(16, 8)
    torch.save(state, path)
    with pytest.raises(ValueError, match="reader"):
        load_model(tmp_path, read_rank=8)


def test_rank_participates_in_digest_and_export_checks(sources, tmp_path):
    base = sources["v5"]
    model, cfg = load_model(base, read_rank=8)
    saved = export_model(model, cfg, base, tmp_path, training={"pilot": True})
    assert saved["training"]["decoder_sha256"] != cfg["training"]["decoder_sha256"]
    for rank in (0, 4, 12):
        with pytest.raises(ValueError, match="read_rank"):
            export_model(model, {**saved, "read_rank": rank}, tmp_path, tmp_path / "copy", training={})
        save_json(tmp_path / "config.json", {**saved, "read_rank": rank})
        with pytest.raises(ValueError, match="configuration"):
            load_model(tmp_path)
        save_json(tmp_path / "config.json", saved)
    model.reader = None
    with pytest.raises(ValueError, match="read_rank"):
        export_model(model, saved, tmp_path, tmp_path / "copy", training={})


@pytest.mark.parametrize("change", ["digest", "collision", "missing", "extra", "untied", "missing_reader"])
def test_upgrade_never_repairs_other_weights(sources, tmp_path, change):
    base = sources["v5"]
    if change == "missing_reader":
        model, cfg = load_model(base, read_rank=8)
        export_model(model, cfg, base, tmp_path, training={"pilot": True})
    else:
        shutil.copytree(base, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "model.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if change == "collision":
        state["reader.out.weight"] = torch.ones(16, 8)
    elif change == "missing":
        del state["loop_gates"]
    elif change == "missing_reader":
        del state["reader.out.weight"]
    elif change == "extra":
        state["unknown"] = torch.zeros(1)
    elif change == "untied":
        state["head.weight"] = state["head.weight"] + 1
    else:
        state["roles"].add_(1)
    torch.save(state, path)
    if change != "digest":
        cfg = _config(tmp_path)
        cfg["training"]["model_sha256"] = sha256(path)
        save_json(tmp_path / "config.json", cfg)
    with pytest.raises((ValueError, RuntimeError)):
        load_model(tmp_path, read_rank=8)


def test_cli_seeds_only_the_new_weights(sources, tmp_path, monkeypatch):
    def migrate(name, *flags):
        output = tmp_path / name
        args = ["checkpoint", str(sources["v5"]), str(output), "--read-rank", "8", *flags]
        monkeypatch.setattr(sys, "argv", args)
        main()
        return load_model(output)

    with torch.random.fork_rng(devices=[]):
        default, cfg = migrate("default")
        repeat, _ = migrate("repeat", "--seed", "42")
        other, _ = migrate("other", "--seed", "43")
    assert cfg["training"]["seed"] == 42
    torch.testing.assert_close(default.state_dict(), repeat.state_dict(), atol=0, rtol=0)
    assert not torch.equal(default.reader.kv.weight, other.reader.kv.weight)
    assert torch.equal(default.loop_gates, other.loop_gates)
