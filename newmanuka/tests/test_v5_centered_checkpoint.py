"""Disambiguate plain and centered readers that have identical state dictionaries."""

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
from manuka.v4.model import ManukaV4
from manuka.v5.centered import CenteredReader
from manuka.v5.checkpoint import export_model, load_model, main


def _config(folder):
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("centered")
    corpus = root / "sentences.txt"
    corpus.write_text("날씨가 어때요?\n오늘은 비가 와요.\n", encoding="utf-8")
    paths = {name: root / name for name in ("v4", "v5", "plain", "centered")}
    v4 = paths["v4"]
    v4.mkdir()
    sp = train_tokenizer(corpus, v4 / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 4, 4, 2, max_len=32, dropout=0)),
        "model_type": "manuka_v4",
        "tokenizer_model": "tiny.model",
        "special_tokens": special_tokens(sp),
        "matching": {"layer": 1, "dimension": 8},
        "adapter": {"rank": 4},
        "prompt_rank": 4,
    }
    save_json(v4 / "config.json", cfg)
    digest = hashlib.sha256((v4 / "tiny.model").read_bytes()).hexdigest()
    save_json(v4 / "manifest.json", {"tokenizer_sha256": digest, "max_len": 32})
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(7)
        original = ManukaV4.from_config(cfg)
        original.roles.normal_(std=0.05)
        original.prompt_attention.out.weight.normal_(std=0.1)
        torch.save(original.state_dict(), v4 / "model.pt")
        model, cfg = load_model(v4)
        model.loop_gates.fill_(0.25)
        export_model(model, cfg, v4, paths["v5"], training={"pilot": True})
        for name in ("plain", "centered"):
            # The two checkpoints deliberately differ only in their reader operation.
            torch.random.default_generator.manual_seed(13)
            model, cfg = load_model(paths["v5"], read_rank=8, centered_read=name == "centered")
            model.reader.out.weight.normal_(std=0.2)
            export_model(model, cfg, paths["v5"], paths[name], training={"pilot": True})
    return paths


@pytest.mark.parametrize("version", ["v4", "v5"])
@torch.no_grad()
def test_upgrade_adds_only_a_neutral_centered_reader(sources, tmp_path, version):
    base = sources[version]
    before, original = load_model(base)
    model, cfg = load_model(base, read_rank=8, centered_read=True)
    assert cfg == original == _config(base)
    assert isinstance(model.reader, CenteredReader) and model.centered_read is True
    prior = {k: v for k, v in model.state_dict().items() if not k.startswith("reader.")}
    torch.testing.assert_close(prior, before.state_dict(), atol=0, rtol=0)
    x = torch.tensor([[1, 7, 9, 2, 5, 6]])
    torch.testing.assert_close(model(x), before(x), atol=0, rtol=0)
    if version == "v4":
        reference = ManukaV4.from_config(cfg).eval()
        reference.load_state_dict(torch.load(base / "model.pt", map_location="cpu", weights_only=True))
        torch.testing.assert_close(model(x), reference(x), atol=0, rtol=0)
    export_model(model, cfg, base, tmp_path, training={"pilot": True})
    assert _config(tmp_path)["centered_read"] is True
    restored, _ = load_model(tmp_path)
    torch.testing.assert_close(restored(x), before(x), atol=0, rtol=0)


@torch.no_grad()
def test_same_tensors_require_different_reader_semantics(sources):
    plain, old = load_model(sources["plain"])
    centered, new = load_model(sources["centered"])
    torch.testing.assert_close(plain.state_dict(), centered.state_dict(), atol=0, rtol=0)
    assert old["training"]["decoder_sha256"] != new["training"]["decoder_sha256"]
    x = torch.tensor([[1, 6, 8, 9, 2, 10]])
    assert not torch.allclose(plain(x), centered(x))


@pytest.mark.parametrize("name", ["plain", "centered"])
def test_existing_mode_is_inherited_and_cannot_be_changed(sources, tmp_path, name):
    base = sources[name]
    centered = name == "centered"
    net, cfg = load_model(base, read_rank=8, centered_read=centered)
    assert net.centered_read is centered
    with pytest.raises(ValueError, match="centered_read"):
        load_model(base, centered_read=not centered)
    export_model(net, cfg, base, tmp_path / "copy", training={"pilot": True})
    saved = _config(tmp_path / "copy")
    assert ("centered_read" in saved) is centered
    assert saved["training"]["decoder_sha256"] == cfg["training"]["decoder_sha256"]
    other, _ = load_model(sources["plain" if centered else "centered"])
    with pytest.raises(ValueError, match="centered_read"):
        export_model(other, cfg, base, tmp_path / "bad", training={})
    net.reader = other.reader
    with pytest.raises(ValueError, match="centered_read"):
        export_model(net, cfg, base, tmp_path / "bad", training={})


@pytest.mark.parametrize("name", ["v5", "plain"])
def test_legacy_digest_and_explicit_false_are_compatible(sources, tmp_path, name):
    shutil.copytree(sources[name], tmp_path, dirs_exist_ok=True)
    cfg = _config(tmp_path)
    assert "centered_read" not in cfg
    # Independent reconstruction of the original v5 digest with and without a reader.
    legacy = {k: v for k, v in cfg.items() if k not in ("tokenizer_model", "training")}
    old = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    assert cfg["training"]["decoder_sha256"] == old
    save_json(tmp_path / "config.json", {**cfg, "centered_read": False})
    assert load_model(tmp_path)[0].centered_read is False


@pytest.mark.parametrize("name", ["plain", "centered"])
def test_swapped_mode_fails_before_weight_loading(sources, tmp_path, monkeypatch, name):
    shutil.copytree(sources[name], tmp_path, dirs_exist_ok=True)
    opposite, _ = load_model(sources["centered" if name == "plain" else "plain"])
    cfg = _config(tmp_path)
    if name == "plain":
        cfg["centered_read"] = True
    else:
        del cfg["centered_read"]
    save_json(tmp_path / "config.json", cfg)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("Loaded unverifiable reader weights"))
    with pytest.raises(ValueError, match="configuration"):
        load_model(tmp_path)
    # A caller supplying a matching live module and the edited config must
    # not be able to re-export the changed operation under a fresh digest.
    with pytest.raises(ValueError, match="configuration"):
        export_model(opposite, cfg, tmp_path, tmp_path / "copy", training={})
    assert not (tmp_path / "copy").exists()


@pytest.mark.parametrize(
    "name,flag", [("v4", True), ("v5", True), ("plain", 0), ("centered", 1), ("v5", None)]
)
def test_migration_cannot_repair_malformed_source_flags(sources, tmp_path, name, flag):
    shutil.copytree(sources[name], tmp_path, dirs_exist_ok=True)
    save_json(tmp_path / "config.json", {**_config(tmp_path), "centered_read": flag})
    with pytest.raises(ValueError, match="centered_read"):
        load_model(tmp_path, read_rank=8, centered_read=True)


@pytest.mark.parametrize("rank,flag", [(0, True), (None, True), (8, 0), (8, 1), (8, "false")])
def test_request_requires_boolean_mode_and_valid_rank(sources, rank, flag):
    with pytest.raises(ValueError, match="centered_read"):
        load_model(sources["v5"], read_rank=rank, centered_read=flag)


def test_cli_inherits_saved_centering_when_flag_is_omitted(sources, tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    args = ["checkpoint", str(sources["v4"]), str(first), "--read-rank", "8", "--centered-read"]
    with torch.random.fork_rng(devices=[]):
        monkeypatch.setattr(sys, "argv", args)
        main()
        monkeypatch.setattr(sys, "argv", ["checkpoint", str(first), str(second)])
        main()
    assert _config(first)["centered_read"] is _config(second)["centered_read"] is True
    assert isinstance(load_model(second)[0].reader, CenteredReader)
