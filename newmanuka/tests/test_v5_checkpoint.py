"""Exercise on-disk v4 migration and v5 restoration without production weights."""

import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from manuka.artifacts import save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import sha256
from manuka.v4.model import AdapterConfig, ManukaV4
from manuka.v4.ranking import RankingConfig
from manuka.v5.checkpoint import export_model, load_model, main
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("v4")
    corpus = root / "corpus.txt"
    corpus.write_text("오늘 기분은 어때요?\n조금 나아졌어요.\n", encoding="utf-8")
    base = root / "model"
    base.mkdir()
    sp = train_tokenizer(corpus, base / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 4, 4, 2, max_len=32, dropout=0)),
        "model_type": "manuka_v4",
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
        "matching": asdict(MatchingConfig(layer=1, dimension=8)),
        "adapter": asdict(AdapterConfig(rank=4, residual_scale=0.6)),
        "ranking": asdict(RankingConfig(reverse=0.2, similarity=0.3)),
        "prompt_rank": 4,
        "generation": {"temperature": 0.72, "candidate_count": 4},
        "training": {"phase": "retrieval_posttraining"},
    }
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(91)
        model = ManukaV4.from_config(cfg).eval()
        model.roles.normal_(std=0.1)
        model.adapter.up.weight.normal_(std=0.1)
        model.prompt_attention.out.weight.normal_(std=0.1)
        torch.save(model.state_dict(), base / "model.pt")
    # These auxiliary files belong to v4 and must not follow the new decoder.
    for name in ("dialogue", "memory"):
        path = base / f"{name}.pt"
        torch.save({"model_sha256": sha256(base / "model.pt")}, path)
        cfg[name] = {"artifact_sha256": sha256(path)}
    cfg["dialogue"]["held_out"] = ["topic/a"]
    save_json(base / "config.json", cfg)
    manifest = {"tokenizer_sha256": sha256(base / "tiny.model"), "max_len": cfg["max_len"]}
    save_json(base / "manifest.json", manifest)
    return base, model, cfg


@pytest.mark.parametrize("loop", [LoopConfig(2, 2, 1), LoopConfig(3, 3, 3)])
@torch.no_grad()
def test_upgrade_and_standalone_restore(source, tmp_path, loop):
    base, original, v4_cfg = source
    before = {p.name: sha256(p) for p in base.iterdir()}
    model, cfg = load_model(base, loop=loop, gradient_checkpointing=True)
    assert cfg == v4_cfg
    assert isinstance(model, ManukaV5) and model.gradient_checkpointing
    assert model.loop_config == loop
    x = torch.tensor([[1, 6, 7, 2, 8], [1, 9, 2, 7, 8]])
    expected = original(x)
    torch.testing.assert_close(model.eval()(x), expected, rtol=0, atol=0)
    model.loop_gates.fill_(0.25)
    if loop.passes > 1:
        assert not torch.allclose(model(x), expected)

    output = tmp_path / "v5"
    training = {"phase": "pilot", "pilot": True}
    export_model(model, cfg, base, output, training=training)
    assert {p.name: sha256(p) for p in base.iterdir()} == before
    for name in ("tiny.model", "manifest.json"):
        assert sha256(output / name) == before[name]
    saved = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert saved["model_type"] == "manuka_v5" and saved["loop"] == asdict(loop)
    assert saved["training"]["pilot"] is True
    assert saved["training"]["model_sha256"] == sha256(output / "model.pt")
    for key in ("generation", "matching", "ranking", "adapter", "prompt_rank", "special_tokens"):
        assert saved[key] == v4_cfg[key]
    for name in ("dialogue", "memory"):
        assert name not in saved and not (output / f"{name}.pt").exists()

    restored, _ = load_model(output)
    assert restored.head.weight is restored.tok_emb.weight
    assert restored.loop_config == loop
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(restored.eval()(x), model(x), rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        export_model(model, cfg, base, output, training=training)


@pytest.fixture
def exported(source, tmp_path):
    base, _, _ = source
    model, cfg = load_model(base)
    output = tmp_path / "v5"
    export_model(model, cfg, base, output, training={"phase": "cold", "pilot": True})
    return output


def test_cold_reexport_keeps_original_holdout_without_stale_dialogue(exported, tmp_path):
    restored, cfg = load_model(exported)
    assert "dialogue" not in cfg and cfg["training"]["style_dev_names"] == ["topic/a"]
    cold = tmp_path / "cold"
    saved = export_model(restored, cfg, exported, cold, training={"phase": "cold", "pilot": True})
    assert saved["training"]["style_dev_names"] == ["topic/a"]
    assert "dialogue" not in saved and not (cold / "dialogue.pt").exists()
    conflict = tmp_path / "conflict"
    with pytest.raises(ValueError, match="(?i)holdout"):
        export_model(restored, cfg, exported, conflict, training={"style_dev_names": ["topic/b"]})
    assert not conflict.exists()


@pytest.mark.parametrize(
    "change", ["loop", "ranking", "rope_scale", "span", "weights", "tokenizer", "manifest", "metadata"]
)
def test_reject_corrupt_export(exported, change):
    config = exported / "config.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if change in ("loop", "ranking", "rope_scale"):
        del cfg[change]
    elif change == "span":
        # Shapes and schedule length alone cannot identify the shared blocks.
        cfg["loop"].update(start=3, end=4)
    elif change == "weights":
        with (exported / "model.pt").open("ab") as stream:
            stream.write(b"modified")
    elif change == "tokenizer":
        (exported / "tiny.model").write_bytes(b"modified")
    elif change == "metadata":
        cfg["training"] = None
    else:
        save_json(exported / "manifest.json", {"tokenizer_sha256": "0" * 64, "max_len": cfg["max_len"]})
    save_json(config, cfg)
    with pytest.raises(ValueError):
        load_model(exported)


def test_cannot_reinterpret_a_saved_loop(exported):
    with pytest.raises(ValueError):
        load_model(exported, loop=LoopConfig(3, 4))


@pytest.mark.parametrize("change", ["untied", "nonfinite", "rope", "heads", "role"])
def test_invalid_model_cannot_be_published(source, tmp_path, change):
    base, _, _ = source
    model, cfg = load_model(base)
    if change == "untied":
        model.head.weight = torch.nn.Parameter(model.tok_emb.weight.detach() + 1)
    elif change == "nonfinite":
        with torch.no_grad():
            model.loop_gates[0, 0] = float("nan")
    elif change == "rope":
        cfg["rope_theta"] *= 2
    elif change == "heads":
        cfg["n_heads"] = 2
    else:
        model.sep = model.bos
    output = tmp_path / "v5"
    with pytest.raises(ValueError):
        export_model(model, cfg, base, output, training={"pilot": True})
    assert not (output / "config.json").exists()


def test_source_change_during_tuning_aborts_export(source, tmp_path):
    base, _, _ = source
    local = shutil.copytree(base, tmp_path / "v4")
    model, cfg = load_model(local)
    save_json(local / "config.json", {**cfg, "rope_scale": 2.0})
    with pytest.raises(ValueError, match="configuration"):
        export_model(model, cfg, local, tmp_path / "v5", training={"pilot": True})


def test_bad_run_metadata_leaves_export_retryable(source, tmp_path):
    base, _, _ = source
    model, cfg = load_model(base)
    output = tmp_path / "v5"
    with pytest.raises(TypeError):
        export_model(model, cfg, base, output, training={"device": torch.device("cpu")})
    assert not output.exists() or not any(output.iterdir())
    export_model(model, cfg, base, output, training={"device": "cpu", "pilot": True})
    assert load_model(output)[1]["training"]["device"] == "cpu"


@pytest.mark.parametrize("change", ["bool_id", "invalid_rotation"])
def test_v4_rejects_invalid_decoder_settings(source, tmp_path, change):
    base, _, cfg = source
    local = shutil.copytree(base, tmp_path / "v4")
    if change == "bool_id":
        tokens = {**cfg["special_tokens"], "BOS": True}  # True equals 1 in Python.
        cfg = {**cfg, "special_tokens": tokens}
    else:
        cfg = {**cfg, "rope_theta": 0.0}  # Invalid frequencies despite finite weights.
    save_json(local / "config.json", cfg)
    with pytest.raises(ValueError):
        load_model(local)


def test_relative_paths_and_checkpoint_local_tokenizer(source, tmp_path, monkeypatch):
    base, _, cfg = source
    monkeypatch.chdir(tmp_path)
    local = shutil.copytree(base, Path("v4"))
    output = Path("run 1") / "model"
    model, metadata = load_model(local)
    export_model(model, metadata, local, output, training={"pilot": True})
    restored, _ = load_model(output)
    assert restored.loop_config == model.loop_config
    # Even a tokenizer with the matching digest must travel inside the checkpoint.
    outside = shutil.copyfile(local / "tiny.model", tmp_path / "tiny.model")
    for name in ("../tiny.model", str(outside)):
        save_json(local / "config.json", {**cfg, "tokenizer_model": name})
        with pytest.raises(ValueError):
            load_model(local)


@torch.no_grad()
def test_cli_and_packed_reexport_are_portable(source, tmp_path, monkeypatch):
    base, _, cfg = source
    monkeypatch.chdir(tmp_path)
    local = shutil.copytree(base, Path("v4 source"))
    # Equal Q and KV head counts enable the additional packed Q/K scale path.
    cfg = {**cfg, "n_kv_heads": cfg["n_heads"]}
    save_json(local / "config.json", cfg)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(26)
        original = ManukaV4.from_config(cfg).eval()
        original.blocks[1].attn.k_norm.weight.uniform_(0.5, 1.5)
        torch.save(original.state_dict(), local / "model.pt")
    cold = Path("실험 결과") / "cold"
    monkeypatch.setattr(sys, "argv", ["checkpoint", str(local), str(cold), "--loop", "2", "4", "3"])
    main()
    net, cfg = load_model(cold)
    run = cfg["training"]
    assert run["phase"] == "cold" and run["pilot"] is True
    assert run["base_sha256"] == sha256(local / "model.pt")
    assert net.loop_config == LoopConfig(2, 4, 3)
    net.loop_gates.fill_(0.2)
    tokens = torch.tensor([[1, 6, 7, 2, 9]])
    eager = net(tokens)
    net.enable_fast_inference()
    packed = net(tokens)
    torch.testing.assert_close(packed, eager)
    output = Path("packed")
    export_model(net, cfg, cold, output, training={"pilot": True})
    restored, _ = load_model(output)
    torch.testing.assert_close(restored.state_dict(), net.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(restored(tokens), eager, atol=0, rtol=0)
    restored.enable_fast_inference()
    torch.testing.assert_close(restored(tokens), packed, atol=0, rtol=0)


@pytest.mark.parametrize("change", ["untied", "nonfinite", "missing"])
def test_reject_invalid_v5_state_with_matching_digest(exported, change):
    path = exported / "model.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if change == "untied":
        state["head.weight"] = state["head.weight"] + 1
    elif change == "missing":
        del state["head.weight"]
    else:
        state["loop_gates"].fill_(float("inf"))
    torch.save(state, path)
    config = exported / "config.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    cfg["training"]["model_sha256"] = sha256(path)
    save_json(config, cfg)
    with pytest.raises(RuntimeError if change == "missing" else ValueError):
        load_model(exported)


@pytest.mark.parametrize("change", ["untied", "nonfinite", "missing", "extra"])
def test_reject_invalid_v4_state(source, tmp_path, change):
    base, original, _ = source
    folder = shutil.copytree(base, tmp_path / "v4")
    state = original.state_dict()
    if change == "untied":
        state["head.weight"] = state["head.weight"] + 1
    elif change == "nonfinite":
        state["roles"] = torch.full_like(state["roles"], float("nan"))
    elif change == "missing":
        del state["adapter.up.weight"]
    else:
        state["foreign"] = torch.ones(1)
    torch.save(state, folder / "model.pt")
    with pytest.raises((ValueError, RuntimeError)):
        load_model(folder)
