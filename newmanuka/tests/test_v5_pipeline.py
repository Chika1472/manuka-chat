"""One CPU update on a synthetic v4 decoder, including export and recovery."""

import json
import math
import shutil
import sys
from dataclasses import asdict

import pytest
import torch

from manuka.artifacts import copy_artifact, save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import prepare, sha256
from manuka.v4.dialogues import data_digest, load_dialogues
from manuka.v4.model import AdapterConfig, ManukaV4
from manuka.v4.ranking import RankingConfig
from manuka.v5.checkpoint import load_model
from manuka.v5.loop import LoopConfig
from manuka.v5.memory import load_memory
from manuka.v5.response import load_response
from manuka.v5.train import main, train


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hashes(directory):
    return {p.name: sha256(p) for p in directory.iterdir() if p.is_file()}


@pytest.mark.parametrize(
    ("flags", "steps"),
    [([], 2), (["--mode", "full"], 2), (["--pilot-steps", "1"], 1), (["--full"], 0)],
)
def test_cli_requires_explicit_full_for_unbounded_data(monkeypatch, flags, steps):
    # Unfreezing all layers must not disable the pilot data limit.
    captured = {}
    monkeypatch.setattr("manuka.v5.train.train", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(sys, "argv", ["train", "run", *flags])
    main()
    assert captured["pilot_steps"] == steps
    assert captured["centered_read"] is None and captured["reader_lr"] is None
    assert captured["branch_weight"] == 0.0


@pytest.mark.parametrize("flags", [["--pilot-steps", "0"], ["--full", "--pilot-steps", "1"]])
def test_invalid_cli_cannot_start_training(monkeypatch, flags):
    monkeypatch.setattr("manuka.v5.train.train", lambda **kwargs: pytest.fail("Unexpected training"))
    monkeypatch.setattr(sys, "argv", ["train", "run", *flags])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "options",
    [
        {"rebuild": True},
        {"epochs": 2},
        {"preference_epochs": 2},
        {"batch_size": 65, "accum": 2},
        {"preference_batch_size": 129},
    ],
)
def test_pilot_limits_are_enforced_before_loading_weights(tmp_path, options):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="pilot"):
        train(output, base=tmp_path / "missing", pilot_steps=2, **options)
    assert not output.exists()


@pytest.mark.parametrize("seed", [-1, 2**64, True])
def test_invalid_seed_fails_before_loading_weights(tmp_path, seed):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="(?i)seed"):
        train(output, base=tmp_path / "missing", seed=seed)
    assert not output.exists()


@pytest.fixture
def inputs(tmp_path):
    base, data, dialogues = (tmp_path / name for name in ("v4", "data", "dialogues"))
    base.mkdir()
    dialogues.mkdir()
    records = [
        {
            "intent": f"fruit_{i}",
            "prompts": [f"{fruit} {s}" for s in ("먹자", "줄까", "많아", "살래", "있어", "좋아")],
            "answers": [f"{fruit} {s}" for s in ("맛있죠.", "좋아요.", "먹어요.")],
        }
        for i, fruit in enumerate(("사과", "포도", "딸기"))
    ]
    examples = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    (dialogues / "fruit.jsonl").write_text(examples, encoding="utf-8")
    pairs = "Q,A,label\n" + "".join(f"질문 {i},대답 {i}입니다.,0\n" for i in range(20))
    source = tmp_path / "pairs.csv"
    source.write_text(pairs, encoding="utf-8")
    corpus = tmp_path / "text.txt"
    corpus.write_text(pairs + examples, encoding="utf-8")
    sp = train_tokenizer(corpus, base / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 2, 4, 2, max_len=48, dropout=0)),
        "model_type": "manuka_v4",
        "matching": asdict(MatchingConfig(layer=1, dimension=8)),
        "adapter": asdict(AdapterConfig(rank=4)),
        "ranking": asdict(RankingConfig()),
        "prompt_rank": 8,
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
    }
    save_json(base / "config.json", cfg)
    torch.manual_seed(17)
    torch.save(ManukaV4.from_config(cfg).state_dict(), base / "model.pt")
    prepare(source, base, data)
    copy_artifact(data / "manifest.json", base)
    (data / "test.jsonl.gz").unlink()  # Training must never open the final evaluation split.
    return dict(
        base=base,
        data=data,
        dialogues=dialogues,
        device="cpu",
        epochs=1,
        batch_size=2,
        accum=1,
        pilot_steps=1,
        preferences=None,
    )


def test_korean_paths_and_explicit_default_loop_resume(inputs, tmp_path):
    for name, folder in (("base", "원본 모델"), ("data", "재학습 자료"), ("dialogues", "대화 자료")):
        inputs[name] = shutil.copytree(inputs[name], tmp_path / "입력" / folder)
    output = tmp_path / "학습 결과" / "마누카 5"
    export = train(output, **inputs)
    model, _ = load_model(export)
    assert model.loop_config == LoopConfig(2, 2, 2)
    finished = hashes(export)
    assert train(output, **inputs, loop=LoopConfig(2, 2, 2), resume=True) == export
    with pytest.raises(ValueError):
        train(output, **inputs, loop=LoopConfig(2, 2, 1), resume=True)
    assert hashes(export) == finished


def test_pilot_exports_selected_decoder_and_checks_completed_run(inputs, tmp_path):
    output = tmp_path / "run"
    original = hashes(inputs["base"])
    export = train(output, **inputs)
    assert export == output / "model"
    assert hashes(inputs["base"]) == original
    assert not (export / "memory.pt").exists() and not (export / "dialogue.pt").exists()

    model, cfg = load_model(export, device="cpu")
    assert cfg["model_type"] == "manuka_v5" and cfg["training"]["pilot"] is True
    assert model.effective_depth == 3 and model.prompt_rank == 8
    assert model.head.weight is model.tok_emb.weight
    sft = cfg["training"]["sft"]
    assert [row["epoch"] for row in sft["history"]] == [0, 1]
    assert all(math.isfinite(row["score"]) for row in sft["history"])
    best = min((row for row in sft["history"] if row["eligible"]), key=lambda row: row["score"])
    assert sft["selected"] == best
    last = torch.load(output / "sft" / "last.pt", map_location="cpu", weights_only=True)
    assert last["scheduler"]["last_epoch"] == 1
    assert last["model"]["loop_gates"].count_nonzero() > 0
    initial, _ = load_model(inputs["base"])
    assert torch.equal(last["model"]["tok_emb.weight"], initial.tok_emb.weight)
    selected = last["model"] if best["epoch"] else initial.state_dict()
    torch.testing.assert_close(model.state_dict(), selected, rtol=0, atol=0)

    finished = hashes(export)
    assert read_json(output / "export.json") == finished
    assert train(output, **inputs, resume=True) == export
    with pytest.raises(FileExistsError):
        train(output, **inputs)
    with pytest.raises(ValueError):
        train(output, **inputs, resume=True, seed=13)
    prepared = output / "prepared" / "style_dev.jsonl.gz"
    saved = prepared.read_bytes()
    prepared.write_bytes(saved + b"changed")
    with pytest.raises(ValueError, match="split"):
        train(output, **inputs, resume=True)
    prepared.write_bytes(saved)
    assert hashes(export) == finished
    with (export / "model.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError):
        train(output, **inputs, resume=True)


def resume_after_interruption(output, inputs, monkeypatch):
    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted export")

    with monkeypatch.context() as patch:
        patch.setattr("manuka.v5.train.export_model", interrupt)
        with pytest.raises(RuntimeError, match="interrupted export"):
            train(output, **inputs)
    assert not (output / "model").exists()
    checkpoints = [output / "sft" / "last.pt"]
    if inputs["preferences"]:
        checkpoints.append(output / "preference" / "last.pt")
    before = [sha256(p) for p in checkpoints]
    # The split files are still intact. Silently accepting a different holdout
    # here would change which examples the next stages are allowed to see.
    plan = output / "plan.json"
    original = plan.read_bytes()
    altered = read_json(plan)
    held = altered["prepared"]["style_dev_names"]
    held[0] = "fruit/fruit_1" if held[0] == "fruit/fruit_0" else "fruit/fruit_0"
    save_json(plan, altered)
    with pytest.raises(ValueError, match="held-out"):
        train(output, **inputs, resume=True)
    assert not (output / "model").exists()
    plan.write_bytes(original)
    export = train(output, **inputs, resume=True)
    assert [sha256(p) for p in checkpoints] == before
    return export


def test_resume_after_export_interruption_reuses_the_same_sft_update(inputs, tmp_path, monkeypatch):
    output = tmp_path / "run"
    export = resume_after_interruption(output, inputs, monkeypatch)
    assert read_json(export / "config.json")["training"]["sft"]["history"] == read_json(
        output / "sft" / "history.json"
    )


@pytest.mark.parametrize("mode,rank", [("tail", None), ("read", 16)])
def test_preference_pilot_binds_comparisons_to_the_run(inputs, tmp_path, monkeypatch, mode, rank):
    comparisons = tmp_path / "preferences"
    comparisons.mkdir()
    source = inputs["dialogues"] / "fruit.jsonl"
    fruits = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    # Compare one answer from each intent. The reserved intent must be skipped
    # even if the SFT style split paired that prompt with a different answer.
    records = [
        {
            "prompt": item["prompts"][0],
            "chosen": item["answers"][0],
            "rejected": "아무거나 먹어요.",
            "reason": "제안한 과일을 구분합니다.",
        }
        for item in fruits
    ]
    path = comparisons / "pairs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    inputs.update(preferences=comparisons, mode=mode, read_rank=rank)
    output = tmp_path / "aligned"
    export = resume_after_interruption(output, inputs, monkeypatch)
    training = read_json(export / "config.json")["training"]
    assert training["preferences_sha256"] == data_digest(comparisons)
    assert training["pairs"] == 2
    stage = training["preference"]
    assert [row["epoch"] for row in stage["history"]] == [0, 1]
    assert all(math.isfinite(row["chosen_nll"]) for row in stage["history"])
    assert stage["history"][0]["score"] == pytest.approx(training["sft"]["selected"]["score"])
    assert stage["selected"]["score"] <= stage["history"][0]["score"]
    state = torch.load(output / "preference" / "last.pt", map_location="cpu", weights_only=True)
    assert stage["selected"] == state["history"][state["best"]["epoch"]]
    model, _ = load_model(export)
    if rank:
        assert model.read_rank == training["inputs"]["read_rank"] == rank
        assert set(state["best"]["weights"]) == {
            name for name, _ in model.named_parameters() if name.startswith("reader.")
        }
    for name, weight in state["best"]["weights"].items():
        assert torch.equal(model.get_parameter(name), weight), name
    for row in records:
        row["chosen"], row["rejected"] = row["rejected"], row["chosen"]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    with pytest.raises(ValueError):
        train(output, **inputs, resume=True)


def test_reader_pilot_initialization_and_resume(inputs, tmp_path):
    output = tmp_path / "reader"
    with pytest.raises(ValueError, match="read_rank"):
        train(output, **inputs, mode="read")
    with pytest.raises(ValueError, match="read_rank"):
        train(output, **inputs, read_rank=6)
    assert not output.exists()

    export = train(output, **inputs, read_rank=8)
    with pytest.raises(ValueError, match="unchanged"):
        train(output, **inputs, read_rank=16, resume=True)
    assert train(output, **inputs, read_rank=8, resume=True) == export
    trained, cfg = load_model(export)
    assert trained.read_rank == cfg["read_rank"] == 8
    torch.manual_seed(91)
    copy, _ = load_model(train(tmp_path / "repeat", **inputs, read_rank=8))
    for key, value in trained.state_dict().items():
        assert torch.equal(value, copy.state_dict()[key]), key

    continued = {**inputs, "base": export}
    with pytest.raises(ValueError, match="read_rank"):
        train(tmp_path / "invalid", **continued, read_rank=0)
    inherited = train(tmp_path / "continued", **continued, mode="read")
    assert read_json(inherited / "config.json")["read_rank"] == 8


@pytest.fixture
def switches(tmp_path):
    preferences = tmp_path / "paired"
    preferences.mkdir()
    rows = []
    for i in range(6):
        for a, b in [("빨강", "파랑"), ("파랑", "빨강")]:
            rows.append(
                dict(prompt=f"{i}번 {a} 쓸까?", chosen=f"{a} 써요.", rejected=f"{b} 써요.", reason="색")
            )
    (preferences / "switch.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return preferences


def test_contrast_pilot_subsamples_whole_reversals_and_checks_resume(inputs, tmp_path, monkeypatch, switches):
    inputs.update(preferences=switches, contrast_weight=1.0, read_rank=8, mode="read")
    output = tmp_path / "switch"
    with pytest.raises(ValueError, match="even"):
        train(output, **inputs, preference_batch_size=3)
    export = resume_after_interruption(output, inputs, monkeypatch)
    meta = read_json(export / "config.json")["training"]
    assert meta["pairs"] == 4
    assert meta["preference"]["history"][1]["optimizer_steps"] == 1
    assert meta["inputs"]["objective"]["contrast_weight"] == 1.0
    with pytest.raises(ValueError, match="unchanged"):
        train(output, **{**inputs, "contrast_weight": 0.5}, resume=True)


def test_centered_reader_and_branch_resume(inputs, tmp_path, monkeypatch, switches):
    output = tmp_path / "centered"
    inputs.update(
        preferences=switches,
        mode="read",
        read_rank=16,
        centered_read=True,
        reader_lr=2e-4,
        contrast_weight=1.0,
        branch_weight=0.5,
    )
    export = resume_after_interruption(output, inputs, monkeypatch)
    model, cfg = load_model(export)
    plan = cfg["training"]["inputs"]
    assert cfg["centered_read"] is model.centered_read is plan["centered_read"] is True
    assert cfg["read_rank"] == model.read_rank == 16
    assert plan["reader_lr"] == inputs["reader_lr"] != plan["gate_lr"]
    assert plan["objective"]["branch_weight"] == 0.5
    assert plan["objective"]["contrast_weight"] == 1.0
    sft = torch.load(output / "sft" / "last.pt", map_location="cpu", weights_only=True)
    pref = torch.load(output / "preference" / "last.pt", map_location="cpu", weights_only=True)
    # SFT schedules this separate LR. Preference tuning keeps it fixed.
    assert {g["initial_lr"] for g in sft["optimizer"]["param_groups"]} == {inputs["reader_lr"]}
    assert {g["lr"] for g in pref["optimizer"]["param_groups"]} == {inputs["reader_lr"]}
    assert sft["model"]["reader.out.weight"].count_nonzero() > 0
    assert pref["inputs"]["objective"] == plan["objective"]
    assert pref["history"][-1]["optimizer_steps"] == 1
    initial, _ = load_model(inputs["base"])
    for name, weight in initial.named_parameters():
        assert torch.equal(sft["model"][name], weight), name
        assert torch.equal(model.get_parameter(name), weight), name
    for name, weight in model.reader.named_parameters():
        assert torch.equal(pref["best"]["weights"][f"reader.{name}"], weight), name

    for change in ({"centered_read": False}, {"reader_lr": 3e-4}, {"branch_weight": 0.1}):
        with pytest.raises(ValueError, match="unchanged"):
            train(output, **{**inputs, **change}, resume=True)


def test_incompatible_reader_and_branch_options_fail_before_sft(inputs, tmp_path, monkeypatch, switches):
    monkeypatch.setattr("manuka.v5.train.run_sft", lambda *a, **kw: pytest.fail("Unexpected SFT"))
    inputs.update(preferences=switches, read_rank=16, contrast_weight=1.0)
    invalid = (
        {"centered_read": True, "read_rank": 0},
        {"centered_read": 1},
        {"reader_lr": 1e-4, "read_rank": 0},
        {"reader_lr": 1e-4, "mode": "gates"},
        {"reader_lr": 0.0},
        {"reader_lr": math.nan},
        {"branch_weight": 0.5, "contrast_weight": 0.0},
        {"branch_weight": math.inf},
        {"branch_weight": -0.1},
    )
    for i, options in enumerate(invalid):
        with pytest.raises(ValueError):
            train(tmp_path / f"invalid-{i}", **{**inputs, **options})


def test_centered_reader_cli_and_inheritance(inputs, tmp_path, monkeypatch, switches):
    output = tmp_path / "실험"
    args = ["train", str(output), "--mode", "read", "--device", "cpu", "--pilot-steps", "1"]
    for name in ("base", "data", "dialogues"):
        args.extend((f"--{name}", str(inputs[name])))
    args += [
        "--preferences",
        str(switches),
        "--read-rank",
        "16",
        "--centered-read",
        "--reader-lr",
        "0.0002",
        "--contrast-weight",
        "1",
        "--branch-weight",
        "0.5",
    ]
    monkeypatch.setattr(sys, "argv", args)
    main()
    base = output / "model"
    cfg = read_json(base / "config.json")
    assert cfg["centered_read"] is True and cfg["read_rank"] == 16
    assert cfg["training"]["inputs"]["reader_lr"] == 2e-4
    assert cfg["training"]["inputs"]["objective"]["branch_weight"] == 0.5
    inputs.update(base=base, mode="read")
    with pytest.raises(ValueError, match="centered_read"):
        train(tmp_path / "changed", **inputs, centered_read=False)
    continued = train(tmp_path / "continued", **inputs)
    model, _ = load_model(continued)
    assert model.centered_read and model.read_rank == 16
    assert train(tmp_path / "continued", **inputs, read_rank=16, centered_read=True, resume=True) == continued


def rebuild_cli(output, inputs, monkeypatch):
    args = ["train", str(output), "--full", "--rebuild", "--device", "cpu", "--batch-size", "64"]
    for name in ("base", "data", "dialogues"):
        args.extend((f"--{name}", str(inputs[name])))
    monkeypatch.setattr(sys, "argv", args)
    main()


def test_rebuild_requires_two_training_intents_before_sft(inputs, tmp_path, monkeypatch):
    source = inputs["dialogues"] / "fruit.jsonl"
    records = source.read_text(encoding="utf-8").splitlines(keepends=True)
    source.write_text("".join(records[:2]), encoding="utf-8")
    monkeypatch.setattr("manuka.v5.train.run_sft", lambda *a, **kw: pytest.fail("Unexpected SFT"))
    output = tmp_path / "too-few"
    with pytest.raises(ValueError, match="(?i)intent"):
        rebuild_cli(output, inputs, monkeypatch)
    assert not (output / "model").exists()


def test_one_synthetic_batch_rebuilds_both_retrieval_artifacts(inputs, tmp_path, monkeypatch):
    # Exercise the non-pilot export branch on 16 synthetic replay + 12 style pairs.
    output = tmp_path / "검색 재구축"
    rebuild_cli(output, inputs, monkeypatch)
    export = output / "model"
    model, cfg = load_model(export)
    last = torch.load(output / "sft" / "last.pt", map_location="cpu", weights_only=True)
    assert last["scheduler"]["last_epoch"] == 1
    memory = load_memory(export, "cpu")
    assert memory is not None and memory.weight == cfg["memory"]["mixture"]["weight"]
    assert cfg["memory"]["nll"] <= cfg["memory"]["baseline_nll"]
    head = load_response(export, model)
    held = cfg["training"]["prepared"]["style_dev_names"]
    assert cfg["dialogue"]["held_out"] == held and len(held) == 1
    examples = load_dialogues(inputs["dialogues"], head.tokenizer, model.max_len)
    assert head.answers == [item.answers for item in examples if item.name not in held]
    assert cfg["dialogue"]["data_sha256"] == data_digest(inputs["dialogues"])
