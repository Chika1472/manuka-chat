"""Exercise one CPU optimizer update, checkpoint selection and a standalone v4 export."""

import json
import math
from dataclasses import asdict, replace

import pytest
import torch

from manuka.artifacts import copy_artifact, save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.engine import Trainer
from manuka.v3.memory import build_memory
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v3.prepare import prepare, sha256
from manuka.v4.dialogues import data_digest, load_dialogues
from manuka.v4.evaluate import load_model
from manuka.v4.finetune import finetune
from manuka.v4.memory import load_memory
from manuka.v4.model import ManukaV4, model_from_config
from manuka.v4.pretrain import DEFAULT_TRAIN, pretrain
from manuka.v4.response import load_response


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_dialogue_head(export, model, dialogues, held_out):
    head = load_response(export, model)
    examples = load_dialogues(dialogues, head.tokenizer, model.max_len)
    training = [item for item in examples if item.name not in held_out]
    assert len(held_out) == 1 and len(training) == 3
    artifact = load_state(export / "dialogue.pt")
    expected = {head.tokenizer.decode(list(p)) for item in training for p in item.prompts}
    assert set(artifact["texts"]) == expected
    assert head.answers == [item.answers for item in training]
    answer = head.reply(list(training[0].prompts[0]), max_new_tokens=24, seed=42)
    assert answer and tuple(answer) in training[0].answers
    return head


@pytest.fixture
def inputs(tmp_path):
    base, data, dialogues = (tmp_path / name for name in ("v3", "data", "dialogues"))
    base.mkdir()
    dialogues.mkdir()
    records = [
        {
            "intent": f"fruit_{index}",
            "prompts": [f"{fruit} {suffix}" for suffix in ("먹자", "줄까", "많아", "살래", "있어", "좋아")],
            "answers": [f"{fruit} {suffix}" for suffix in ("맛있죠.", "좋아요.", "먹어요.")],
        }
        for index, fruit in enumerate(("사과", "포도", "수박", "딸기"))
    ]
    examples = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    (dialogues / "fruit.jsonl").write_text(examples, encoding="utf-8")
    pairs = "Q,A,label\n" + "".join(f"질문 {i},대답 {i}입니다.,0\n" for i in range(55))
    source = tmp_path / "pairs.csv"
    source.write_text(pairs, encoding="utf-8")
    corpus = tmp_path / "text.txt"
    corpus.write_text(pairs + examples, encoding="utf-8")
    sp = train_tokenizer(corpus, base / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 2, 4, 2, max_len=32, dropout=0)),
        "model_type": "manuka_v3",
        "matching": asdict(MatchingConfig(layer=2, dimension=16)),
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
    }
    save_json(base / "config.json", cfg)
    torch.manual_seed(17)
    torch.save(ManukaV3.from_config(cfg).state_dict(), base / "model.pt")
    prepare(source, base, data)
    copy_artifact(data / "manifest.json", base)
    (data / "test.jsonl.gz").unlink()
    # A deliberately tiny source memory distinguishes a rebuild from a copied artifact.
    build_memory(base, data, capacity=7, dimension=8, device="cpu")
    return dict(base=base, data=data, dialogues=dialogues, epochs=1, adapter_epochs=1, device="cpu")


def test_finetune_exports_the_best_decoder(inputs, tmp_path):
    output = tmp_path / "run"
    base = inputs["base"]
    original = {p.name: sha256(p) for p in base.iterdir()}
    export = finetune(output, **inputs)
    assert export == output / "model"
    assert {p.name: sha256(p) for p in base.iterdir()} == original
    plan = read_json(output / "plan.json")
    assert plan["inputs"]["base_sha256"] == original["model.pt"]
    splits = plan["prepared"]["splits"]
    assert [splits[name]["pairs"] for name in ("train", "dev", "style_dev")] == [61, 6, 6]
    history = read_json(output / "history.json")
    assert [item["epoch"] for item in history] == [0, 1]
    for item in history:
        assert all(math.isfinite(item[k]) for k in ("dev_nll", "style_nll", "score"))
        assert item["score"] == pytest.approx((item["dev_nll"] + item["style_nll"]) / 2)
        assert item["eligible"] == (item["dev_nll"] <= history[0]["dev_nll"] + 0.02)

    last = load_state(output / "last.pt")
    # The original 43 training rows and 18 supplemental rows fit in one 32 x 2 update.
    assert last["epoch"] == last["scheduler"]["last_epoch"] == 1
    assert last["optimizer"]["state"]
    assert last["cuda_rng_state_all"] is None
    initial = load_state(base / "model.pt")
    assert not torch.equal(last["model"]["tok_emb.weight"], initial["tok_emb.weight"])
    for name in ("roles", "projection.1.weight"):
        assert torch.equal(last["model"][name], initial[name])
    best = min((item for item in history if item["eligible"]), key=lambda item: item["score"])
    assert last["best"] == best["score"]
    selected = initial if best["epoch"] == 0 else last["model"]

    cfg = read_json(export / "config.json")
    assert cfg["sft"]["inputs"] == plan["inputs"]
    assert cfg["sft"]["selected"] == best
    model = load_model(export, cfg, "cpu")
    assert isinstance(model, ManukaV4)
    state = model.state_dict()
    for key, tensor in selected.items():
        assert torch.equal(state[key], tensor), key
    assert load_memory(export, "cpu").values.numel() > 7
    assert cfg["training"] == read_json(export / "run.json")
    assert cfg["training"]["training_pairs"] == {"replay": 43, "supplemental": 18 * 3}
    assert cfg["dialogue"]["data_sha256"] == data_digest(inputs["dialogues"])
    assert cfg["dialogue"]["held_out"] == plan["prepared"]["style_dev_names"]
    check_dialogue_head(export, model, inputs["dialogues"], cfg["dialogue"]["held_out"])


@pytest.fixture
def continued_pretraining(inputs, tmp_path):
    source = tmp_path / "documents.jsonl"
    with source.open("w", encoding="utf-8") as stream:
        for i in range(16):
            doc = {"doc_id": f"story-{i}", "text": f"기록 {i}. 달이 뜬 밤."}
            print(json.dumps(doc, ensure_ascii=False), file=stream)
    config = replace(
        DEFAULT_TRAIN,
        epochs=1,
        batch_size=8,
        accum=2,
        val_fraction=0.25,
        gradient_checkpointing=True,
        loss_chunk_size=32,
    )
    run = tmp_path / "pretrain"
    report = pretrain(run, source=source, base=inputs["base"], config=config, mtp_weight=0.1, device="cpu")
    return run, report


def test_pretrain_then_reverse_sft_with_intermediate_intent_features(inputs, tmp_path, continued_pretraining):
    run, report = continued_pretraining
    assert [row["epoch"] for row in report["history"]] == [0, 1]
    checkpoint = load_state(run / "checkpoint-1.pt")
    assert checkpoint["model"]["mtp_head.up.weight"].count_nonzero() > 0
    pretrained = run / "model"
    assert not (pretrained / "memory.pt").exists()
    assert not any(k.startswith("mtp_head.") for k in load_state(pretrained / "model.pt"))

    export = finetune(
        tmp_path / "sft",
        **{**inputs, "base": pretrained},
        gradient_checkpointing=True,
        loss_chunk_size=32,
        reverse_weight=0.2,
        intent_layer=1,
    )
    cfg = read_json(export / "config.json")
    assert cfg["sft"]["source_phase"] == "continued_pretrain"
    assert cfg["sft"]["inputs"]["base_sha256"] == report["model_sha256"]
    assert cfg["sft"]["inputs"]["reverse_weight"] == 0.2
    assert cfg["sft"]["inputs"]["settings"]["gradient_checkpointing"]
    model = load_model(export, cfg, "cpu")
    assert isinstance(model, ManukaV4) and not hasattr(model, "mtp_head")
    assert model.head.weight is model.tok_emb.weight
    assert load_memory(export, "cpu").values.numel() > 7
    head = check_dialogue_head(export, model, inputs["dialogues"], cfg["dialogue"]["held_out"])
    assert cfg["dialogue"]["intermediate_layer"] == 1
    assert head.keys.shape == (18, model.matching.dimension + 2 * cfg["d_model"])


def test_sft_rejects_swapped_pretraining_weights_before_preparation(
    inputs, tmp_path, continued_pretraining, monkeypatch
):
    run, report = continued_pretraining
    pretrained = run / "model"
    # Another valid tied decoder has the same architecture but a different identity.
    torch.manual_seed(83)
    replacement = ManukaV3.from_config(read_json(pretrained / "config.json"))
    torch.save(replacement.state_dict(), pretrained / "model.pt")
    assert sha256(pretrained / "model.pt") != report["model_sha256"]

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("Prepared SFT data before checking the pretraining weights")

    monkeypatch.setattr("manuka.v4.finetune.prepare_sft", unexpected_preparation)
    with pytest.raises(ValueError, match="pretraining"):
        finetune(tmp_path / "sft", **{**inputs, "base": pretrained})


def test_sft_rejects_mismatched_tied_vocabulary_weights(inputs, tmp_path):
    path = inputs["base"] / "model.pt"
    state = load_state(path)
    # Break shared storage first so the input embedding retains its original value.
    state["head.weight"] = state["head.weight"].clone()
    state["head.weight"][0, 0] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="tied"):
        finetune(tmp_path / "sft", **inputs)


@pytest.mark.parametrize(("updated_loss", "selected_epoch"), [(4.9, 1), (5.1, 0)])
def test_prompt_attention_tracks_selected_decoder(
    inputs, tmp_path, monkeypatch, updated_loss, selected_epoch
):
    output = tmp_path / "run"
    validation = iter((5.0, 5.0, updated_loss, updated_loss))
    monkeypatch.setattr(Trainer, "evaluate", lambda trainer, loader: next(validation))
    export = finetune(output, **inputs, prompt_rank=8)
    cfg = read_json(export / "config.json")
    assert cfg["sft"]["selected"]["epoch"] == selected_epoch
    model = load_model(export, cfg, "cpu")
    trained = load_state(output / "last.pt")["model"]
    # The output projection starts at zero. Weight decay alone cannot move it.
    assert trained["prompt_attention.out.weight"].count_nonzero() > 0

    if selected_epoch:
        assert cfg["prompt_rank"] == 8
        assert isinstance(model.prompt_attention, torch.nn.Module)
        selected = load_state(output / "best-1.pt")
        reference = model_from_config({**cfg, "model_type": "manuka_v4_decoder"})
        torch.testing.assert_close(selected, trained, rtol=0, atol=0)
    else:
        assert cfg["prompt_rank"] == 0
        assert model.prompt_attention is None
        selected = load_state(inputs["base"] / "model.pt")
        reference = model_from_config(read_json(inputs["base"] / "config.json"))

    decoder = {k: v for k, v in model.state_dict().items() if not k.startswith("adapter.")}
    torch.testing.assert_close(decoder, selected, rtol=0, atol=0)
    reference.load_state_dict(selected)
    reference.eval()
    # Move SEP between rows so both prefix processing and answer conditioning are exercised.
    tokens = torch.tensor([[1, 7, 8, 2, 9, 10], [1, 9, 2, 7, 8, 10]])
    with torch.inference_mode():
        torch.testing.assert_close(model(tokens), reference(tokens), atol=0, rtol=0)


@pytest.mark.parametrize(("dev_delta", "selected_epoch"), [(0.02, 1), (0.03, 0)])
def test_resume_selects_best_eligible_epoch_after_interruption(
    inputs, tmp_path, monkeypatch, dev_delta, selected_epoch
):
    output = tmp_path / "run"
    # The style improvement wins on the mean, but must not override the dev cap.
    validation = iter((5.0, 5.0, 5.0 + dev_delta, 4.8))

    def interrupt_export(*args, **kwargs):
        raise RuntimeError("interrupted export")

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "evaluate", lambda trainer, loader: next(validation))
        patch.setattr("manuka.v4.finetune.build_memory", interrupt_export)
        with pytest.raises(RuntimeError, match="interrupted export"):
            finetune(output, **inputs)
    assert not (output / "model").exists()
    history = read_json(output / "history.json")
    assert history[1]["score"] < history[0]["score"]
    assert history[0]["eligible"] and history[1]["eligible"] == (selected_epoch == 1)
    checkpoint_hash = sha256(output / "last.pt")
    export = finetune(output, **inputs, resume=True)
    assert read_json(export / "config.json")["sft"]["selected"] == history[selected_epoch]
    assert sha256(output / "last.pt") == checkpoint_hash
    initial = load_state(inputs["base"] / "model.pt")
    selected = load_state(output / "last.pt")["model"] if selected_epoch else initial
    final = load_state(export / "model.pt")
    for key, tensor in selected.items():
        assert torch.equal(final[key], tensor), key


def test_completed_run_rejects_changes_to_settings_data_and_weights(inputs, tmp_path):
    output = tmp_path / "run"
    export = finetune(output, **inputs)
    checkpoint_hash = sha256(output / "last.pt")
    finished = {p.name: sha256(p) for p in export.iterdir()}
    assert read_json(output / "export.json") == finished
    assert finetune(output, **inputs, resume=True) == export
    with pytest.raises(FileExistsError):
        finetune(output, **inputs)
    with pytest.raises(ValueError, match="unchanged"):
        finetune(output, **inputs, resume=True, seed=77)
    path = inputs["dialogues"] / "fruit.jsonl"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace("사과 먹자", "사과 줄래"), encoding="utf-8")
    with pytest.raises(ValueError, match="unchanged"):
        finetune(output, **inputs, resume=True)
    path.write_text(original, encoding="utf-8")
    prepared = output / "prepared" / "train.jsonl.gz"
    original_split = prepared.read_bytes()
    prepared.write_bytes(original_split + b"changed")
    with pytest.raises(ValueError, match="split"):
        finetune(output, **inputs, resume=True)
    prepared.write_bytes(original_split)
    assert {p.name: sha256(p) for p in export.iterdir()} == finished
    weights = export / "model.pt"
    with weights.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="export"):
        finetune(output, **inputs, resume=True)
    weights.unlink()
    with pytest.raises(ValueError, match="export"):
        finetune(output, **inputs, resume=True)
    assert sha256(output / "last.pt") == checkpoint_hash
