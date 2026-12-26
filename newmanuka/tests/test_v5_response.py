"""CPU cold tests for selective Korean response retrieval."""

import json
import shutil

import pytest
import torch

from manuka.artifacts import save_json, write_line
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import sha256
from manuka.v4.intent import score_intents
from manuka.v5 import response
from manuka.v5.lexical import DEFAULT_JAMO_WEIGHT, LexicalIndex
from manuka.v5.model import ManukaV5


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("response-v5")
    source, output = root / "source", root / "model"
    source.mkdir()
    output.mkdir()
    # The final prompt/answer of each training group overlaps the other role
    # of a held-out or replay dev example after normalization.
    rows = [
        {
            "intent": "tea",
            "prompts": [
                "보리차 한 잔",
                "보리차 마실래",
                "보리차 마셔",
                "보리차 줘",
                "보리차요",
                "복사해두세요!",
            ],
            "answers": ["따뜻한 보리차요?", "시원하게 마셔요.", "중요한서류."],
        },
        {
            "intent": "stars",
            "prompts": [
                "밤하늘 별 보자",
                "밤하늘 별 볼래",
                "밤하늘 별빛",
                "밤하늘 별 많아",
                "밤하늘 별 봐",
                "담요주세요!",
            ],
            "answers": ["어떤 별이 보여요?", "별이 참 밝아요.", "얼음컵."],
        },
        {
            "intent": "files",
            "prompts": ["중요한 서류", "문서 복사", "서류 정리", "파일 백업", "문서 백업", "서류 보관"],
            "answers": ["복사해 두세요.", "정리해 볼까요?", "백업했어요?"],
        },
    ]
    corpus = source / "tiny.jsonl"
    with corpus.open("wb") as stream:
        for row in rows:
            write_line(stream, row)
    sp = train_tokenizer(corpus, output / "tiny", 512)
    specials = special_tokens(sp)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(51)
        arch = ModelConfig(sp.get_piece_size(), 16, 3, 4, 2, max_len=64, dropout=0)
        model = ManukaV5(arch, MatchingConfig(layer=2, dimension=8), specials=specials).eval()
        with torch.no_grad():
            model.loop_gates.fill_(0.2)
    torch.save(model.state_dict(), output / "model.pt")
    save_json(output / "manifest.json", {"tokenizer_sha256": sha256(output / "tiny.model")})
    pair = [
        specials["BOS"],
        *sp.encode("얼음 컵"),
        specials["SEP"],
        *sp.encode("담요 주세요."),
        specials["EOS"],
    ]
    dev = [{"input_ids": pair}]
    meta = response.fit_response(
        model, sp, source, output, intermediate_layer=1, held_out=("tiny/files",), dev=dev
    )
    cfg = {
        "model_type": "manuka_v5",
        "tokenizer_model": "tiny.model",
        "special_tokens": specials,
        "dialogue": meta,
        "training": {
            "prepared": {
                "style_dev_names": ["tiny/files"],
                "dialogues_sha256": meta["data_sha256"],
                "response_intents": 2,
                "source_pairs": {"dev": 1},
            }
        },
    }
    save_json(output / "config.json", cfg)
    return output, model, rows, meta


def test_fit_excludes_both_roles_before_calibration_and_loads_selected_kernel(checkpoint):
    output, model, rows, meta = checkpoint
    assert (meta["samples"], meta["classes"], meta["answers"]) == (10, 2, 4)
    state = torch.load(output / "dialogue.pt", map_location="cpu", weights_only=True)
    assert state["held_out"] == meta["held_out"] == ["tiny/files"]
    assert state["texts"] == [p for row in rows[:2] for p in row["prompts"][:-1]]
    assert [t["jamo_weight"] for t in meta["lexical_trials"]] == [0.0, DEFAULT_JAMO_WEIGHT]
    head = response.load_response(output, model)
    assert head.keys.shape == (10, 40)
    assert head.enabled and meta["loo_precision"] >= meta["precision_target"]
    for group, row in zip(head.answers, rows[:2], strict=True):
        assert [head.tokenizer.decode(list(a)) for a in group] == row["answers"][:2]
        query = head.tokenizer.encode(row["prompts"][0])
        answer = head.reply(query, max_new_tokens=32, seed=33)
        assert tuple(answer) in group
        assert head.reply(query, max_new_tokens=32, seed=33) == answer
        assert head.reply(query, max_new_tokens=1, seed=33) is None
    head.enabled = False
    assert head.reply(query, max_new_tokens=32, seed=33) is None


def test_unknown_holdout_fails_closed(checkpoint):
    output, model, _, _ = checkpoint
    sp = response.load_response(output, model).tokenizer
    with pytest.raises(ValueError, match="held-out"):
        response.fit_response(model, sp, output.parent / "source", output, held_out=("tiny/typo",))


def test_korean_checkpoint_and_tokenizer_paths(checkpoint, tmp_path):
    original, model, _, _ = checkpoint
    output = shutil.copytree(original, tmp_path / "실험 결과")
    path = output / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["tokenizer_model"] = "작은 토크나이저.model"
    (output / "tiny.model").rename(output / cfg["tokenizer_model"])
    save_json(path, cfg)
    head = response.load_response(output, model)
    assert head.tokenizer.decode(head.tokenizer.encode("보리차 한 잔")) == "보리차 한 잔"


def test_loaded_classifier_must_obey_training_holdout(checkpoint, tmp_path):
    original, model, _, _ = checkpoint
    output = shutil.copytree(original, tmp_path / "model")
    config = output / "config.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    cfg["training"]["prepared"]["style_dev_names"] = ["tiny/stars"]
    save_json(config, cfg)
    with pytest.raises(ValueError, match="holdout"):
        response.load_response(output, model)


def test_direct_rebuild_preserves_cold_export_reservations(checkpoint, tmp_path):
    original, model, _, _ = checkpoint
    output = shutil.copytree(original, tmp_path / "model")
    source = original.parent / "source"
    sp = response.load_response(output, model).tokenizer
    with pytest.raises(ValueError, match="complete replay dev"):
        response.fit_response(model, sp, source, output)
    path = output / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    del cfg["dialogue"]
    cfg["training"] = {"style_dev_names": ["tiny/files"]}
    save_json(path, cfg)
    meta = response.fit_response(model, sp, source, output)
    assert meta["held_out"] == ["tiny/files"]
    assert (meta["samples"], meta["answers"]) == (11, 5)


def test_jamo_calibration_preserves_abstention_for_unknown_and_ambiguous_queries():
    # Orthogonal semantic keys and distinct syllables offer no off-diagonal
    # evidence. Only the jamo index can learn the two shared onset/vowel pairs.
    texts = list("가각간갈강감도독돈돌동돔")
    keys = torch.eye(len(texts))
    state, report = response._calibrate(keys, texts, torch.arange(len(texts)) // 6)
    assert report["lexical_trials"][0]["loo_accepted"] == 0
    assert report["enabled"] and report["jamo_weight"] == DEFAULT_JAMO_WEIGHT
    index = LexicalIndex(texts, jamo_weight=report["jamo_weight"])
    lexical = torch.stack([index.query(q) for q in ("가", "돌", "별", "각동")])
    labels, accepted = score_intents(state, torch.zeros_like(lexical), lexical)
    assert accepted.tolist() == [True, True, False, False]
    assert labels[:2].tolist() == [0, 1]


@pytest.mark.parametrize(
    "trials,selected,enabled",
    [
        ([(2, 1.0), (4, 0.75)], 0, True),
        ([(2, 1.0), (3, 1.0)], 1, True),
        ([(2, 1.0), (2, 1.0)], 0, True),
        ([(4, 0.75), (4, 0.5)], 0, False),
    ],
)
def test_training_only_selection_prefers_target_then_coverage(monkeypatch, trials, selected, enabled):
    texts = ["안녕", "안뇽", "감사", "고마워"]
    labels = torch.tensor([0, 0, 1, 1])
    candidates = iter(enumerate(trials))

    def fit(semantic, lexical, ids):
        i, (count, precision) = next(candidates)
        index = LexicalIndex(texts, jamo_weight=DEFAULT_JAMO_WEIGHT if i else 0)
        torch.testing.assert_close(lexical, index.gram())
        torch.testing.assert_close(semantic, torch.eye(4))
        assert ids is labels
        return {"trial": i}, dict(
            loo_accuracy=0.75, loo_precision=precision, loo_accepted=count, precision_target=0.9
        )

    monkeypatch.setattr(response, "fit_intents", fit)
    state, report = response._calibrate(torch.eye(4), texts, labels)
    assert state["trial"] == selected and report["enabled"] is enabled
    assert report["jamo_weight"] == (DEFAULT_JAMO_WEIGHT if selected else 0)


@pytest.mark.parametrize(
    "change", ["model.pt", "dialogue.pt", "tiny.model", "jamo", "holdout", "key", "id", "layer", "threshold"]
)
def test_refuse_incompatible_artifacts_even_with_recomputed_hash(checkpoint, tmp_path, change):
    original, model, _, _ = checkpoint
    output = shutil.copytree(original, tmp_path / "model")
    if change.endswith(".pt") or change.endswith(".model"):
        with (output / change).open("ab") as stream:
            stream.write(b"changed")
    else:
        path = output / "dialogue.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if change == "jamo":
            state["jamo_weight"] = 1.0
        elif change == "holdout":
            state["held_out"] = []
        elif change == "key":
            state["keys"][0, 0] = float("nan")
        elif change == "layer":
            state["matching_layer"] = 1
        elif change == "threshold":
            state["classifier"]["min_margin"] = 0
        else:
            state["answers"][0] = ((model.sep,), *state["answers"][0][1:])
        torch.save(state, path)
        cfg = json.loads((output / "config.json").read_text(encoding="utf-8"))
        cfg["dialogue"]["artifact_sha256"] = sha256(path)
        save_json(output / "config.json", cfg)
    with pytest.raises(ValueError, match="[Dd]ialogue"):
        response.load_response(output, model)
