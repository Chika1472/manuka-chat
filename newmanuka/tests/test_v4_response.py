"""CPU checks for intent abstention, answer reranking and the saved dialogue head."""

import json
import random
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manuka.artifacts import save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import sha256
from manuka.v4 import response
from manuka.v4.model import ManukaV4

SPECIAL = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}


@pytest.fixture
def head(monkeypatch):
    model = SimpleNamespace(bos=1, sep=2, max_len=12, tok_emb=SimpleNamespace(num_embeddings=32))
    artifact = {
        "keys": torch.eye(2),
        "texts": ["차 한 잔", "별 보기"],
        "answers": [((7, 8), (9, 10, 11, 12), (13, 14, 15, 16, 17)), ((18, 19),)],
        "classifier": {"alpha": torch.eye(2), "semantic_weight": 1.0, "min_score": 0.6, "min_margin": 0.2},
    }
    monkeypatch.setattr(response, "intent_vectors", lambda *_: torch.tensor([[1.0, 0.0]]))
    return response.ResponseHead(artifact, model, SimpleNamespace(decode=lambda _: "차 한 잔"), SPECIAL)


def test_abstains_before_encoding_empty_or_special_prompts(head, monkeypatch):
    monkeypatch.setattr(response, "intent_vectors", lambda *_: pytest.fail("Encoded invalid prompt"))
    for prompt in [[], *([5, token] for token in SPECIAL.values())]:
        assert head.reply(prompt, max_new_tokens=5, seed=1) is None


@pytest.mark.parametrize("query", [[0.5, -0.5], [0.72, 0.69]])
def test_weak_or_ambiguous_intents_skip_decoder(head, monkeypatch, query):
    monkeypatch.setattr(response, "intent_vectors", lambda *_: torch.tensor([query]))
    monkeypatch.setattr(response, "score_pairs", lambda *_: pytest.fail("Scored an unsupported intent"))
    assert head.reply([5, 6], max_new_tokens=5, seed=1) is None


def test_reply_uses_both_scores_and_seed_without_changing_global_rng(head, monkeypatch):
    def score(model, pairs, specials):
        assert model is head.model and specials == SPECIAL
        assert pairs == [((1, 5, 6, 2), (*a, 3)) for a in head.answers[0]]
        # The first candidate wins on combined alone, the last on likelihood
        # alone. The middle one wins when both signals are taken into account.
        return {"combined": np.array([10, 0, -100]), "likelihood": np.array([-30, -1, 0])}

    monkeypatch.setattr(response, "score_pairs", score)
    state = random.getstate()
    assert head.reply([5, 6], max_new_tokens=5, seed=1) == [9, 10, 11, 12]
    tied = {"combined": np.zeros(3), "likelihood": np.zeros(3)}
    monkeypatch.setattr(response, "score_pairs", lambda *_: tied)
    first = head.reply([5, 6], max_new_tokens=5, seed=1)
    assert first == head.reply([5, 6], max_new_tokens=5, seed=1)
    assert first != head.reply([5, 6], max_new_tokens=5, seed=2)
    assert random.getstate() == state


def test_context_and_generation_limits_only_allow_complete_answers(head, monkeypatch):
    seen = []

    def score(model, pairs, specials):
        seen.append(pairs)
        return {"combined": np.zeros(len(pairs)), "likelihood": np.zeros(len(pairs))}

    monkeypatch.setattr(response, "score_pairs", score)
    assert head.reply([5], max_new_tokens=0, seed=1) is None
    assert head.reply([5], max_new_tokens=1, seed=1) is None
    assert head.reply([5] * 8, max_new_tokens=12, seed=1) is None
    assert not seen
    assert head.reply([5], max_new_tokens=2, seed=1) == [7, 8]
    # Seven content tokens, two answer tokens and BOS/SEP/EOS fill width 12.
    assert head.reply([5] * 7, max_new_tokens=12, seed=1) == [7, 8]
    assert seen == [[((1, 5, 2), (7, 8, 3))], [((1, *([5] * 7), 2), (7, 8, 3))]]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny-response")
    source, output = root / "source", root / "output"
    source.mkdir()
    output.mkdir()
    records = [
        {
            "intent": "tea",
            "prompts": ["보리차 마시자", "보리차 마실래", "보리차 한 잔", "보리차 먹자", "보리차 줘", "보리차 마셔"],
            "answers": ["따뜻한 보리차요?", "시원하게 마셔요.", "한 잔 따라 볼까요?"],
        },
        {
            "intent": "stars",
            "prompts": ["밤하늘 별 보자", "밤하늘 별 볼래", "밤하늘 별 많아", "밤하늘 별 예뻐", "밤하늘 별 봐", "밤하늘 별빛"],
            "answers": ["어떤 별이 보여요?", "별이 참 밝아요.", "별자리를 찾아볼까요?"],
        },
    ]
    corpus = source / "tiny.jsonl"
    corpus.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    sp = train_tokenizer(corpus, output / "tiny", 512)
    specials = special_tokens(sp)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        arch = ModelConfig(sp.get_piece_size(), 16, 2, 4, 2, max_len=64)
        model = ManukaV4(arch, MatchingConfig(layer=1, dimension=8), specials=specials).eval()
    torch.save(model.state_dict(), output / "model.pt")
    save_json(output / "manifest.json", {"tokenizer_sha256": sha256(output / "tiny.model")})
    meta = response.fit_response(model, sp, source, output)
    config = {"tokenizer_model": "tiny.model", "special_tokens": specials, "dialogue": meta}
    save_json(output / "config.json", config)
    return output, model, records, meta


def test_tiny_korean_head_fits_saves_and_replies_from_both_intents(checkpoint):
    directory, model, records, meta = checkpoint
    assert (meta["samples"], meta["classes"], meta["answers"]) == (12, 2, 6)
    head = response.load_response(directory, model)
    assert head.keys.shape == (12, 24)
    assert head.classifier["alpha"].shape == (12, 2)
    for record in records:
        ids = head.tokenizer.encode(record["prompts"][0])
        answer = head.reply(ids, max_new_tokens=32, seed=42)
        assert answer and head.tokenizer.decode(answer) in record["answers"]
        assert answer == head.reply(ids, max_new_tokens=32, seed=42)


@pytest.mark.parametrize("changed", ["dialogue.pt", "model.pt", "tiny.model", "data_sha256"])
def test_load_rejects_mismatched_artifacts(checkpoint, tmp_path, changed):
    original, model, _, _ = checkpoint
    directory = shutil.copytree(original, tmp_path / "copy")
    path = directory / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if changed == "data_sha256":
        config["dialogue"]["data_sha256"] = "0" * 64
        save_json(path, config)
    else:
        with (directory / changed).open("ab") as stream:
            stream.write(b"changed")
    with pytest.raises(ValueError, match="Dialogue"):
        response.load_response(directory, model)


@pytest.mark.parametrize("field", ["keys", "alpha", "texts", "answers"])
def test_load_checks_dialogue_dimensions_even_with_matching_digest(checkpoint, tmp_path, field):
    original, model, _, _ = checkpoint
    directory = shutil.copytree(original, tmp_path / "copy")
    artifact = directory / "dialogue.pt"
    state = torch.load(artifact, map_location="cpu", weights_only=True)
    if field == "keys":
        state["keys"] = state["keys"][:, :-1]
    elif field == "alpha":
        state["classifier"]["alpha"] = state["classifier"]["alpha"][:, :-1]
    else:
        state[field] = state[field][:-1]
    torch.save(state, artifact)
    path = directory / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["dialogue"]["artifact_sha256"] = sha256(artifact)
    save_json(path, config)
    with pytest.raises(ValueError, match="dimensions"):
        response.load_response(directory, model)
