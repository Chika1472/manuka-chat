"""Validate explicit preference labels and keep development texts out of all roles."""

import io
import json
import random

import pytest
import sentencepiece as spm

from manuka.corpus import special_tokens
from manuka.v3.prepare import normalize
from manuka.v5.data import blocked_sides
from manuka.v5.preferences import Preference, load_preferences


@pytest.fixture(scope="module")
def sp():
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(
            [
                "처음 질문 다음 답변 좋아요 별로예요. 0123456789!",
                "ㄱ ㅏ ᆨ 가 각 Straße STRASSE ABC abc マヌカ Σ σ ς",
            ]
        ),
        model_writer=model,
        model_type="char",
        vocab_size=64,
        hard_vocab_limit=False,
        pad_id=0,
        bos_id=1,
        eos_id=3,
        unk_id=4,
        control_symbols=["<sep>"],
        num_threads=1,
        minloglevel=2,
    )
    return spm.SentencePieceProcessor(model_proto=model.getvalue())


ROW = dict(prompt="처음 질문", chosen="좋아요.", rejected="별로예요.", reason="이유는 학습하지 않음")
OTHER = dict(prompt="다음 질문", chosen="답변 1", rejected="답변 2", reason="다른 상황")


def write(path, *rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8-sig")
    return path


def load(path, sp, max_len=64, **kwargs):
    return load_preferences(path, sp, special_tokens(sp), max_len, **kwargs)


def test_order_and_content_only(tmp_path, sp):
    write(tmp_path / "a.jsonl", OTHER)
    path = write(tmp_path / "Z.jsonl", ROW)
    pairs = load(tmp_path, sp)
    assert pairs[:1] == load(path, sp)
    assert pairs == [
        Preference(*(tuple(sp.encode(row[field])) for field in ("prompt", "chosen", "rejected")))
        for row in (ROW, OTHER)
    ]


@pytest.mark.parametrize("field", ["prompt", "chosen", "rejected"])
def test_block_any_role_after_normalization(tmp_path, sp, field):
    write(tmp_path / "all.jsonl", ROW, OTHER)
    blocked = (" ".join(text) + "!" for text in [ROW[field]])
    assert [pair.prompt for pair in load(tmp_path, sp, blocked=blocked)] == [
        tuple(sp.encode(OTHER["prompt"]))
    ]
    with pytest.raises(ValueError, match="held-out"):
        load(tmp_path, sp, blocked=[ROW["prompt"], OTHER["rejected"]])


def test_multilingual_holdout_after_width_case_and_jamo_changes(tmp_path, sp):
    # Separators can leave decomposed Jamo in a pre-normalized dev key.
    variants = [
        ("ㄱ ㅏ", "ㄱ ㅏ"),
        ("각", "가 ᆨ"),
        ("Straße", "STRASSE"),
        ("abc", "ＡＢＣ"),
        ("マヌカ", "ﾏﾇｶ"),
        ("Σ", "ς"),
    ]
    rng = random.Random(42)
    rows = []
    for field in ("prompt", "chosen", "rejected"):
        for _, variant in variants:
            for _ in range(3):
                text = rng.choice([" ", "!", "\u200b", "  "]).join(variant)
                row = dict(OTHER, prompt=f"질문 {len(rows)}", chosen=f"답변 {len(rows) + 100}")
                row[field] = text
                rows.append(row)
    path = write(tmp_path / "mixed.jsonl", *rows, ROW)
    blocked = {normalize(original) for original, _ in variants}
    assert len(load(path, sp)) == len(rows) + 1
    assert load(path, sp, blocked=blocked) == load(write(tmp_path / "clean.jsonl", ROW), sp)


def test_replay_and_whole_intent_holdout_block_every_role(tmp_path, sp):
    dialogues = tmp_path / "bank"
    dialogues.mkdir()
    item = dict(
        intent="held",
        prompts=[f"처음 질문 {i}" for i in range(6)],
        answers=["답변 3", "답변 4", "ㄱ ㅏ"],
    )
    write(dialogues / "topic.jsonl", item)
    ids = [sp.bos_id(), *sp.encode("질문 9"), sp.piece_to_id("<sep>"), *sp.encode("답변 9"), sp.eos_id()]
    blocked = blocked_sides(dialogues, sp, special_tokens(sp), 64, [{"input_ids": ids}], ["topic/held"])
    rows = [
        dict(ROW, prompt="답변 9"),
        dict(ROW, chosen="질문 9"),
        dict(ROW, rejected="처음질문５!"),
        dict(ROW, rejected="가"),
    ]
    path = write(tmp_path / "prefs.jsonl", *rows, OTHER)
    assert load(path, sp, blocked=blocked) == load(write(tmp_path / "clean.jsonl", OTHER), sp)


@pytest.mark.parametrize("reverse", [True, False])
def test_detect_duplicate_or_inverted_comparisons_across_files(tmp_path, sp, reverse):
    write(tmp_path / "a.jsonl", OTHER)
    row = dict(OTHER, chosen="답변 １!", prompt="다 음질 문", reason="새 이유")
    if reverse:
        row["chosen"], row["rejected"] = row["rejected"], row["chosen"]
    write(tmp_path / "b.jsonl", row)
    with pytest.raises(ValueError, match="b.jsonl:1.*duplicate or reversed.*a.jsonl:1"):
        load(tmp_path, sp)


def test_distinct_comparisons_can_share_prompt_or_responses(tmp_path, sp):
    write(tmp_path / "a.jsonl", ROW, dict(ROW, rejected="답변 2"), dict(ROW, prompt="다음 질문"))
    assert len(load(tmp_path, sp)) == 3


@pytest.mark.parametrize("field", ["chosen", "rejected"])
def test_longer_side_must_fit_with_all_specials(tmp_path, sp, field):
    row = {**ROW, field: "다음 답변 0123456789"}
    path = write(tmp_path / "a.jsonl", row)
    limit = len(sp.encode(row["prompt"])) + len(sp.encode(row[field])) + 3
    assert len(load(path, sp, limit)) == 1
    with pytest.raises(ValueError, match="max_len"):
        load(path, sp, limit - 1)


@pytest.mark.parametrize(
    "record",
    [
        None,
        {"prompt": "처음 질문", "chosen": "좋아요", "rejected": "별로예요"},
        dict(ROW, extra="x"),
        dict(ROW, prompt="\u200b"),
        dict(ROW, chosen=None),
        dict(ROW, rejected=[]),
        dict(ROW, reason="  "),
        dict(ROW, prompt="🙂"),
        dict(ROW, chosen="🙂"),
        dict(ROW, rejected="🙂"),
        dict(ROW, rejected="좋아요!"),
    ],
)
def test_invalid_record_reports_location(tmp_path, sp, record):
    path = write(tmp_path / "bad.jsonl", OTHER, record)
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        load(path, sp)


@pytest.mark.parametrize("value", ["\u200d \u202e", "답변\x00", "답변\ud800"])
def test_invalid_unicode_before_native_tokenization(tmp_path, sp, value):
    path = tmp_path / "malformed.jsonl"
    path.write_text(json.dumps(dict(ROW, chosen=value)), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed.jsonl:1.*Unicode.*chosen"):
        load(path, sp)


def test_missing_empty_and_malformed_sources(tmp_path, sp):
    with pytest.raises(ValueError, match="No preference JSONL"):
        load(tmp_path, sp)
    path = write(tmp_path / "empty.jsonl")
    with pytest.raises(ValueError, match="Empty"):
        load(path, sp)
    for line in ("{", '{"chosen":"0","chosen":"1"}'):
        path.write_text(line, encoding="utf-8")
        with pytest.raises(ValueError, match="empty.jsonl:1 invalid JSON"):
            load(path, sp)


def test_invalid_configuration_or_tokenizer(tmp_path, sp):
    path = write(tmp_path / "a.jsonl", ROW)
    with pytest.raises(ValueError, match="max_len"):
        load(path, sp, 4)
    with pytest.raises(ValueError, match="special tokens"):
        load_preferences(path, sp, dict(special_tokens(sp), SEP=3), 64)
    with pytest.raises(ValueError, match="blocked"):
        load(path, sp, blocked=ROW["prompt"])
    auto_bos = spm.SentencePieceProcessor(model_proto=sp.serialized_model_proto(), add_bos=True)
    with pytest.raises(ValueError, match="special"):
        load(path, auto_bos)
