"""The authored intent bank must survive tokenization without losing distinctions."""

import io
import json

import pytest
import sentencepiece as spm

from manuka.v4.dialogues import Intent, data_digest, load_dialogues


@pytest.fixture(scope="module")
def tokenizer():
    # Keep byte fallback off to exercise the UNK path for an unfamiliar emoji.
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["오늘 안녕 반가워요 0123456789."]),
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


def row(prefix="", count=6):
    return {
        "intent": "say_hello",
        "prompts": [f"{prefix}안녕 {i}" for i in range(count)],
        "answers": [f"반가워요 {i}." for i in range(3)],
    }


def write(path, *rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.mark.parametrize("count", [6, 10])
def test_sorted_names_and_unwrapped_content_tokens(tmp_path, tokenizer, count):
    first, last = row(count=count), row("오늘 ", count=count)
    write(tmp_path / "z.jsonl", last)
    write(tmp_path / "a.jsonl", first)
    intents = load_dialogues(tmp_path, tokenizer, 64)
    assert [i.name for i in intents] == ["a/say_hello", "z/say_hello"]
    assert intents[0] == Intent(
        "a/say_hello",
        tuple(tuple(tokenizer.encode(text)) for text in first["prompts"]),
        tuple(tuple(tokenizer.encode(text)) for text in first["answers"]),
    )


@pytest.mark.parametrize("split_files", [False, True])
@pytest.mark.parametrize("first,second", [(6, 10), (10, 6)])
def test_reject_mixed_prompt_counts(tmp_path, tokenizer, first, second, split_files):
    left = row(count=first)
    right = {**row("오늘 ", count=second), "intent": "greet_today"}
    if split_files:
        write(tmp_path / "a.jsonl", left)
        write(tmp_path / "b.jsonl", right)
    else:
        write(tmp_path / "x.jsonl", left, right)
    with pytest.raises(ValueError, match=f"inconsistent prompt count, expected {first}"):
        load_dialogues(tmp_path, tokenizer, 64)


def test_digest_tracks_contents_and_names_across_checkouts(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    write(left / "a.jsonl", row())
    source = (left / "a.jsonl").read_bytes().replace(b"\r\n", b"\n")
    other = right / "a.jsonl"
    other.write_bytes(source.replace(b"\n", b"\r\n"))
    assert data_digest(left) == data_digest(right)
    write(other, row("오늘 "))
    assert data_digest(left) != data_digest(right)
    other.write_bytes(source)
    other.rename(right / "b.jsonl")
    assert data_digest(left) != data_digest(right)


def test_missing_empty_and_bad_json(tmp_path, tokenizer):
    with pytest.raises(ValueError, match="No dialogue"):
        load_dialogues(tmp_path, tokenizer, 64)
    path = tmp_path / "x.jsonl"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Empty"):
        load_dialogues(tmp_path, tokenizer, 64)
    path.write_bytes(b"garbage")
    with pytest.raises(ValueError, match="x.jsonl:1"):
        load_dialogues(tmp_path, tokenizer, 64)


@pytest.mark.parametrize(
    "change",
    [
        {"intent": "not valid"},
        {"unknown": []},
        {"prompts": []},
        {"prompts": row(count=8)["prompts"]},
        {"answers": ["한 개"]},
        {"answers": [None, "하나", "둘"]},
        {"prompts": ["\u200b", *row()["prompts"][1:]]},
    ],
)
def test_bad_record(tmp_path, tokenizer, change):
    write(tmp_path / "x.jsonl", {**row(), **change})
    with pytest.raises(ValueError, match="x.jsonl:1"):
        load_dialogues(tmp_path, tokenizer, 64)


def test_duplicate_name_or_cross_file_prompt(tmp_path, tokenizer):
    path = tmp_path / "x.jsonl"
    write(path, row(), row("오늘 "))
    with pytest.raises(ValueError, match="duplicate intent"):
        load_dialogues(tmp_path, tokenizer, 64)
    write(path, row())
    other = row("오늘 ")
    other["prompts"][0] = " 안녕   0 "
    write(tmp_path / "y.jsonl", other)
    with pytest.raises(ValueError, match="y.jsonl:1.*duplicate prompt.*x.jsonl:1"):
        load_dialogues(tmp_path, tokenizer, 64)


@pytest.mark.parametrize("key", ["prompts", "answers"])
def test_collisions_after_sentencepiece_normalization(tmp_path, tokenizer, key):
    item = row()
    item[key][1] = item[key][0].replace("0", "０")
    write(tmp_path / "x.jsonl", item)
    with pytest.raises(ValueError, match="duplicate"):
        load_dialogues(tmp_path, tokenizer, 64)


def test_unknown_emoji_allowed_only_in_prompt(tmp_path, tokenizer):
    item = row()
    item["prompts"][0] += "🙂"
    path = tmp_path / "x.jsonl"
    write(path, item)
    assert tokenizer.unk_id() in load_dialogues(tmp_path, tokenizer, 64)[0].prompts[0]
    item["answers"][0] += "🙂"
    write(path, item)
    with pytest.raises(ValueError, match="UNK in answer"):
        load_dialogues(tmp_path, tokenizer, 64)


def test_reject_tokenizer_that_already_inserts_bos(tmp_path, tokenizer):
    sp = spm.SentencePieceProcessor(model_proto=tokenizer.serialized_model_proto(), add_bos=True)
    write(tmp_path / "x.jsonl", row())
    with pytest.raises(ValueError, match="control token"):
        load_dialogues(tmp_path, sp, 64)


def test_longest_cross_pair_must_fit_including_specials(tmp_path, tokenizer):
    item = row()
    item["prompts"][0] += " 안녕"
    item["answers"][2] += " 반가워요"
    write(tmp_path / "x.jsonl", item)
    limit = len(tokenizer.encode(item["prompts"][0])) + len(tokenizer.encode(item["answers"][2])) + 3
    assert len(load_dialogues(tmp_path, tokenizer, limit)) == 1
    with pytest.raises(ValueError, match="max_len"):
        load_dialogues(tmp_path, tokenizer, limit - 1)
