"""Keep opposite response choices together when validating and filtering files."""

import io
import json

import pytest
import sentencepiece as spm

from manuka.corpus import special_tokens
from manuka.v5.preferences import Preference, load_preferences, validate_pairs


@pytest.fixture(scope="module")
def sp():
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["질문 답변 0123456789.!"]),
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


def comparison(i):
    a, b = f"답변 {i}", f"답변 {i + 1}"
    return (
        dict(prompt=f"질문 {i}", chosen=a, rejected=b, reason="첫 번째 상황"),
        dict(prompt=f"질문 {i + 1}", chosen=b, rejected=a, reason="다른 상황"),
    )


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def load(path, sp, *, blocked=()):
    return load_preferences(path, sp, special_tokens(sp), 64, blocked=blocked, paired=True)


def test_adjacency_and_token_equivalence(tmp_path, sp):
    first, second = comparison(1)
    # Width changes are fine when the tokenizer maps both strings to identical IDs.
    write(tmp_path / "b.jsonl", *comparison(3))
    write(tmp_path / "a.jsonl", first, dict(second, chosen="답변 ２"))
    rows = load(tmp_path, sp)
    assert len(rows) == 4
    assert [sp.decode(list(row.prompt)) for row in rows] == [f"질문 {i}" for i in range(1, 5)]
    validate_pairs(rows)
    assert rows == load_preferences(tmp_path, sp, special_tokens(sp), 64)


@pytest.mark.parametrize("held", ["질문 1", "질 문 ２!", "답변 1", "답변 2"])
def test_exclude_both_neighbors_and_preserve_later_pairs(tmp_path, sp, held):
    path = write(tmp_path / "a.jsonl", *comparison(1), *comparison(3), *comparison(5))
    rows = load(path, sp, blocked=[held])
    assert rows == load(path, sp)[2:]
    validate_pairs(rows)
    with pytest.raises(ValueError, match="held-out"):
        load(path, sp, blocked=[held, "질문 4", "질문 5"])


def test_file_boundaries_apply_before_holdout_filtering(tmp_path, sp):
    first, second = comparison(1)
    write(tmp_path / "a.jsonl", first)
    write(tmp_path / "b.jsonl", second, *comparison(3))
    assert len(load_preferences(tmp_path, sp, special_tokens(sp), 64)) == 4
    with pytest.raises(ValueError, match="a.jsonl.*even"):
        load(tmp_path, sp, blocked=["질문 1"])


@pytest.mark.parametrize("field", ["chosen", "rejected"])
def test_require_exact_token_swap_even_for_excluded_rows(tmp_path, sp, field):
    first, second = comparison(1)
    # Normalization drops punctuation, but the additional token breaks the swap.
    second[field] += "!"
    path = write(tmp_path / "a.jsonl", first, second, *comparison(3))
    assert len(load_preferences(path, sp, special_tokens(sp), 64)) == 4
    with pytest.raises(ValueError, match="a.jsonl:2.*swap"):
        load(path, sp, blocked=["질문 1"])


def test_normalized_prompt_collision_and_cross_file_duplicates(tmp_path, sp):
    first, second = comparison(1)
    path = write(tmp_path / "a.jsonl", first, dict(second, prompt="질 문 １!"))
    with pytest.raises(ValueError, match="duplicate or reversed"):
        load(path, sp)
    write(path, first, second)
    write(tmp_path / "b.jsonl", second, first)
    with pytest.raises(ValueError, match="b.jsonl:1.*duplicate.*a.jsonl:2"):
        load(tmp_path, sp)


def test_direct_validation_for_training_batches():
    a = Preference((5,), (7,), (8,))
    b = Preference((6,), (8,), (7,))
    tie = Preference((5,), (7,), (7,))
    validate_pairs([a, b])
    for invalid in (
        [],
        [a],
        [a, b, a],
        [a, Preference(a.prompt, b.chosen, b.rejected)],
        [a, b, a, Preference(b.prompt, (9,), b.rejected)],
        [tie, Preference(b.prompt, tie.chosen, tie.rejected)],
    ):
        with pytest.raises(ValueError):
            validate_pairs(invalid)
