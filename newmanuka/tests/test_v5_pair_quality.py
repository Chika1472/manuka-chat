"""Corpus-level checks on the authored v5 preferences, independent of training."""

import json
from pathlib import Path

import pytest
import sentencepiece as spm

from manuka.corpus import clean_text, special_tokens
from manuka.v3.prepare import normalize
from manuka.v5.preferences import load_preferences

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v5"
TOPICS = {"boundaries", "context", "practical", "support"}


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def test_authored_pairs_are_distinct_from_each_other_and_v4():
    # Include both roles of both v4 banks. The v5 comparisons should supply
    # fresh examples even when the SFT pipeline selects a different bank.
    seen = {}
    for name in ("v4", "v4-extended"):
        files = sorted((DATA.parent / name).glob("*.jsonl"))
        assert files, name
        for path in files:
            for row in records(path):
                for text in row["prompts"] + row["answers"]:
                    seen[normalize(text)] = path

    files = sorted(DATA.glob("*.jsonl"))
    assert TOPICS <= {p.stem for p in files}
    for path in files:
        rows = records(path)
        assert rows, path
        for line, row in enumerate(rows, 1):
            for field in ("prompt", "chosen", "rejected"):
                key = normalize(clean_text(row[field]))
                location = f"{path.name}:{line}:{field}"
                assert key not in seen, (location, seen.get(key))
                seen[key] = location
            reason = normalize(clean_text(row["reason"]))
            assert reason and reason not in (
                normalize(row["chosen"]),
                normalize(row["rejected"]),
            )


def test_response_length_is_a_weak_label_cue():
    # The tracked 0611 tokenizer is byte-identical to the v4 pilot tokenizer.
    tokenizer = ROOT / "model" / "manuka-model-v4" / "spm32k.model"
    if not tokenizer.is_file():
        tokenizer = ROOT / "model" / "manuka-model-0611" / "spm32k.model"
    if not tokenizer.is_file():
        pytest.skip("Source-only distribution without the 32k tokenizer")
    sp = spm.SentencePieceProcessor(model_proto=tokenizer.read_bytes())
    pairs = load_preferences(DATA, sp, special_tokens(sp), 512)
    gaps = [len(p.chosen) - len(p.rejected) for p in pairs]
    # Ignore ties. Flag a shortcut if choosing by length alone gets more
    # than two comparisons right for each one it gets wrong.
    longer = sum(gap > 0 for gap in gaps)
    shorter = sum(gap < 0 for gap in gaps)
    assert max(longer, shorter) <= 2 * min(longer, shorter)
