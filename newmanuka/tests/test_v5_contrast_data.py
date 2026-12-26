"""Validate the authored counterfactuals without accessing any blind questions."""

import json
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
import sentencepiece as spm

from manuka.corpus import clean_text, special_tokens
from manuka.v3.prepare import normalize
from manuka.v5.preferences import load_preferences

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "v5-contrast"
DEV = ROOT / "benchmarks" / "v5_sensitivity.jsonl"
FIELDS = ("prompt_a", "prompt_b", "answer_a", "answer_b")


def _key(text):
    return unicodedata.normalize("NFKC", normalize(clean_text(text)))


def _rows(path):
    def unique_keys(items):
        obj = dict(items)
        assert len(obj) == len(items), f"Duplicate JSON field in {path}"
        return obj

    return [
        json.loads(line, object_pairs_hook=unique_keys)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
    ]


def _groups():
    files = sorted(TRAIN.glob("*.jsonl"))
    assert {"events", "tasks"} <= {p.stem for p in files}
    for path in files:
        rows = _rows(path)
        assert rows and len(rows) % 2 == 0, path
        for i in range(0, len(rows), 2):
            a, b = rows[i : i + 2]
            loc = f"{path.name}:{i + 1}-{i + 2}"
            for row in (a, b):
                assert row.keys() == {"prompt", "chosen", "rejected", "reason"}, loc
                assert all(isinstance(s, str) and _key(s) for s in row.values()), loc
            assert (a["chosen"], a["rejected"]) == (b["rejected"], b["chosen"]), loc
            # Each answer occurs twice by design. Register it just once.
            yield loc, (a["prompt"], b["prompt"], a["chosen"], b["chosen"])

    ids, categories = set(), Counter()
    for case in _rows(DEV):
        assert case.keys() == {"id", "category", *FIELDS}
        assert all(isinstance(s, str) and _key(s) for s in case.values())
        case_id = case["id"].strip()
        assert case_id not in ids
        ids.add(case_id)
        categories[case["category"]] += 1
        yield case_id, tuple(case[field] for field in FIELDS)
    assert set(categories) == {"quantity", "outcome", "polarity", "instruction"}
    assert len(set(categories.values())) == 1, categories


def test_new_texts_are_distinct_across_all_roles_and_groups():
    seen = {}
    original = sorted((ROOT / "data" / "v5").glob("*.jsonl"))
    assert original
    for path in original:
        for i, row in enumerate(_rows(path), 1):
            for field in ("prompt", "chosen", "rejected"):
                seen[_key(row[field])] = f"{path.name}:{i}:{field}"
    for location, texts in _groups():
        for role, text in zip(FIELDS, texts, strict=True):
            key = _key(text)
            assert key not in seen, (location, role, seen.get(key))
            seen[key] = (location, role)


def test_crossed_pairs_remain_distinct_and_fit_after_tokenization():
    for version in ("v4", "0611"):
        path = ROOT / "model" / f"manuka-model-{version}" / "spm32k.model"
        if path.is_file():
            break
    else:
        pytest.skip("Source-only distribution without the 32k tokenizer")
    sp = spm.SentencePieceProcessor(model_proto=path.read_bytes())
    specials = special_tokens(sp)
    reserved = set(specials.values())
    for location, texts in _groups():
        encoded = [sp.encode(text) for text in texts]
        for text, ids in zip(texts, encoded, strict=True):
            assert ids and reserved.isdisjoint(ids), location
            assert _key(sp.decode(ids)) == _key(text), location
        longest = max(map(len, encoded[:2])) + max(map(len, encoded[2:])) + 3
        assert longest <= 512, location

    # Exercise the real filter with every sensitivity prompt and answer blocked.
    blocked = []
    for case in _rows(DEV):
        # The held-out alternatives are length-matched within each case.
        assert len(sp.encode(case["answer_a"])) == len(sp.encode(case["answer_b"])), (
            case["id"]
        )
        blocked.extend(case[k] for k in FIELDS)
    pairs = load_preferences(TRAIN, sp, specials, 512, paired=True, blocked=blocked)
    assert len(pairs) == sum(len(_rows(path)) for path in TRAIN.glob("*.jsonl"))
