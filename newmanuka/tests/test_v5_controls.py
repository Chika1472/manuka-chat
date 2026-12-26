"""Audit the matched prompt controls and the separate sensitivity cases."""

import json
from collections import Counter
from pathlib import Path

import pytest
import sentencepiece as spm

from benchmarks.v5_sensitivity import TEXTS, _pairs, _read_cases
from manuka.corpus import special_tokens
from manuka.v3.prepare import DEFAULT_DATA
from manuka.v5.data import replay_rows
from manuka.v5.preferences import _key, load_preferences

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {"c": "copy", "r": "reversal", "d": "distractor"}


@pytest.fixture(scope="module")
def datasets():
    return {
        name: _read_cases(ROOT / "benchmarks" / f"v5_{name}.jsonl")[0] for name in ("controls", "sensitivity")
    }


def _texts(cases):
    for row in cases:
        for field in TEXTS:
            yield _key(row[field])


def test_matched_groups_preserve_the_answer_order(datasets):
    controls, sensitivity = datasets["controls"], datasets["sensitivity"]
    index = {row["id"]: row for row in controls}
    assert index.keys() == {f"{c}{i:02}" for c in CONDITIONS for i in range(1, 9)}
    assert index.keys().isdisjoint(row["id"] for row in sensitivity)
    assert len(sensitivity) == 32
    for uid, row in index.items():
        assert row["category"] == CONDITIONS[uid[0]]
        reference = index["c" + uid[1:]]
        for field in ("answer_a", "answer_b"):
            assert row[field] == reference[field], (uid, field)

    # Only the answer alternatives are shared across the three conditions.
    prompts = [r[k] for r in controls for k in ("prompt_a", "prompt_b")]
    answers = [r[k] for r in controls for k in ("answer_a", "answer_b")]
    assert len(set(map(_key, prompts))) == len(prompts)
    assert set(Counter(map(_key, answers)).values()) == {len(CONDITIONS)}
    assert set(map(_key, prompts)).isdisjoint(map(_key, answers))
    assert set(_texts(controls)).isdisjoint(_texts(sensitivity))


@pytest.mark.parametrize("folder", ["v4", "v4-extended", "v5", "v5-contrast"])
def test_no_authored_training_side_matches_an_evaluation_text(datasets, folder):
    blocked = {key for rows in datasets.values() for key in _texts(rows)}
    paths = sorted((ROOT / "data" / folder).glob("*.jsonl"))
    assert paths
    for path in paths:
        for line, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            row = json.loads(raw)
            if "prompts" in row:
                sides = row["prompts"] + row["answers"]
            else:
                sides = (row["prompt"], row["chosen"], row["rejected"])
            assert blocked.isdisjoint(map(_key, sides)), (path.name, line)


@pytest.fixture(scope="module")
def tokenizer():
    for version in ("v4", "0611"):
        path = ROOT / "model" / f"manuka-model-{version}" / "spm32k.model"
        if path.is_file():
            return path, spm.SentencePieceProcessor(model_proto=path.read_bytes())
    pytest.skip("Source-only distribution without the 32k tokenizer")


def test_matched_lengths_and_crossed_tokenizations(datasets, tokenizer):
    _, sp = tokenizer
    cfg = {"special_tokens": special_tokens(sp), "max_len": 512}
    for cases in datasets.values():
        # The benchmark checks reserved tokens and all four context lengths.
        assert len(list(_pairs(cases, sp, cfg))) == 4 * len(cases)
        for row in cases:
            encoded = {field: sp.encode(row[field]) for field in TEXTS}
            for field, ids in encoded.items():
                assert _key(sp.decode(ids)) == _key(row[field]), (row["id"], field)
            assert len(encoded["answer_a"]) == len(encoded["answer_b"]), row["id"]


@pytest.mark.parametrize("folder", ["v5", "v5-contrast"])
def test_blocking_both_probes_preserves_all_preferences(datasets, tokenizer, folder):
    _, sp = tokenizer
    path = ROOT / "data" / folder
    blocked = [row[k] for cases in datasets.values() for row in cases for k in TEXTS]
    pairs = load_preferences(
        path, sp, special_tokens(sp), 512, paired=folder == "v5-contrast", blocked=blocked
    )
    expected = sum(len(p.read_text(encoding="utf-8-sig").splitlines()) for p in path.glob("*.jsonl"))
    assert len(pairs) == expected


def test_controls_isolate_the_answer_token_and_balance_recency(datasets, tokenizer):
    _, sp = tokenizer
    lengths, distractor_last = set(), []
    by_id = {row["id"]: row for row in datasets["controls"]}
    for row in datasets["controls"]:
        p, q, a, b = (sp.encode(row[k]) for k in TEXTS)
        lengths.update([len(p), len(q)])
        changes = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
        assert len(changes) == 1, row["id"]
        alternatives = changes[0]
        for field, prompt, correct in zip(("prompt_a", "prompt_b"), (p, q), alternatives, strict=True):
            mentions = [t for t in prompt if t in alternatives]
            if row["category"] == "copy":
                assert mentions == [correct], row["id"]
            elif row["category"] == "reversal":
                assert set(mentions) == set(alternatives) and mentions[-1] != correct, row["id"]
            else:
                assert Counter(mentions) == Counter(alternatives), row["id"]
                # The distractor replaces only a neutral modifier in the copy condition.
                base = sp.encode(by_id["c" + row["id"][1:]][field])
                inserted = [y for x, y in zip(base, prompt, strict=True) if x != y]
                assert inserted == [t for t in alternatives if t != correct], (row["id"], field)
                distractor_last.append(mentions[-1] == correct)
    assert len(lengths) == 1
    assert sum(distractor_last) * 2 == len(distractor_last)


def test_no_replay_training_side_matches_an_evaluation_text(datasets, tokenizer):
    data = ROOT / DEFAULT_DATA
    if not (data / "train.jsonl.gz").is_file():
        pytest.skip("No prepared replay data in the source-only distribution")
    path, sp = tokenizer
    cfg = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
    blocked = {key for rows in datasets.values() for key in _texts(rows)}
    for i, row in enumerate(replay_rows(data, "train", cfg, path), 1):
        ids = row["input_ids"]
        sep = ids.index(cfg["special_tokens"]["SEP"])
        for side in (ids[1:sep], ids[sep + 1 : -1]):
            assert _key(sp.decode(side)) not in blocked, i
