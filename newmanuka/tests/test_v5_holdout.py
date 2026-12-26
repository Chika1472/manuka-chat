"""Keep both sides of each blind contrast independent from the training texts."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import pytest
import sentencepiece as spm

from manuka.v3.prepare import DEFAULT_DATA, checked_split
from manuka.v5.preferences import _key, _unique_keys

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"


def _rows(path):
    return [
        json.loads(line, object_pairs_hook=_unique_keys)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
    ]


@pytest.fixture(scope="module")
def holdout():
    return _rows(BENCHMARKS / "v5_dialogue_eval.jsonl")


def test_paired_blind_rubrics(holdout):
    groups = defaultdict(list)
    assert len(holdout) == len({r["id"] for r in holdout}) == 48
    for row in holdout:
        assert set(row) == {"id", "group", "prompt", "intent", "reference"}
        assert all(isinstance(value, str) and value.strip() for value in row.values())
        groups[row["group"]].append(row)
    for name, pair in groups.items():
        assert len(pair) == 2, name
        assert _key(pair[0]["intent"]) != _key(pair[1]["intent"]), name
    # An eight-question pilot block must contain four complete contrasts.
    for i in range(0, len(holdout), 8):
        assert len({row["group"] for row in holdout[i : i + 8]}) == 4
    texts = [_key(row[k]) for row in holdout for k in ("prompt", "reference")]
    assert len(set(texts)) == len(texts)


def test_no_reused_evaluation_or_supplemental_text(holdout):
    reserved = {_key(row[k]) for row in holdout for k in ("prompt", "reference")}
    previous = _rows(BENCHMARKS / "v4_dialogue_eval.jsonl")
    assert reserved.isdisjoint(_key(row[k]) for row in previous for k in ("prompt", "reference"))
    for version in ("v4", "v4-extended", "v5"):
        sources = sorted((ROOT / "data" / version).glob("*.jsonl"))
        assert sources, version
        for path in sources:
            for row in _rows(path):
                if version == "v5":
                    texts = (row["prompt"], row["chosen"], row["rejected"])
                else:
                    texts = (*row["prompts"], *row["answers"])
                assert reserved.isdisjoint(map(_key, texts)), path


def test_replay_disjoint_after_tokenization(holdout):
    # Optional local artifacts. The benchmark itself performs runtime overlap checks.
    data = ROOT / DEFAULT_DATA
    base = ROOT / "model" / "manuka-model-v4"
    if not base.is_dir():
        base = ROOT / "model" / "manuka-model-v3"
    if not data.is_dir() or not base.is_dir():
        pytest.skip("Replay data and tokenizer are not bundled with source-only checkouts")
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    tokenizer = base / cfg["tokenizer_model"]
    sp = spm.SentencePieceProcessor(model_proto=tokenizer.read_bytes())
    reserved = set()
    for row in holdout:
        prompt, reference = sp.encode([row["prompt"], row["reference"]], num_threads=1)
        assert len(prompt) + len(reference) + 3 <= cfg["max_len"]
        for field, ids in (("prompt", prompt), ("reference", reference)):
            assert not set(cfg["special_tokens"].values()).intersection(ids), row["id"]
            key = _key(sp.decode(ids))
            assert key == _key(row[field]), row["id"]
            reserved.add(key)
    assert len(reserved) == 2 * len(holdout)
    for split in ("train", "dev"):
        path = checked_split(data, split, cfg, tokenizer)
        with gzip.open(path, "rb") as stream:
            for line in stream:
                ids = json.loads(line)["input_ids"]
                sep = ids.index(cfg["special_tokens"]["SEP"])
                for side in (ids[1:sep], ids[sep + 1 : -1]):
                    assert _key(sp.decode(side)) not in reserved, split
