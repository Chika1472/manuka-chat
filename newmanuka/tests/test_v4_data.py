"""Integrity checks for the v3 data used to fit a v4 adapter."""

import gzip
import json
from dataclasses import asdict

import pytest

from manuka.artifacts import copy_artifact, save_json, write_line
from manuka.config import ModelConfig
from manuka.corpus import SFT_KIND, special_tokens, train_tokenizer
from manuka.v3.prepare import sha256
from manuka.v4.data import load_source


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    root = tmp_path_factory.mktemp("spm")
    text = root / "corpus.txt"
    text.write_text("질문과 대답\n", encoding="utf-8")
    sp = train_tokenizer(text, root / "tiny", 512)
    return root / "tiny.model", sp


def pair(q, a):
    return {
        "kind": SFT_KIND,
        "pair_kind": "0",
        "input_ids": [1, q, 2, a, 3],
        "labels": [-100, -100, -100, a, 3],
    }


@pytest.fixture
def source(tmp_path, tokenizer):
    model, sp = tokenizer
    base, data = tmp_path / "base", tmp_path / "data"
    base.mkdir()
    data.mkdir()
    copy_artifact(model, base)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 2, 4, 2, max_len=16)),
        "model_type": "manuka_v3",
        "matching": {"layer": 1, "dimension": 8},
        "special_tokens": special_tokens(sp),
        "tokenizer_model": model.name,
    }
    save_json(base / "config.json", cfg)

    def write(dev, **counts):
        # Update both checksums to isolate structural errors from file corruption.
        manifest = {"max_len": cfg["max_len"], "tokenizer_sha256": sha256(model), "splits": {}}
        for name, rows in (("train", [pair(5, 6), pair(5, 7)]), ("dev", dev)):
            path = data / f"{name}.jsonl.gz"
            with gzip.open(path, "wb") as stream:
                for row in rows:
                    write_line(stream, row)
            manifest["splits"][name] = {
                "pairs": len(rows),
                "tokens": sum(len(row["input_ids"]) for row in rows),
                "file_sha256": sha256(path),
            }
        manifest["splits"]["dev"].update(counts)
        save_json(base / "manifest.json", manifest)
        (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    write([pair(8, 9)])
    return base, data, cfg, write


def test_load_source_keeps_order_and_never_requires_test_data(source):
    base, data, cfg, _ = source
    assert load_source(base, data) == (cfg, [pair(5, 6), pair(5, 7)], [pair(8, 9)])


@pytest.mark.parametrize("file", ["train.jsonl.gz", "dev.jsonl.gz", "tiny.model", "manifest.json"])
def test_source_rejects_mismatched_artifacts(source, file):
    base, data, _, _ = source
    directory = base if file == "tiny.model" else data
    (directory / file).write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest|Tokenizer"):
        load_source(base, data)


@pytest.mark.parametrize(
    "change", [{"model_type": "manuka_v4"}, {"vocab_size": 8}, {"special_tokens": {}}, {"max_len": 64}]
)
def test_source_rejects_incompatible_config(source, change):
    base, data, cfg, _ = source
    save_json(base / "config.json", {**cfg, **change})
    with pytest.raises(ValueError, match="manuka_v3|Tokenizer"):
        load_source(base, data)


@pytest.mark.parametrize("q,a", [(5, 9), (6, 9), (8, 5), (8, 7)])
def test_source_rejects_train_dev_overlap_in_either_role(source, q, a):
    base, data, _, write = source
    write([pair(q, a)])
    with pytest.raises(ValueError, match="overlap"):
        load_source(base, data)


@pytest.mark.parametrize("counts", [{"pairs": 2}, {"tokens": 4}, {"pairs": True}, {"tokens": 5.0}, {}])
def test_source_rejects_bad_counts_or_empty_split(source, counts):
    base, data, _, write = source
    write([pair(8, 9)] if counts else [], **counts)
    with pytest.raises(ValueError, match="counts"):
        load_source(base, data)


@pytest.mark.parametrize(
    "change",
    [
        {"input_ids": [1, 8, 2, 2, 3]},
        {"input_ids": [1, 2, 8, 9, 3]},
        {"input_ids": [1, 8, 9, 2, 3]},
        {"input_ids": [1, 8, 2, 9, 4]},
        {"input_ids": [1, 8, 2, 0, 3]},
        {"input_ids": [1, 8, 2, 999, 3]},
        {"input_ids": [1, 8.0, 2, 9, 3]},
        {"input_ids": [1] + [8] * 16 + [2, 9, 3]},
        {"labels": [-100, 8, -100, 9, 3]},
        {"labels": [-100, -100, -100, 9, -100]},
        {"labels": [-100, -100, -100, 8, 3]},
        {"kind": "pretrain"},
        {"pair_kind": None},
    ],
)
def test_source_rejects_malformed_rows_even_with_matching_hashes(source, change):
    base, data, _, write = source
    write([{**pair(8, 9), **change}])
    with pytest.raises(ValueError, match="dev.jsonl.gz:1"):
        load_source(base, data)
