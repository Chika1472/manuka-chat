"""Exercise streaming continued-pretraining preparation with synthetic documents only."""

import gzip
import json
import shutil
import unicodedata

import pytest

from manuka.artifacts import save_json
from manuka.corpus import clean_text, special_tokens, train_tokenizer
from manuka.data import load_rows
from manuka.v3.prepare import checked_split, sha256
from manuka.v4.pretrain_data import checked_tokenizer, prepare_corpus


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    path = tmp_path_factory.mktemp("base")
    corpus = path / "tiny.txt"
    corpus.write_text("".join(f"문서 번호 {i} 내용입니다.\n" for i in range(50)), encoding="utf-8")
    sp = train_tokenizer(corpus, path / "tiny", 512)
    cfg = {
        "model_type": "manuka_v3",
        "max_len": 9,
        "vocab_size": sp.get_piece_size(),
        "tokenizer_model": "tiny.model",
        "special_tokens": special_tokens(sp),
    }
    save_json(path / "config.json", cfg)
    save_json(path / "manifest.json", {"max_len": 9, "tokenizer_sha256": sha256(path / "tiny.model")})
    return path


def _source(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8-sig") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _read_documents(path, cfg, stats):
    """Reconstruct documents and independently verify every shifted training target."""
    special = cfg["special_tokens"]
    docs, current = [], []
    with gzip.open(path, "rb") as stream:
        for row in map(json.loads, stream):
            assert set(row) == {"kind", "input_ids"} and row["kind"] == "pretrain"
            chunk = row["input_ids"]
            assert 2 <= len(chunk) <= cfg["max_len"]
            if current:
                assert chunk[0] == current[-1]
                current.extend(chunk[1:])
            else:
                assert chunk[0] == special["BOS"]
                current = chunk
            if current[-1] == special["EOS"]:
                docs.append(tuple(current[1:-1]))
                current = []
            else:
                assert len(chunk) == cfg["max_len"]
    assert not current and docs
    rows = load_rows(
        path, "pretrain", max_len=cfg["max_len"], vocab_size=cfg["vocab_size"], pad_id=special["PAD"]
    )
    assert stats == {
        "documents": len(docs),
        "rows": len(rows),
        "tokens": rows.token_count,
        "targets": rows.target_count,
        "file_sha256": sha256(path),
    }
    targets = [token for doc in docs for token in (*doc, special["EOS"])]
    assert rows.batch(list(range(len(rows)))).targets.tolist() == targets
    return docs


@pytest.mark.parametrize("max_len", [2, 9])
def test_pretraining_round_trip_grouping_and_reproducibility(base, tmp_path, max_len):
    checkpoint = shutil.copytree(base, tmp_path / "checkpoint")
    for filename in ("config.json", "manifest.json"):
        path = checkpoint / filename
        save_json(path, {**json.loads(path.read_text()), "max_len": max_len})
    cfg, sp, digest = checked_tokenizer(checkpoint)
    rows = [{"text": f"문서 번호 {i} 내용입니다.", "doc_id": f"group-{i // 2}"} for i in range(40)]
    rows.extend({"text": f"기타 문서 {i}"} for i in range(20))
    rows += [
        {"text": "긴 글 시작 " + "문서 내용입니다. " * 36, "doc_id": "group-0"},
        {"text": "a  b\nＣ", "doc_id": "group-0"},
        {"text": "a\tb C ", "doc_id": "group-1"},
        {"text": "a b C"},
        {"text": "문서  번호 2 내용입니다.", "doc_id": "group-2"},
    ]
    source = _source(tmp_path / "input.jsonl", rows)
    reverse = _source(tmp_path / "reversed.jsonl.gz", reversed(rows))
    out = tmp_path / "prepared"
    report = prepare_corpus(source, checkpoint, out, dev_fraction=0.4, seed=15)
    assert report == json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert report["source_sha256"] == sha256(source) and report["tokenizer_sha256"] == digest
    assert report["duplicates"] == 3 and report["documents"] == len(rows) - 3
    assert report == prepare_corpus(source, checkpoint, out, dev_fraction=0.4, seed=15)
    other = prepare_corpus(reverse, checkpoint, tmp_path / "reversed", dev_fraction=0.4, seed=15)
    assert other["splits"] == report["splits"]
    found = {}
    for name in ("train", "dev"):
        path = checked_split(out, name, cfg, checkpoint / "tiny.model")
        for doc in _read_documents(path, cfg, report["splits"][name]):
            assert doc not in found
            found[doc] = name

    def encoded(row):
        return tuple(sp.encode(clean_text(unicodedata.normalize("NFKC", row["text"]))))

    assert set(found) == {encoded(row) for row in rows}
    # The last four records link groups 0, 1 and 2 transitively via duplicates.
    assert len({found[encoded(row)] for row in rows[:6] + rows[-5:]}) == 1
    for i in range(0, 40, 2):
        assert found[encoded(rows[i])] == found[encoded(rows[i + 1])]


def test_hash_split_is_seeded_and_stable_when_appending_other_documents(base, tmp_path):
    cfg, _, _ = checked_tokenizer(base)
    rows = [{"text": f"문서 {i}"} for i in range(80)]

    def assignment(records, seed):
        source = _source(tmp_path / "data.jsonl", records)
        out = tmp_path / "prepared"
        report = prepare_corpus(source, base, out, dev_fraction=0.35, seed=seed)
        return {
            doc: split
            for split, stats in report["splits"].items()
            for doc in _read_documents(out / f"{split}.jsonl.gz", cfg, stats)
        }

    before = assignment(rows[:40], 42)
    after = assignment(rows, 42)
    assert before.items() <= after.items()
    assert assignment(rows, 43) != after


def test_empty_grouped_split_never_replaces_previous_artifacts(base, tmp_path):
    source = _source(tmp_path / "input.jsonl", ({"text": f"항목 {i}"} for i in range(40)))
    out = tmp_path / "prepared"
    prepare_corpus(source, base, out, dev_fraction=0.5)
    before = {file.name: sha256(file) for file in out.iterdir()}
    linked = [
        {"text": "하나", "doc_id": "a"},
        {"text": "둘", "doc_id": "b"},
        {"text": "셋", "doc_id": "c"},
        {"text": "하나", "doc_id": "b"},
        {"text": "둘", "doc_id": "c"},
    ]
    for rows in (linked, []):
        with pytest.raises(ValueError, match="Empty .* split"):
            prepare_corpus(_source(source, rows), base, out, dev_fraction=0.5)
        assert {file.name: sha256(file) for file in out.iterdir()} == before


@pytest.mark.parametrize(
    "line,error",
    [
        ("{", "invalid JSON"),
        ('["bad"]', "text"),
        ('{"text": 3}', "text"),
        ('{"text":"  "}', "empty text"),
        ('{"text":"note","doc_id":null}', "doc_id"),
        ('{"text":"note","doc_id":"  "}', "doc_id"),
    ],
)
def test_invalid_document_has_source_location(base, tmp_path, line, error):
    source = tmp_path / "docs.jsonl"
    source.write_text('{"text":"ok"}\n' + line, encoding="utf-8")
    with pytest.raises(ValueError, match=f"docs.jsonl:2 .*{error}"):
        prepare_corpus(source, base, tmp_path / "bad")


def test_validate_configuration_and_protect_source_files(base, tmp_path):
    path = _source(tmp_path / "train.jsonl.gz", [{"text": "한 문서"}])
    for output in (tmp_path, base):
        with pytest.raises(ValueError, match="separate"):
            prepare_corpus(path, base, output)
    for fraction in (0, 1, float("nan"), -0.2):
        with pytest.raises(ValueError, match="dev_fraction"):
            prepare_corpus(path, base, tmp_path / "out", dev_fraction=fraction)
    checkpoint = shutil.copytree(base, tmp_path / "changed")
    config = checkpoint / "config.json"
    cfg = json.loads(config.read_text())
    cfg["special_tokens"]["EOS"] = 1
    save_json(config, cfg)
    with pytest.raises(ValueError, match="configuration"):
        checked_tokenizer(checkpoint)
    (checkpoint / "tiny.model").write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        checked_tokenizer(checkpoint)
