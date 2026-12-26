"""Cold checks for replay integrity and whole-intent exclusion across training stages."""

import gzip
from dataclasses import asdict

import pytest

from manuka.artifacts import copy_artifact, read_line, save_json, write_line
from manuka.config import ModelConfig
from manuka.corpus import IGNORE, special_tokens, train_tokenizer
from manuka.v3.prepare import normalize, sha256
from manuka.v4.data import _validate_pair
from manuka.v4.sft_data import _pair, _sides, _write
from manuka.v5.data import blocked_sides, prepare_data, replay_rows, select_pilot


def _read(directory, split):
    with gzip.open(directory / f"{split}.jsonl.gz", "rb") as stream:
        return list(map(read_line, stream))


def _save(directory, groups):
    with (directory / "topics.jsonl").open("wb") as stream:
        for group in groups:
            write_line(stream, group)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    root = tmp_path_factory.mktemp("tokenizer")
    text = root / "text.txt"
    text.write_text("훈련 검증 그룹 질문 답변 0123456789!\n", encoding="utf-8")
    return root / "tiny.model", train_tokenizer(text, root / "tiny", 512)


@pytest.fixture
def source(tmp_path, tokenizer):
    base, data, dialogues = (tmp_path / name for name in ("base", "replay", "dialogues"))
    for path in (base, data, dialogues):
        path.mkdir()
    path, sp = tokenizer
    copy_artifact(path, base)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 2, 4, 2, max_len=64)),
        "model_type": "manuka_v4",
        "special_tokens": special_tokens(sp),
        "matching": {"layer": 1, "dimension": 8},
        "tokenizer_model": "tiny.model",
    }
    save_json(base / "config.json", cfg)
    manifest = {"max_len": 64, "tokenizer_sha256": sha256(base / "tiny.model"), "splits": {}}
    for split, role in (("train", "훈련"), ("dev", "검증")):
        pair = _pair(cfg["special_tokens"], sp.encode(role + " 질문"), sp.encode(role + " 답변"), "replay")
        manifest["splits"][split] = _write(data / f"{split}.jsonl.gz", [pair])
    for directory in (base, data):
        save_json(directory / "manifest.json", manifest)
    groups = [
        {
            "intent": f"group_{i}",
            "prompts": [f"그룹 {i} 질문 {j}" for j in range(6)],
            "answers": [f"그룹 {i} 답변 {j}" for j in range(3)],
        }
        for i in range(5)
    ]
    _save(dialogues, groups)
    return base, data, dialogues, sp, cfg, groups


def test_replay_rows_only_reads_requested_training_split(source):
    base, data, _, _, cfg, _ = source
    tokenizer = base / cfg["tokenizer_model"]
    (data / "dev.jsonl.gz").write_bytes(b"invalid")
    assert replay_rows(data, "train", cfg, tokenizer) == _read(data, "train")
    with pytest.raises(ValueError, match="train and dev"):
        replay_rows(data, "test", cfg, tokenizer)


def test_prepare_data_supports_korean_paths(tmp_path, source):
    base, data, dialogues, *_ = source
    local = base.rename(tmp_path / "기본 모형")
    out = tmp_path / "준비 결과"
    result = prepare_data(local, data, dialogues, out)
    assert result["splits"]["dev"]["file_sha256"] == sha256(out / "dev.jsonl.gz")


def test_seeded_holdout_preserves_replay_and_deterministic_targets(tmp_path, source):
    base, data, dialogues, _, cfg, _ = source
    output = tmp_path / "out"
    report = prepare_data(base, data, dialogues, output)
    assert prepare_data(base, data, dialogues, tmp_path / "again") == report
    assert report["holdout_source"] == "seed"
    assert report["style_dev_intents"] == 1 and report["response_intents"] == 4
    assert report["source_sha256"]["dev"] == report["splits"]["dev"]["file_sha256"]
    assert _read(output, "train")[:1] == _read(data, "train")
    for split, count in (("train", 25), ("dev", 1), ("style_dev", 6)):
        rows = _read(output, split)
        assert len(rows) == count == report["splits"][split]["pairs"]
        assert sha256(output / f"{split}.jsonl.gz") == report["splits"][split]["file_sha256"]
        for row in rows:
            _validate_pair(row, cfg, split)
            assert (row["pair_kind"] in report["style_dev_names"]) == (split == "style_dev")
    save_json(base / "config.json", {**cfg, "model_type": "manuka_v5", "training": {"prepared": report}})
    resumed = prepare_data(base, data, dialogues, tmp_path / "resumed")
    assert resumed["holdout_source"] == "checkpoint"
    assert resumed["splits"] == report["splits"]


@pytest.mark.parametrize(
    "metadata",
    [
        {"dialogue": {"held_out": ["topics/group_2"]}},
        {"sft": {"style_dev_names": ["topics/group_2"]}},
        {"model_type": "manuka_v5", "training": {"style_dev_names": ["topics/group_2"]}},
        {"model_type": "manuka_v5", "training": {"prepared": {"style_dev_names": ["topics/group_2"]}}},
    ],
)
def test_reuses_prior_split_across_seeds_and_without_response_head(tmp_path, source, metadata):
    base, data, dialogues, _, cfg, _ = source
    save_json(base / "config.json", {**cfg, **metadata})
    for seed in (42, 123):
        report = prepare_data(base, data, dialogues, tmp_path / str(seed), seed=seed)
        assert report["holdout_source"] == "checkpoint"
        assert report["style_dev_names"] == ["topics/group_2"]


def test_reserves_every_alternative_for_sft_and_preference_tuning(tmp_path, source):
    base, data, dialogues, sp, cfg, groups = source
    held = ["topics/group_0"]
    save_json(base / "config.json", {**cfg, "dialogue": {"held_out": held}})
    groups[0]["prompts"][0] = "훈련답변!"
    groups[0]["prompts"][1] = "검증답변!"
    # Even a held prompt removed by replay filtering must block a supplemental answer.
    groups[1]["answers"][0] = "훈련 답변"
    groups[2]["prompts"][0] = "검증답변!!"
    groups[3]["prompts"][0] = "그룹0답변1"
    _save(dialogues, groups)
    out = tmp_path / "out"
    report = prepare_data(base, data, dialogues, out)
    assert report["skipped"] == {"train": 4, "style_dev": 2}
    special = cfg["special_tokens"]
    dev = _read(out, "dev")
    blocked = blocked_sides(dialogues, sp, special, 64, dev, held)
    assert {normalize(t) for t in groups[0]["prompts"] + groups[0]["answers"]} <= blocked
    assert {"검증질문", "검증답변"} <= blocked
    assert _sides(_read(out, "train")[1:], sp, special["SEP"]).isdisjoint(blocked)
    assert _sides(_read(out, "style_dev"), sp, special["SEP"]).isdisjoint(_sides(dev, sp, special["SEP"]))


@pytest.mark.parametrize("problem", ["unknown", "conflict", "manifest", "overlap", "wrong_model"])
def test_invalid_data_is_rejected_before_writing(tmp_path, source, problem):
    base, data, dialogues, sp, cfg, _ = source
    if problem == "unknown":
        cfg["dialogue"] = {"held_out": ["missing"]}
    elif problem == "conflict":
        cfg["dialogue"] = {"held_out": ["topics/group_1"]}
        cfg["training"] = {"style_dev_names": ["topics/group_2"]}
    elif problem == "manifest":
        (data / "dev.jsonl.gz").write_bytes(b"changed")
    elif problem == "overlap":
        pair = _pair(cfg["special_tokens"], sp.encode("훈련답변!"), sp.encode("검증 답변"), "replay")
        manifest = read_line((data / "manifest.json").read_bytes())
        manifest["splits"]["dev"] = _write(data / "dev.jsonl.gz", [pair])
        for directory in (base, data):
            save_json(directory / "manifest.json", manifest)
    else:
        cfg["model_type"] = "manuka_v3"
    save_json(base / "config.json", cfg)
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        prepare_data(base, data, dialogues, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"tokenizer_model": "../tiny.model"},
        {"tokenizer_model": None},
        {"special_tokens": {}},
        {"vocab_size": 0},
        {"max_len": 64.0},
        {"training": {"prepared": None}},
        {"sft": {"held_out": ["topics/group_0", "topics/group_0"]}},
    ],
)
def test_invalid_custom_metadata_fails_before_creating_output(tmp_path, source, change):
    base, data, dialogues, _, cfg, _ = source
    save_json(base / "config.json", {**cfg, **change})
    with pytest.raises(ValueError):
        prepare_data(base, data, dialogues, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_replay_checks_labels_and_counts_even_when_checksums_match(source):
    base, data, _, _, cfg, _ = source
    rows = _read(data, "train")
    rows[0]["labels"][1] = rows[0]["input_ids"][1]
    manifest = read_line((data / "manifest.json").read_bytes())
    manifest["splits"]["train"] = _write(data / "train.jsonl.gz", rows)
    save_json(data / "manifest.json", manifest)
    with pytest.raises(ValueError, match="labels"):
        replay_rows(data, "train", cfg, base / cfg["tokenizer_model"])
    manifest["splits"]["train"]["pairs"] += 1
    rows[0]["labels"][1] = IGNORE
    manifest["splits"]["train"]["file_sha256"] = _write(data / "train.jsonl.gz", rows)["file_sha256"]
    save_json(data / "manifest.json", manifest)
    with pytest.raises(ValueError, match="counts"):
        replay_rows(data, "train", cfg, base / cfg["tokenizer_model"])


def test_pilot_retains_both_training_sources_and_full_exclusions(tmp_path, source):
    base, data, dialogues, sp, cfg, _ = source
    manifest = read_line((data / "manifest.json").read_bytes())
    dev = [
        _pair(cfg["special_tokens"], sp.encode(f"검증 질문 {i}"), sp.encode("검증 답변"), "replay")
        for i in range(5)
    ]
    manifest["splits"]["dev"] = _write(data / "dev.jsonl.gz", dev)
    for directory in (base, data):
        save_json(directory / "manifest.json", manifest)

    def run(name):
        out = tmp_path / name
        info = prepare_data(base, data, dialogues, out)
        original = {k: _read(out, k) for k in info["splits"]}
        result = select_pilot(out, info, train_size=2, dev_size=3, seed=4)
        assert {**result, "splits": info["splits"]} == info
        assert info["splits"]["train"]["pairs"] == 25
        assert [r["pair_kind"] == "replay" for r in _read(out, "train")] == [True, False]
        for split, size in (("train", 2), ("dev", 3), ("style_dev", 3)):
            rows = _read(out, split)
            assert len(rows) == size == result["splits"][split]["pairs"]
            assert all(row in original[split] for row in rows)
            assert result["splits"][split]["file_sha256"] == sha256(out / f"{split}.jsonl.gz")
        assert _read(data, "dev") == dev
        return result

    assert run("first") == run("again")


def test_pilot_checks_all_splits_before_modifying_files(tmp_path, source):
    base, data, dialogues, *_ = source
    out = tmp_path / "out"
    info = prepare_data(base, data, dialogues, out)
    assert select_pilot(out, info, train_size=100, dev_size=100, seed=33) == info
    with pytest.raises(ValueError, match="positive"):
        select_pilot(out, info, train_size=0, dev_size=1, seed=33)
    (out / "style_dev.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="style_dev"):
        select_pilot(out, info, train_size=1, dev_size=1, seed=33)
    assert sha256(out / "train.jsonl.gz") == info["splits"]["train"]["file_sha256"]
