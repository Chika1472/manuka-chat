"""Check SFT preparation with synthetic examples and a tiny local tokenizer."""

import gzip
import json
from collections import Counter
from dataclasses import asdict

import pytest

from manuka.artifacts import read_line, save_json, write_line
from manuka.config import ModelConfig
from manuka.corpus import SFT_KIND, pack_pair, special_tokens, train_tokenizer
from manuka.v3.prepare import manifest_id, normalize, sha256
from manuka.v4.data import _validate_pair
from manuka.v4.dialogues import Intent, data_digest, load_dialogues
from manuka.v4.sft_data import prepare_sft, response_intents, retrieval_rows


@pytest.fixture
def source(tmp_path):
    base, data, dialogues = (tmp_path / name for name in ("base", "data", "dialogues"))
    for directory in (base, data, dialogues):
        directory.mkdir()
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("기존 훈련 검증 질문 답변 그룹 0123456789!\n", encoding="utf-8")
    sp = train_tokenizer(corpus, base / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 2, 4, 2, max_len=64)),
        "model_type": "manuka_v3",
        "matching": {"layer": 1, "dimension": 8},
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
    }
    save_json(base / "config.json", cfg)
    # No model weights, test split or external datasets are present.
    manifest = {"max_len": 64, "tokenizer_sha256": sha256(base / "tiny.model"), "splits": {}}
    for name, word in (("train", "훈련"), ("dev", "검증")):
        row = pack_pair(
            {"kind": SFT_KIND, "pair_kind": "original"},
            sp.encode(f"기존 {word} 질문"),
            sp.encode(f"기존 {word} 답변"),
            cfg["special_tokens"],
            cfg["max_len"],
        )
        path = data / f"{name}.jsonl.gz"
        with gzip.open(path, "wb") as stream:
            write_line(stream, row)
        manifest["splits"][name] = {
            "pairs": 1,
            "tokens": len(row["input_ids"]),
            "file_sha256": sha256(path),
        }
    for directory in (base, data):
        save_json(directory / "manifest.json", manifest)
    return base, data, dialogues, sp, cfg


def _groups(count=6, *, size=20):
    return [
        {
            "intent": f"group_{i}",
            "prompts": [f"그룹 {i} 질문 {n}" for n in range(count)],
            "answers": [f"그룹 {i} 답변 {n}" for n in range(3)],
        }
        for i in range(size)
    ]


def _save(directory, groups):
    with (directory / "topics.jsonl").open("wb") as stream:
        for row in groups:
            write_line(stream, row)


def _read(directory, name):
    with gzip.open(directory / f"{name}.jsonl.gz", "rb") as stream:
        return list(map(read_line, stream))


@pytest.mark.parametrize("count", [6, 10])
def test_reproducible_whole_intent_holdout_and_balanced_targets(tmp_path, source, count):
    base, data, dialogues, sp, cfg = source
    output = tmp_path / "out"
    _save(dialogues, _groups(count, size=220))
    report = prepare_sft(base, data, dialogues, output)
    assert json.loads(json.dumps(report)) == report
    assert prepare_sft(base, data, dialogues, tmp_path / "again", seed=42) == report
    other = prepare_sft(base, data, dialogues, tmp_path / "other", seed=43)
    assert other["style_dev_names"] != report["style_dev_names"]
    assert report["manifest_sha256"] == manifest_id(data)
    assert report["tokenizer_sha256"] == sha256(base / "tiny.model")
    assert report["dialogues_sha256"] == data_digest(dialogues)
    assert report["train_intents"] == 198 and report["style_dev_intents"] == 22
    assert report["response_intents"] == 198
    assert report["skipped"] == {"train": 0, "style_dev": 0}
    assert report["source_sha256"]["dev"] == report["splits"]["dev"]["file_sha256"]
    assert report["source_sha256"]["train"] == sha256(data / "train.jsonl.gz")
    assert _read(output, "train")[:1] == _read(data, "train")
    assert {p.name for p in output.iterdir()} == {"train.jsonl.gz", "dev.jsonl.gz", "style_dev.jsonl.gz"}
    for name, n in (("train", 1 + 198 * count), ("dev", 1), ("style_dev", 22 * count)):
        rows = _read(output, name)
        assert len(rows) == n
        assert report["splits"][name] == {
            "pairs": n,
            "tokens": sum(len(r["input_ids"]) for r in rows),
            "file_sha256": sha256(output / f"{name}.jsonl.gz"),
        }
    styles = {i.name: i for i in load_dialogues(dialogues, sp, 64)}
    assignments = {name: {} for name in styles}
    for split, rows in (("train", _read(output, "train")[1:]), ("style_dev", _read(output, "style_dev"))):
        for row in rows:
            name, ids = row["pair_kind"], row["input_ids"]
            assert (name in report["style_dev_names"]) == (split == "style_dev")
            cut = _validate_pair(row, cfg, split)
            assignments[name][tuple(ids[1:cut])] = tuple(ids[cut + 1 : -1])
    for name, intent in styles.items():
        assert set(assignments[name]) == set(intent.prompts)
        distribution = Counter(assignments[name].values())
        assert set(distribution) == set(intent.answers)
        assert sorted(distribution.values()) == ([2, 2, 2] if count == 6 else [3, 3, 4])


def test_exclude_both_roles_across_original_and_style_splits(tmp_path, source):
    base, data, dialogues, sp, cfg = source
    groups = _groups()
    _save(dialogues, groups)
    output = tmp_path / "output"
    held = prepare_sft(base, data, dialogues, output)["style_dev_names"]
    dev = [g for g in groups if "topics/" + g["intent"] in held]
    train = [g for g in groups if g not in dev]
    # Prompt/answer and answer/prompt collisions, including normalized variants.
    dev[0]["prompts"][0] = "기존훈련답변!"
    dev[1]["answers"][0] = "기존 훈련 질문"
    train[0]["prompts"][0] = "기존 검증 답변"
    train[1]["answers"][0] = "기존검증질문!"
    train[2]["prompts"][0] = dev[0]["answers"][0]
    train[3]["answers"][0] = dev[0]["prompts"][4]
    train[4]["answers"][0] = dev[0]["answers"][1]
    _save(dialogues, groups)
    report = prepare_sft(base, data, dialogues, output)
    assert report["skipped"] == {"train": 8, "style_dev": 3}
    assert report["style_dev_names"] == held

    def texts(name):
        result = set()
        for row in _read(output, name):
            ids, cut = row["input_ids"], _validate_pair(row, cfg, name)
            for side in (ids[1:cut], ids[cut + 1 : -1]):
                result.add(normalize(sp.decode(side)))
        return result

    assert texts("train").isdisjoint(texts("dev") | texts("style_dev"))
    assert _read(output, "train")[:1] == _read(data, "train")
    assert _read(output, "dev") == _read(data, "dev")


def test_register_all_compatible_replies_for_grouped_retrieval(source):
    _, _, dialogues, sp, cfg = source
    _save(dialogues, _groups(size=4))
    intents = load_dialogues(dialogues, sp, 64)
    rows = list(retrieval_rows(intents, cfg["special_tokens"]))
    assert len(rows) == len(intents) * 6 * 3
    pairs = []
    for row in rows:
        sep = _validate_pair(row, cfg, "retrieval")
        tokens = row["input_ids"]
        pairs.append((row["pair_kind"], tuple(tokens[1:sep]), tuple(tokens[sep + 1 : -1])))
    assert pairs == [
        (item.name.split("/")[0], q, a) for item in intents for q in item.prompts for a in item.answers
    ]


def test_response_intents_filter_each_role_and_remove_emptied_groups(source):
    _, data, dialogues, sp, cfg = source
    keep, no_prompts, no_answers, held = _groups(size=4)
    keep["prompts"][:2] = ["기존검증답변!", held["answers"][2] + "!"]
    keep["answers"][:2] = ["기존 검증 질문", held["prompts"][3] + "!"]
    no_prompts["prompts"] = ["기존 검증 질문" + "!" * i for i in range(6)]
    no_answers["answers"] = [held["answers"][1] + "!" * i for i in range(3)]
    _save(dialogues, [keep, no_prompts, no_answers, held])
    intents = load_dialogues(dialogues, sp, 64)
    first, _, third, last = intents
    dev, specials = _read(data, "dev"), cfg["special_tokens"]
    assert response_intents(intents, sp, specials, dev) == [
        Intent(first.name, first.prompts[1:], first.answers[1:]),
        third,
        last,
    ]
    assert response_intents(intents, sp, specials, dev, (last.name,)) == [
        Intent(first.name, first.prompts[2:], first.answers[2:])
    ]


def test_response_count_reserves_even_held_out_prompts_removed_from_style_dev(tmp_path, source):
    base, data, dialogues, sp, cfg = source
    groups = _groups(size=3)
    _save(dialogues, groups)
    output = tmp_path / "out"
    held = prepare_sft(base, data, dialogues, output)["style_dev_names"]
    withheld = next(g for g in groups if "topics/" + g["intent"] in held)
    withheld["prompts"][0] = "기존 훈련 질문"
    candidate = next(g for g in groups if g is not withheld)
    candidate["answers"] = ["기존훈련질문" + "!" * i for i in range(3)]
    _save(dialogues, groups)

    report = prepare_sft(base, data, dialogues, output)
    assert report["skipped"]["style_dev"] == 1
    assert report["train_intents"] == 2
    allowed = response_intents(
        load_dialogues(dialogues, sp, 64), sp, cfg["special_tokens"], _read(data, "dev"), held
    )
    assert report["response_intents"] == len(allowed) == 1
    assert allowed[0].name != "topics/" + candidate["intent"]


def test_reject_tiny_holdout_and_overwriting_sources(tmp_path, source):
    base, data, dialogues, _, _ = source
    _save(dialogues, _groups()[:1])
    with pytest.raises(ValueError, match="two dialogue intents"):
        prepare_sft(base, data, dialogues, tmp_path / "output")
    for destination in (base, data, dialogues):
        with pytest.raises(ValueError, match="separate"):
            prepare_sft(base, data, dialogues, destination)


def test_reject_empty_style_split_before_publishing_files(tmp_path, source):
    base, data, dialogues, _, _ = source
    groups = _groups(size=2)
    for i, group in enumerate(groups):
        group["prompts"] = ["기존 훈련 질문" + "!" * (i * 6 + j) for j in range(6)]
    _save(dialogues, groups)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="filtering overlap"):
        prepare_sft(base, data, dialogues, output)
    assert not output.exists()
