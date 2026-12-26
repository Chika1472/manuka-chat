"""Synthetic CPU-only checks for blind dialogue generation and independent ballots."""

import gzip
import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from benchmarks import v4_blind as blind
from manuka.artifacts import copy_artifact, save_json
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.prepare import prepare
from manuka.v4.dialogues import data_digest


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def paths(tmp_path):
    base, model, data, extra, output = (tmp_path / name for name in ("v3", "v4", "data", "extra", "result"))
    extra.mkdir()
    source = tmp_path / "pairs.csv"
    source.write_text("Q,A,label\n" + "".join(f"질문{i},대답{i},0\n" for i in range(30)), encoding="utf-8")
    sp = train_tokenizer(source, tmp_path / "tiny", 512)
    for directory in (base, model):
        directory.mkdir()
        copy_artifact(tmp_path / "tiny.model", directory)
        cfg = dict(
            model_type=f"manuka_{directory.name}",
            special_tokens=special_tokens(sp),
            tokenizer_model="tiny.model",
            vocab_size=sp.get_piece_size(),
            max_len=32,
        )
        save_json(directory / "config.json", cfg)
        (directory / "model.pt").write_bytes(b"synthetic")
    prepare(source, base, data)
    copy_artifact(data / "manifest.json", base)
    with gzip.open(data / "train.jsonl.gz", "rb") as stream:
        ids = json.loads(next(stream))["input_ids"]
    first = sp.decode(ids[1 : ids.index(2)])
    write(
        extra / "intents.jsonl", [dict(intent="질문", prompts=["어제", "오늘", "내일", "나", "너", "ＡＢ"])]
    )
    prompts = ["새벽", first + "!", "낮", "a b!", "저녁", "밤", "밤?"]
    items = [dict(id=f"q{i}", prompt=p, intent="질문", reference="비공개") for i, p in enumerate(prompts)]
    evaluation = write(tmp_path / "synthetic.jsonl", items)
    return dict(model=model, base=base, data=data, prompts=evaluation, extra=extra, output=output)


@pytest.fixture
def sample(paths, monkeypatch):
    calls = []

    def load(directory, device):
        assert device == "cpu"
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))

        def reply(prompt, *, seed):
            calls.append((directory.name, prompt, seed))
            result = SimpleNamespace(text=prompt + ("입니다" if directory == paths["base"] else "이에요"))
            if directory == paths["model"]:
                result.source = "dialogue"
            return result

        return SimpleNamespace(cfg=cfg, generate_reply=reply, generation_defaults={"candidate_count": 4})

    monkeypatch.setattr(blind, "_load", load)
    return paths, calls


def test_real_dashboard_generation_on_tiny_cpu_checkpoints(paths):
    import torch

    from manuka.config import ModelConfig
    from manuka.v4.model import model_from_config

    def unblind(directory):
        keys = blind._indexed(directory / "key.jsonl")
        return {
            uid: {keys[uid][side]: row[side] for side in ("A", "B")}
            for uid, row in blind._indexed(directory / "blind.jsonl").items()
        }

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for name in ("base", "model"):
            directory = paths[name]
            cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            cfg.update(asdict(ModelConfig(cfg["vocab_size"], 16, 1, 4, 2, max_len=32, dropout=0)))
            cfg["matching"] = {"layer": 1, "dimension": 8}
            cfg["generation"] = {"candidate_count": 2, "max_new_tokens": 3, "min_new_tokens": 1}
            save_json(directory / "config.json", cfg)
            torch.save(model_from_config(cfg).state_dict(), directory / "model.pt")
        meta = blind.generate(**paths)
        replay = paths["output"].with_name("replay")
        blind.generate(**{**paths, "output": replay})
        assert unblind(paths["output"]) == unblind(replay)
    finally:
        torch.set_num_threads(previous)
    assert meta["source_counts"] == {"v3": {"decoder": 4}, "v4": {"decoder": 4}}
    assert all(check["generation"]["candidate_count"] == 2 for check in meta["checkpoints"].values())


def test_default_generation_and_blind_cli(sample, monkeypatch):
    args, calls = sample
    out = args["output"]
    cmd = ["v4_blind", str(args["model"])]
    for k in ("base", "data", "prompts", "extra", "output"):
        cmd.extend([f"--{k}", str(args[k])])
    monkeypatch.setattr(sys, "argv", cmd)
    blind.main()
    rows, key, excluded = (blind._indexed(out / name) for name in blind.FILES)
    assert set(rows) == set(key) == {"q0", "q2", "q4", "q5"}
    assert [row["A"] for row in key.values()].count("v3") == 2
    assert excluded["q1"]["sources"] == ["train.jsonl.gz"]
    assert excluded["q3"]["sources"] == ["intents.jsonl"]
    assert excluded["q6"]["reason"] == "duplicate_prompt"
    assert all(row["scored"] is False for row in excluded.values())
    assert len(calls) == 8
    for i, (uid, row) in enumerate(rows.items()):
        assert set(row) == {"id", "prompt", "intent", "A", "B"}
        seed = 13243 + int(uid[1:]) * 13
        assert key[uid]["seed"] == seed
        assert calls[2 * i : 2 * i + 2] == [(v, row["prompt"], seed) for v in ("v3", "v4")]
        assert row["A"].endswith("입니다") == (key[uid]["A"] == "v3")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["source_counts"] == {"v3": {"decoder": 4}, "v4": {"dialogue": 4}}
    assert meta["dialogue_data_sha256"] == data_digest(args["extra"])
    assert (meta["eligible"], meta["excluded"]) == (4, 3)
    assert "비공개" not in (out / "blind.jsonl").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        blind.generate(**args)


def test_judgment_cli_decodes_winners_and_resamples_whole_prompts(sample, monkeypatch):
    args, calls = sample
    blind.generate(**args)
    out = args["output"]
    key = blind._indexed(out / "key.jsonl")

    def ballot(name, votes):
        judgments = []
        for (uid, row), vote in zip(key.items(), votes, strict=True):
            winner = {"v3": "A" if row["A"] == "v3" else "B", "v4": "A" if row["A"] == "v4" else "B"}
            judgments.append(dict(id=uid, winner=winner.get(vote, vote)))
        return write(out / name, reversed(judgments))

    first = ballot("first.jsonl", ("v4", "v4", "tie", "both_bad"))
    second = ballot("second.jsonl", ("v4", "v3", "tie", "both_bad"))
    monkeypatch.setattr(
        sys, "argv", ["v4_blind", "--output", str(out), "--judgments", str(first), str(second)]
    )
    blind.main()
    assert len(calls) == 8  # Reporting never reopens a model.
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["votes"] == {"v3": 1, "v4": 3, "tie": 2, "both_bad": 2}
    assert summary["strict_majority"] == {"v3": 0, "v4": 1, "tie": 1, "both_bad": 1, "no_majority": 1}
    assert summary["unanimous_prompts"] == 3
    assert summary["v4_minus_v3_vote_share"]["difference"] == 0.25
    assert summary["v4_minus_v3_vote_share"]["ci95"] == [0, 0.75]
    assert summary == blind.report(out, [first, second])


def test_reject_invalid_ballots_and_changed_artifacts(sample):
    args, _ = sample
    blind.generate(**args)
    out = args["output"]
    votes = [dict(id=uid, winner="tie") for uid in blind._indexed(out / "blind.jsonl")]
    judge = out / "judge.jsonl"
    for invalid, match in (
        (votes[:-1], "missing IDs"),
        (votes + [dict(id="q1", winner="B")], "unexpected IDs"),
        (votes + [votes[0]], "duplicate ID"),
        ([dict(votes[0], winner="v4"), *votes[1:]], "invalid winner"),
    ):
        with pytest.raises(ValueError, match=match):
            blind.report(out, [write(judge, invalid)])
    write(judge, votes)
    with pytest.raises(ValueError, match="separate"):
        blind.report(out, [judge, judge])
    (out / "key.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed comparison"):
        blind.report(out, [judge])


def test_reject_partial_overlap_audit(sample):
    args, calls = sample
    write(args["extra"] / "bad.jsonl", [dict(prompts=["ok", None])])
    with pytest.raises(ValueError, match="prompts list"):
        blind.generate(**args)
    assert not calls


def test_v4_dialogue_data_must_match_checkpoint(sample):
    args, calls = sample
    path = args["model"] / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["dialogue"] = {"data_sha256": data_digest(args["extra"])}
    save_json(path, cfg)
    write(args["extra"] / "unexpected.jsonl", [dict(prompts=["추가"])])
    with pytest.raises(ValueError, match="checkpoint dialogue data"):
        blind.generate(**args)
    assert not calls and not args["output"].exists()
