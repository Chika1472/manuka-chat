"""Tiny synthetic checkpoints and ballots for grouped v5 evaluation."""

import gzip
import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from benchmarks import v5_blind as blind
from manuka.artifacts import copy_artifact, save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.prepare import prepare
from manuka.v4.dialogues import data_digest


def write(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 1)
    data, base, model, extra, preferences = (tmp_path / n for n in ("replay", "v4", "v5", "bank", "pairs"))
    for folder in (base, model, extra, preferences):
        folder.mkdir()
    source = tmp_path / "qa.csv"
    source.write_text("Q,A,label\n" + "".join(f"질문{i},답{i},0\n" for i in range(25)), encoding="utf-8")
    sp = train_tokenizer(source, tmp_path / "tok", 512)
    write(extra / "a.jsonl", [dict(intent="chat", prompts=list("abcdef"), answers=["하나", "둘", "셋"])])
    write(preferences / "a.jsonl", [dict(prompt="어제", chosen="오늘", rejected="내일", reason="시점")])
    for folder in (base, model):
        copy_artifact(tmp_path / "tok.model", folder)
        cfg = asdict(ModelConfig(sp.get_piece_size(), 16, 3, 4, 2, max_len=48, dropout=0))
        cfg.update(
            model_type=f"manuka_{folder.name}",
            special_tokens=special_tokens(sp),
            tokenizer_model="tok.model",
            matching={"layer": 1, "dimension": 8},
            generation={"candidate_count": 2, "max_new_tokens": 3},
        )
        if folder == model:
            cfg["loop"] = {"start": 2, "end": 2, "passes": 2}
            cfg["training"] = dict(
                pilot=True,
                preferences_sha256=data_digest(preferences),
                prepared={"dialogues_sha256": data_digest(extra)},
            )
        save_json(folder / "config.json", cfg)
        (folder / "model.pt").write_bytes(b"fixture")
    prepare(source, base, data)
    for folder in (base, model):
        copy_artifact(data / "manifest.json", folder)
    with gzip.open(data / "train.jsonl.gz", "rb") as stream:
        ids = json.loads(next(stream))["input_ids"]
    replay_answer = sp.decode(ids[ids.index(2) + 1 : -1])
    examples = ["새벽", "낮", "저녁", "밤", "밤?", "Ｂ!", "둘", "어제", "오 늘", "내일", replay_answer]
    prompts = write(
        tmp_path / "evaluation.jsonl",
        [
            dict(id=i, group=i // 2, prompt=q, intent="질문", reference="비공개")
            for i, q in enumerate(examples)
        ],
    )
    return dict(
        base=base,
        model=model,
        data=data,
        extra=[extra],
        preferences=preferences,
        output=tmp_path / "output",
        prompts=prompts,
    )


@pytest.fixture
def generated(paths, monkeypatch):
    calls = []

    def load(directory, device, *, decoder_only):
        assert device == "cpu"
        assert not decoder_only

        def reply(prompt, *, seed):
            calls.append((prompt, seed))
            return SimpleNamespace(text=directory.name if prompt != "밤" else "같음", source="decoder")

        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        return SimpleNamespace(
            cfg=cfg, generate_reply=reply, generation_defaults=cfg["generation"], memory=None, response=None
        )

    monkeypatch.setattr(blind, "_load", load)
    meta = blind.generate(**paths)
    assert len(calls) == 8 and calls[:4] == calls[4:]
    assert (meta["eligible"], meta["excluded"], meta["identical"]) == (4, 7, 1)
    return paths["output"]


def test_masking_overlap_and_balanced_positions(generated):
    judged, key, excluded = (blind._indexed(generated / name) for name in blind.FILES)
    assert list((generated / "judge").iterdir()) == [generated / "judge/blind.jsonl"]
    assert set(judged) == set(key)
    assert {r["source_id"] for r in key.values()} == set(range(4))
    assert sum(row["A"] == "v5" for row in key.values()) == 2
    for uid, item in judged.items():
        assert set(item) == {"id", "prompt", "intent", "A", "B"}
        assert type(uid) is int and len(str(uid)) == 9
        assert key[uid]["seed"] == 13243 + key[uid]["source_id"] * 13
        if key[uid]["source_id"] != 3:
            assert item["A"] == key[uid]["A"]
    assert excluded[4]["reason"] == "duplicate_prompt"
    assert all(excluded[i]["reason"] == "training_overlap" for i in range(5, 11))


def test_limit_counts_eligible_rows_and_preserves_seed_offsets(generated, paths):
    rows = list(blind._records(paths["prompts"]).values())
    write(paths["prompts"], [rows[-1], *rows[:-1]])  # The first row is a replay answer.
    paths["output"] = generated.with_name("partial")
    meta = blind.generate(**paths, limit=1, seed=70)
    assert (meta["eligible"], meta["excluded"], meta["omitted"], meta["contrast_groups"]) == (1, 7, 3, 1)
    key = json.loads((paths["output"] / "private/key.jsonl").read_text(encoding="utf-8"))
    assert (key["source_id"], key["seed"]) == (0, 83)
    judge = write(paths["output"] / "vote.jsonl", [dict(id=key["id"], winner="tie")])
    assert blind.report(paths["output"], [judge])["v5_minus_v4_vote_share"]["ci95"] is None


def test_clustered_ballots_and_cli(generated, monkeypatch):
    key = blind._indexed(generated / "private/key.jsonl")
    ids = sorted(key, key=lambda uid: key[uid]["source_id"])
    winners = ["A" if key[i]["A"] == "v5" else "B" for i in ids[:2]]
    ballots = [dict(id=i, winner=w) for i, w in zip(ids, [*winners, "both_bad", "tie"], strict=True)]
    judge = write(generated / "judge.jsonl", reversed(ballots))
    monkeypatch.setattr(sys, "argv", ["v5_blind", "--output", str(generated), "--judgments", str(judge)])
    blind.main()
    summary = json.loads((generated / "private/summary.json").read_text(encoding="utf-8"))
    assert summary["votes"] == {"v4": 0, "v5": 2, "both_bad": 1, "tie": 1}
    assert summary["v5_minus_v4_vote_share"] == {"difference": 0.5, "ci95": [0, 1], "contrast_groups": 2}
    second = write(generated / "second.jsonl", [dict(id=ids[0], winner="tie"), *ballots[1:]])
    assert blind.report(generated, [judge, second])["strict_majority"]["no_majority"] == 1
    # Opposite preferences within a group always cancel in a group bootstrap.
    opposite = dict(id=ids[0], winner="A" if winners[0] == "B" else "B")
    write(second, [opposite, *ballots[1:]])
    assert blind.report(generated, [second])["v5_minus_v4_vote_share"]["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="eligible IDs"):
        blind.report(generated, [write(second, ballots[:-1])])
    with pytest.raises(ValueError, match="Identical"):
        blind.report(generated, [write(second, [*ballots[:-1], dict(id=ids[3], winner="A")])])
    (generated / "judge/blind.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        blind.report(generated, [judge])


def test_reject_ambiguous_and_stale_votes(generated):
    ballots = [dict(id=uid, winner="tie") for uid in blind._indexed(generated / "judge/blind.jsonl")]
    judge = generated / "judge.jsonl"
    for row, error in (
        (dict(id=1, winner="tie"), "eligible IDs"),
        (dict(id=str(ballots[0]["id"]), winner="tie"), "invalid or duplicate ID"),
        (dict(ballots[0], winner="v5"), "Invalid winner"),
        (dict(ballots[0], note="both"), "fields"),
        (ballots[1], "duplicate ID"),
    ):
        with pytest.raises(ValueError, match=error):
            blind.report(generated, [write(judge, [row, *ballots[1:]])])
    judge.write_text('{"id":1,"winner":"A","winner":"B"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        blind.report(generated, [judge])
    with pytest.raises(ValueError, match="separate judgment"):
        blind.report(generated, [judge, judge])
    assert not (generated / "private/summary.json").exists()


def test_reject_inconsistent_inputs_before_loading(paths):
    with pytest.raises(ValueError, match="Expected a v4"):
        blind.generate(**{**paths, "base": paths["model"]})
    write(paths["extra"][0] / "new.jsonl", [])
    with pytest.raises(ValueError, match="checkpoint dialogue data"):
        blind.generate(**paths)
    assert not paths["output"].exists()


def test_reject_mismatched_preference_digest_before_loading(paths):
    write(paths["preferences"] / "a.jsonl", [])
    with pytest.raises(ValueError, match="Preference files"):
        blind.generate(**paths)
    assert not paths["output"].exists()


def test_tiny_real_decoders(paths, monkeypatch, capsys):
    import torch

    from manuka.v4.model import model_from_config
    from manuka.v5.checkpoint import export_model, load_model

    base = paths["base"]
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    torch.save(model_from_config(cfg).state_dict(), base / "model.pt")
    net, cfg = load_model(base)
    paths["model"] = base.with_name("한글 경로")
    export_model(net, cfg, base, paths["model"], training={"pilot": True})
    # A training-only bundle can retain v4 bank metadata without the bank itself.
    cfg["dialogue"] = {"data_sha256": data_digest(paths["extra"][0])}
    save_json(base / "config.json", cfg)
    args = ["v5_blind", str(paths["model"]), "--limit", "2", "--decoder-only"]
    for name in ("base", "data", "preferences", "output", "prompts", "extra"):
        args.extend([f"--{name}", str(paths[name][0] if name == "extra" else paths[name])])
    monkeypatch.setattr(sys, "argv", args)
    blind.main()
    public = json.loads(capsys.readouterr().out)
    assert public == {"eligible": 2, "excluded": 7, "omitted": 2, "judge_file": "judge/blind.jsonl"}
    meta = json.loads((paths["output"] / "private/metadata.json").read_text(encoding="utf-8"))
    assert (meta["eligible"], meta["omitted"]) == (2, 2)
    assert meta["checkpoints"]["v5"]["pilot"]
    assert all(c["sources"] == {"decoder": 2} for c in meta["checkpoints"].values())
    assert all(not c["response_bank"] and not c["memory"] for c in meta["checkpoints"].values())
    with pytest.raises(FileExistsError):
        blind.generate(**paths)

    def unblind(output):
        rows, key = (blind._indexed(output / name) for name in blind.FILES[:2])
        return {(k["source_id"], k[side]): rows[uid][side] for uid, k in key.items() for side in ("A", "B")}

    first = unblind(paths["output"])
    paths["output"] = base.with_name("rerun")
    blind.generate(**paths, decoder_only=True, limit=2)
    assert first == unblind(paths["output"])
    cfg["generation"]["temperature"] = 0.123
    save_json(base / "config.json", cfg)
    paths["output"] = base.with_name("mismatched")
    with pytest.raises(ValueError, match="identical sampling settings"):
        blind.generate(**paths, decoder_only=True, limit=1)
    assert not paths["output"].exists()
