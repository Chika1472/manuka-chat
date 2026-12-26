"""Cold exclusion checks with synthetic training rows and no decoder updates."""

import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from manuka.v4.dialogues import Intent
from manuka.v5 import exclusion
from manuka.v5.preferences import Preference

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
EXAMPLES = [
    ("가족 사진", "앨범을 펼쳐요."),
    ("문패 AB12", "글씨가 잘 보여요."),
    ("화분 이름", "초록 잎이에요."),
    ("나무 의자", "천으로 닦아요."),
]


class Tokenizer:
    """One deliberate alias makes the decoded form differ from the original."""

    def encode(self, text, out_type=int):
        return [ord(c) + 5 for c in text.replace("화분 이름", "식물 별칭")]

    def decode(self, ids):
        return "".join(chr(t - 5) for t in ids)

    def get_piece_size(self):
        return 0x110005


SP = Tokenizer()
SAFE = Preference(*(tuple(SP.encode(s)) for s in ("질문", "답변", "대안")))


def write_smoke(path, examples):
    path.write_text(
        "".join(json.dumps(dict(prompt=q, reference=a)) + "\n" for q, a in examples),
        encoding="utf-8-sig",
    )


def write_sft(directory, question="서랍", answer="열어요."):
    ids = [1, *SP.encode(question), 2, *SP.encode(answer), 3]
    labels = [-100] * (ids.index(2) + 1) + ids[ids.index(2) + 1 :]
    with gzip.open(directory / "train.jsonl.gz", "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"input_ids": ids, "labels": labels}) + "\n")


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    path = tmp_path / "public.jsonl"
    monkeypatch.setattr(exclusion, "SMOKE_PATH", path)
    write_smoke(path, EXAMPLES)
    write_sft(tmp_path)
    return tmp_path


def test_guard_is_read_only_and_checks_whole_sides(prepared):
    write_sft(prepared, question="나무 의자도 있어요.", answer="가족 사진관")
    path = prepared / "train.jsonl.gz"
    before = path.read_bytes()
    for pairs in (None, [], [SAFE]):
        assert exclusion.guard_training(prepared, pairs, SP, SPECIALS) is None
    assert path.read_bytes() == before


def test_project_reservations_are_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert exclusion.SMOKE_PATH == Path(exclusion.__file__).resolve().parents[2] / "benchmarks/v5_smoke.jsonl"
    # Read the checked-in inputs at runtime without mirroring their text in tests.
    rows = [json.loads(line) for line in exclusion.SMOKE_PATH.read_text(encoding="utf-8-sig").splitlines()]
    assert len(rows) == 4
    check = exclusion._checker(SP)
    for row in rows:
        for field in ("prompt", "reference"):
            with pytest.raises(ValueError, match="probe.*smoke"):
                check(SP.encode(row[field]), "probe")


@pytest.mark.parametrize("field", ["question", "answer"])
@pytest.mark.parametrize("text", ["나무 의자", "천 으로 닦아 요!", "ㄱ ㅏ족 사진", "문패 ａＢ１２"])
def test_check_both_sft_roles_after_normalization(prepared, field, text):
    write_sft(prepared, **{field: text})
    with pytest.raises(ValueError, match=f"{field}.*smoke") as error:
        exclusion.guard_training(prepared, [], SP, SPECIALS)
    assert text not in str(error.value)


@pytest.mark.parametrize("field", ["prompt", "chosen", "rejected"])
@pytest.mark.parametrize("text", ["화분  이름!", "식물 별 칭", "앨범을\u200b펼쳐요!", "초록 잎이에요."])
def test_check_all_preference_roles_original_and_roundtrip(prepared, field, text):
    pair = replace(SAFE, **{field: tuple(SP.encode(text))})
    with pytest.raises(ValueError, match=f"Preference 2 {field}.*smoke"):
        exclusion.guard_training(prepared, [SAFE, pair], SP, SPECIALS)
    with pytest.raises(ValueError, match=f"Preference 2 {field}.*smoke"):
        exclusion.guard_preferences([SAFE, pair], SP, SPECIALS)


def test_missing_or_incomplete_reservations_fail_closed(prepared, monkeypatch):
    for rows in ([], EXAMPLES[:3], [*EXAMPLES[:3], EXAMPLES[0]], [*EXAMPLES[:3], ("", "빈칸")]):
        write_smoke(exclusion.SMOKE_PATH, rows)
        with pytest.raises(ValueError, match="smoke"):
            exclusion.guard_training(prepared, [SAFE], SP, SPECIALS)
    monkeypatch.setattr(exclusion, "SMOKE_PATH", prepared / "missing.jsonl")
    with pytest.raises(FileNotFoundError):
        exclusion.guard_training(prepared, [], SP, SPECIALS)


def test_incomplete_training_cannot_bypass_guard(prepared):
    with pytest.raises(FileNotFoundError):
        exclusion.guard_training(prepared / "missing", [], SP, SPECIALS)
    write_sft(prepared, answer="")
    with pytest.raises(ValueError, match="invalid content"):
        exclusion.guard_training(prepared, [], SP, SPECIALS)
    with gzip.open(prepared / "train.jsonl.gz", "wb") as stream:
        stream.write(b'{"input_ids":[1,5,2,6,2,7,3]}\n')
    with pytest.raises(ValueError, match="expected BOS"):
        exclusion.guard_training(prepared, [], SP, SPECIALS)


def test_reject_alternate_targets_and_late_overlap(prepared):
    path = prepared / "train.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        row = json.loads(next(stream))
    changed = dict(row, labels=[-100] * len(row["labels"]))
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(changed) + "\n")
    with pytest.raises(ValueError, match="labels"):
        exclusion.guard_training(prepared, None, SP, SPECIALS)

    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
        stream.write(json.dumps({"input_ids": [1, 11, 2, *SP.encode(EXAMPLES[-1][1]), 3]}) + "\n")
    with pytest.raises(ValueError, match=":2 answer.*smoke"):
        exclusion.guard_training(prepared, [], SP, SPECIALS)


@pytest.mark.parametrize("role,text", [("prompts", "ㄱ ㅏ족 사진"), ("answers", "앨범을 펼쳐요!")])
def test_rebuild_checks_unsampled_dialogue_alternatives(prepared, monkeypatch, role, text):
    from manuka.v5 import response

    # A clean SFT sample does not guarantee that the remaining alternatives are clean.
    exclusion.guard_training(prepared, (), SP, SPECIALS)
    first = Intent("safe", (SAFE.prompt,), (SAFE.chosen,))
    other = Intent("other", (SAFE.chosen,), (SAFE.rejected,))
    extra = (*getattr(other, role), tuple(SP.encode(text)))
    other = replace(other, **{role: extra})
    monkeypatch.setattr(response, "load_dialogues", lambda *_: [first, other])
    monkeypatch.setattr(SP, "serialized_model_proto", lambda: b"fixture", raising=False)
    manifest = {"tokenizer_sha256": hashlib.sha256(b"fixture").hexdigest()}
    (prepared / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=f"Response intent 2 {role} 2.*smoke"):
        response.fit_response(SimpleNamespace(max_len=64, sep=2), SP, prepared, prepared)
    assert not (prepared / "dialogue.pt").exists()


def test_loop_pilot_rejects_leak_before_sampling_training_rows(prepared, monkeypatch):
    from benchmarks import v5_loop

    cfg = dict(
        model_type="manuka_v4", n_layers=3, matching={"layer": 1},
        tokenizer_model="stub.model", special_tokens=SPECIALS,
    )
    (prepared / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (prepared / "manifest.json").write_text("{}", encoding="utf-8")
    write_sft(prepared, answer=EXAMPLES[1][1])
    monkeypatch.setattr(v5_loop, "checkpoint_tokenizer", lambda *_: SP)
    monkeypatch.setattr(v5_loop, "checked_split", lambda _, name, *_rest: name)

    def dev_only(name, *_):
        assert name == "dev"
        return []

    monkeypatch.setattr(v5_loop, "_sample", dev_only)
    with pytest.raises(ValueError, match="answer.*smoke"):
        v5_loop.benchmark(prepared, prepared, steps=1)


def test_standalone_memory_rejects_overlap_before_loading_decoder(prepared, monkeypatch):
    from manuka.v5 import memory

    cfg = dict(model_type="manuka_v5", special_tokens=SPECIALS)
    (prepared / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (prepared / "manifest.json").write_text("{}", encoding="utf-8")
    write_sft(prepared, question=EXAMPLES[3][0])
    monkeypatch.setattr(memory, "_tokenizer", lambda *_: SP)
    with pytest.raises(ValueError, match="question.*smoke"):
        memory.build_memory(prepared, prepared, device="cpu")
    assert not (prepared / "memory.pt").exists()
