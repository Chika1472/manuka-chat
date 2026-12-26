"""Exercise the paired dashboard benchmark with tiny CPU exports."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from benchmarks.v4_generation import ManukaGenerator, compare, severe_repetition, summarize
from manuka.artifacts import copy_artifact, save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.prepare import prepare, sha256
from manuka.v4.model import model_from_config


def test_generation_diagnostics():
    assert severe_repetition("가나다 가나다, 가나다!")
    assert severe_repetition("ABabＡＢ")
    assert not severe_repetition("가가가가가")
    assert not severe_repetition("가나다라마바사")
    prompts = ["가나다", "질문", "나", "다"]
    references = ["가나다", "가나다", "다", "라"]
    replies = [("가나다!", 2, 10), ("가 나 다", 2, 20), ("", 0, 30), ("라라라라라라", 4, 40)]
    scores, values = summarize(replies, prompts, references)
    assert scores["high_prompt_overlap_count"] == 1
    assert scores["severe_repetition_count"] == scores["empty_count"] == 1
    assert scores["unique_reply_count"] == 2
    assert scores["distinct_2"] == pytest.approx(3 / 9)
    assert scores["median_ms"] == 25
    assert scores["p95_ms"] == pytest.approx(38.5)
    assert values["reference_character_rouge_l"] == pytest.approx([1, 1, 0, 2 / 7])
    assert summarize([("", 0, 1)], ["a"], ["b"])[0]["distinct_2"] == 0


@pytest.mark.parametrize("decoder_only", [False, True])
def test_generation_pairs_real_dashboard_calls_and_excludes_warmup(tmp_path, monkeypatch, decoder_only):
    source = tmp_path / "pairs.csv"
    source.write_text("Q,A,label\n" + "".join(f"질문{i},답변{i},0\n" for i in range(30)), encoding="utf-8")
    sp = train_tokenizer(source, tmp_path / "tiny", 512)
    v3, v4, data = tmp_path / "v3", tmp_path / "v4", tmp_path / "data"
    for path, temperature in ((v3, 0.7), (v4, 0.9)):
        path.mkdir()
        cfg = {
            **asdict(ModelConfig(sp.get_piece_size(), 16, 1, 4, 2, max_len=32, dropout=0)),
            "model_type": f"manuka_{path.name}",
            "matching": {"layer": 1, "dimension": 8},
            "special_tokens": special_tokens(sp),
            "tokenizer_model": "tiny.model",
            "generation": {"temperature": temperature, "min_new_tokens": 1},
        }
        copy_artifact(tmp_path / "tiny.model", path)
        save_json(path / "config.json", cfg)
        torch.save(model_from_config(cfg).state_dict(), path / "model.pt")
    prepare(source, v3, data)
    for path in (v3, v4):
        copy_artifact(data / "manifest.json", path)
    (v4 / "dialogue.pt").write_bytes(b"tiny dialogue fixture")

    calls = []
    generate = ManukaGenerator.generate_reply

    def reply(ids, *, seed, max_new_tokens):
        # Select a reply for the warmups and only the first measured prompt.
        return ids[:1] if seed <= 13243 else None

    def record(self, prompt, **kwargs):
        calls.append((self.model_dir.name, prompt, kwargs))
        if self.model_dir.name == "v4":
            self.response = SimpleNamespace(reply=reply)
            return generate(self, prompt, **kwargs)
        result = generate(self, prompt, **kwargs)
        # Older dashboard results did not identify a source.
        return SimpleNamespace(text=result.text, token_count=result.token_count)

    monkeypatch.setattr(ManukaGenerator, "generate_reply", record)
    # Only measured calls consume the outer clock, in v3/v4/v4/v3 order.
    clock = iter([0, 2, 3, 4, 5, 7, 8, 12])
    monkeypatch.setattr("benchmarks.v4_generation.time", SimpleNamespace(perf_counter=clock.__next__))
    mode = {"decoder_only": True} if decoder_only else {}
    report = compare(v4, v3, data, limit=2, candidates=2, max_new_tokens=3, **mode)
    json.dumps(report, allow_nan=False)
    assert report["generation"]["use_dialogue"] is not decoder_only
    assert all(options["use_dialogue"] is not decoder_only for _, _, options in calls)
    assert report["dialogue_sha256"] == {"v4": sha256(v4 / "dialogue.pt")}
    assert report["scores"]["v3"]["source_counts"] == {"decoder": 2, "dialogue": 0}
    selected = 0 if decoder_only else 1
    assert report["scores"]["v4"]["source_counts"] == {"decoder": 2 - selected, "dialogue": selected}
    assert report["scores"]["v3"]["median_ms"] == 3000
    assert report["scores"]["v4"]["median_ms"] == 1500
    assert report["median_speedup_v3_over_v4"] == 2
    assert report["warmup_per_model"] == report["prompts"] == 2
    assert len(calls) == 8
    assert [name for name, _, _ in calls[4:]] == ["v3", "v4", "v4", "v3"]
    for i, seed in enumerate((13243, 13256)):
        left, right = calls[4 + 2 * i : 6 + 2 * i]
        assert left[1:] == right[1:]
        assert left[2]["seed"] == seed and left[2]["candidate_count"] == 2
        assert left[2]["temperature"] == 0.7 and left[2]["max_new_tokens"] == 3
    assert report["paired_v4_minus_v3"]["reference_character_rouge_l"]["prompt_clusters"] == 2
    with pytest.raises(ValueError, match="v4 checkpoint"):
        compare(v3, v3, data, limit=1)
