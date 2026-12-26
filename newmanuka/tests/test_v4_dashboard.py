"""Small CPU checkpoints exercise the shared inference API and Streamlit defaults."""

import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.prepare import manifest_id, sha256
from manuka.v4 import response
from manuka.v4.memory import TokenMemory
from manuka.v4.model import ManukaV4, model_from_config

DASHBOARD = Path(__file__).resolve().parents[1] / "streamlit-dashboard"
sys.path.insert(0, str(DASHBOARD))
import manuka_inference as inference  # noqa: E402


@pytest.fixture
def checkpoint(tmp_path):
    folder = tmp_path / "model" / "manuka-model-v4"
    folder.mkdir(parents=True)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("질문입니다.\n대답입니다.\n안녕하세요!\n", encoding="utf-8")
    sp = train_tokenizer(corpus, folder / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 2, 4, 2, max_len=32)),
        "model_type": "manuka_v4",
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
        "matching": {"dimension": 8, "layer": 1},
        "adapter": {"rank": 4},
        "ranking": {"character": 1.0},
        "generation": {"candidate_count": 3, "max_new_tokens": 5, "min_new_tokens": 1},
        "training": {"calibration": {"memory": {}}},
    }
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    manifest = {"tokenizer_sha256": sha256(folder / "tiny.model")}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5)
        torch.save(ManukaV4.from_config(cfg).state_dict(), folder / "model.pt")
    memory = TokenMemory(
        torch.zeros(16), torch.eye(16, 4), torch.eye(4), torch.arange(5, 9)
    )
    torch.save(
        {
            "state": memory.state_dict(),
            "mixture": {"temperature": 1.1, "scale": 18.0, "weight": 0.25},
            "model_sha256": sha256(folder / "model.pt"),
            "manifest_sha256": manifest_id(folder),
        },
        folder / "memory.pt",
    )
    return folder


@pytest.fixture
def dialogue(checkpoint, monkeypatch):
    gen = inference.ManukaGenerator(checkpoint, device="cpu")
    examples = checkpoint.parent / "examples"
    examples.mkdir()
    with (examples / "examples.jsonl").open("w", encoding="utf-8") as stream:
        for intent, short, long, answer in [
            ("ask", "질문", "질문입니다", "답"),
            ("hello", "안녕", "안녕하세요", "안녕"),
        ]:
            row = {
                "intent": intent,
                "prompts": [s + p for s in (short, long) for p in ("", ".", "!")],
                "answers": [answer + p for p in ("", ".", "!")],
            }
            print(json.dumps(row), file=stream)
    gen.cfg["dialogue"] = response.fit_response(gen.model, gen.sp, examples, checkpoint)
    (checkpoint / "config.json").write_text(json.dumps(gen.cfg), encoding="utf-8")
    load = Mock(wraps=response.load_response)
    monkeypatch.setattr(response, "load_response", load)
    return load


def test_cpu_v4_sampling_and_selection(checkpoint, monkeypatch):
    gen = inference.ManukaGenerator(checkpoint, device="cpu")
    assert gen.info()["model_type"] == "manuka_v4"
    assert isinstance(gen.model, ManukaV4) and not gen.model.training
    assert isinstance(gen.memory, TokenMemory) and gen.memory.temperature == 1.1
    assert len(gen.model.character_table) == gen.sp.get_piece_size()
    assert "질" in "".join(gen.model.character_table)
    attention = gen.model.blocks[0].attn
    assert (
        attention.q_proj.weight.untyped_storage().data_ptr()
        == attention.k_proj.weight.untyped_storage().data_ptr()
    )

    sampled = []
    draw = inference.sample_filtered

    def record(*args, **kwargs):
        sampled.append(draw(*args, **kwargs))
        return sampled[-1]

    monkeypatch.setattr(inference, "sample_filtered", record)
    gen.generate_reply("질문", seed=7)
    assert sampled and all(len(row) == 3 for row in sampled)
    first = [row[0] for row in sampled]
    sampled.clear()
    gen.generate_reply("질문", candidate_count=1, seed=7)
    assert [row[0] for row in sampled] == first
    assert gen._select_reply([1, 5, 2], [[6, 3], [7, 3]]) in ([6], [7])
    assert (
        gen.sample_next_token(torch.full((gen.sp.get_piece_size(),), -torch.inf), [])
        == gen.eos
    )


def test_only_v4_multi_candidate_selection_repairs_incomplete_sentences(checkpoint):
    gen = inference.ManukaGenerator(checkpoint, device="cpu")
    prompt = [gen.bos, *gen.encode_text("질문"), gen.sep]
    fragment = gen.encode_text("질문")
    answer = gen.encode_text("안녕하세요!")
    truncated = answer + fragment
    assert gen._select_reply(prompt, [fragment, truncated]) == answer
    assert gen._select_reply(prompt, [truncated]) == truncated
    assert gen._select_reply(prompt, [fragment, fragment]) == fragment
    assert gen._select_reply(prompt, [[], [gen.eos]]) == []
    for kind in ("manuka_v3", "gpt_scratch"):
        gen.model = model_from_config({**gen.cfg, "model_type": kind})
        assert gen._select_reply(prompt, [fragment, truncated]) == fragment


def test_small_context_keeps_question_for_prompt_attention(checkpoint, dialogue):
    gen = inference.ManukaGenerator(checkpoint, device="cpu")
    question = "안녕하세요!"
    tokens = gen.encode_text(question)
    assert len(tokens) > 1
    gen.response.reply = reply = Mock(return_value=None)
    result = gen.generate_reply(question, seed=4, max_ctx=len(tokens) + 7, max_new_tokens=64)
    reply.assert_called_once_with(tokens, max_new_tokens=4, seed=4)
    assert result.prompt_token_count == len(tokens)
    assert result.token_count <= 5


def test_dialogue_respects_prompt_budget_and_decoder_opt_out(checkpoint, dialogue):
    gen = inference.ManukaGenerator(checkpoint, device="cpu")
    dialogue.assert_called_once_with(checkpoint.resolve(), gen.model)
    prompt = "안녕하세요! " * 10 + "질문"
    n = len(gen.encode_text("질문"))
    gen.response.reply = reply = Mock(wraps=gen.response.reply)
    result = gen.generate_reply(prompt, seed=42, max_ctx=n + 7, max_new_tokens=5)
    reply.assert_called_once_with(
        gen.encode_text(prompt)[-n:], max_new_tokens=4, seed=42
    )
    assert result.source == "dialogue" and result.text in ("답", "답!", "답.")
    assert result.prompt_token_count == n and result.token_count == len(
        gen.encode_text(result.text)
    )
    assert gen.generate_reply(prompt, candidate_count=1).source == "decoder"
    direct = gen.generate_reply("질문", seed=5, max_new_tokens=1, use_dialogue=False)
    assert direct.source == "decoder" and reply.call_count == 1
    fallback = gen.generate_reply("질문", seed=5, max_new_tokens=1)
    assert fallback.source == "decoder" and fallback.text == direct.text
    assert reply.call_count == 2


def test_streamlit_selects_complete_v4_then_preserves_fallbacks(
    checkpoint, dialogue, tmp_path
):
    testing = pytest.importorskip("streamlit.testing.v1")
    dashboard = tmp_path / DASHBOARD.name
    dashboard.mkdir()
    app = shutil.copy(DASHBOARD / "streamlit_messenger_app.py", dashboard)
    v3 = checkpoint.with_name("manuka-model-v3")
    v3.mkdir()
    (v3 / "model.pt").write_bytes(b"placeholder")

    def open_app():
        page = testing.AppTest.from_file(app, default_timeout=10).run()
        assert not page.exception
        return page

    page = open_app()
    assert page.text_input[0].value == str(checkpoint)
    assert any("Manuka v4" in item.value for item in page.markdown)
    page.selectbox[0].set_value("cpu").run()
    page.chat_input[0].set_value("질문").run()
    assert not page.exception
    reply = page.session_state["messages"][-1]
    assert not reply["error"] and reply["meta"]["model"] == "Manuka v4"
    assert reply["meta"]["device"] == "cpu"
    assert reply["meta"]["source"] == "dialogue" and reply["content"] in (
        "답",
        "답!",
        "답.",
    )
    assert any("학습 예시에서 선택" in item.value for item in page.markdown)
    toggle = next(item for item in page.checkbox if "학습 응답" in item.label)
    toggle.set_value(False).run()
    assert dialogue.call_count == 1
    artifact = checkpoint / "dialogue.pt"
    stat = artifact.stat()
    os.utime(artifact, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    page.chat_input[0].set_value("질문").run()
    assert dialogue.call_count == 2
    assert page.session_state["messages"][-1]["meta"]["source"] == "decoder"
    assert any(
        "직접 생성" in item.value and "학습 예시에서 선택" in item.value
        for item in page.markdown
    )
    controls = {item.label: item for item in page.slider}
    assert controls["Reply candidates"].value == 3
    controls["Context length"].set_value(4).run()
    assert not page.exception

    original = artifact.read_bytes()
    artifact.unlink()
    assert open_app().text_input[0].value == str(v3)
    artifact.write_bytes(original)
    memory = checkpoint / "memory.pt"
    memory.write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")
    assert open_app().text_input[0].value == str(v3)
    memory.unlink()
    assert open_app().text_input[0].value == str(v3)
    (v3 / "model.pt").unlink()
    assert open_app().text_input[0].value.endswith("manuka-model-0611")
