"""Cold-test the deployed v5 decoder and optional retrieval heads on CPU."""

import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from manuka.artifacts import copy_artifact, save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.v3.prepare import prepare, sha256
from manuka.v4.model import ManukaV4
from manuka.v5.checkpoint import export_model, load_model
from manuka.v5.memory import build_memory
from manuka.v5.model import ManukaV5
from manuka.v5.response import ResponseHead, fit_response

DASHBOARD = Path(__file__).resolve().parents[1] / "streamlit-dashboard"
sys.path.insert(0, str(DASHBOARD))
from manuka_inference import ManukaGenerator, score_pairs  # noqa: E402


@pytest.fixture
def deployed(tmp_path):
    base = tmp_path / "model" / "manuka-model-v4"
    base.mkdir(parents=True)
    source = tmp_path / "pairs.csv"
    source.write_text(
        "Q,A,label\n" + "".join(f"질문입니다{i},안녕하세요! 대답입니다{i},0\n" for i in range(10)),
        encoding="utf-8",
    )
    sp = train_tokenizer(source, base / "tiny", 512)
    cfg = {
        **asdict(ModelConfig(sp.get_piece_size(), 16, 3, 4, 2, max_len=48, dropout=0)),
        "model_type": "manuka_v4",
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
        "matching": {"dimension": 8, "layer": 1},
        "adapter": {"rank": 4},
        "ranking": {"character": 1.0},
        "prompt_rank": 4,
        "generation": {"candidate_count": 3, "max_new_tokens": 7, "min_new_tokens": 2},
    }
    save_json(base / "config.json", cfg)
    data = tmp_path / "data"
    prepare(source, base, data)
    copy_artifact(data / "manifest.json", base)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5)
        torch.save(ManukaV4.from_config(cfg).state_dict(), base / "model.pt")
    net, cfg = load_model(base)
    with torch.no_grad():
        net.loop_gates.fill_(0.3)
    folder = base.with_name("manuka-model-v5")
    export_model(net, cfg, base, folder, training={"pilot": False})
    return folder


def test_v5_decoder_and_token_memory(deployed, tmp_path):
    gen = ManukaGenerator(deployed, device="cpu")
    assert isinstance(gen.model, ManukaV5) and not gen.model.training
    assert gen.info()["model_type"] == "manuka_v5"
    assert gen.model.effective_depth == 5 and gen.model.loop_gates.count_nonzero()
    assert gen.memory is gen.response is None
    result = gen.generate_reply("질문", seed=5)
    assert result.source == "decoder" and 2 <= result.token_count <= 7
    assert result.text == gen.generate_reply("질문", seed=5).text

    path = build_memory(deployed, tmp_path / "data", device="cpu", dimension=4, capacity=6)
    gen.cfg["memory"] = {"artifact_sha256": sha256(path)}
    save_json(deployed / "config.json", gen.cfg)
    with_memory = ManukaGenerator(deployed, device="cpu")
    assert with_memory.memory.values.numel() == 6
    assert with_memory.generate_reply("질문", seed=5).source == "decoder"
    path.unlink()
    with pytest.raises(ValueError, match="memory"):
        ManukaGenerator(deployed, device="cpu")


def test_decoder_only_skips_training_bundle_sidecars(deployed):
    for folder in (deployed, deployed.with_name("manuka-model-v4")):
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        cfg["dialogue"] = {"artifact_sha256": "absent"}
        cfg["memory"] = {"artifact_sha256": "absent"}
        save_json(folder / "config.json", cfg)
        # A comparison of bare decoders must not initialize either retrieval head.
        gen = ManukaGenerator(folder, device="cpu", decoder_only=True)
        assert gen.response is gen.memory is None
        assert gen.generate_reply("질문", seed=5, candidate_count=1).source == "decoder"


def test_v5_ranks_requested_number_alongside_complete_korean(deployed, tmp_path):
    local = shutil.copytree(deployed, tmp_path / "실험 결과")
    gen = ManukaGenerator(local, device="cpu")
    prompt = [gen.bos, *gen.encode_text("숫자만"), gen.sep]
    candidates = [[*gen.encode_text(text), gen.eos] for text in ("42", "안녕하세요!")]
    with patch("manuka_inference.score_pairs", wraps=score_pairs) as rank:
        gen._select_reply(prompt, candidates)
    assert {answer for _, answer in rank.call_args.args[1]} == set(map(tuple, candidates))
    legacy = ManukaGenerator(deployed.with_name("manuka-model-v4"), device="cpu")
    assert legacy._select_reply(prompt, candidates) == candidates[1][:-1]


def test_v5_streamlit_response_and_fallbacks(deployed, tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")
    dashboard = tmp_path / DASHBOARD.name
    dashboard.mkdir()
    app = shutil.copy(DASHBOARD / "streamlit_messenger_app.py", dashboard)

    def open_app():
        page = testing.AppTest.from_file(app, default_timeout=20).run()
        assert not page.exception
        return page

    gen = ManukaGenerator(deployed, device="cpu")
    examples = tmp_path / "examples"
    examples.mkdir()
    with (examples / "examples.jsonl").open("w", encoding="utf-8") as stream:
        for name, short, long, answer in (
            ("ask", "질문", "질문입니다", "답"),
            ("hello", "안녕", "안녕하세요", "안녕"),
        ):
            row = {
                "intent": name,
                "prompts": [s + p for s in (short, long) for p in ("", ".", "!")],
                "answers": [answer + p for p in ("", ".", "!")],
            }
            print(json.dumps(row), file=stream)
    gen.cfg["dialogue"] = fit_response(gen.model, gen.sp, examples, deployed)
    save_json(deployed / "config.json", gen.cfg)
    assert isinstance(ManukaGenerator(deployed, device="cpu").response, ResponseHead)
    page = open_app()
    assert page.text_input[0].value == str(deployed)
    page.selectbox[0].set_value("cpu").run()
    page.chat_input[0].set_value("질문").run()
    reply = page.session_state["messages"][-1]
    assert not reply["error"] and reply["meta"]["model"] == "Manuka v5"
    assert reply["meta"]["source"] == "dialogue" and reply["content"] in ("답", "답!", "답.")
    toggle = next(item for item in page.checkbox if "학습 응답" in item.label)
    toggle.set_value(False).run()
    page.chat_input[0].set_value("질문").run()
    assert page.session_state["messages"][-1]["meta"]["source"] == "decoder"
    assert any("직접 생성" in item.value and "학습 예시에서 선택" in item.value for item in page.markdown)

    fallback = str(deployed.with_name("manuka-model-v4"))
    gen.cfg["training"]["pilot"] = True
    save_json(deployed / "config.json", gen.cfg)
    page = open_app()
    assert page.text_input[0].value == fallback
    page.text_input[0].set_value(str(deployed)).run()
    assert any("파일럿" in item.value for item in page.caption)
    gen.cfg["training"]["pilot"] = False
    save_json(deployed / "config.json", {**gen.cfg, "loop": {}})
    assert open_app().text_input[0].value == fallback
    save_json(deployed / "config.json", {**gen.cfg, "memory": {"artifact_sha256": "missing"}})
    assert open_app().text_input[0].value == fallback
    save_json(deployed / "config.json", gen.cfg)
    (deployed / "dialogue.pt").unlink()
    assert open_app().text_input[0].value == fallback
