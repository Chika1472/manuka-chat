"""Small, offline training runs using the real archive formats and tokenizer."""

import gzip
import json
import sys
import unicodedata
from dataclasses import replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest
import sentencepiece as spm
import torch

from manuka.artifacts import atomic_path
from manuka.corpus import DAILY_FILENAME, encode_pairs, special_tokens, train_tokenizer
from manuka.dialogue import SFT_ROWS, prepare_0527, select_pairs
from manuka.preprocess import clean_corpus_text, lm_chunks, prepare_0611
from manuka.train import DEFAULTS, ModelConfig, archive_model, train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit-dashboard"))
from manuka_inference import ManukaGenerator  # noqa: E402


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "dataset"
    path.mkdir()
    # Korean filenames copied from Drive can be in decomposed Unicode form.
    daily = path / unicodedata.normalize("NFD", DAILY_FILENAME)
    turns = [
        {"form": "오늘은 어떤 계획이 있어?", "speaker_id": "a", "start": "0.1"},
        {"form": " ", "original_form": "산책을 나가자.", "speaker_id": "a", "start": 1},
        {"form": "같이 걸어가면 좋겠다!", "speaker_id": "b", "start": 2},
        {"form": "집 앞에서 만날까?", "speaker_id": "a", "start": 3},
        {"form": "구독 버튼을 눌러주세요.", "speaker_id": "b", "start": 4},
        {"form": "다음에 또 이야기해요.", "speaker_id": "a", "start": 5},
    ]
    with ZipFile(daily, "w") as archive:
        for i in range(3):
            doc = {"document": [{"id": f"d{i}", "utterance": turns[::-1]}]}
            archive.writestr(f"{i}.json", json.dumps(doc, ensure_ascii=False).encode("cp949"))
    with ZipFile(path / "뉴스_데이터.zip", "w") as archive:
        news = "오늘 오후에는 한강공원에서 책을 읽고 저녁에는 친구들과 갔다. " * 4
        archive.writestr("article.txt", news)
        archive.writestr("article.jsonl", json.dumps({"body": news}))
        archive.writestr("article.json", json.dumps({"document": {"paragraph": [{"form": news}]}}))
    with ZipFile(path / "메신저_데이터.zip", "w") as archive:
        archive.writestr(
            "data.csv", "doc_id,speaker,form\nx,a,좋은 아침이야\nx,b,오늘 어디 가니\ny,c,내일 만나자\n"
        )
    return path


def test_daily_pair_filters_and_order(dataset):
    path = dataset / unicodedata.normalize("NFD", DAILY_FILENAME)
    pairs, stats, counts, bad = select_pairs(path, sft=True)
    assert not bad and len(pairs) == 6
    assert counts == {"next_1": 6}
    assert stats["same_speaker_skipped"] == 3 and stats["quality_filtered_pairs"] == 6
    assert {p.prompt for p in pairs} == {"산책을 나가자.", "같이 걸어가면 좋겠다!"}
    assert all(p.prompt_speaker != p.response_speaker for p in pairs)
    assert select_pairs(path, sft=True)[0] == pairs
    _, _, counts, _ = select_pairs(path, sft=False)
    assert counts == {"next_1": 15, "next_2": 12}


def test_plain_chunks_and_reserved_symbols():
    assert clean_corpus_text("<b>한국어</b><spk_00>  안녕 <turn>") == "한국어 <spk_00> 안녕 <turn>"
    chunks = list(lm_chunks([31] * (510 * 2 + 13), {"BOS": 1, "EOS": 3}))
    assert len(chunks) == 2 and all(len(chunk) == 512 for chunk in chunks)
    assert all(chunk[0] == 1 and chunk[-1] == 3 for chunk in chunks)


def test_tokenizer_accepts_long_korean_lines(tmp_path):
    source = tmp_path / "corpus.txt"
    text = "오늘은 한강공원에서 달리기 좋은 날입니다. " * 250
    assert len(text) < 8000 and len(text.encode("utf-8")) > 4192
    source.write_text(text + "\n", encoding="utf-8")
    sp = train_tokenizer(source, tmp_path / "spm", 512)
    assert sp.decode(sp.encode(text)).strip() == text.strip()


def test_batched_tokenization_matches_single_sentences_across_boundary(tmp_path):
    source = tmp_path / "corpus.txt"
    source.write_text("같이 산책을 갈까요?\n네 좋아요!\n", encoding="utf-8")
    sp = train_tokenizer(source, tmp_path / "spm", 512)
    special = special_tokens(sp)
    pairs = [{"prompt": f"같이 산책을 갈까요? {i}", "response": f"{i} 네 좋아요!"} for i in range(1025)]
    for pair, (actual_pair, encoded) in zip(
        pairs, encode_pairs(iter(pairs), sp, special, 512), strict=True
    ):
        assert actual_pair == pair
        prefix = [1, *sp.encode(pair["prompt"]), 2]
        target = [*sp.encode(pair["response"]), 3]
        assert encoded == {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}


def test_interrupted_save_keeps_previous_artifact(tmp_path):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"previous")
    with pytest.raises(OSError, match="interrupted"), atomic_path(path) as tmp:
        tmp.write_bytes(b"incomplete")
        raise OSError("interrupted")
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("version", ["0527", "0611"])
def test_end_to_end(dataset, tmp_path, version):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        run_pipeline(dataset, tmp_path, version)
    finally:
        torch.set_num_threads(old)


def run_pipeline(dataset, tmp_path, version):
    root = tmp_path / "manuka" / version
    prepared = root / "prepared"
    prepare = prepare_0527 if version == "0527" else prepare_0611
    manifest = prepare(root, dataset)
    sp = spm.SentencePieceProcessor(model_file=str(prepared / manifest["tokenizer_model"]))
    special = special_tokens(sp)
    assert special == {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
    pair = {"prompt": "어제 무슨 일이 있었니 " * 50, "response": "이야기 " * 50}
    _, long_pair = next(encode_pairs([pair], sp, special, 64))
    assert len(long_pair["input_ids"]) == 64
    assert long_pair["labels"][-1] == 3 and long_pair["labels"][:32] == [-100] * 32

    if version == "0611":
        assert set(manifest["example_mix"]) == {"daily_dialog", "pretrain"}
        assert manifest["sft_pairs"] == manifest["sft_tokenized_examples"] == 1
        with gzip.open(prepared / manifest["tokenized_file"], "rb") as stream:
            plain = [json.loads(line) for line in stream]
        assert all("input_ids" in row and "labels" not in row for row in plain)
        assert len(plain) == manifest["tokenized_examples"]
    phases = ["0527"] if version == "0527" else ["pretrain", "sft"]
    for phase in phases:
        cfg = replace(DEFAULTS[phase], batch_size=3, epochs=1, accum=2, loss_chunk_size=16)
        arch = None if phase == "sft" else ModelConfig(sp.get_piece_size(), 16, 1, 2, 2)
        output = train(phase, root, config=cfg, architecture=arch, device="cpu")
        with ZipFile(archive_model(output)) as archive:
            for name in ("config.json", "model.pt", "data_manifest.json", manifest["tokenizer_model"]):
                assert archive.read(f"{output.name}/{name}") == (output / name).read_bytes()
            assert archive.getinfo(f"{output.name}/model.pt").compress_type == ZIP_STORED
        with ZipFile(archive_model(output, compress_weights=True)) as archive:
            assert archive.getinfo(f"{output.name}/model.pt").compress_type == ZIP_DEFLATED
            assert archive.read(f"{output.name}/model.pt") == (output / "model.pt").read_bytes()
        gen = ManukaGenerator(output, device="cpu")
        assert gen.model.head.weight is gen.model.tok_emb.weight
        assert gen.cfg["training"]["best_val_loss"] > 0
        assert gen.generate_reply("안녕", max_new_tokens=2, seed=42).token_count <= 2
        if phase == "pretrain":
            # Legacy fallback. A finished epoch must not train twice on resume.
            latest = output / "training_checkpoint_latest.pt"
            latest.rename(output / "training_checkpoint_epoch1.pt")
            train(phase, root, config=cfg, architecture=arch, device="cpu")
            assert not latest.exists()
            tokenizer = output / manifest["tokenizer_model"]
            original = tokenizer.read_bytes()
            tokenizer.write_bytes(b"different tokenizer")
            with pytest.raises(ValueError, match="tokenizer changed"):
                train(phase, root, config=cfg, architecture=arch, device="cpu")
            tokenizer.write_bytes(original)
        if phase == "sft":
            with gzip.open(prepared / SFT_ROWS, "rt", encoding="utf-8") as stream:
                pairs = [json.loads(line) for line in stream]
            assert gen.cfg["sft_data"]["examples"] == len(pairs) == 6
            assert (output / "sft_data_manifest.json").is_file()
            # A complete cache can be used without the original raw data.
            dataset.rename(tmp_path / "unmounted")
            train(phase, root, config=cfg, device="cpu")
            metadata = prepared / "sft_data_manifest.json"
            info = json.loads(metadata.read_text(encoding="utf-8"))
            info["tokenizer_sha256"] = "different"
            metadata.write_text(json.dumps(info), encoding="utf-8")
            with pytest.raises(ValueError, match="tokenizer changed"):
                train(phase, root, config=cfg, device="cpu")
            with pytest.raises(FileNotFoundError):
                train(phase, root, config=cfg, device="cpu", rebuild_sft=True)
