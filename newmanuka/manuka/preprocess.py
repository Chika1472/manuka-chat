"""Build the 0611 tokenizer corpus and plain language-model training examples."""

from __future__ import annotations

import ast
import csv
import gzip
import html
import io
import json
import re
import shutil
from collections import Counter
from itertools import groupby, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .artifacts import copy_artifact, read_line, save_json, write_line
from .corpus import (
    DAILY_FILENAME,
    PRETRAIN_KINDS,
    batches,
    clean_text,
    daily_documents,
    decode,
    documents,
    encode_batch,
    encode_pairs,
    find_zip,
    special_tokens,
    split_words,
    train_tokenizer,
)

CONTEXT = 512
PREFIX = {"daily_dialog": "<daily>", "pretrain": "<pretrain>", "messenger_sft": "<messenger>"}
SYMBOLS = [*PREFIX.values(), "<turn>", "<spk_other>", *(f"<spk_{i:02d}>" for i in range(64))]
PROTECTED = {"<sep>", *SYMBOLS}
TAG = re.compile(r"<[^>]+>")
HANGUL = re.compile("[가-힣ㄱ-ㅎㅏ-ㅣ]")
META = "plain_corpus_meta_04_preprocess_exp.jsonl.gz"
MESSENGER_PAIRS = "messenger_sft_pairs.jsonl.gz"
MESSENGER_ROWS = "messenger_sft_tokenized_examples.jsonl.gz"


def clean_corpus_text(value) -> str:
    text = html.unescape(str(value or ""))
    # Preserve speaker and source symbols in a single pass over the tags.
    text = TAG.sub(lambda m: f" {m[0]} " if m[0] in PROTECTED else " ", text)
    return clean_text(text)


def _usable(text: str) -> bool:
    return len(text) >= 2 and len(HANGUL.findall(text)) >= max(1, int(len(text) * 0.02))


def _pick_text(obj: dict) -> str:
    for key in ("form", "original_form", "text", "content", "sentence", "body"):
        text = clean_corpus_text(obj.get(key))
        if text:
            return text
    return ""


def _text_nodes(node):
    if isinstance(node, str):
        yield clean_corpus_text(node)
    elif isinstance(node, list):
        for item in node:
            yield from _text_nodes(item)
    elif isinstance(node, dict):
        direct = _pick_text(node)
        if direct:
            yield direct
        else:
            for key in ("paragraph", "paragraphs", "sentence", "sentences", "text", "content", "body"):
                if key in node:
                    yield from _text_nodes(node[key])


def _news_documents(name: str, text: str):
    lower = name.lower()
    if lower.endswith(".json"):
        for doc in documents(json.loads(text)):
            yield doc.get("id", "") if isinstance(doc, dict) else "", doc
    elif lower.endswith(".jsonl"):
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                yield f"{name}:{i}", json.loads(line)
    else:
        yield name, text


def _news(path: Path, bad_files: list):
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith((".json", ".jsonl", ".txt", ".text", ".md")):
                continue
            try:
                for doc_id, doc in _news_documents(name, decode(archive.read(name))):
                    text = " ".join(t for t in _text_nodes(doc) if _usable(t))
                    if _usable(text):
                        yield name, str(doc_id or ""), text
            except (ValueError, OSError) as exc:
                bad_files.append({"kind": "pretrain", "source": name, "error": repr(exc)})


def _speaker_id(raw: str) -> str:
    try:
        speaker = ast.literal_eval(raw or "{}")
        if isinstance(speaker, dict):
            return str(speaker.get("id") or "unknown")
    except (ValueError, SyntaxError):
        pass
    return str(raw or "unknown")


def _messenger(path: Path, bad_files: list):
    def doc_id(row):
        return (row.get("doc_id") or row.get("file_id") or "").strip()

    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".csv"):
                continue
            try:
                reader = csv.DictReader(io.StringIO(decode(archive.read(name))))
                for key, group in groupby(filter(doc_id, reader), key=doc_id):
                    turns = []
                    for row in group:
                        text = clean_corpus_text(row.get("form") or row.get("original_form"))
                        if _usable(text):
                            turns.append((_speaker_id(row.get("speaker")), text))
                    if turns:
                        yield name, key, turns
            except (ValueError, OSError, csv.Error) as exc:
                bad_files.append({"kind": "messenger_sft", "source": name, "error": repr(exc)})


def _tag_turns(turns):
    speakers, tagged = {}, []
    for speaker, text in turns:
        if speaker not in speakers:
            index = len(speakers)
            speakers[speaker] = f"<spk_{index:02d}>" if index < 64 else "<spk_other>"
        tagged.append((speakers[speaker], text))
    return tagged, len(speakers)


def _build_corpus(work: Path, daily: Path, news: Path, messenger: Path) -> dict:
    docs, lines, chars, speakers = Counter(), Counter(), Counter(), Counter()
    bad_files = []
    pair_count = 0

    def emit(kind, source, doc_id, text, speaker_count=0):
        written = False
        for chunk in split_words(text, 8000):
            if not _usable(chunk):
                continue
            line = f"{PREFIX[kind]} {chunk}"
            corpus.write(line + "\n")
            write_line(meta, {"kind": kind, "source": source, "doc_id": doc_id})
            lines[kind] += 1
            chars[kind] += len(line)
            written = True
        if written:
            docs[kind] += 1
            if kind == "daily_dialog":
                speakers[str(speaker_count)] += 1

    with (
        (work / "corpus.txt").open("w", encoding="utf-8") as corpus,
        gzip.open(work / META, "wb", compresslevel=3) as meta,
        gzip.open(work / MESSENGER_PAIRS, "wb", compresslevel=3) as pairs,
    ):
        for name, key, turns in daily_documents(daily, Counter(), bad_files, "daily_dialog"):
            valid = []
            for turn in turns:
                text = _pick_text(turn)
                if _usable(text):
                    valid.append((str(turn.get("speaker_id") or turn.get("speaker") or "unknown"), text))
            tagged, count = _tag_turns(valid)
            emit("daily_dialog", name, key, " ".join(f"<turn> {s} {t}" for s, t in tagged), count)
        for name, key, text in _news(news, bad_files):
            emit("pretrain", name, key, text)
        for name, key, turns in _messenger(messenger, bad_files):
            tagged, _ = _tag_turns(turns)
            emit("messenger_sft", name, key, " ".join(f"<turn> {s} {t}" for s, t in tagged))
            for (left, prompt), (right, response) in pairwise(tagged):
                write_line(
                    pairs,
                    {
                        "prompt": prompt,
                        "response": response,
                        "prompt_speaker": left,
                        "response_speaker": right,
                        "kind": "messenger_sft",
                        "doc_id": key,
                        "source": name,
                    },
                )
                pair_count += 1

    if not lines:
        raise ValueError(f"No usable corpus lines. Rejected files: {bad_files[:3]}")
    return {
        "source_documents": docs,
        "corpus_lines": lines,
        "corpus_chars": chars,
        "daily_speaker_count_docs": speakers,
        "sft_pairs": pair_count,
        "bad_file_count": len(bad_files),
        "bad_files_sample": bad_files[:50],
    }


def lm_chunks(body: list[int], special: dict, max_len: int = CONTEXT):
    for start in range(0, len(body), max_len - 2):
        chunk = body[start : start + max_len - 2]
        if len(chunk) + 2 >= 16:
            yield [special["BOS"], *chunk, special["EOS"]]


def _plain_documents(corpus, meta, sp):
    records = zip(corpus, map(read_line, meta), strict=True)
    plain = ((line.strip(), row) for line, row in records if row["kind"] in PRETRAIN_KINDS)
    for group in batches(plain, 128):
        texts, metadata = zip(*group)
        yield from zip(encode_batch(sp, list(texts)), metadata, strict=True)


def _tokenize(work: Path, sp) -> dict:
    special = special_tokens(sp)
    kinds = Counter()
    tokens = longest = 0
    with (
        (work / "corpus.txt").open(encoding="utf-8") as corpus,
        gzip.open(work / META, "rb") as meta,
        gzip.open(work / "tokenized_examples.jsonl.gz", "wb", compresslevel=3) as out,
    ):
        for body, row in _plain_documents(corpus, meta, sp):
            for ids in lm_chunks(body, special):
                # Plain LM targets are the input shifted by one token.
                write_line(out, {"input_ids": ids, **row})
                kinds[row["kind"]] += 1
                tokens += len(ids)
                longest = max(longest, len(ids))
    if not kinds:
        raise ValueError("No plain language-model chunks reached the 16-token minimum")

    count = sft_tokens = sft_longest = 0
    with (
        gzip.open(work / MESSENGER_PAIRS, "rb") as pairs,
        gzip.open(work / MESSENGER_ROWS, "wb", compresslevel=3) as out,
    ):
        for _, row in encode_pairs(map(read_line, pairs), sp, special, CONTEXT):
            if row is not None:
                write_line(out, row)
                count += 1
                sft_tokens += len(row["input_ids"])
                sft_longest = max(sft_longest, len(row["input_ids"]))
    return {
        "training_examples": sum(kinds.values()),
        "tokenized_examples": sum(kinds.values()),
        "example_mix": kinds,
        "tokens_per_epoch_before_padding": tokens,
        "max_token_length": longest,
        "sft_tokenized_examples": count,
        "sft_tokens_per_epoch_before_padding": sft_tokens,
        "sft_max_token_length": sft_longest,
    }


def prepare_0611(root: Path, dataset: Path) -> dict:
    daily = find_zip(root, dataset, DAILY_FILENAME)
    news = find_zip(root, dataset, "뉴스_데이터.zip")
    messenger = find_zip(root, dataset, "메신저.zip", "메신저_데이터.zip", "messenger.zip")
    prepared = root / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        stats = _build_corpus(work, daily, news, messenger)
        print("Corpus lines", dict(stats["corpus_lines"]))
        sp = train_tokenizer(work / "corpus.txt", work / "spm32k", 32000, SYMBOLS)
        stats.update(_tokenize(work, sp))
        with (
            (work / "corpus.txt").open("rb") as source,
            gzip.open(work / "plain_corpus.txt.gz", "wb", compresslevel=3) as out,
        ):
            shutil.copyfileobj(source, out)
        for name in (
            "spm32k.model",
            "spm32k.vocab",
            "tokenized_examples.jsonl.gz",
            "plain_corpus.txt.gz",
            META,
            MESSENGER_PAIRS,
            MESSENGER_ROWS,
        ):
            copy_artifact(work / name, prepared)

    manifest = {
        "experiment": "04-preprocess-exp",
        "task": "plain_language_modeling",
        "data_root": str(root),
        "daily_zip_path": str(daily),
        "pretrain_zip_path": str(news),
        "messenger_zip_path": str(messenger),
        "prepared_dir": str(prepared),
        "model_dir": str(root / "manuka-model"),
        **stats,
        "context_length": CONTEXT,
        "sft_pair_mode": "single_turn_previous_to_next",
        "format": "plain LM: BOS + text chunk + EOS; labels=input_ids",
        "sft_format": "single-turn: BOS + previous utterance text + SEP + next utterance text + EOS; labels mask prompt",
        "speaker_format": "<turn> <spk_XX> utterance text for daily_dialog records",
        "special_tokens": special_tokens(sp),
        "user_defined_symbols": SYMBOLS,
        "tokenizer_model": "spm32k.model",
        "tokenized_file": "tokenized_examples.jsonl.gz",
        "sft_pairs_file": MESSENGER_PAIRS,
        "sft_tokenized_file": MESSENGER_ROWS,
        "plain_corpus_file": "plain_corpus.txt.gz",
        "corpus_meta_file": META,
    }
    save_json(prepared / "data_manifest.json", manifest)
    return manifest
