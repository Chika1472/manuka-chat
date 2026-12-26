"""Text, archive and SentencePiece helpers shared by both preparation pipelines."""

from __future__ import annotations

import gzip
import json
import os
import re
import unicodedata
from collections import Counter
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import sentencepiece as spm

from .artifacts import write_line

IGNORE = -100
PRETRAIN_KINDS = {"daily_dialog", "pretrain"}
SFT_KIND = "daily_dialog_sft"
DAILY_FILENAME = "일상대화_데이터.zip"
SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    return SPACE.sub(" ", (text or "").replace("\u200b", " ").replace("\ufeff", " ").strip())


def split_words(text: str, limit: int):
    if len(text) <= limit:
        if text:
            yield text
        return
    words, size = [], 0
    for word in text.split():
        if words and size + 1 + len(word) > limit:
            yield " ".join(words)
            words, size = [], 0
        size += len(word) + bool(words)
        words.append(word)
    if words:
        yield " ".join(words)


def find_zip(root: Path, dataset: Path, *names: str) -> Path:
    for folder in (dataset, root / "dataset", root):
        for name in names:
            for form in ("NFC", "NFD"):
                path = folder / unicodedata.normalize(form, name)
                if path.is_file():
                    return path
    raise FileNotFoundError(f"Missing {names} in {dataset}, {root / 'dataset'} or {root}")


def decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def documents(data):
    if isinstance(data, dict) and isinstance(data.get("document"), (dict, list)):
        data = data["document"]
    if isinstance(data, list):
        yield from data
    elif isinstance(data, dict):
        yield data


def _sort_key(utterance):
    try:
        start = float(utterance.get("start"))
    except (ValueError, TypeError):
        start = float("inf")
    return start, str(utterance.get("id", ""))


def daily_documents(path: Path, stats: Counter, bad_files: list, kind: str):
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".json"):
                continue
            stats["json_files"] += 1
            try:
                data = json.loads(decode(archive.read(name)))
            except (ValueError, OSError) as exc:
                bad_files.append({"kind": kind, "source": name, "error": repr(exc)})
                continue
            for doc in documents(data):
                if not isinstance(doc, dict):
                    continue
                stats["documents"] += 1
                utterances = doc.get("utterance", [])
                if not isinstance(utterances, list):
                    continue
                turns = sorted((u for u in utterances if isinstance(u, dict)), key=_sort_key)
                stats["utterances_seen"] += len(turns)
                yield name, str(doc.get("id", "")), turns


def train_tokenizer(corpus: Path, prefix: Path, size: int, symbols=()):
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=size,
        model_type="unigram",
        character_coverage=0.9998,
        # The 0611 corpus uses up to 8,000 characters plus a source tag.
        # SentencePiece limits lines in bytes. Allow four UTF-8 bytes per character.
        max_sentence_length=32768,
        pad_id=0,
        bos_id=1,
        eos_id=3,
        unk_id=4,
        control_symbols=["<sep>"],
        user_defined_symbols=list(symbols),
        byte_fallback=True,
        hard_vocab_limit=False,
        num_threads=max(1, os.cpu_count() or 1),
        minloglevel=1,
    )
    return spm.SentencePieceProcessor(model_file=str(prefix.with_suffix(".model")))


def special_tokens(sp) -> dict[str, int]:
    ids = {
        "PAD": sp.pad_id(),
        "BOS": sp.bos_id(),
        "SEP": sp.piece_to_id("<sep>"),
        "EOS": sp.eos_id(),
        "UNK": sp.unk_id(),
    }
    if min(ids.values()) < 0 or len(set(ids.values())) != len(ids):
        raise ValueError(f"Tokenizer needs distinct PAD, BOS, SEP, EOS and UNK tokens, got {ids}")
    return ids


def batches(items, size: int):
    """Bound the working set while using SentencePiece's native thread pool."""
    items = iter(items)
    while batch := list(islice(items, size)):
        yield batch


def encode_batch(sp, texts: list[str]) -> list[list[int]]:
    return sp.encode(texts, out_type=int, num_threads=min(8, os.cpu_count() or 1))


def encode_pairs(pairs, sp, special: dict, max_len: int):
    for group in batches(pairs, 1024):
        texts = [text for pair in group for text in (pair["prompt"], pair["response"])]
        encoded = encode_batch(sp, texts)
        for pair, prompt, response in zip(group, encoded[::2], encoded[1::2], strict=True):
            yield pair, pack_pair(pair, prompt, response, special, max_len)


def pack_pair(
    pair: dict, prompt: list[int], response: list[int], special: dict, max_len: int
) -> dict | None:
    # Reserve room for BOS, the end of the prompt and SEP. Never truncate EOS.
    response = response[: max(8, max_len - 32) - 1]
    response.append(special["EOS"])
    room = max_len - len(response) - 2
    if room <= 0:
        return None
    prompt = prompt[-room:]
    prefix = [special["BOS"], *prompt, special["SEP"]]
    return {
        "input_ids": prefix + response,
        "labels": [IGNORE] * len(prefix) + response,
        **{k: v for k, v in pair.items() if k not in ("prompt", "response")},
    }


def write_pairs(pairs, path: Path, tokenized: Path, sp, max_len: int) -> dict:
    """Stream both files together, without a second list of tokenized examples."""
    special = special_tokens(sp)
    count = tokens = longest = 0
    with (
        gzip.open(path, "wb", compresslevel=3) as raw,
        gzip.open(tokenized, "wb", compresslevel=3) as encoded,
    ):
        for pair, row in encode_pairs(pairs, sp, special, max_len):
            write_line(raw, pair)
            if row is None:
                continue
            write_line(encoded, row)
            size = len(row["input_ids"])
            count += 1
            tokens += size
            longest = max(longest, size)
    return {"examples": count, "tokens": tokens, "longest": longest}
