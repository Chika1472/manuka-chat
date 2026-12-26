"""Daily-dialogue pair selection for 0527 and supervised fine-tuning."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from .artifacts import copy_artifact, save_json
from .corpus import (
    DAILY_FILENAME,
    SFT_KIND,
    clean_text,
    daily_documents,
    find_zip,
    special_tokens,
    split_words,
    train_tokenizer,
    write_pairs,
)

HANGUL = re.compile("[가-힣]")
ASCII = re.compile("[A-Za-z]")
DIGIT = re.compile("[0-9]")
REPEAT = re.compile(r"(.)\1{5,}")
BROADCAST_CUES = (
    "자 여러분",
    "여러분들",
    "안녕하세요 여러분",
    "이번 영상",
    "오늘 영상",
    "구독",
    "좋아요",
    "알림 설정",
    "시청해 주셔서",
    "시청해주셔서",
    "채널",
    "댓글로",
    "고정 댓글",
    "링크를",
    "설명란",
)
NOISY_MARKERS = ("http://", "https://", "www.", "@", "#", "[음악]", "[웃음]", "(웃음)", "(박수)")
SFT_LIMIT = 300_000
SFT_PAIRS = "daily_dialog_sft_pairs_hq300k.jsonl.gz"
SFT_ROWS = "daily_dialog_sft_tokenized_examples_hq300k.jsonl.gz"
SFT_MODE = "daily_01_split_strict_cross_speaker_next_1_shuffle_hq300k"
SEED = 42


def _usable(text: str, ratio: float) -> bool:
    return len(HANGUL.findall(text)) >= max(1, int(len(text) * ratio))


def _quality(text: str, min_chars: int) -> bool:
    text = text.strip()
    size = len(text)
    if size < min_chars or not _usable(text, 0.2):
        return False
    lower = text.lower()
    return (
        not any(marker in lower for marker in NOISY_MARKERS)
        and not any(cue in text for cue in BROADCAST_CUES)
        and len(DIGIT.findall(text)) <= 0.25 * size
        and len(ASCII.findall(text)) <= 0.45 * size
        and not REPEAT.search(text)
        and len(set(text.replace(" ", ""))) >= max(3, int(size * 0.08))
    )


class Pair(NamedTuple):
    prompt: str
    response: str
    kind: str
    doc_id: str
    source: str
    prompt_speaker: str
    response_speaker: str

    def as_row(self, sft: bool) -> dict:
        if sft:
            return {**self._asdict(), "kind": SFT_KIND, "pair_kind": self.kind}
        return {"prompt": self.prompt, "response": self.response, "kind": self.kind, "doc_id": self.doc_id}


def select_pairs(path: Path, *, sft: bool):
    # Keep the original order before seeded sampling, including each recipe's
    # different handling of ellipses and same-speaker turns.
    boundary = re.compile(r"(?<=[.!?])\s+" if sft else r"(?<=[.!?…])\s+")
    ratio = 0.20 if sft else 0.10
    stats, kinds, bad_files = Counter(), Counter(), []
    pairs = []
    for name, doc_id, turns in daily_documents(path, stats, bad_files, SFT_KIND if sft else "daily_dialog"):
        units = []
        for turn in turns:
            text = clean_text(turn.get("form")) or clean_text(turn.get("original_form"))
            speaker = str(turn.get("speaker_id") or "unknown")
            for sentence in boundary.split(text):
                for part in split_words(sentence, 512):
                    if _usable(part, ratio):
                        units.append((part, speaker))
        stats["usable_units"] += len(units)
        for step in (1,) if sft else (1, 2):
            kind = f"next_{step}"
            for i in range(len(units) - step):
                prompt, left = units[i]
                response, right = units[i + step]
                if sft:
                    if left == right:
                        stats["same_speaker_skipped"] += 1
                        continue
                    prompt, response = prompt[:240], response[:300]
                    if not _quality(prompt, 2) or not _quality(response, 4):
                        stats["quality_filtered_pairs"] += 1
                        continue
                elif len(prompt) > 512 or len(response) > 512:
                    # Only a single word can exceed split_words' limit. All
                    # other units already passed the same Hangul check above.
                    prompt, response = prompt[:512], response[:512]
                    if not _usable(prompt, ratio) or not _usable(response, ratio):
                        continue
                pairs.append(Pair(prompt, response, kind, doc_id, name, left, right))
                kinds[kind] += 1
    if not pairs:
        raise ValueError(f"No dialogue pairs produced from {path}. Rejected files: {bad_files[:3]}")
    random.Random(SEED).shuffle(pairs)
    if sft:
        stats["pairs_step_1"] = stats["candidate_pairs_before_sample"] = len(pairs)
        del pairs[SFT_LIMIT:]
        stats["selected_pairs"] = len(pairs)
    return pairs, stats, kinds, bad_files


def prepare_0527(root: Path, dataset: Path) -> dict:
    path = find_zip(root, dataset, DAILY_FILENAME)
    pairs, stats, kinds, bad_files = select_pairs(path, sft=False)
    if bad_files:
        raise ValueError(f"Unreadable daily dialogue documents: {bad_files[:3]}")
    prepared = root / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        corpus = work / "corpus.txt"
        with corpus.open("w", encoding="utf-8") as stream:
            for pair in pairs:
                stream.write(f"{pair.prompt} <sep> {pair.response}\n")
        sp = train_tokenizer(corpus, work / "spm16k", 16000)
        raw, tokens = work / "pairs.jsonl.gz", work / "tokenized_examples.jsonl.gz"
        counts = write_pairs((pair.as_row(False) for pair in pairs), raw, tokens, sp, 512)
        for file in (raw, tokens, work / "spm16k.model", work / "spm16k.vocab"):
            copy_artifact(file, prepared)
    manifest = {
        "data_root": str(root),
        "zip_path": str(path),
        "prepared_dir": str(prepared),
        "model_dir": str(root / "manuka-model"),
        **stats,
        "training_examples": len(pairs),
        "tokenized_examples": counts["examples"],
        "example_mix": dict(kinds),
        "tokens_per_epoch_before_padding": counts["tokens"],
        "context_length": 512,
        "format": "BOS + prompt + SEP + response + EOS",
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "spm16k.model",
        "tokenized_file": tokens.name,
        "pairs_file": raw.name,
    }
    save_json(prepared / "data_manifest.json", manifest)
    return manifest


def prepare_sft(
    root: Path,
    dataset: Path,
    manifest: dict,
    sp,
    max_len: int,
    *,
    rebuild: bool = False,
) -> dict:
    prepared = root / "prepared"
    source = Path(manifest.get("daily_zip_path") or dataset / DAILY_FILENAME)
    metadata = prepared / "sft_data_manifest.json"
    tokenizer_id = hashlib.sha256(sp.serialized_model_proto()).hexdigest()
    if not rebuild and (prepared / SFT_ROWS).is_file():
        print(f"Using cached SFT rows in {prepared / SFT_ROWS}")
        if metadata.exists():
            existing = json.loads(metadata.read_text(encoding="utf-8"))
            if existing.get("tokenized_file") == SFT_ROWS:
                if existing.get("tokenizer_sha256", tokenizer_id) != tokenizer_id:
                    raise ValueError(
                        "Cached SFT tokenizer changed. Run with --rebuild-sft or rebuild_sft=True"
                    )
                return existing
        stats, kinds, bad_files = {"cached": 1}, {}, []
    else:
        if not source.is_file():
            source = find_zip(root, dataset, DAILY_FILENAME)
        pairs, stats, kinds, bad_files = select_pairs(source, sft=True)
        with TemporaryDirectory() as tmp:
            raw, tokens = Path(tmp) / SFT_PAIRS, Path(tmp) / SFT_ROWS
            counts = write_pairs((pair.as_row(True) for pair in pairs), raw, tokens, sp, max_len)
            if not counts["examples"]:
                raise ValueError("No SFT pairs fit the model context")
            copy_artifact(raw, prepared)
            copy_artifact(tokens, prepared)
    return {
        "phase": "sft",
        "kind": SFT_KIND,
        "pair_mode": SFT_MODE,
        "source_zip": str(source),
        "pairs_file": SFT_PAIRS,
        "tokenized_file": SFT_ROWS,
        "tokenizer_sha256": tokenizer_id,
        "max_rows": SFT_LIMIT,
        "text_field_priority": ["form", "original_form"],
        "min_len": 1,
        "min_prompt_chars": 2,
        "min_response_chars": 4,
        "max_prompt_chars": 240,
        "max_response_chars": 300,
        "min_hangul_ratio": 0.2,
        "max_digit_ratio": 0.25,
        "max_ascii_ratio": 0.45,
        "max_repeat_char_run": 5,
        "window_steps": [1],
        "allow_same_speaker_pairs": False,
        "split_sentences": True,
        "shuffle": True,
        "seed": SEED,
        "candidate_pair_kind_counts": dict(kinds),
        "build_stats": dict(stats),
        "bad_file_count": len(bad_files),
        "bad_files_sample": bad_files[:50],
    }
