"""Read the original Korean dialogue intents used for v4 training."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from ..artifacts import read_line
from ..corpus import clean_text, special_tokens

DEFAULT_DIALOGUES = Path("data/v4")
_NAME = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
_PROMPT_COUNTS = (6, 10)
_ANSWERS = 3


@dataclass(frozen=True)
class Intent:
    """Content tokens in author order. The caller supplies BOS, SEP and EOS."""

    name: str
    prompts: tuple[tuple[int, ...], ...]
    answers: tuple[tuple[int, ...], ...]


def _files(directory: Path) -> list[Path]:
    paths = sorted(directory.glob("*.jsonl"), key=lambda p: p.name)
    if not paths:
        raise ValueError(f"No dialogue JSONL files in {directory}")
    return paths


def data_digest(directory: Path) -> str:
    """Bind intent names and contents independently of checkout path and line endings."""
    digest = hashlib.sha256()
    for path in _files(directory):
        digest.update(path.name.encode("utf-8") + b"\0")
        text = path.read_text(encoding="utf-8-sig")
        digest.update(hashlib.sha256(text.encode("utf-8")).digest())
    return digest.hexdigest()


def _texts(row: dict, key: str, counts: tuple[int, ...], location: str) -> list[str]:
    values = row[key]
    if not isinstance(values, list) or len(values) not in counts:
        expected = " or ".join(map(str, counts))
        raise ValueError(f"{location} expected {expected} {key}")
    texts = [clean_text(text) if isinstance(text, str) else "" for text in values]
    if not all(texts):
        raise ValueError(f"{location} expected nonempty strings in {key}")
    return texts


def _records(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        line_no = 0
        for line_no, line in enumerate(stream, 1):
            location = f"{path}:{line_no}"
            try:
                row = read_line(line)
            except ValueError as exc:
                raise ValueError(f"{location} invalid JSON") from exc
            if not isinstance(row, dict) or row.keys() != {"intent", "prompts", "answers"}:
                raise ValueError(f"{location} expected only intent, prompts and answers")
            if not isinstance(row["intent"], str) or not _NAME.fullmatch(row["intent"]):
                raise ValueError(f"{location} expected a snake_case intent name")
            prompts = _texts(row, "prompts", _PROMPT_COUNTS, location)
            answers = _texts(row, "answers", (_ANSWERS,), location)
            yield location, f"{path.stem}/{row['intent']}", prompts + answers
        if line_no == 0:
            raise ValueError(f"Empty dialogue file {path}")


def load_dialogues(directory: Path, tokenizer, max_len: int) -> list[Intent]:
    """Require every prompt/answer combination to fit the context without truncation."""
    if type(max_len) is not int or max_len < 5:
        raise ValueError("max_len must leave room for two texts, BOS, SEP and EOS")
    specials = special_tokens(tokenizer)
    unk = specials.pop("UNK")
    reserved = set(specials.values())
    intents = []
    names = set()
    seen_prompts = {}
    prompt_count = None
    for path in _files(directory):
        for location, name, texts in _records(path):
            if prompt_count is None:
                prompt_count = len(texts) - _ANSWERS
            elif len(texts) - _ANSWERS != prompt_count:
                raise ValueError(f"{location} inconsistent prompt count, expected {prompt_count} prompts")
            if name in names:
                raise ValueError(f"{location} duplicate intent {name}")
            names.add(name)
            # One small native batch per intent avoids launching worker threads for short texts.
            encoded = tokenizer.encode(texts, out_type=int, num_threads=1)
            content = tuple(tuple(ids) for ids in encoded)
            for text, ids in zip(texts, content, strict=True):
                if not ids or not reserved.isdisjoint(ids):
                    raise ValueError(f"{location} empty encoding or control token in {text!r}")
            prompts, answers = content[:prompt_count], content[prompt_count:]
            for i, prompt in enumerate(prompts):
                if prompt in seen_prompts:
                    raise ValueError(
                        f"{location} duplicate prompt {texts[i]!r} after encoding, "
                        f"first seen at {seen_prompts[prompt]}"
                    )
                seen_prompts[prompt] = location
            for i, answer in enumerate(answers):
                if unk in answer:
                    raise ValueError(f"{location} UNK in answer {texts[prompt_count + i]!r}")
            if len(set(answers)) != len(answers):
                raise ValueError(f"{location} duplicate answers after encoding")
            size = max(map(len, prompts)) + max(map(len, answers)) + 3
            if size > max_len:
                raise ValueError(f"{location} {name} needs {size} tokens, exceeding max_len={max_len}")
            intents.append(Intent(name, prompts, answers))
    return intents
