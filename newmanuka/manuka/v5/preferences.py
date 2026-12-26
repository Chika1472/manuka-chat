"""Load explicit Korean response comparisons without crossing development splits."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..corpus import clean_text, special_tokens
from ..v3.prepare import normalize


@dataclass(frozen=True)
class Preference:
    """Content tokens only. The objective adds BOS, SEP and EOS."""

    prompt: tuple[int, ...]
    chosen: tuple[int, ...]
    rejected: tuple[int, ...]


def validate_pairs(pairs: Sequence[Preference]) -> None:
    """Require consecutive comparisons to reverse the same two responses."""
    if not pairs or len(pairs) % 2:
        raise ValueError("Paired preferences require a positive even number of records")
    for i in range(0, len(pairs), 2):
        first, second = pairs[i], pairs[i + 1]
        if first.prompt == second.prompt:
            raise ValueError("Paired preferences require different prompts")
        if (
            first.chosen == first.rejected
            or first.chosen != second.rejected
            or first.rejected != second.chosen
        ):
            raise ValueError("Paired preferences must swap distinct chosen and rejected tokens exactly")


_FIELDS = ("prompt", "chosen", "rejected", "reason")


def _key(text):
    # v3 strips separators after NFKC. Separated Jamo ("ᄀ ᅡ") become
    # adjacent, so compose again to also match a pre-normalized holdout.
    return unicodedata.normalize("NFKC", normalize(clean_text(text)))


def _unique_keys(items):
    row = dict(items)
    if len(row) != len(items):
        raise ValueError("duplicate JSON key")
    return row


def _records(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        line_no = 0
        for line_no, line in enumerate(stream, 1):
            location = f"{path}:{line_no}"
            try:
                row = json.loads(line, object_pairs_hook=_unique_keys)
            except ValueError as exc:
                raise ValueError(f"{location} invalid JSON: {exc}") from exc
            if not isinstance(row, dict) or row.keys() != set(_FIELDS):
                raise ValueError(f"{location} expected only prompt, chosen, rejected and reason")
            for name in _FIELDS:
                text = clean_text(row[name]) if isinstance(row[name], str) else ""
                # Byte fallback can encode an invisible-only reply. Reject
                # malformed surrogate escapes before calling SentencePiece.
                if not any(c.isprintable() and not c.isspace() for c in text) or any(
                    unicodedata.category(c) in {"Cc", "Cs"} for c in text
                ):
                    raise ValueError(f"{location} expected nonempty Unicode text in {name}")
                row[name] = text
            # The rationale documents the label; never include it in supervision.
            yield location, [row[name] for name in _FIELDS[:-1]]
        if not line_no:
            raise ValueError(f"Empty preference file {path}")


def load_preferences(
    path: Path,
    tokenizer,
    specials: dict,
    max_len: int,
    *,
    blocked: Iterable[str] = (),
    paired: bool = False,
) -> list[Preference]:
    """Read one JSONL or a directory in filename order, without truncation.

    Exclude a whole comparison when any side matches a held-out string, before
    or after tokenization. Supply both roles of development data in `blocked`.
    With paired=True, validate and filter adjacent rows together within each file.
    """
    if type(paired) is not bool:
        raise ValueError("paired must be a boolean")
    if type(max_len) is not int or max_len < 5:
        raise ValueError("max_len must leave room for two texts, BOS, SEP and EOS")
    if specials != special_tokens(tokenizer) or any(type(t) is not int for t in specials.values()):
        raise ValueError("Tokenizer and configured special tokens disagree")
    if isinstance(blocked, str):
        raise ValueError("Expected a collection of blocked texts, not one string")
    held = {_key(text) for text in blocked}
    reserved = set(specials.values())
    vocab_size = tokenizer.get_piece_size()
    # Sort like data_digest, including on Windows where Path ignores case.
    paths = sorted(path.glob("*.jsonl"), key=lambda p: p.name) if path.is_dir() else [path]
    if not paths:
        raise ValueError(f"No preference JSONL files in {path}")

    pairs = []
    seen = {}
    for source in paths:
        group = []
        keep = True
        for location, texts in _records(source):
            # A native thread pool per three short texts costs more than
            # serial encoding and decoding, even with one batch worker.
            encoded = [tokenizer.encode(text, out_type=int) for text in texts]
            for name, ids in zip(_FIELDS[:-1], encoded, strict=True):
                if not ids or any(
                    type(t) is not int or t in reserved or not 0 <= t < vocab_size for t in ids
                ):
                    raise ValueError(f"{location} empty encoding, special or invalid token in {name}")
            size = len(encoded[0]) + max(map(len, encoded[1:])) + 3
            if size > max_len:
                raise ValueError(f"{location} needs {size} tokens, exceeding max_len={max_len}")
            key = tuple(_key(tokenizer.decode(ids)) for ids in encoded)
            if key[1] == key[2]:
                raise ValueError(f"{location} chosen and rejected are equivalent")
            comparison = (key[0], frozenset(key[1:]))
            if comparison in seen:
                raise ValueError(
                    f"{location} duplicate or reversed preference, first seen at {seen[comparison]}"
                )
            seen[comparison] = location
            group.append(Preference(*map(tuple, encoded)))
            keep = keep and held.isdisjoint(key) and held.isdisjoint(map(_key, texts))
            if paired:
                if len(group) == 1:
                    continue
                # Check adjacency before dropping held-out examples. Filtering
                # first could silently turn two unrelated rows into a pair.
                try:
                    validate_pairs(group)
                except ValueError as exc:
                    raise ValueError(f"{location} {exc}") from exc
            if keep:
                pairs.extend(group)
            group.clear()
            keep = True
        if group:
            raise ValueError(f"{source} paired preferences require an even number of records per file")
    if not pairs:
        raise ValueError("No preference pairs remain after excluding held-out texts")
    return pairs
