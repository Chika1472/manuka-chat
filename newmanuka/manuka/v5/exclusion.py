"""Keep the four public smoke questions and their references out of v5 updates."""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from pathlib import Path

from ..corpus import IGNORE, clean_text
from ..v4.dialogues import Intent
from .preferences import Preference, _key, _unique_keys

SMOKE_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "v5_smoke.jsonl"


def _reserved(tokenizer):
    originals, encoded, decoded = set(), set(), set()
    with SMOKE_PATH.open(encoding="utf-8-sig") as stream:
        number = 0
        for number, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=_unique_keys)
            for field in ("prompt", "reference"):
                text = row.get(field) if isinstance(row, dict) else None
                if not isinstance(text, str) or not any(c.isprintable() and not c.isspace() for c in text):
                    raise ValueError(f"{SMOKE_PATH}:{number} invalid smoke {field}")
                ids = tokenizer.encode(clean_text(text), out_type=int)
                if not ids:
                    raise ValueError(f"{SMOKE_PATH}:{number} empty smoke encoding")
                originals.add(_key(text))
                encoded.add(tuple(ids))
                decoded.add(_key(tokenizer.decode(ids)))
    if len(originals) != 8 or number != 4:
        raise ValueError("Expected four distinct smoke questions and four distinct references")
    return originals | decoded, encoded


def _checker(tokenizer, controls=()):
    """Matching complete token sequences and decoded text covers alternative tokenizations."""
    keys, encoded = _reserved(tokenizer)
    vocab = tokenizer.get_piece_size()

    def check(ids, location):
        if not isinstance(ids, (list, tuple)) or not ids or any(
            type(t) is not int or t in controls or not 0 <= t < vocab for t in ids
        ):
            raise ValueError(f"{location} invalid content tokens")
        if tuple(ids) in encoded or _key(tokenizer.decode(list(ids))) in keys:
            # Report the offending row and role without copying evaluation data into logs.
            raise ValueError(f"{location} overlaps a reserved smoke question or reference")

    return check


def guard_responses(examples: Sequence[Intent], tokenizer) -> None:
    """Check every retained bank alternative, including answers never sampled for SFT."""
    check = _checker(tokenizer)
    for i, item in enumerate(examples, 1):
        for role in ("prompts", "answers"):
            for j, ids in enumerate(getattr(item, role), 1):
                check(ids, f"Response intent {i} {role} {j}")


def guard_preferences(pairs: Sequence[Preference], tokenizer, specials: dict) -> None:
    """Check all three roles before a preference-only update."""
    check = _checker(tokenizer, {specials[k] for k in ("BOS", "SEP", "EOS", "PAD")})
    for number, pair in enumerate(pairs, 1):
        for field in ("prompt", "chosen", "rejected"):
            check(getattr(pair, field), f"Preference {number} {field}")


def guard_training(
    prepared: Path, pairs: Sequence[Preference] | None, tokenizer, specials: dict
) -> None:
    """Fail before training if any supervised or rejected side matches a smoke text."""
    bos, sep, eos, pad = (specials[k] for k in ("BOS", "SEP", "EOS", "PAD"))
    check = _checker(tokenizer, {bos, sep, eos, pad})
    path = prepared / "train.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
        number = 0
        for number, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=_unique_keys)
            ids = row.get("input_ids") if isinstance(row, dict) else None
            if (
                not isinstance(ids, list)
                or len(ids) < 5
                or ids[0] != bos
                or ids[-1] != eos
                or ids.count(sep) != 1
                or any(type(t) is not int for t in ids)
            ):
                raise ValueError(f"{path}:{number} expected BOS question SEP answer EOS")
            cut = ids.index(sep)
            check(ids[1:cut], f"{path}:{number} question")
            check(ids[cut + 1 : -1], f"{path}:{number} answer")
            # The generic collator accepts explicit alternate labels. V5 SFT
            # targets must be exactly the checked response followed by EOS.
            if "labels" in row and row["labels"] != [IGNORE] * (cut + 1) + ids[cut + 1 :]:
                raise ValueError(f"{path}:{number} labels differ from the checked response")
        if not number:
            raise ValueError(f"{path} has no training rows")
    if pairs:
        guard_preferences(pairs, tokenizer, specials)
