"""Prepare v5 replay and dialogue SFT while retaining the checkpoint's validation intents."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from itertools import chain
from pathlib import Path

import sentencepiece as spm

from ..artifacts import read_line
from ..corpus import special_tokens
from ..v3.prepare import checked_split, manifest_id, sha256
from ..v4.data import _validate_pair
from ..v4.dialogues import data_digest, load_dialogues
from ..v4.sft_data import _side, _sides, _style_rows, _write, response_intents


def replay_rows(data: Path, split: str, cfg: dict, tokenizer: Path) -> list[dict]:
    """Read one verified replay split for SFT or rebuilding token memory."""
    if split not in ("train", "dev"):
        raise ValueError("Only train and dev replay splits may be used during training")
    path = checked_split(data, split, cfg, tokenizer)
    info = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["splits"][split]
    rows = []
    tokens = 0
    with gzip.open(path, "rb") as stream:
        for i, line in enumerate(stream, 1):
            row = read_line(line)
            _validate_pair(row, cfg, f"{path}:{i}")
            rows.append(row)
            tokens += len(row["input_ids"])
    counts = info.get("pairs"), info.get("tokens")
    if not rows or any(type(n) is not int for n in counts) or counts != (len(rows), tokens):
        raise ValueError(f"Empty {split} or counts differ from the replay manifest")
    return rows


def checkpoint_tokenizer(base: Path, cfg: dict):
    """Verify and load the same tokenizer bytes for preparation, training and inference."""
    name = cfg.get("tokenizer_model")
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".model":
        raise ValueError("Expected a local SentencePiece .model filename")
    # SentencePiece's native path loader can reject Korean paths on Windows.
    payload = (base / name).read_bytes()
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if (
        hashlib.sha256(payload).hexdigest() != manifest.get("tokenizer_sha256")
        or type(cfg.get("max_len")) is not int
        or manifest.get("max_len") != cfg["max_len"]
    ):
        raise ValueError("Tokenizer or context length mismatch")
    sp = spm.SentencePieceProcessor(model_proto=payload)
    if (
        type(cfg.get("vocab_size")) is not int
        or sp.get_piece_size() != cfg["vocab_size"]
        or special_tokens(sp) != cfg.get("special_tokens")
        or any(type(t) is not int for t in cfg["special_tokens"].values())
    ):
        raise ValueError("Tokenizer and decoder vocabulary mismatch")
    return sp


def _replay(base, data):
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("model_type") not in ("manuka_v4", "manuka_v5"):
        raise ValueError("Expected a v4 or v5 checkpoint")
    if manifest_id(base) != manifest_id(data):
        raise ValueError("Replay manifest differs from the selected checkpoint")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    sp = checkpoint_tokenizer(base, cfg)
    model_file = base / cfg["tokenizer_model"]
    train = replay_rows(data, "train", cfg, model_file)
    dev = replay_rows(data, "dev", cfg, model_file)
    return cfg, sp, manifest, train, dev


def checkpoint_holdout(cfg: dict) -> list[str]:
    """Recover the whole-intent split even when a v5 export omits the dialogue head."""
    prior = set()
    for section in ("dialogue", "sft", "training"):
        meta = cfg.get(section, {})
        if not isinstance(meta, dict) or not isinstance(meta.get("prepared", {}), dict):
            raise ValueError("Invalid checkpoint holdout metadata")
        for source in (meta, meta.get("prepared", {})):
            for key in ("held_out", "style_dev_names"):
                values = source.get(key, [])
                if not isinstance(values, list) or any(
                    not isinstance(n, str) or not n.strip() for n in values
                ):
                    raise ValueError("Invalid checkpoint holdout names")
                if not values:
                    continue
                names = set(values)
                if len(names) != len(values) or (prior and prior != names):
                    raise ValueError("Conflicting checkpoint holdout names")
                prior = names
    return sorted(prior)


def _reserved(intents, tokenizer, held):
    if not held.issubset(item.name for item in intents):
        raise ValueError("Unknown held-out dialogue intent")
    return {
        _side(tokenizer, ids)
        for item in intents
        if item.name in held
        for ids in chain(item.prompts, item.answers)
    }


def blocked_sides(dialogues: Path, tokenizer, specials: dict, max_len: int, dev, held_out) -> set[str]:
    """Exclude both replay dev roles and *all* held-out alternatives from preference tuning."""
    intents = load_dialogues(dialogues, tokenizer, max_len)
    return _sides(dev, tokenizer, specials["SEP"]) | _reserved(intents, tokenizer, set(held_out))


def prepare_data(base: Path, data: Path, dialogues: Path, output: Path, *, seed: int = 42) -> dict:
    """Keep replay intact and pair one response per supplemental prompt.

    Reserve complete intents before sampling targets. A held-out text remains
    blocked even if its pair is dropped from style validation due to overlap.
    """
    if output.resolve() in {base.resolve(), data.resolve(), dialogues.resolve()}:
        raise ValueError("Choose a separate SFT output directory")
    cfg, sp, manifest, train, dev = _replay(base, data)
    special = cfg["special_tokens"]
    train_text = _sides(train, sp, special["SEP"])
    dev_text = _sides(dev, sp, special["SEP"])
    if not train_text.isdisjoint(dev_text):
        raise ValueError("Normalized text overlap between replay train and dev")
    digest = data_digest(dialogues)
    intents = load_dialogues(dialogues, sp, cfg["max_len"])
    if len(intents) < 2:
        raise ValueError("At least two dialogue intents are needed for a holdout")
    rng = random.Random(seed)
    names = [item.name for item in intents]
    # Keep the v4 RNG sequence for paired targets, including when the same
    # seed and corpus are used to continue a model with a recorded holdout.
    sampled = rng.sample(names, max(1, round(len(names) * 0.1)))
    prior = checkpoint_holdout(cfg)
    held = set(prior or sampled)
    if not held < set(names):
        raise ValueError("Checkpoint holdout must be a proper subset of the dialogue intents")
    style_dev, skipped_dev = _style_rows(
        (item for item in intents if item.name in held), sp, special, rng, train_text | dev_text
    )
    extra, skipped_train = _style_rows(
        (item for item in intents if item.name not in held),
        sp,
        special,
        rng,
        dev_text | _reserved(intents, sp, held),
    )
    if data_digest(dialogues) != digest:
        raise ValueError("Dialogues changed during preparation")
    output.mkdir(parents=True, exist_ok=True)
    return {
        "seed": seed,
        "holdout_source": "checkpoint" if prior else "seed",
        "manifest_sha256": manifest_id(data),
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "dialogues_sha256": digest,
        "source_sha256": {k: manifest["splits"][k]["file_sha256"] for k in ("train", "dev")},
        "source_pairs": {"train": len(train), "dev": len(dev)},
        "train_intents": len(intents) - len(held),
        "response_intents": len(response_intents(intents, sp, special, dev, held)),
        "style_dev_intents": len(held),
        "style_dev_names": sorted(held),
        "skipped": {"train": skipped_train, "style_dev": skipped_dev},
        "splits": {
            "train": _write(output / "train.jsonl.gz", train + extra),
            "dev": _write(output / "dev.jsonl.gz", dev, original=data / "dev.jsonl.gz"),
            "style_dev": _write(output / "style_dev.jsonl.gz", style_dev),
        },
    }


def select_pilot(prepared: Path, info: dict, *, train_size: int, dev_size: int, seed: int) -> dict:
    """Shrink only the prepared files. Preserve the full holdout and source metadata.

    Sample uniformly within each training source, proportionally to its size
    with a minimum of one example per source when the budget permits.
    """
    if any(type(n) is not int or n < 1 for n in (train_size, dev_size)):
        raise ValueError("Pilot split sizes must be positive integers")
    rng = random.Random(seed)
    splits = info["splits"].copy()
    selected = {}
    for name in ("train", "dev", "style_dev"):
        path = prepared / f"{name}.jsonl.gz"
        if sha256(path) != splits[name]["file_sha256"]:
            raise ValueError(f"Modified prepared split: {name}")
        total = splits[name]["pairs"]
        size = train_size if name == "train" else dev_size
        if size >= total:
            continue
        if name == "train" and size >= 2:
            # prepare_data writes replay first, then supplemental rows.
            replay = info["source_pairs"]["train"]
            if not 0 < replay < total:
                raise ValueError("Pilot selection requires the original prepared training split")
            count = max(1, min(size - 1, round(size * replay / total)))
            indices = set(rng.sample(range(replay), count))
            indices.update(rng.sample(range(replay, total), size - count))
        else:
            indices = set(rng.sample(range(total), size))
        with gzip.open(path, "rb") as stream:
            rows = [read_line(line) for i, line in enumerate(stream) if i in indices]
        if len(rows) != size:
            raise ValueError(f"Prepared {name} does not match its recorded size")
        selected[name] = rows

    # Verify every input before overwriting any of the prepared split files.
    for name, rows in selected.items():
        splits[name] = _write(prepared / f"{name}.jsonl.gz", rows)
    return {**info, "splits": splits}
