"""Prepare response-only SFT data with a separate whole-intent development split."""

from __future__ import annotations

import gzip
import random
import shutil
from itertools import chain
from pathlib import Path

import sentencepiece as spm

from ..artifacts import atomic_path, write_line
from ..corpus import IGNORE, SFT_KIND
from ..v3.prepare import manifest_id, normalize, sha256
from .data import load_source
from .dialogues import Intent, data_digest, load_dialogues


def _side(tokenizer, ids):
    # Apply the same text equivalence as v3 splitting, in either dialogue role.
    return normalize(tokenizer.decode(list(ids)))


def _sides(rows, tokenizer, sep):
    sides = set()
    for row in rows:
        ids = row["input_ids"]
        cut = ids.index(sep)
        sides.add(_side(tokenizer, ids[1:cut]))
        sides.add(_side(tokenizer, ids[cut + 1 : -1]))
    return sides


def response_intents(intents, tokenizer, specials, dev, held_out=()) -> list[Intent]:
    """Exclude both roles of dev and every held-out intent from the response bank.

    Reserve all authored alternatives, including those omitted from style_dev
    during pairing or overlap filtering. Retain the original order of safe texts.
    """
    held = set(held_out)
    blocked = _sides(dev, tokenizer, specials["SEP"])
    candidates = []
    for item in intents:
        if item.name in held:
            blocked.update(_side(tokenizer, ids) for ids in chain(item.prompts, item.answers))
        else:
            candidates.append(item)

    result = []
    for item in candidates:
        prompts = tuple(p for p in item.prompts if _side(tokenizer, p) not in blocked)
        answers = tuple(a for a in item.answers if _side(tokenizer, a) not in blocked)
        if prompts and answers:
            result.append(Intent(item.name, prompts, answers))
    return result


def _pair(special, prompt, answer, category):
    prefix = [special["BOS"], *prompt, special["SEP"]]
    target = [*answer, special["EOS"]]
    return {
        "input_ids": prefix + target,
        "labels": [IGNORE] * len(prefix) + target,
        "kind": SFT_KIND,
        "pair_kind": category,
    }


def retrieval_rows(intents: list[Intent], special: dict):
    """Register every valid pairing so contrastive batches never reject an alternative reply."""
    for intent in intents:
        # Mix nearby situations in the grouped pass, even when exact intent names differ.
        topic = intent.name.split("/", 1)[0]
        for prompt in intent.prompts:
            for answer in intent.answers:
                yield _pair(special, prompt, answer, topic)


def _style_rows(intents, tokenizer, special, rng, blocked):
    rows = []
    skipped = 0
    for intent in intents:
        offset = rng.randrange(len(intent.answers))
        for i, prompt in enumerate(intent.prompts):
            answer = intent.answers[(i + offset) % len(intent.answers)]
            if _side(tokenizer, prompt) in blocked or _side(tokenizer, answer) in blocked:
                skipped += 1
                continue
            rows.append(_pair(special, prompt, answer, intent.name))
    if not rows:
        raise ValueError("No supplemental examples left in a split after filtering overlap")
    return rows, skipped


def _write(path, rows, *, original=None):
    with atomic_path(path) as tmp:
        if original is not None:
            shutil.copyfile(original, tmp)
        else:
            with (
                tmp.open("wb") as raw,
                gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=3, mtime=0) as stream,
            ):
                for row in rows:
                    write_line(stream, row)
    return {
        "pairs": len(rows),
        "tokens": sum(len(row["input_ids"]) for row in rows),
        "file_sha256": sha256(path),
    }


def prepare_sft(base: Path, data: Path, dialogues: Path, output: Path, *, seed: int = 42) -> dict:
    """Keep the v3 train and dev examples intact. Hold out 10% of the new intents.

    Assign each prompt one response by cycling through the authored alternatives
    from a seeded starting point. Drop conflicting supplemental pairs, giving the
    original splits priority, followed by the held-out style examples.
    """
    if output.resolve() in {base.resolve(), data.resolve(), dialogues.resolve()}:
        raise ValueError("Choose a separate SFT output directory")
    cfg, train, dev = load_source(base, data)
    special = cfg["special_tokens"]
    model_file = base / cfg["tokenizer_model"]
    tokenizer = spm.SentencePieceProcessor(model_file=str(model_file))
    intents = load_dialogues(dialogues, tokenizer, cfg["max_len"])
    if len(intents) < 2:
        raise ValueError("At least two dialogue intents are needed for a whole-intent holdout")

    rng = random.Random(seed)
    held = set(rng.sample([i.name for i in intents], max(1, round(len(intents) * 0.1))))
    style_dev, skipped_dev = _style_rows(
        (i for i in intents if i.name in held),
        tokenizer,
        special,
        rng,
        _sides(train, tokenizer, special["SEP"]),
    )
    extra, skipped_train = _style_rows(
        (i for i in intents if i.name not in held),
        tokenizer,
        special,
        rng,
        _sides(chain(dev, style_dev), tokenizer, special["SEP"]),
    )

    output.mkdir(parents=True, exist_ok=True)
    return {
        "seed": seed,
        "manifest_sha256": manifest_id(data),
        "tokenizer_sha256": sha256(model_file),
        "dialogues_sha256": data_digest(dialogues),
        "source_sha256": {name: sha256(data / f"{name}.jsonl.gz") for name in ("train", "dev")},
        "source_pairs": {"train": len(train), "dev": len(dev)},
        "train_intents": len(intents) - len(held),
        "response_intents": len(response_intents(intents, tokenizer, special, dev, held)),
        "style_dev_intents": len(held),
        "style_dev_names": sorted(held),
        "skipped": {"train": skipped_train, "style_dev": skipped_dev},
        "splits": {
            "train": _write(output / "train.jsonl.gz", train + extra),
            "dev": _write(output / "dev.jsonl.gz", dev, original=data / "dev.jsonl.gz"),
            "style_dev": _write(output / "style_dev.jsonl.gz", style_dev),
        },
    }
