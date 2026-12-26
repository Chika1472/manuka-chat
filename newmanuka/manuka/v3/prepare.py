"""Build disjoint splits from a Q,A CSV or the 0611 raw dialogue-pairs JSONL.gz."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path

import sentencepiece as spm

from ..artifacts import atomic_path, read_line, save_json, write_line
from ..corpus import SFT_KIND, clean_text, encode_pairs, special_tokens

DEFAULT_BASE = Path("model/manuka-model-0611")
DEFAULT_DATA = Path("text_dataset/manuka-v3/prepared")


def read_pairs(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            for row in map(read_line, f):
                yield row["prompt"], row["response"], row.get("pair_kind", "")
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                yield row["Q"], row["A"], (row.get("label") or "").strip()


def normalize(text: str) -> str:
    canonical = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in canonical if ch.isalnum()) or canonical


def split_pairs(records, seed: int):
    """Keep entire connected components together, including repeated answers."""
    parent = {}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    pairs = {}
    for prompt, answer, category in records:
        prompt, answer = clean_text(prompt), clean_text(answer)
        if not prompt or not answer:
            continue
        q, a = normalize(prompt), normalize(answer)
        parent.setdefault(q, q)
        parent.setdefault(a, a)
        parent[root(q)] = root(a)
        pairs.setdefault((q, a), dict(prompt=prompt, response=answer, pair_kind=category, kind=SFT_KIND))

    groups = defaultdict(list)
    for (q, _), pair in pairs.items():
        groups[root(q)].append(pair)
    if len(groups) < 3:
        raise ValueError("At least three independent groups of question/answer pairs are required")
    blocks = list(groups.values())
    random.Random(seed).shuffle(blocks)
    n = max(1, round(len(blocks) * 0.1))
    return {
        "train": [pair for block in blocks[2 * n :] for pair in block],
        "dev": [pair for block in blocks[n : 2 * n] for pair in block],
        "test": [pair for block in blocks[:n] for pair in block],
    }


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest_id(directory: Path) -> str:
    """Compare manifest contents independently of JSON formatting and line endings."""
    payload = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def checked_split(directory: Path, split: str, cfg: dict, tokenizer: Path) -> Path:
    """Tie every training and evaluation run to the prepared data and tokenizer."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if sha256(tokenizer) != manifest["tokenizer_sha256"] or cfg["max_len"] != manifest["max_len"]:
        raise ValueError("Tokenizer or context length differs from the prepared data")
    path = directory / f"{split}.jsonl.gz"
    if sha256(path) != manifest["splits"][split]["file_sha256"]:
        raise ValueError(f"The {split} file does not match the data manifest")
    return path


def prepare(source: Path, base: Path, directory: Path, seed: int = 2026) -> dict:
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    tokenizer = base / cfg["tokenizer_model"]
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    special = special_tokens(sp)
    if special != cfg["special_tokens"] or sp.get_piece_size() != cfg["vocab_size"]:
        raise ValueError("Tokenizer and base model configuration disagree")
    directory.mkdir(exist_ok=True, parents=True)
    manifest = {
        "source": source.name,
        "source_sha256": sha256(source),
        "tokenizer_sha256": sha256(tokenizer),
        "max_len": cfg["max_len"],
        "split_seed": seed,
        "splits": {},
    }
    encoded_split = {}
    for name, pairs in split_pairs(read_pairs(source), seed).items():
        path = directory / f"{name}.jsonl.gz"
        tokens = 0
        with (
            atomic_path(path) as tmp,
            tmp.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=3, mtime=0) as stream,
        ):
            for _, row in encode_pairs(pairs, sp, special, cfg["max_len"]):
                if row is None:
                    raise ValueError("Dialogue pair does not fit the context")
                # Normalization and truncation can turn distinct strings into identical tokens.
                ids = row["input_ids"]
                sep = ids.index(special["SEP"])
                if sep <= 1 or sep >= len(ids) - 2 or ids.count(special["SEP"]) != 1:
                    raise ValueError("Expected non-empty text on each side of a single SEP")
                for side in (ids[1:sep], ids[sep + 1 : -1]):
                    if encoded_split.setdefault(tuple(side), name) != name:
                        raise ValueError("Tokenization produced overlap between splits")
                tokens += len(ids)
                write_line(stream, row)
        manifest["splits"][name] = {"pairs": len(pairs), "tokens": tokens, "file_sha256": sha256(path)}
    save_json(directory / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.base, args.data, args.seed), indent=2))


if __name__ == "__main__":
    main()
