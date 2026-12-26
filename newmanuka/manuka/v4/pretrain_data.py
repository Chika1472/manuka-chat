"""Prepare continued pretraining from UTF-8 .jsonl or .jsonl.gz documents.

Each line is an object with a nonempty string "text" and an optional nonempty
string "doc_id". Use the same ID for related records that must stay together.
Text is NFKC-normalized with whitespace folded, preserving case and punctuation.
Identical encoded documents are stored once, joining all associated ID groups.
The temporary disk index scales with the corpus. RAM scales with one document.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import unicodedata
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sentencepiece as spm

from ..artifacts import read_line, save_json, write_line
from ..corpus import clean_text, special_tokens
from ..v3.prepare import sha256


def checked_tokenizer(base: Path) -> tuple[dict, spm.SentencePieceProcessor, str]:
    """Validate tokenizer metadata and the original manifest when supplied."""
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("model_type") != "manuka_v3":
        raise ValueError("Expected a manuka_v3 base configuration")
    name = cfg.get("tokenizer_model")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("Expected a tokenizer filename inside the base checkpoint")
    path = base / name
    digest = sha256(path)
    manifest = base / "manifest.json"
    if manifest.is_file():
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if metadata.get("tokenizer_sha256") != digest or metadata.get("max_len") != cfg.get("max_len"):
            raise ValueError("Tokenizer or context length differs from the base manifest")
    sp = spm.SentencePieceProcessor(model_file=str(path))
    if (
        cfg.get("special_tokens") != special_tokens(sp)
        or any(type(t) is not int for t in cfg["special_tokens"].values())
        or type(cfg.get("vocab_size")) is not int
        or cfg.get("vocab_size") != sp.get_piece_size()
    ):
        raise ValueError("Tokenizer and base configuration disagree")
    if type(cfg.get("max_len")) is not int or cfg["max_len"] < 2:
        raise ValueError("max_len must allow at least one next-token target")
    return cfg, sp, digest


def _records(source: Path):
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = read_line(line)
            except ValueError as exc:
                raise ValueError(f"{source}:{number} invalid JSON") from exc
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"{source}:{number} expected a string text field")
            text = clean_text(unicodedata.normalize("NFKC", row["text"]))
            if not text:
                raise ValueError(f"{source}:{number} empty text")
            group = None
            if "doc_id" in row:
                value = row["doc_id"]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{source}:{number} expected a nonempty string doc_id")
                group = b"id:" + hashlib.sha256(value.strip().encode()).digest()
            yield number, text, group


def _root(db, key):
    """Resolve aliases on disk, shortening repeated lookups without retaining paths."""
    root = key
    while link := db.execute("SELECT parent FROM aliases WHERE child = ?", (root,)).fetchone():
        root = link[0]
    if root != key:
        db.execute("UPDATE aliases SET parent = ? WHERE child = ?", (root, key))
    return root


def _index(db, source, sp, special):
    db.execute("CREATE TABLE docs (digest BLOB PRIMARY KEY, owner BLOB, ids BLOB) WITHOUT ROWID")
    db.execute("CREATE TABLE aliases (child BLOB PRIMARY KEY, parent BLOB) WITHOUT ROWID")
    reserved = {special[k] for k in ("BOS", "EOS", "SEP", "PAD")}
    documents = duplicates = 0
    for number, text, group in _records(source):
        body = sp.encode(text, out_type=int)
        if not body or not reserved.isdisjoint(body):
            raise ValueError(f"{source}:{number} empty encoding or reserved token in text")
        # Explicit byte order makes the document identity independent of host endianness.
        ids = np.asarray([special["BOS"], *body, special["EOS"]], dtype="<u4").tobytes()
        digest = hashlib.sha256(ids).digest()
        owner = group or b"text:" + digest
        inserted = db.execute("INSERT OR IGNORE INTO docs VALUES (?, ?, ?)", (digest, owner, ids))
        if inserted.rowcount:
            documents += 1
            continue
        duplicates += 1
        previous = db.execute("SELECT owner FROM docs WHERE digest = ?", (digest,)).fetchone()[0]
        # A late duplicate can connect two groups whose other documents were
        # already indexed. The minimum key gives an order-independent identity.
        low, high = sorted((_root(db, previous), _root(db, owner)))
        if low != high:
            db.execute("INSERT INTO aliases VALUES (?, ?)", (high, low))
    return documents, duplicates


def _write_splits(db, stage: Path, max_len: int, dev_fraction: float, seed: int) -> dict:
    paths = {name: stage / f"{name}.jsonl.gz" for name in ("train", "dev")}
    counts = {name: dict(documents=0, rows=0, tokens=0, targets=0) for name in paths}
    prefix = f"{seed}:".encode()
    threshold = int(dev_fraction * (1 << 64))
    with ExitStack() as stack:
        streams = {}
        for name, path in paths.items():
            raw = stack.enter_context(path.open("wb"))
            streams[name] = stack.enter_context(
                gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=3, mtime=0)
            )
        for owner, payload in db.execute("SELECT owner, ids FROM docs ORDER BY digest"):
            key = hashlib.sha256(prefix + _root(db, owner)).digest()
            name = "dev" if int.from_bytes(key[:8], "big") < threshold else "train"
            stats = counts[name]
            stats["documents"] += 1
            ids = np.frombuffer(payload, dtype="<u4")
            # Shift labels exactly once in load_rows. Reuse the final ID as
            # context for the next chunk, never as a second prediction target.
            for start in range(0, len(ids) - 1, max_len - 1):
                chunk = ids[start : start + max_len].tolist()
                write_line(streams[name], {"kind": "pretrain", "input_ids": chunk})
                stats["rows"] += 1
                stats["tokens"] += len(chunk)
                stats["targets"] += len(chunk) - 1
    for name, path in paths.items():
        if not counts[name]["documents"]:
            raise ValueError(f"Empty {name} split. Add independent documents or adjust dev_fraction or seed.")
        counts[name]["file_sha256"] = sha256(path)
    return counts


def prepare_corpus(
    source: Path, base: Path, output: Path, *, dev_fraction: float = 0.02, seed: int = 42
) -> dict:
    """Split whole groups by seeded SHA-256, then write document-local BOS…EOS streams.

    The split fraction is a hash threshold, so small inputs can leave a split
    empty. In that case no artifacts are published. Counts distinguish stored
    tokens (including chunk overlap) from supervised next-token targets.
    """
    if not source.name.endswith((".jsonl", ".jsonl.gz")):
        raise ValueError("Expected a .jsonl or .jsonl.gz corpus")
    if type(dev_fraction) not in (int, float) or not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between zero and one")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    files = ("train.jsonl.gz", "dev.jsonl.gz", "manifest.json")
    if output.resolve() == base.resolve() or source.resolve() in {
        (output / name).resolve() for name in files
    }:
        raise ValueError("Choose a separate pretraining output directory")
    cfg, sp, tokenizer_hash = checked_tokenizer(base)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        with closing(sqlite3.connect(stage / "documents.db")) as db:
            documents, duplicates = _index(db, source, sp, cfg["special_tokens"])
            splits = _write_splits(db, stage, cfg["max_len"], dev_fraction, seed)
        report = {
            "source": source.name,
            "source_sha256": sha256(source),
            "tokenizer_sha256": tokenizer_hash,
            "vocab_size": cfg["vocab_size"],
            "special_tokens": cfg["special_tokens"],
            "max_len": cfg["max_len"],
            "split_seed": seed,
            "dev_fraction": dev_fraction,
            "documents": documents,
            "duplicates": duplicates,
            "splits": splits,
        }
        save_json(stage / "manifest.json", report)
        for name in files:
            (stage / name).replace(output / name)
    return report
