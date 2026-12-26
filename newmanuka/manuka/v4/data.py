"""Load the original v3 training and development pairs for frozen-decoder adaptation."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import sentencepiece as spm

from ..artifacts import read_line
from ..config import ModelConfig
from ..corpus import IGNORE, SFT_KIND, special_tokens
from ..v3.model import MatchingConfig
from ..v3.prepare import checked_split, manifest_id


def _validate_pair(row: dict, cfg: dict, location: str) -> int:
    """Return the SEP index for a complete, response-only supervised v3 pair."""
    if (
        not isinstance(row, dict)
        or row.get("kind") != SFT_KIND
        or not isinstance(row.get("pair_kind"), str)
    ):
        raise ValueError(f"{location} expected a categorized SFT pair")
    ids, labels = row.get("input_ids"), row.get("labels")
    if (
        not isinstance(ids, list)
        or not 5 <= len(ids) <= cfg["max_len"]
        or any(type(t) is not int or not 0 <= t < cfg["vocab_size"] for t in ids)
    ):
        raise ValueError(f"{location} invalid input tokens or sequence length")
    s = cfg["special_tokens"]
    if (
        ids[0] != s["BOS"]
        or ids[-1] != s["EOS"]
        or s["PAD"] in ids
        or s["BOS"] in ids[1:]
        or s["EOS"] in ids[:-1]
        or ids.count(s["SEP"]) != 1
    ):
        raise ValueError(f"{location} expected BOS, prompt, SEP, response, EOS without padding")
    sep = ids.index(s["SEP"])
    if sep <= 1 or sep >= len(ids) - 2:
        raise ValueError(f"{location} expected non-empty prompt and response")
    if labels != [IGNORE] * (sep + 1) + ids[sep + 1 :] or any(type(t) is not int for t in labels):
        raise ValueError(f"{location} labels must mask through SEP and match the response including EOS")
    return sep


def load_source(base: Path, data: Path) -> tuple[dict, list[dict], list[dict]]:
    """Check the v3 checkpoint and both prepared splits without opening the test split."""
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("model_type") not in ("manuka_v3", "manuka_v4_decoder"):
        raise ValueError("Expected a manuka_v3 or tuned v4 decoder source checkpoint")
    if manifest_id(base) != manifest_id(data):
        raise ValueError("The prepared data manifest differs from the v3 checkpoint manifest")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    try:
        arch = ModelConfig.from_pretrain(cfg)
        MatchingConfig(**cfg["matching"]).validate(arch.n_layers)
        tokenizer = base / cfg["tokenizer_model"]
        if tokenizer.name != cfg["tokenizer_model"]:
            raise ValueError("Expected a tokenizer filename inside the v3 checkpoint")
        paths = {name: checked_split(data, name, cfg, tokenizer) for name in ("train", "dev")}
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete v3 configuration or data manifest") from exc
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    if (
        type(arch.max_len) is not int
        or type(arch.vocab_size) is not int
        or arch.vocab_size != sp.get_piece_size()
        or cfg.get("special_tokens") != special_tokens(sp)
        or any(type(t) is not int for t in cfg["special_tokens"].values())
    ):
        raise ValueError("Tokenizer and v3 model configuration disagree")

    # A train prompt also cannot serve as a dev answer, or vice versa.
    train_sides = set()
    splits = {}
    for name, path in paths.items():
        rows = []
        tokens = 0
        with gzip.open(path, "rb") as stream:
            for line_no, line in enumerate(stream, 1):
                row = read_line(line)
                sep = _validate_pair(row, cfg, f"{path}:{line_no}")
                ids = row["input_ids"]
                for side in (tuple(ids[1:sep]), tuple(ids[sep + 1 : -1])):
                    if name == "train":
                        train_sides.add(side)
                    elif side in train_sides:
                        raise ValueError(f"{path}:{line_no} token overlap between train and dev")
                rows.append(row)
                tokens += len(ids)
        expected = manifest["splits"][name]
        counts = expected.get("pairs"), expected.get("tokens")
        if not rows or any(type(n) is not int for n in counts) or counts != (len(rows), tokens):
            raise ValueError(f"Empty {name} split or pair/token counts differ from the manifest")
        splits[name] = rows
    return cfg, splits["train"], splits["dev"]
