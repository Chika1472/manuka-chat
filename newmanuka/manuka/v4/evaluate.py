"""Evaluate held-out response tokens and dialogue matching with the v3 candidate protocol."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import sentencepiece as spm
import torch

from ..artifacts import read_line, save_json
from ..corpus import special_tokens
from ..v3.evaluate import accuracy, contrasts, summarize
from ..v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256
from .memory import load_memory
from .model import model_from_config
from .ranking import character_table
from .scoring import score_pairs


def checked_config(directory: Path, data: Path, split: str) -> tuple[dict, Path]:
    """Verify the complete split identity, including when token memory is disabled."""
    if split not in ("dev", "test"):
        raise ValueError("Evaluate on dev or test")
    if manifest_id(directory) != manifest_id(data):
        raise ValueError("Model and evaluation data must have the same manifest")
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    tokenizer = directory / cfg["tokenizer_model"]
    path = checked_split(data, split, cfg, tokenizer)
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    if (
        special_tokens(sp) != cfg["special_tokens"]
        or any(type(t) is not int for t in cfg["special_tokens"].values())
        or sp.get_piece_size() != cfg["vocab_size"]
    ):
        raise ValueError("Tokenizer and model configuration disagree")
    return cfg, path


def load_model(directory: Path, cfg: dict, device: str):
    """Use the FP32 decoder and the reference normalization path for both checkpoints."""
    model = model_from_config(cfg).float()
    if cfg.get("ranking", {}).get("character"):
        model.character_table = character_table(
            spm.SentencePieceProcessor(model_file=str(directory / cfg["tokenizer_model"]))
        )
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval()


def candidate_sets(rows, specials: dict, max_len: int, choices: int, seed: int) -> dict:
    """Construct both directions once so paired runs share exact candidate lists."""
    if not rows:
        raise ValueError("Empty evaluation split")
    candidates = {}
    directions = ("answers", "prompts") if choices > 1 else ("answers",)
    for direction in directions:
        candidates[direction] = list(
            contrasts(rows, specials["SEP"], choices, seed, max_len, vary_answers=direction == "answers")
        )
    return candidates


def read_candidates(path: Path, cfg: dict, choices: int, seed: int) -> dict:
    with gzip.open(path, "rb") as stream:
        rows = list(map(read_line, stream))
    return candidate_sets(rows, cfg["special_tokens"], cfg["max_len"], choices, seed)


@torch.inference_mode()
def score_candidates(model, candidates, specials: dict, *, choices: int, batch_size: int, memory=None):
    """Retain per-reference statistics until paired differences have been computed."""
    model.eval()
    results = {}
    for direction, pairs in candidates.items():
        scores = score_pairs(model, pairs, specials, batch_size=batch_size, rank=choices > 1, memory=memory)
        if direction == "answers":
            for field in ("loss", "tokens", "hits"):
                results[field] = scores[field][::choices]
        if choices > 1:
            for method in ("likelihood", "pmi", "normalized", "similarity", "reverse", "combined"):
                if method in scores:
                    results[f"{direction}_{method}"] = accuracy(scores[method], choices)
    return results


def measure(model, rows, specials: dict, *, choices=4, seed=73, batch_size=64, memory=None):
    candidates = candidate_sets(rows, specials, model.max_len, choices, seed)
    return score_candidates(
        model, candidates, specials, choices=choices, batch_size=batch_size, memory=memory
    )


def evaluate(
    directory: Path,
    data: Path,
    split: str,
    device: str,
    choices: int = 4,
    seed: int = 73,
    *,
    use_memory: bool = True,
    batch_size: int = 64,
):
    cfg, path = checked_config(directory, data, split)
    candidates = read_candidates(path, cfg, choices, seed)
    model = load_model(directory, cfg, device)
    memory = load_memory(directory, device) if use_memory else None
    return score_candidates(
        model, candidates, cfg["special_tokens"], choices=choices, batch_size=batch_size, memory=memory
    )


def evaluation_parser(description: str, *, require_output: bool = False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--choices", type=int, default=4, help="Set to 1 for response metrics only")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--output", type=Path, required=require_output)
    return parser


def main():
    args = evaluation_parser(__doc__).parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    scores = evaluate(
        args.model,
        args.data,
        args.split,
        device,
        args.choices,
        args.seed,
        use_memory=not args.no_memory,
        batch_size=args.batch_size,
    )
    memory = not args.no_memory and (args.model / "memory.pt").is_file()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    report = {
        "split": args.split,
        "memory": memory,
        "choices": args.choices,
        "seed": args.seed,
        "device": device,
        "batch_size": args.batch_size,
        "manifest_sha256": manifest_id(args.data),
        "split_sha256": manifest["splits"][args.split]["file_sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "model_sha256": sha256(args.model / "model.pt"),
        "config_sha256": sha256(args.model / "config.json"),
        "memory_sha256": sha256(args.model / "memory.pt") if memory else None,
        **summarize(scores),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
