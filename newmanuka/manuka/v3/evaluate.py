"""Measure answer likelihood and both directions of same-category dialogue matching."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from ..artifacts import read_line, save_json
from ..corpus import IGNORE
from .memory import load_memory
from .model import model_from_config
from .prepare import DEFAULT_DATA, checked_split, manifest_id
from .scoring import score_pairs


def contrasts(rows, sep_id: int, choices: int, seed: int, max_len: int, *, vary_answers: bool):
    """Put the reference first. Never offer another recorded positive as a distractor."""
    if choices < 1:
        raise ValueError("choices must be positive")
    by_label = defaultdict(list)
    known = set()
    for row in rows:
        ids = row["input_ids"]
        start = ids.index(sep_id) + 1
        prefix, answer = tuple(ids[:start]), tuple(ids[start:])
        if not answer or row["labels"] != [IGNORE] * start + list(answer):
            raise ValueError("Expected a masked question followed by the complete response")
        by_label[row["pair_kind"]].append((prefix, answer))
        known.add((prefix, answer))

    rng = random.Random(seed)
    for group in by_label.values():
        for question, answer in group:
            yield question, answer
            if choices == 1:
                continue
            selected = set()
            # Use the same random draws for the two directions. In a small or
            # repetitive category we may have to inspect all remaining pairs.
            indices = rng.sample(range(len(group)), min(len(group), 10 * choices))
            sampled = set(indices)
            remaining = (i for i in range(len(group)) if i not in sampled)
            for index in chain(indices, remaining):
                other_q, other_a = group[index]
                if other_q == question or other_a == answer:
                    continue
                pair = (question, other_a) if vary_answers else (other_q, answer)
                if pair in known or pair in selected or len(pair[0]) + len(pair[1]) > max_len:
                    continue
                selected.add(pair)
                yield pair
                if len(selected) == choices - 1:
                    break
            else:
                raise ValueError("Too few eligible distractors. Use --choices 1 for NLL only.")


def accuracy(scores: np.ndarray, choices: int) -> np.ndarray:
    """Return fractional top-1 credit on ties, so a constant predictor scores 1/k."""
    table = scores.reshape(-1, choices)
    winners = table == table.max(axis=1, keepdims=True)
    return winners[:, 0] / winners.sum(axis=1)


@torch.inference_mode()
def measure(model, rows, specials: dict, *, choices=4, seed=73, batch_size=64, memory=None):
    """Compute per-example statistics for paired comparisons on the same prompts."""
    model.eval()
    if not rows:
        raise ValueError("Empty evaluation split")
    results = {}
    directions = ("answers", "prompts") if choices > 1 else ("answers",)
    for direction in directions:
        pairs = list(
            contrasts(
                rows, specials["SEP"], choices, seed, model.max_len, vary_answers=direction == "answers"
            )
        )
        scores = score_pairs(model, pairs, specials, batch_size=batch_size, rank=choices > 1, memory=memory)
        if direction == "answers":
            for field in ("loss", "tokens", "hits"):
                results[field] = scores[field][::choices]
        if choices > 1:
            for method in ("likelihood", "pmi", "normalized", "similarity", "reverse", "combined"):
                if method in scores:
                    results[f"{direction}_{method}"] = accuracy(scores[method], choices)
    return results


def summarize(scores: dict) -> dict:
    count = int(scores["tokens"].sum())
    loss = float(scores["loss"].sum() / count)
    return {
        "pairs": len(scores["tokens"]),
        "response_tokens": count,
        "nll": loss,
        "perplexity": math.exp(loss),
        "token_accuracy": float(scores["hits"].sum() / count),
        **{k: float(v.mean()) for k, v in scores.items() if k.startswith(("answers_", "prompts_"))},
    }


def evaluate(
    directory: Path,
    data: Path,
    split: str,
    device: str,
    choices: int = 4,
    seed: int = 73,
    *,
    use_memory: bool = True,
):
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    path = checked_split(data, split, cfg, directory / cfg["tokenizer_model"])
    with gzip.open(path, "rb") as stream:
        rows = list(map(read_line, stream))
    model = model_from_config(cfg)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    memory = load_memory(directory, device) if use_memory else None
    if memory is not None and manifest_id(directory) != manifest_id(data):
        raise ValueError("Memory must be evaluated on the original data split")
    return measure(model.to(device), rows, cfg["special_tokens"], choices=choices, seed=seed, memory=memory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--choices", type=int, default=4)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores = evaluate(
        args.model, args.data, args.split, device, args.choices, args.seed, use_memory=not args.no_memory
    )
    report = {
        "split": args.split,
        "memory": not args.no_memory and (args.model / "memory.pt").is_file(),
        "choices": args.choices,
        "seed": args.seed,
        **summarize(scores),
    }
    if args.output:
        save_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
