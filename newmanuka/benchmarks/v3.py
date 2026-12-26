"""Paired evaluation of V3, the same-data control, and their optional token memories."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from manuka.artifacts import read_line, save_json
from manuka.v3.evaluate import contrasts, evaluate, summarize
from manuka.v3.prepare import DEFAULT_BASE, DEFAULT_DATA, manifest_id, sha256


def paired_deltas(control: dict, model: dict, groups: np.ndarray, seed: int = 2026) -> dict:
    """Resample entire groups of repeated reference answers, preserving paired outcomes."""
    if not np.array_equal(control["tokens"], model["tokens"]) or len(groups) != len(model["tokens"]):
        raise ValueError("Comparisons require the same references in the same order")
    _, index = np.unique(groups, return_inverse=True)
    count = int(index.max()) + 1
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(count, np.full(count, 1 / count), size=2000)

    def delta(values, denominator):
        sums = np.bincount(index, weights=values)
        sizes = np.bincount(index, weights=denominator)
        estimates = (samples @ sums) / (samples @ sizes)
        low, high = np.quantile(estimates, [0.025, 0.975])
        return {"difference": float(sums.sum() / sizes.sum()), "ci95": [float(low), float(high)]}

    tokens = control["tokens"]
    pairs = np.ones_like(tokens)
    return {
        "answer_clusters": count,
        "nll": delta(model["loss"] - control["loss"], tokens),
        "token_accuracy": delta(model["hits"] - control["hits"], tokens),
        **{
            direction: delta(model[f"{direction}_combined"] - control[f"{direction}_normalized"], pairs)
            for direction in ("answers", "prompts")
        },
    }


def benchmark(model: Path, control: Path, data: Path, *, split="dev", seed=73, published=DEFAULT_BASE):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
    manifest_hash = manifest_id(data)
    for path in (model, control):
        if manifest_id(path) != manifest_hash:
            raise ValueError("Use models trained on the specified dataset")
    with gzip.open(data / f"{split}.jsonl.gz", "rb") as f:
        rows = list(map(read_line, f))
    references = contrasts(rows, cfg["special_tokens"]["SEP"], 1, seed, cfg["max_len"], vary_answers=True)
    answer_keys = {}
    groups = np.array([answer_keys.setdefault(a, len(answer_keys)) for _, a in references])
    results = {}
    runs = {"published": published, "control": control, "v3": model}
    if (model / "memory.pt").is_file() and (control / "memory.pt").is_file():
        runs.update(control_memory=control, v3_memory=model)
    for name, path in runs.items():
        scores = evaluate(path, data, split, device, seed=seed, use_memory=name.endswith("_memory"))
        results[name] = scores
        print(name, json.dumps(summarize(scores)), flush=True)
    return {
        "split": split,
        "choices": 4,
        "distractor_seed": seed,
        "manifest_sha256": manifest_hash,
        "model_sha256": {k: sha256(v / "model.pt") for k, v in runs.items() if not k.endswith("_memory")},
        "memory_sha256": {
            k.removesuffix("_memory"): sha256(v / "memory.pt")
            for k, v in runs.items()
            if k.endswith("_memory")
        },
        "scores": {k: summarize(v) for k, v in results.items()},
        "paired_v3_minus_control": {
            name: paired_deltas(results[name.replace("v3", "control")], results[name], groups)
            for name in results
            if name.startswith("v3")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--published", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(
        args.model, args.control, args.data, split=args.split, seed=args.seed, published=args.published
    )
    save_json(args.output, result)


if __name__ == "__main__":
    main()
