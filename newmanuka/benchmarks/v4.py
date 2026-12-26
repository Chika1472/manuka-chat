"""Compare Manuka v4 with v3 on identical dev or test candidates, with paired intervals."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from manuka.artifacts import read_line, save_json
from manuka.v3.prepare import DEFAULT_DATA, manifest_id, sha256
from manuka.v4.evaluate import (
    candidate_sets,
    checked_config,
    evaluation_parser,
    load_model,
    score_candidates,
    summarize,
)
from manuka.v4.memory import load_memory

DEFAULT_BASE = Path("model/manuka-model-v3")
BOOTSTRAP_SEED = 2026
BOOTSTRAP_SAMPLES = 2000


def answer_groups(pairs, choices: int) -> np.ndarray:
    """Index reference answers in scoring order, which groups source rows by category."""
    keys = {}
    return np.array([keys.setdefault(answer, len(keys)) for _, answer in pairs[::choices]])


def scores_by_label(rows, results: dict) -> dict:
    """Slice the existing scores in the first-seen label order used by v3 contrasts."""
    counts = Counter(row["pair_kind"] for row in rows)
    if any(len(scores["tokens"]) != len(rows) for scores in results.values()):
        raise ValueError("Expected one score per labeled reference")
    report = {}
    start = 0
    for label, count in counts.items():
        section = slice(start, start + count)
        start += count
        report[label] = {}
        for name, scores in results.items():
            tokens = int(scores["tokens"][section].sum())
            hits = int(scores["hits"][section].sum())
            summary = {
                "pairs": count,
                "response_tokens": tokens,
                "token_hits": hits,
                "nll": float(scores["loss"][section].sum() / tokens),
                "token_accuracy": hits / tokens,
            }
            for direction in ("answers", "prompts"):
                key = f"{direction}_combined"
                if key in scores:
                    # Fractional credit is retained when the best candidates tie.
                    credit = float(scores[key][section].sum())
                    summary[key] = credit / count
                    summary[f"{direction}_hits"] = credit
            report[label][name] = summary
    return report


def paired_deltas(base: dict, model: dict, groups: np.ndarray, seed: int = BOOTSTRAP_SEED) -> dict:
    """Resample complete answer clusters with the same draws for both models and all metrics."""
    tokens = base["tokens"]
    if (
        not len(tokens)
        or np.shape(groups) != (len(tokens),)
        or not np.array_equal(tokens, model["tokens"])
        or np.any(tokens <= 0)
    ):
        raise ValueError("Comparisons require the same nonempty references in the same order")
    _, index = np.unique(groups, return_inverse=True)
    sizes = np.bincount(index)
    token_counts = np.bincount(index, weights=tokens)
    count = len(sizes)
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(count, np.full(count, 1 / count), size=BOOTSTRAP_SAMPLES)

    def delta(key, denominator):
        values = np.subtract(model[key], base[key], dtype=np.float64)
        sums = np.bincount(index, weights=values)
        estimates = (samples @ sums) / (samples @ denominator)
        return {
            "difference": float(sums.sum() / denominator.sum()),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        }

    result = {
        "answer_clusters": count,
        "nll": delta("loss", token_counts),
        "token_accuracy": delta("hits", token_counts),
    }
    if "answers_combined" in model or "answers_combined" in base:
        for direction in ("answers", "prompts"):
            result[direction] = delta(f"{direction}_combined", sizes)
    return result


def benchmark(
    model: Path,
    base: Path = DEFAULT_BASE,
    data: Path = DEFAULT_DATA,
    *,
    split: str = "dev",
    seed: int = 73,
    choices: int = 4,
    batch_size: int = 64,
    device: str | None = None,
    use_memory: bool = True,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    paths = {"v3": base, "v4": model}
    configs = {}
    for version, directory in paths.items():
        cfg, path = checked_config(directory, data, split)
        if cfg.get("model_type") != f"manuka_{version}":
            raise ValueError(f"Expected a Manuka {version} checkpoint at {directory}")
        configs[version] = cfg

    base_memory = (base / "memory.pt").is_file()
    model_memory = (model / "memory.pt").is_file()
    calibration = configs["v4"].get("training", {}).get("calibration", {})
    if use_memory and (base_memory != model_memory or ("memory" in calibration and not model_memory)):
        raise ValueError("Provide memory.pt for both checkpoints or use --no-memory")
    with_memory = use_memory and model_memory
    with gzip.open(path, "rb") as stream:
        rows = list(map(read_line, stream))
    cfg = configs["v3"]
    candidates = candidate_sets(rows, cfg["special_tokens"], cfg["max_len"], choices, seed)
    groups = answer_groups(candidates["answers"], choices)
    suffixes = ("", "_memory") if with_memory else ("",)
    results = {}
    for version, directory in paths.items():
        cfg = configs[version]
        network = load_model(directory, cfg, device)
        for suffix in suffixes:
            name = version + suffix
            results[name] = score_candidates(
                network,
                candidates,
                cfg["special_tokens"],
                choices=choices,
                batch_size=batch_size,
                memory=load_memory(directory, device) if suffix else None,
            )
            print(name, json.dumps(summarize(results[name])), flush=True)
        del network
    return {
        "split": split,
        "choices": choices,
        "distractor_seed": seed,
        "device": device,
        "batch_size": batch_size,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "samples": BOOTSTRAP_SAMPLES, "unit": "reference_answer"},
        "manifest_sha256": manifest_id(data),
        "split_sha256": sha256(path),
        "tokenizer_sha256": sha256(base / configs["v3"]["tokenizer_model"]),
        "model_sha256": {k: sha256(v / "model.pt") for k, v in paths.items()},
        "config_sha256": {k: sha256(v / "config.json") for k, v in paths.items()},
        "memory_sha256": {k: sha256(v / "memory.pt") for k, v in paths.items() if with_memory},
        "scores": {k: summarize(v) for k, v in results.items()},
        "by_label": scores_by_label(rows, results),
        "paired_v4_minus_v3": {
            "v4" + suffix: paired_deltas(results["v3" + suffix], results["v4" + suffix], groups)
            for suffix in suffixes
        },
    }


def main():
    parser = evaluation_parser(__doc__, require_output=True)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    args = parser.parse_args()
    result = benchmark(
        args.model,
        args.base,
        args.data,
        split=args.split,
        seed=args.seed,
        choices=args.choices,
        batch_size=args.batch_size,
        device=args.device,
        use_memory=not args.no_memory,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(json.dumps(result["paired_v4_minus_v3"], indent=2))


if __name__ == "__main__":
    main()
