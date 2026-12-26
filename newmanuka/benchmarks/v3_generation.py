"""Compare seeded free generation. Character overlap is a diagnostic, not a human rating."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

from manuka.artifacts import read_line, save_json
from manuka.v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256
from manuka.v3.scoring import character_f1

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit-dashboard"))
from manuka_inference import ManukaGenerator  # noqa: E402


def paired_overlap(control, ranked, prompts):
    """Resample whole prompts to avoid counting repeated inputs as independent."""
    if not len(prompts) or len(control) != len(prompts) or len(ranked) != len(prompts):
        raise ValueError("Expect one score per prompt in both modes")
    _, index = np.unique(prompts, return_inverse=True)
    sizes = np.bincount(index)
    deltas = np.bincount(index, weights=np.subtract(ranked, control))
    groups = len(sizes)
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(groups, np.full(groups, 1 / groups), size=2000)
    distribution = (weights @ deltas) / (weights @ sizes)
    return {
        "prompt_clusters": groups,
        "difference": float(deltas.sum() / sizes.sum()),
        "ci95": np.quantile(distribution, [0.025, 0.975]).tolist(),
    }


def compare(model: Path, control: Path, data: Path, split: str, count: int, device: str) -> dict:
    if manifest_id(model) != manifest_id(control) or manifest_id(model) != manifest_id(data):
        raise ValueError("Use the same dataset for generation and both models")
    v3, base = ManukaGenerator(model, device), ManukaGenerator(control, device)
    path = checked_split(data, split, v3.cfg, model / v3.cfg["tokenizer_model"])
    with gzip.open(path, "rb") as f:
        rows = list(map(read_line, f))
    if not 1 <= count <= len(rows):
        raise ValueError("Count must be within the evaluation split")

    if (v3.memory is None) != (base.memory is None):
        raise ValueError("Enable or remove memory for both models")
    modes = {
        "control_single": (base, 1),
        "control_ranked": (base, 4),
        "v3_single": (v3, 1),
        "v3_ranked": (v3, 4),
    }
    measures = {key: [] for key in modes}
    prompts = []
    order = random.Random(962).sample(range(len(rows)), count)
    for n, index in enumerate(order):
        tokens = rows[index]["input_ids"]
        sep = tokens.index(v3.sep)
        prompt, answer = v3.decode_text(tokens[1:sep]), v3.decode_text(tokens[sep + 1 : -1])
        prompts.append(prompt)
        for key, (generator, candidates) in modes.items():
            result = generator.generate_reply(
                prompt, max_new_tokens=42, seed=13243 + n * 13, candidate_count=candidates
            )
            measures[key].append(
                (
                    character_f1(result.text, answer),
                    character_f1(result.text, prompt) > 0.6,
                    result.token_count,
                    result.elapsed_seconds * 1000,
                    not result.text,
                )
            )
        if (n + 1) % 50 == 0:
            print(f"Generated replies for {n + 1}/{count} prompts", flush=True)

    scores = {}
    for name, values in measures.items():
        similarity, echo, length, latency, empty = zip(*values, strict=True)
        scores[name] = {
            "reference_character_rouge_l": statistics.mean(similarity),
            "high_prompt_overlap_count": sum(echo),
            "empty_count": sum(empty),
            "mean_tokens": statistics.mean(length),
            "median_ms": statistics.median(latency),
        }
    overlaps = {key: [item[0] for item in values] for key, values in measures.items()}
    return {
        "split": split,
        "prompts": count,
        "prompt_seed": 962,
        "max_new_tokens": 42,
        "device": device,
        "threads": torch.get_num_threads(),
        "manifest_sha256": manifest_id(data),
        "model_sha256": {"control": sha256(control / "model.pt"), "v3": sha256(model / "model.pt")},
        "memory": {"control": base.memory is not None, "v3": v3.memory is not None},
        "memory_sha256": {
            k: sha256(p / "memory.pt")
            for k, p in (("control", control), ("v3", model))
            if (p / "memory.pt").is_file()
        },
        "scores": scores,
        "paired_reference_rouge_l": {
            f"{right}_minus_{left}": paired_overlap(overlaps[left], overlaps[right], prompts)
            for left, right in (
                ("control_single", "v3_single"),
                ("control_ranked", "v3_ranked"),
                ("v3_single", "v3_ranked"),
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(4)
    report = compare(args.model, args.control, args.data, args.split, args.count, args.device)
    save_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
