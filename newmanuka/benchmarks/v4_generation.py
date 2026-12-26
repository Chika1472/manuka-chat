"""Compare seeded v3 and v4 dashboard replies. Reference overlap is a diagnostic."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from benchmarks.v3_generation import ManukaGenerator, paired_overlap
from manuka.artifacts import read_line, save_json
from manuka.v3.prepare import DEFAULT_DATA, manifest_id, normalize, sha256
from manuka.v3.scoring import character_f1
from manuka.v4.evaluate import checked_config

PROMPT_SEED = 962
REPLY_SEED = 13243
SEED_STRIDE = 13


def severe_repetition(text: str) -> bool:
    """At least half the normalized character trigrams are duplicates within a reply."""
    text = normalize(text)
    if len(text) < 6:
        return False
    trigrams = {text[i : i + 3] for i in range(len(text) - 2)}
    return 2 * len(trigrams) <= len(text) - 2


def summarize(replies, prompts, references):
    texts, lengths, latency = zip(*replies, strict=True)
    normalized = [normalize(text) for text in texts]
    bigrams = [s[i : i + 2] for s in normalized for i in range(len(s) - 1)]
    per_prompt = {
        "reference_character_rouge_l": [
            character_f1(t, ref) for t, ref in zip(texts, references, strict=True)
        ],
        "high_prompt_overlap_rate": [
            int(character_f1(t, q) > 0.6) for t, q in zip(texts, prompts, strict=True)
        ],
        "severe_repetition_rate": [int(severe_repetition(t)) for t in texts],
    }
    scores = {
        "reference_character_rouge_l": statistics.mean(per_prompt["reference_character_rouge_l"]),
        "high_prompt_overlap_count": sum(per_prompt["high_prompt_overlap_rate"]),
        "severe_repetition_count": sum(per_prompt["severe_repetition_rate"]),
        "empty_count": texts.count(""),
        "unique_reply_count": len(set(normalized) - {""}),
        "distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else 0.0,
        "mean_tokens": statistics.mean(lengths),
        "median_ms": statistics.median(latency),
        "p95_ms": float(np.quantile(latency, 0.95)),
    }
    return scores, per_prompt


def compare(
    model: Path,
    base: Path,
    data: Path = DEFAULT_DATA,
    *,
    split: str = "dev",
    limit: int = 100,
    device: str = "cpu",
    candidates: int = 4,
    max_new_tokens: int = 42,
    decoder_only: bool = False,
) -> dict:
    if not 1 <= candidates <= 8 or max_new_tokens < 1:
        raise ValueError("Use 1 to 8 candidates and a positive token budget")
    paths = {"v3": base, "v4": model}
    generators = {}
    for name, directory in paths.items():
        cfg, path = checked_config(directory, data, split)
        if cfg.get("model_type") != f"manuka_{name}":
            raise ValueError(f"Expected a {name} checkpoint at {directory}")
        generators[name] = ManukaGenerator(directory, device)

    v3, v4 = generators["v3"], generators["v4"]
    if (v3.memory is None) != (v4.memory is None):
        raise ValueError("Enable or remove memory for both models")
    with gzip.open(path, "rb") as stream:
        rows = list(map(read_line, stream))
    if not 1 <= limit <= len(rows):
        raise ValueError("Limit must be within the evaluation split")

    prompts, references = [], []
    for index in random.Random(PROMPT_SEED).sample(range(len(rows)), limit):
        tokens = rows[index]["input_ids"]
        sep = tokens.index(v3.sep)
        prompts.append(v3.decode_text(tokens[1:sep]))
        references.append(v3.decode_text(tokens[sep + 1 : -1]))

    # Pin v3 sampling settings even if the v4 export has different defaults.
    options = {
        **v3.generation_defaults,
        "candidate_count": candidates,
        "max_new_tokens": min(max_new_tokens, v3.max_len - 3),
        "use_dialogue": not decoder_only,
    }
    options["min_new_tokens"] = min(options["min_new_tokens"], options["max_new_tokens"])
    if options["eos_requires_sentence_end"] and v3.sentence_end_regex != v4.sentence_end_regex:
        raise ValueError("The sentence end patterns must match for this EOS policy")

    warmup = min(3, limit)
    for i, prompt in enumerate(prompts[:warmup]):
        for generator in generators.values():
            generator.generate_reply(prompt, seed=i * SEED_STRIDE, **options)

    replies = {name: [] for name in paths}
    sources = {name: Counter(decoder=0, dialogue=0) for name in paths}
    for i, prompt in enumerate(prompts):
        seed = REPLY_SEED + i * SEED_STRIDE
        # Alternate first position and include sampling, selection, and text decoding.
        for name in ("v3", "v4") if i % 2 == 0 else ("v4", "v3"):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            result = generators[name].generate_reply(prompt, seed=seed, **options)
            if device == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - start) * 1000
            replies[name].append((result.text, result.token_count, latency_ms))
            sources[name][getattr(result, "source", "decoder")] += 1
        if (i + 1) % 25 == 0:
            print(f"Generated replies for {i + 1}/{limit} prompts", flush=True)

    scores, values = {}, {}
    for name, items in replies.items():
        scores[name], values[name] = summarize(items, prompts, references)
        scores[name]["source_counts"] = dict(sources[name])
    return {
        "split": split,
        "prompts": limit,
        "prompt_seed": PROMPT_SEED,
        "reply_seed": REPLY_SEED,
        "reply_seed_stride": SEED_STRIDE,
        "generation": options,
        "warmup_per_model": warmup,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "manifest_sha256": manifest_id(data),
        "model_sha256": {k: sha256(p / "model.pt") for k, p in paths.items()},
        "config_sha256": {k: sha256(p / "config.json") for k, p in paths.items()},
        "memory_sha256": {
            k: sha256(p / "memory.pt") for k, p in paths.items() if (p / "memory.pt").is_file()
        },
        "dialogue_sha256": {
            k: sha256(p / "dialogue.pt") for k, p in paths.items() if (p / "dialogue.pt").is_file()
        },
        "definitions": {
            "high_prompt_overlap": "Prompt character ROUGE-L F1 > 0.6",
            "severe_repetition": "At least 6 normalized characters and at least 50% duplicate trigrams",
            "distinct_2": "Unique / total normalized character bigrams within replies, pooled across prompts",
            "unique_reply_count": "Distinct nonempty normalized replies",
        },
        "scores": scores,
        "changed_reply_count": sum(a[0] != b[0] for a, b in zip(replies["v3"], replies["v4"], strict=True)),
        "median_speedup_v3_over_v4": scores["v3"]["median_ms"] / scores["v4"]["median_ms"],
        "paired_v4_minus_v3": {
            key: paired_overlap(values["v3"][key], values["v4"][key], prompts) for key in values["v3"]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--base", type=Path, default=Path("model/manuka-model-v3"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=42)
    parser.add_argument(
        "--decoder-only", action="store_true", help="Disable learned dialogue reply selection"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    if args["device"] == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    report = compare(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
