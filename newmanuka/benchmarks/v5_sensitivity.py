"""Measure whether the decoder's answer preference tracks a change in the prompt.

Each row supplies two prompts and two answers. The correct pairs are aa and bb.
A positive change shows movement toward the correct answer, even if one answer
still wins for both prompts. Report both-correct counts separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from manuka.artifacts import save_json
from manuka.v3.prepare import sha256
from manuka.v4.scoring import score_pairs
from manuka.v5.checkpoint import load_model
from manuka.v5.data import checkpoint_tokenizer
from manuka.v5.preferences import _unique_keys

DEFAULT_DATA = Path("benchmarks/v5_sensitivity.jsonl")
TEXTS = ("prompt_a", "prompt_b", "answer_a", "answer_b")


def _read_cases(data):
    payload = data.read_bytes()
    cases, ids = [], set()
    for line, text in enumerate(payload.decode("utf-8-sig").splitlines(), 1):
        location = f"{data}:{line}"
        try:
            case = json.loads(text, object_pairs_hook=_unique_keys)
        except ValueError as exc:
            raise ValueError(f"{location} invalid JSON: {exc}") from exc
        if not isinstance(case, dict) or case.keys() != {"id", "category", *TEXTS}:
            raise ValueError(f"{location} expected id, category, prompt_a, prompt_b, answer_a, answer_b")
        if any(not isinstance(value, str) or not value.strip() for value in case.values()):
            raise ValueError(f"{location} expected nonempty strings")
        case = {key: value.strip() for key, value in case.items()}
        if case["id"] in ids:
            raise ValueError(f"{location} duplicate ID {case['id']!r}")
        ids.add(case["id"])
        cases.append(case)
    if not cases:
        raise ValueError("Expected at least one sensitivity case")
    return cases, hashlib.sha256(payload).hexdigest()


def _pairs(cases, tokenizer, cfg):
    specials = cfg["special_tokens"]
    reserved = set(specials.values())
    for case in cases:
        encoded = tokenizer.encode([case[key] for key in TEXTS], out_type=int, num_threads=1)
        if any(not side or reserved.intersection(side) for side in encoded):
            raise ValueError(f"{case['id']}: empty encoding or special token")
        prompts, answers = encoded[:2], encoded[2:]
        if prompts[0] == prompts[1] or answers[0] == answers[1]:
            raise ValueError(f"{case['id']}: prompts and answers must each differ after encoding")
        if max(map(len, prompts)) + max(map(len, answers)) + 3 > cfg["max_len"]:
            raise ValueError(f"{case['id']}: a crossed pair exceeds max_len")
        for prompt in prompts:
            for answer in answers:
                yield (specials["BOS"], *prompt, specials["SEP"]), (*answer, specials["EOS"])


def _result(case, values):
    aa, ab, ba, bb = map(float, values)
    if not all(math.isfinite(x) for x in (aa, ab, ba, bb)):
        raise FloatingPointError(f"{case['id']}: non-finite decoder score")

    def outcome(margin):
        return "win" if margin > 0 else "loss" if margin < 0 else "tie"

    return {
        "id": case["id"],
        "category": case["category"],
        "aa": aa,
        "ab": ab,
        "ba": ba,
        "bb": bb,
        "margin_a": aa - ab,
        "margin_b": bb - ba,
        "outcome_a": outcome(aa - ab),
        "outcome_b": outcome(bb - ba),
        "both_correct": aa > ab and bb > ba,
        "change": (aa - ab) - (ba - bb),
    }


def _summary(rows):
    def rates(values):
        wins = sum(v > 0 for v in values)
        ties = values.count(0)
        return dict(
            total=len(values),
            wins=wins,
            ties=ties,
            losses=len(values) - wins - ties,
            win_rate=wins / len(values),
        )

    a = [r["margin_a"] for r in rows]
    b = [r["margin_b"] for r in rows]
    changes = [r["change"] for r in rows]
    both = sum(r["both_correct"] for r in rows)
    return {
        "cases": len(rows),
        "questions": rates(a + b),
        "prompt_a": rates(a),
        "prompt_b": rates(b),
        "both_correct": both,
        "both_correct_rate": both / len(rows),
        "positive_changes": sum(x > 0 for x in changes),
        "zero_changes": changes.count(0),
        "negative_changes": sum(x < 0 for x in changes),
        "mean_change": math.fsum(changes) / len(rows),
    }


def _score(net, cfg, cases, pairs, device, batch_size):
    # The v4 forward scorer projects only positions predicting the response
    # and EOS. Disabling ranking also skips all reverse and retrieval features.
    with torch.autocast(device_type=device, enabled=False):
        scores = score_pairs(
            net.float().eval(),
            pairs,
            cfg["special_tokens"],
            batch_size=batch_size,
            rank=False,
            memory=None,
        )
    means = (-scores["loss"] / scores["tokens"]).reshape(-1, 4)
    rows = [_result(case, values) for case, values in zip(cases, means, strict=True)]
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    return {
        "overall": _summary(rows),
        "by_category": {category: _summary(items) for category, items in groups.items()},
        "rows": rows,
    }


def _measure(directory, cases, device, batch_size, ablate_reader):
    net, cfg = load_model(directory, device=device)
    if cfg["model_type"] != "manuka_v5":
        raise ValueError(f"Expected an exported v5 checkpoint at {directory}")
    tokenizer = checkpoint_tokenizer(directory, cfg)
    pairs = list(_pairs(cases, tokenizer, cfg))
    scores = _score(net, cfg, cases, pairs, device, batch_size)
    if ablate_reader and net.reader is not None:
        # Only this private in-memory copy is altered. Keep the trained
        # decoder, gates, question encoder and any legacy prompt head fixed.
        with torch.no_grad():
            net.reader.out.weight.zero_()
        scores["reader_muted"] = _score(net, cfg, cases, pairs, device, batch_size)
    return {
        "path": str(directory),
        "model_sha256": cfg["training"]["model_sha256"],  # Verified by load_model.
        "config_sha256": sha256(directory / "config.json"),
        "tokenizer_sha256": sha256(directory / cfg["tokenizer_model"]),
        "loop": cfg["loop"],
        "read_rank": net.read_rank,
        **scores,
    }


def benchmark(models, *, data=DEFAULT_DATA, device="cpu", batch_size=16, ablate_reader=False):
    if not models or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected at least one checkpoint and a positive batch_size")
    cases, digest = _read_cases(data)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        results = [_measure(path, cases, device, batch_size, ablate_reader) for path in models]
    finally:
        torch.set_float32_matmul_precision(precision)
    if len({m["tokenizer_sha256"] for m in results}) != 1:
        raise ValueError("Use the same tokenizer to compare per-token log probabilities")
    return {
        "data": str(data),
        "data_sha256": digest,
        "device": device,
        "torch": str(torch.__version__),
        "batch_size": batch_size,
        "dtype": "float32",
        "retrieval": False,
        "score": "mean log p(answer + EOS | BOS + prompt + SEP), nats per target token",
        "change": "(aa - ab) - (ba - bb)",
        "ties": "Exact zero margins count as ties and remain in the win-rate denominator.",
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ablate-reader", action="store_true", help="Also score with reader output muted")
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    if output.resolve() == args["data"].resolve() or any(
        output.resolve().parent == model.resolve() for model in args["models"]
    ):
        parser.error("Choose a separate report path outside the model directories and input data")
    report = benchmark(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    for model in report["models"]:
        print(model["path"], json.dumps(model["overall"]))
        if "reader_muted" in model:
            print("  reader muted", json.dumps(model["reader_muted"]["overall"]))


if __name__ == "__main__":
    main()
