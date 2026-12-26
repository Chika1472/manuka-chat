"""Reproduce the lexical-only pilot on training prompts, without loading a model.

Run python -m benchmarks.v5_lexical. Each intent has five indexed prompts and
five other queries. The score of an intent is the best similarity to any of
its indexed prompts. A k-way tie for first place gives each winner 1/k credit.
"""

import json
import random
import unicodedata
from pathlib import Path

import torch

from manuka.v3.prepare import normalize
from manuka.v4.dialogues import data_digest
from manuka.v4.lexical import LexicalIndex as V4Index
from manuka.v5.lexical import JAMO_VERSION, LexicalIndex

_SEED = 73
_VOWELS = dict(
    zip(
        unicodedata.normalize("NFKC", "ㅏㅓㅗㅜㅣㅡㅐㅔㅕㅑㅛㅠ"),
        unicodedata.normalize("NFKC", "ㅓㅏㅜㅗㅡㅣㅔㅐㅑㅕㅠㅛ"),
        strict=True,
    )
)


def _perturb(text, rng):
    chars = list(unicodedata.normalize("NFD", text))
    positions = [i for i, c in enumerate(chars) if c in _VOWELS]
    if positions:
        i = rng.choice(positions)
        chars[i] = _VOWELS[chars[i]]
    return unicodedata.normalize("NFC", "".join(chars))


def _credit(index, prompts):
    scores = torch.stack([index.query(p) for p in prompts])
    best = scores.view(len(prompts), -1, 5).amax(dim=2)
    winners = best == best.amax(dim=1, keepdim=True)
    rows = torch.arange(len(prompts), device="cpu")
    return winners[rows, rows // 5].double() / winners.sum(dim=1)


def _compare(previous, index, prompts):
    old, new = _credit(previous, prompts), _credit(index, prompts)
    return {
        "v4": {"credit": old.sum().item(), "accuracy": old.mean().item()},
        "v5": {"credit": new.sum().item(), "accuracy": new.mean().item()},
        "improved": int((new > old).sum()),
        "regressed": int((new < old).sum()),
    }


def benchmark(directory: Path = Path("data/v4-extended")) -> dict:
    digest = data_digest(directory)
    rng = random.Random(_SEED)
    intents = []
    for path in sorted(directory.glob("*.jsonl"), key=lambda p: p.name):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
        # Keep the five exploratory intents per topic out of this comparison.
        excluded = rng.sample(rows, 5)
        selected = [r["prompts"] for r in rows if r not in excluded][:5]
        if len(selected) != 5 or any(len(row) != 10 for row in selected):
            raise ValueError(f"Expected ten prompts and at least ten intents per topic in {path}")
        intents.extend(selected)

    train = [p for row in intents for p in row[:5]]
    queries = [p for row in intents for p in row[5:]]
    perturbed = [_perturb(q, rng) for q in queries]
    previous, index = V4Index(train), LexicalIndex(train)
    return {
        "data_sha256": digest,
        "seed": _SEED,
        "intents": len(intents),
        "indexed": len(train),
        "queries": len(queries),
        "normalized_overlap": len(set(map(normalize, train)) & set(map(normalize, queries))),
        "perturbed": sum(a != b for a, b in zip(queries, perturbed, strict=True)),
        "lexical_version": JAMO_VERSION,
        "jamo_weight": index.jamo_weight,
        "clean": _compare(previous, index, queries),
        "vowel_swap": _compare(previous, index, perturbed),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(benchmark(), indent=2))
