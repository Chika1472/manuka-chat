"""Decompose saved v5 sensitivity reports without opening weights or evaluation text.

python -m benchmarks.v5_decompose sensitivity.json --probe tokens.json --output parts.json

The first active model is the reference for paired differences unless a unique
model SHA prefix is supplied. A token probe may cover a subset of the models.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from manuka.artifacts import save_json


def _logp(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value > 0:
        raise ValueError("Expected a finite nonpositive log probability")
    return value


def _parts(a, b):
    """Use both correct-answer margins directly, including exact ties."""
    if a == 0 or b == 0:
        outcome = "tie"
    elif a > 0:
        outcome = "both_correct" if b > 0 else "always_a"
    else:
        outcome = "always_b" if b > 0 else "both_wrong"
    return dict(margin_a=a, margin_b=b, c=a / 2 + b / 2, b=a / 2 - b / 2, outcome=outcome)


def _first(row, probe):
    prefix = probe["prefix_ids"]
    lengths = probe["answer_tokens"]
    if not isinstance(prefix, list) or any(type(t) is not int or t < 0 for t in prefix):
        raise ValueError("Invalid token prefix")
    if any(type(lengths[s]) is not int or lengths[s] <= len(prefix) for s in "ab"):
        raise ValueError("Answer lengths must include the branch token and EOS")
    branch = probe["branch"]
    tokens = [branch["prompt_a"][s]["id"] for s in "ab"]
    if any(type(t) is not int or t < 0 for t in tokens) or tokens[0] == tokens[1]:
        raise ValueError("Expected two distinct branch tokens")
    margins = []
    for side, other in ("ab", "ba"):
        options = branch[f"prompt_{side}"]
        ids = [options[s]["id"] for s in "ab"]
        if any(type(t) is not int for t in ids) or ids != tokens:
            raise ValueError("Branch token identities changed between prompts")
        # Divide by the full response length, not the number of branch
        # tokens. Prefix terms cancel only when both lengths are equal.
        p = {s: _logp(options[s]["logp"]) / lengths[s] for s in "ab"}
        if any(p[s] < row[side + s] - 1e-4 for s in "ab"):
            raise ValueError("Branch log probability is below the entire response score")
        margins.append(p[side] - p[other])
    return _parts(*margins)


def decompose_row(row, probe=None):
    """Decompose one crossed 2×2 score matrix in nats per target token."""
    aa, ab, ba, bb = (_logp(row[k]) for k in ("aa", "ab", "ba", "bb"))
    a, b = aa - ab, bb - ba
    result = dict(id=row["id"], category=row["category"], **_parts(a, b))
    if probe is not None:
        if (row["id"], row["category"]) != (probe["id"], probe["category"]):
            raise ValueError("Probe case mismatch")
        first = _first(row, probe)
        result.update(
            common_tokens=len(probe["prefix_ids"]),
            answer_tokens=probe["answer_tokens"],
            first=first,
            rest=_parts(a - first["margin_a"], b - first["margin_b"]),
        )
    return result


def _metrics(row):
    a, b = row["margin_a"], row["margin_b"]
    values = dict(
        c=row["c"], b=row["b"], abs_c=abs(row["c"]), abs_b=abs(row["b"]), min_margin=min(a, b),
        both_correct_rate=float(a > 0 and b > 0), question_win_rate=((a > 0) + (b > 0)) / 2,
        positive_c_rate=float(row["c"] > 0),
    )
    if "first" in row:
        values["first_both_rate"] = float(row["first"]["outcome"] == "both_correct")
        for part in ("first", "rest"):
            values[part + "_c"] = row[part]["c"]
            values[part + "_b"] = row[part]["b"]
            values[part + "_abs_c"] = abs(row[part]["c"])
            values[part + "_abs_b"] = abs(row[part]["b"])
    return values


def _means(rows, weights, reference=None):
    current = [_metrics(row) for row in rows]
    keys = list(current[0])
    if reference is not None:
        base = [_metrics(row) for row in reference]
        keys = [k for k in keys if k in base[0]]
    values = np.array([[r[k] for k in keys] for r in current])
    if reference is not None:
        values -= np.array([[r[k] for k in keys] for r in base])
    # Use identical resampled case counts for each model. Paired intervals
    # operate on case differences, never differences of interval endpoints.
    draws = weights @ values / len(rows)
    limits = np.quantile(draws, [0.025, 0.975], axis=0).T
    return {
        "mean": dict(zip(keys, values.mean(axis=0).tolist(), strict=True)),
        "ci95": dict(zip(keys, limits.tolist(), strict=True)),
    }


def _summary(rows, weights):
    counts = Counter(row["outcome"] for row in rows)
    outcomes = ("both_correct", "both_wrong", "always_a", "always_b", "tie")
    result = {
        "cases": len(rows),
        "outcomes": {k: counts[k] for k in outcomes},
        "positive_c_without_both": [
            r["id"] for r in rows if r["c"] > 0 and r["outcome"] != "both_correct"
        ],
        **_means(rows, weights),
    }
    if "first" in rows[0]:
        result["first_both_lost"] = [
            r["id"] for r in rows
            if r["first"]["outcome"] == "both_correct" and r["outcome"] != "both_correct"
        ]
        result["full_both_gained"] = [
            r["id"] for r in rows
            if r["first"]["outcome"] != "both_correct" and r["outcome"] == "both_correct"
        ]
    return result


def _difference(rows, base, weights):
    flips = []
    for r, ref in zip(rows, base, strict=True):
        for side in ("a", "b"):
            old, new = ref["margin_" + side], r["margin_" + side]
            if np.sign(old) != np.sign(new):
                flips.append(dict(id=r["id"], side=side, before=old, after=new))
    return dict(flips=flips, **_means(rows, weights, reference=base))


def _keyed(items, key):
    index = {}
    for item in items:
        uid = key(item)
        if uid in index:
            raise ValueError(f"Duplicate key {uid!r}")
        index[uid] = item
    if not index:
        raise ValueError("Empty report or rows")
    return index


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _case_id(row):
    if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "category")):
        raise ValueError("Expected a nonempty case ID and category")
    return row["id"]


def _design(first, draws, seed):
    """Fix a canonical case order and one resampling plan for all aligned tables."""
    if type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected positive integer draws and a nonnegative integer seed")
    cases = _keyed(first["rows"], _case_id)
    ids = sorted(cases)
    groups = defaultdict(list)
    for i, uid in enumerate(ids):
        groups[cases[uid]["category"]].append(i)
    rng = np.random.default_rng(seed)
    weights = np.empty((draws, len(ids)))
    for group in groups.values():
        n = len(group)
        weights[:, group] = rng.multinomial(n, np.full(n, 1 / n), size=draws)

    def align(table):
        index = _keyed(table["rows"], _case_id)
        if index.keys() != cases.keys() or any(index[k]["category"] != cases[k]["category"] for k in ids):
            raise ValueError("Mismatched case IDs or categories")
        return index

    def summarize(answer, tokens=None):
        index = align(answer)
        branch = align(tokens) if tokens is not None else {}
        rows = [decompose_row(index[uid], branch.get(uid)) for uid in ids]
        return {
            "overall": _summary(rows, weights),
            "by_category": {k: _summary([rows[i] for i in g], weights[:, g]) for k, g in groups.items()},
            "rows": rows,
        }

    return summarize, weights


def summarize_scores(answer, tokens=None, *, draws=10_000, seed=42):
    """Analyze the answer and tokens tables from the same in-memory factorial cell.

    For separate files use decompose() to verify model, tokenizer and data hashes.
    """
    summarize, _ = _design(answer, draws, seed)
    return summarize(answer, tokens)


def _load(paths):
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
        if report["retrieval"] is not False or report["dtype"] != "float32":
            raise ValueError("Expected FP32 decoder scores without retrieval")
        if not report["models"]:
            raise ValueError(f"Empty report: {path}")
        for model in report["models"]:
            hashes = [report.get("data_sha256")]
            hashes.extend(model.get(k + "_sha256") for k in ("model", "config", "tokenizer"))
            if not all(isinstance(h, str) and h.strip() for h in hashes):
                raise ValueError(f"Missing provenance digest in {path}")
            yield report["data_sha256"], model


def _identity(item):
    model = item[1]
    return model["model_sha256"], model["config_sha256"]


def decompose(reports, *, probes=(), draws=10_000, seed=42, reference=None):
    """Join reports by digests and case ID, with stratified paired bootstrap intervals."""
    models = _keyed(_load(reports), _identity)
    tokens = _keyed(_load(probes), _identity) if probes else {}
    if not tokens.keys() <= models.keys():
        raise ValueError("Probe checkpoint or config does not match a sensitivity model")
    if reference is not None:
        matches = [k for k in models if k[0].startswith(reference)]
        if not reference or len(matches) != 1:
            raise ValueError("Expected a unique reference model SHA prefix")
        key = matches[0]
        models = {key: models[key], **models}
    digest, first = next(iter(models.values()))
    for data_sha, model in (*models.values(), *tokens.values()):
        if data_sha != digest or model["tokenizer_sha256"] != first["tokenizer_sha256"]:
            raise ValueError("Mismatched dataset or tokenizer")

    summarize, weights = _design(first, draws, seed)
    results = []
    for key, (_, model) in models.items():
        meta = {k: model[k] for k in ("path", "model_sha256", "config_sha256", "read_rank", "loop")}
        result = {**meta, **summarize(model, tokens[key][1] if key in tokens else None)}
        if results:
            result["minus_first_model"] = _difference(result["rows"], results[0]["rows"], weights)
        if "reader_muted" in model:
            muted = summarize(model["reader_muted"])
            result["reader_muted"] = muted
            result["active_minus_muted"] = _difference(result["rows"], muted["rows"], weights)
        results.append(result)
    return {
        "data_sha256": digest,
        "tokenizer_sha256": first["tokenizer_sha256"],
        "reference_sha256": first["model_sha256"],
        "units": "Nats per target token including EOS. Each case has equal weight.",
        "margins": "A = aa - ab, B = bb - ba. c = (A+B)/2, b = (A-B)/2. Both correct iff c > abs(b).",
        "bias": "b favors answer A when positive, within these two prompts only.",
        "first": "First divergent token logp divided by full answer length, not a free-generation score.",
        "rest": "Residual includes EOS unless it branches, prefix effects for unequal lengths and rounding.",
        "additivity": "Signed c and b each sum across first and rest. Absolute values need not add.",
        "bootstrap": {
            "draws": draws, "seed": seed,
            "method": "95% percentile intervals. Resample whole cases within category, paired across models.",
            "scope": "Development-case variability only. No training-seed or model-selection uncertainty.",
        },
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--probe", action="append", type=Path, default=[])
    parser.add_argument("--reference", help="Unique model SHA prefix to use as the first model")
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in args.reports + args.probe}:
        parser.error("Keep output separate from source reports")
    report = decompose(
        args.reports, probes=args.probe, draws=args.draws, seed=args.seed, reference=args.reference
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, report)
    for model in report["models"]:
        print(model["path"], json.dumps(model["overall"]["mean"]))


if __name__ == "__main__":
    main()
