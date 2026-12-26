"""Blind Korean single-turn comparison. Give judges only blind.jsonl.

Judge intent, relevance and naturalness independently. Record one JSON object per
eligible ID with winner A, B, tie (both acceptable) or both_bad (neither acceptable).
Score complete judgment files together after the judges have finished.
"""

from __future__ import annotations

import argparse
import gzip
import json
import secrets
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sentencepiece as spm

from manuka.artifacts import atomic_path, save_json, write_line
from manuka.corpus import special_tokens
from manuka.v3.prepare import DEFAULT_DATA, checked_split, manifest_id, normalize, sha256
from manuka.v4.dialogues import DEFAULT_DIALOGUES, data_digest

BASE = Path("model/manuka-model-v3")
PROMPTS = Path("benchmarks/v4_dialogue_eval.jsonl")
FILES = ("blind.jsonl", "key.jsonl", "excluded.jsonl")
VERSIONS = ("v3", "v4")
SEED_STRIDE = 13


def _rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"{path}:{line} invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line} expected an object")
            yield row


def _indexed(path):
    rows = {}
    for row in _rows(path):
        uid = row.get("id")
        if type(uid) not in (int, str) or not str(uid).strip() or uid in rows:
            raise ValueError(f"{path} missing, invalid or duplicate ID {uid!r}")
        rows[uid] = row
    return rows


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _training_prompts(base, data, extra):
    """Decode just the v3 training prefixes, then index all supplemental prompt variants."""
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "manuka_v3" or manifest_id(base) != manifest_id(data):
        raise ValueError("Expected the v3 checkpoint and its original training data")
    tokenizer = base / cfg["tokenizer_model"]
    train = checked_split(data, "train", cfg, tokenizer)
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    special = special_tokens(sp)
    if special != cfg["special_tokens"]:
        raise ValueError("Inconsistent v3 special tokens")
    origins = defaultdict(set)
    counts = Counter()
    for row in _rows(train):
        ids = row["input_ids"]
        end = ids.index(special["SEP"])
        if end < 2 or ids[0] != special["BOS"] or ids.count(special["SEP"]) != 1:
            raise ValueError("Malformed v3 training prompt")
        origins[normalize(sp.decode(ids[1:end]))].add(train.name)
        counts[train] += 1
    expected = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["splits"]["train"]["pairs"]
    if not counts[train] or counts[train] != expected:
        raise ValueError("Empty or incomplete v3 training split")
    for path in sorted(extra.glob("*.jsonl")):
        counts[path] = 0
        for row in _rows(path):
            prompts = row.get("prompts")
            if not isinstance(prompts, list) or not prompts or not all(map(_text, prompts)):
                raise ValueError(f"{path} expected a nonempty prompts list")
            for prompt in prompts:
                origins[normalize(prompt)].add(path.name)
                counts[path] += 1
        if not counts[path]:
            raise ValueError(f"{path} contains no prompt variants")
    sources = {path.name: {"prompts": count, "sha256": sha256(path)} for path, count in counts.items()}
    return origins, sources


def _partition(prompts, origins):
    eligible, excluded, seen = [], [], set()
    for i, (uid, row) in enumerate(_indexed(prompts).items()):
        if not all(_text(row.get(k)) for k in ("prompt", "intent", "reference")):
            raise ValueError(f"{prompts} invalid prompt, intent or reference for ID {uid!r}")
        item = {k: row[k] for k in ("id", "prompt", "intent")}
        normalized = normalize(item["prompt"])
        matches = sorted(origins.get(normalized, ()))
        if matches or normalized in seen:
            reason = "training_overlap" if matches else "duplicate_prompt"
            excluded.append(dict(item, scored=False, reason=reason, sources=matches))
        else:
            eligible.append((i, item))
        seen.add(normalized)
    if not eligible and not excluded:
        raise ValueError("Empty evaluation set")
    return eligible, excluded


def _load(directory, device):
    from benchmarks.v3_generation import ManukaGenerator

    return ManukaGenerator(directory, device)


def generate(
    model,
    output,
    *,
    base=BASE,
    data=DEFAULT_DATA,
    prompts=PROMPTS,
    extra=DEFAULT_DIALOGUES,
    device="cpu",
    seed=13243,
):
    """Use deployment defaults and share only the prompt and generation seed across models."""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    dialogue_digest = data_digest(extra)
    prompt_digest = sha256(prompts)
    origins, sources = _training_prompts(base, data, extra)
    eligible, excluded = _partition(prompts, origins)
    generators, checkpoints = {}, {}
    for version, directory in zip(VERSIONS, (base, model), strict=True):
        generator = _load(directory, device)
        if generator.cfg.get("model_type") != f"manuka_{version}":
            raise ValueError(f"Expected a {version} checkpoint at {directory}")
        expected = (generator.cfg.get("dialogue") or {}).get("data_sha256")
        if expected is not None and expected != dialogue_digest:
            raise ValueError("Supplemental training prompts differ from the checkpoint dialogue data")
        generators[version] = generator
        artifacts = [directory / name for name in ("config.json", generator.cfg["tokenizer_model"])]
        artifacts.extend(sorted(directory.glob("*.pt")))
        checkpoints[version] = {
            "generation": generator.generation_defaults,
            "files": {path.name: sha256(path) for path in artifacts},
        }

    # Preserve position balance without disclosing a public seed for the answer key.
    rng = secrets.SystemRandom()
    orders = [VERSIONS, VERSIONS[::-1]] * (len(eligible) // 2)
    if len(eligible) % 2:
        orders.append(rng.choice([VERSIONS, VERSIONS[::-1]]))
    rng.shuffle(orders)
    blind, key = [], []
    counts = {version: Counter() for version in VERSIONS}
    for (i, item), (left, right) in zip(eligible, orders, strict=True):
        reply_seed = seed + SEED_STRIDE * i
        replies = {}
        for version, generator in generators.items():
            result = generator.generate_reply(item["prompt"], seed=reply_seed)
            replies[version] = result.text
            counts[version][getattr(result, "source", "decoder")] += 1
        blind.append(dict(item, A=replies[left], B=replies[right]))
        key.append(dict(id=item["id"], A=left, B=right, seed=reply_seed))
        if len(blind) % 25 == 0:
            print(f"Generated {len(blind)}/{len(eligible)} pairs", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in zip(FILES, (blind, key, excluded), strict=True):
        with atomic_path(output / filename) as tmp, tmp.open("wb") as stream:
            for row in rows:
                write_line(stream, row)
    metadata = {
        "eligible": len(blind),
        "excluded": len(excluded),
        "exclusion_reasons": Counter(row["reason"] for row in excluded),
        "prompts_sha256": prompt_digest,
        "dialogue_data_sha256": dialogue_digest,
        "training": sources,
        "checkpoints": checkpoints,
        "source_counts": counts,
        "device": device,
        "seed": seed,
        "seed_stride": SEED_STRIDE,
        "sha256": {name: sha256(output / name) for name in FILES},
    }
    save_json(output / "metadata.json", metadata)
    return metadata


def _counts(votes):
    totals = Counter(votes)
    return {option: totals[option] for option in (*VERSIONS, "tie", "both_bad")}


def report(output, judgments):
    """Count ballots by judge and summarize agreement without treating judges as extra prompts."""
    meta = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    for name in FILES:
        if sha256(output / name) != meta["sha256"][name]:
            raise ValueError(f"Changed comparison file {name}")
    blind, key, excluded = (_indexed(output / name) for name in FILES)
    if not blind or blind.keys() != key.keys() or not blind.keys().isdisjoint(excluded):
        raise ValueError("Inconsistent or empty eligible ID set")
    if any((r["A"], r["B"]) not in (VERSIONS, VERSIONS[::-1]) for r in key.values()):
        raise ValueError("Invalid blind assignment")
    if not judgments or len({p.resolve() for p in judgments}) != len(judgments):
        raise ValueError("Provide a separate judgment file for each judge")
    by_prompt = {uid: [] for uid in blind}
    judges = []
    for path in judgments:
        rows = _indexed(path)
        if rows.keys() != blind.keys():
            missing, extra = blind.keys() - rows.keys(), rows.keys() - blind.keys()
            raise ValueError(f"{path} missing IDs {missing!r}, unexpected IDs {extra!r}")
        votes = []
        for uid, row in rows.items():
            choice = row.get("winner")
            if choice not in ("A", "B", "tie", "both_bad"):
                raise ValueError(f"{path} invalid winner for {uid!r}")
            vote = key[uid].get(choice, choice)
            by_prompt[uid].append(vote)
            votes.append(vote)
        judges.append({"file": path.name, "sha256": sha256(path), "votes": _counts(votes)})

    majority, margins = Counter(), []
    for votes in by_prompt.values():
        best, count = Counter(votes).most_common(1)[0]
        majority[best if 2 * count > len(votes) else "no_majority"] += 1
        margins.append((votes.count("v4") - votes.count("v3")) / len(votes))
    # Bootstrap complete prompts with all their ballots. Both kinds of tie have zero margin.
    rng = np.random.default_rng(2026)
    draws = rng.choice(margins, size=(2000, len(margins))).mean(axis=1)
    summary = {
        "eligible": len(blind),
        "excluded": len(excluded),
        "blind_sha256": meta["sha256"]["blind.jsonl"],
        "judges": judges,
        "votes": _counts(v for values in by_prompt.values() for v in values),
        "strict_majority": {k: majority[k] for k in (*VERSIONS, "tie", "both_bad", "no_majority")},
        "unanimous_prompts": sum(len(set(v)) == 1 for v in by_prompt.values()) if len(judges) > 1 else None,
        "v4_minus_v3_vote_share": {
            "difference": float(np.mean(margins)),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "bootstrap": {"unit": "prompt", "samples": len(draws), "seed": 2026},
        },
    }
    save_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, nargs="+", help="Score one complete JSONL file per judge")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--extra", type=Path, default=DEFAULT_DIALOGUES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=13243)
    args = parser.parse_args()
    if args.judgments:
        if args.model:
            parser.error("Omit the model when scoring existing judgments")
        result = report(args.output, args.judgments)
    else:
        if not args.model:
            parser.error("Specify the v4 checkpoint or --judgments")
        del args.judgments
        result = generate(**vars(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
