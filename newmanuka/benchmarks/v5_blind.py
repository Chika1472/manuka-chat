"""Blind v4/v5 comparison. Give judges only judge/blind.jsonl.

Judge fit to the stated intent, helpfulness and natural Korean. Return one JSON
object per ID with winner A, B, tie (both acceptable) or both_bad. Score all
completed judgment files together. Keep contrast groups together when resampling.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import secrets
from collections import Counter, defaultdict
from pathlib import Path

import sentencepiece as spm
import torch

from benchmarks.v4_blind import SEED_STRIDE, _indexed, _text
from manuka.artifacts import atomic_path, save_json, write_line
from manuka.corpus import clean_text
from manuka.v3.prepare import DEFAULT_DATA, manifest_id, sha256
from manuka.v4.dialogues import _records as dialogue_records
from manuka.v4.dialogues import data_digest
from manuka.v4.sft_data import _sides
from manuka.v5.data import checkpoint_tokenizer, replay_rows
from manuka.v5.preferences import _key, _unique_keys
from manuka.v5.preferences import _records as preference_records

VERSIONS = ("v4", "v5")
PROMPTS = Path("benchmarks/v5_dialogue_eval.jsonl")
EXTRA = (Path("data/v4"), Path("data/v4-extended"))
PREFERENCES = Path("data/v5")
OUTCOMES = (*VERSIONS, "tie", "both_bad")
FILES = ("judge/blind.jsonl", "private/key.jsonl", "private/excluded.jsonl")


def _records(path, *, ballots=False):
    """Reject duplicate JSON keys and ambiguous IDs before indexing human-edited files."""
    required = {"id", "winner"} if ballots else {"id", "prompt", "intent", "reference"}
    allowed = required if ballots else required | {"group"}
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {}
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, 1):
            try:
                row = json.loads(text, object_pairs_hook=_unique_keys)
            except ValueError as exc:
                raise ValueError(f"{path}:{line} invalid JSON: {exc}") from exc
            if not isinstance(row, dict) or not required <= row.keys() <= allowed:
                raise ValueError(f"{path}:{line} unexpected or missing fields")
            uid = row["id"]
            if (type(uid) is not int and (ballots or not _text(uid))) or uid in rows:
                raise ValueError(f"{path}:{line} invalid or duplicate ID")
            rows[uid] = row
    return rows


def _load(directory, device, *, decoder_only):
    from benchmarks.v3_generation import ManukaGenerator

    return ManukaGenerator(directory, device, decoder_only=decoder_only)


def _audit(base, model, data, extra, preferences, prompts):
    """Exclude both roles of replay, all authored alternatives and both sides of preferences."""
    if isinstance(extra, Path):
        extra = [extra]
    manifest = manifest_id(data)
    dialogues = [data_digest(directory) for directory in extra]
    preference_hash = data_digest(preferences)
    for version, directory in zip(VERSIONS, (base, model), strict=True):
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") != f"manuka_{version}" or manifest_id(directory) != manifest:
            raise ValueError(f"Expected a {version} checkpoint with the same replay manifest")
        training = cfg.get("training", {})
        inputs = training.get("inputs", {})
        for digest in (
            (cfg.get("dialogue") or {}).get("data_sha256"),
            training.get("dialogues_sha256"),
            training.get("prepared", {}).get("dialogues_sha256"),
            inputs.get("dialogues_sha256"),
            cfg.get("sft", {}).get("inputs", {}).get("dialogues_sha256"),
        ):
            if digest is not None and digest not in dialogues:
                raise ValueError("Missing checkpoint dialogue data in --extra")
        for source in (training, inputs):
            if source.get("preferences_sha256") not in (None, preference_hash):
                raise ValueError("Preference files differ from checkpoint training data")
        sp = checkpoint_tokenizer(directory, cfg)

    # Both checkpoints have already been matched to this tokenizer and manifest.
    origins = defaultdict(set)
    replay = replay_rows(data, "train", cfg, model / cfg["tokenizer_model"])
    for side in _sides(replay, sp, cfg["special_tokens"]["SEP"]):
        origins[_key(side)].add("train.jsonl.gz")
    for directory in (*extra, preferences):
        reader = preference_records if directory == preferences else dialogue_records
        for path in sorted(directory.glob("*.jsonl")):
            for *_, texts in reader(path):
                for text in texts:
                    origins[_key(text)].add(str(path))
                    origins[_key(sp.decode(sp.encode(text)))].add(str(path))

    # Compare the raw and round-tripped keys. Distinct Unicode spellings can
    # collapse to the same tokenized text before the first generated token.
    eligible, excluded, groups, seen = [], [], {}, set()
    for i, (uid, row) in enumerate(_records(prompts).items()):
        if not all(_text(row.get(k)) for k in ("prompt", "intent", "reference")):
            raise ValueError(f"Invalid prompt, intent or reference for ID {uid!r}")
        group = row.get("group", uid)
        if type(group) not in (int, str) or not str(group).strip():
            raise ValueError(f"Invalid contrast group for ID {uid!r}")
        groups[uid] = json.dumps(["group" if "group" in row else "id", group])
        ids = sp.encode(clean_text(row["prompt"]))
        if not ids or len(ids) > cfg["max_len"] - 4:
            raise ValueError(f"Empty or overlong prompt for ID {uid!r}")
        keys = {_key(row["prompt"]), _key(sp.decode(ids))}
        matches = sorted(set().union(*(origins.get(k, ()) for k in keys)))
        item = {k: row[k] for k in ("id", "prompt", "intent")}
        if matches or not seen.isdisjoint(keys):
            reason = "training_overlap" if matches else "duplicate_prompt"
            excluded.append(dict(item, scored=False, reason=reason, sources=matches))
        else:
            eligible.append((i, item))
        seen.update(keys)
    provenance = dict(
        manifest_sha256=manifest,
        dialogues_sha256=dialogues,
        preferences_sha256=preference_hash,
        prompts_sha256=sha256(prompts),
    )
    return eligible, excluded, groups, provenance


def generate(
    model,
    output,
    *,
    base,
    data=DEFAULT_DATA,
    prompts=PROMPTS,
    extra=EXTRA,
    preferences=PREFERENCES,
    device="cpu",
    seed=13243,
    limit=None,
    decoder_only=False,
):
    """Compare deployed settings or isolate single-candidate decoders without retrieval."""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Expected a positive limit")
    if type(seed) is not int:
        raise ValueError("Expected an integer generation seed")
    eligible, excluded, groups, provenance = _audit(base, model, data, extra, preferences, prompts)
    selected = eligible[:limit]
    if not selected:
        raise ValueError("No eligible evaluation prompts")

    # Load one model at a time so each uses the same device budget.
    checkpoints, replies = {}, {}
    for version, directory in zip(VERSIONS, (base, model), strict=True):
        generator = _load(directory, device, decoder_only=decoder_only)
        settings = dict(generator.generation_defaults)
        if decoder_only:
            if generator.memory is not None or generator.response is not None:
                raise RuntimeError("Decoder-only comparison must disable retrieval for both checkpoints")
            settings["candidate_count"] = 1
            if version == "v5" and settings != checkpoints["v4"]["generation"]:
                raise ValueError("Decoder-only comparison requires identical sampling settings")
        files = ["config.json", generator.cfg["tokenizer_model"], "model.pt"]
        if generator.memory is not None:
            files.append("memory.pt")
        if generator.response is not None:
            files.append("dialogue.pt")
        options = {"candidate_count": 1} if decoder_only else {}
        results = [
            generator.generate_reply(item["prompt"], seed=seed + i * SEED_STRIDE, **options)
            for i, item in selected
        ]
        replies[version] = [r.text for r in results]
        checkpoints[version] = {
            "generation": settings,
            "pilot": generator.cfg.get("training", {}).get("pilot"),
            "files": {name: sha256(directory / name) for name in files},
            "sources": Counter(r.source for r in results),
            "memory": generator.memory is not None,
            "response_bank": generator.response is not None,
        }
        del generator

    # Run-specific IDs hide the source groups and prevent reusing a different run's ballots.
    rng = secrets.SystemRandom()
    ids = rng.sample(range(100_000_000, 1_000_000_000), len(selected))
    orders = [VERSIONS, VERSIONS[::-1]] * (len(selected) // 2)
    if len(selected) % 2:
        orders.append(rng.choice([VERSIONS, VERSIONS[::-1]]))
    rng.shuffle(orders)
    blind, key = [], []
    for j, ((i, item), (a, b)) in enumerate(zip(selected, orders, strict=True)):
        uid = item["id"]
        blind.append(dict(item, id=ids[j], A=replies[a][j], B=replies[b][j]))
        key.append(dict(id=ids[j], source_id=uid, A=a, B=b, seed=seed + i * SEED_STRIDE, group=groups[uid]))
    rng.shuffle(blind)
    output.mkdir(parents=True, exist_ok=True)
    (output / "private").mkdir()
    (output / "judge").mkdir()
    for filename, rows in zip(FILES, (blind, key, excluded), strict=True):
        with atomic_path(output / filename) as tmp, tmp.open("wb") as stream:
            for row in rows:
                write_line(stream, row)
    meta = dict(
        eligible=len(blind),
        excluded=len(excluded),
        omitted=len(eligible) - len(blind),
        limit=limit,
        contrast_groups=len({r["group"] for r in key}),
        identical=sum(r["A"] == r["B"] for r in blind),
        decoder_only=decoder_only,
        device=device,
        seed=seed,
        seed_stride=SEED_STRIDE,
        checkpoints=checkpoints,
        runtime=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            sentencepiece=spm.__version__,
            cpu_threads=torch.get_num_threads(),
        ),
        sha256={name: sha256(output / name) for name in FILES},
        **provenance,
    )
    save_json(output / "private/metadata.json", meta)
    return meta


def report(output, judgments):
    """Average votes per prompt, then bootstrap whole contrast groups."""
    from benchmarks.v3_generation import paired_overlap

    meta = json.loads((output / "private/metadata.json").read_text(encoding="utf-8"))
    for name in FILES:
        if sha256(output / name) != meta["sha256"][name]:
            raise ValueError(f"Changed comparison file {name}")
    blind, key, excluded = (_indexed(output / name) for name in FILES)
    source_ids = {r["source_id"] for r in key.values()}
    if (
        not blind
        or blind.keys() != key.keys()
        or len(source_ids) != len(blind)
        or not source_ids.isdisjoint(excluded)
        or len(blind) != meta["eligible"]
        or len(excluded) != meta["excluded"]
        or len({r["group"] for r in key.values()}) != meta["contrast_groups"]
    ):
        raise ValueError("Inconsistent eligible IDs")
    if any((r["A"], r["B"]) not in (VERSIONS, VERSIONS[::-1]) for r in key.values()):
        raise ValueError("Invalid blind assignment")
    if not judgments or len({p.resolve() for p in judgments}) != len(judgments):
        raise ValueError("Provide a separate judgment file per judge")
    votes = {uid: Counter() for uid in key}
    judges, totals = [], Counter()
    for path in judgments:
        ballots = _records(path, ballots=True)
        if ballots.keys() != key.keys():
            raise ValueError(f"{path} must include exactly the eligible IDs")
        counts = Counter()
        for uid, row in ballots.items():
            choice = row.get("winner")
            if choice not in ("A", "B", "tie", "both_bad"):
                raise ValueError(f"Invalid winner for {uid!r}")
            if choice in ("A", "B") and blind[uid]["A"] == blind[uid]["B"]:
                raise ValueError(f"Identical answers require tie or both_bad for {uid!r}")
            winner = key[uid].get(choice, choice)
            counts[winner] += 1
            votes[uid][winner] += 1
        totals.update(counts)
        judges.append(dict(file=path.name, sha256=sha256(path), votes=dict(counts)))
    majority = Counter()
    for counts in votes.values():
        best, count = counts.most_common(1)[0]
        majority[best if 2 * count > len(judges) else "no_majority"] += 1
    shares = [[counts[v] / len(judges) for counts in votes.values()] for v in VERSIONS]
    delta = paired_overlap(*shares, [row["group"] for row in key.values()])
    delta["contrast_groups"] = delta.pop("prompt_clusters")
    if delta["contrast_groups"] < 2:
        delta["ci95"] = None
    summary = dict(
        eligible=len(blind),
        excluded=len(excluded),
        judges=judges,
        blind_sha256=meta["sha256"][FILES[0]],
        omitted=meta["omitted"],
        identical=meta["identical"],
        decoder_only=meta["decoder_only"],
        votes={v: totals[v] for v in OUTCOMES},
        strict_majority={v: majority[v] for v in (*OUTCOMES, "no_majority")},
        v5_minus_v4_vote_share=delta,
    )
    save_json(output / "private/summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--prompts", type=Path, default=PROMPTS, help="Use separate prompts for pilot runs")
    parser.add_argument("--extra", type=Path, nargs="+", default=EXTRA)
    parser.add_argument("--preferences", type=Path, default=PREFERENCES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=13243, help="Seed for model sampling only")
    parser.add_argument("--limit", type=int, help="Use only the first N eligible prompts")
    parser.add_argument("--decoder-only", action="store_true", help="Disable memory, bank and reranking")
    args = parser.parse_args()
    if args.judgments:
        if args.model or args.base:
            parser.error("Omit checkpoints when scoring judgments")
        result = report(args.output, args.judgments)
    else:
        if not args.model or not args.base:
            parser.error("Specify the v5 checkpoint and --base V4 or --judgments")
        del args.judgments
        meta = generate(**vars(args))
        # Keep checkpoint settings, generation seeds and source counts private
        # even if the operator shares the terminal output with a judge.
        result = {name: meta[name] for name in ("eligible", "excluded", "omitted")}
        result["judge_file"] = FILES[0]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
