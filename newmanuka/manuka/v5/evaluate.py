"""Compare v5 and v4 on a fixed sample of prepared dev references and their distractors."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import torch

from ..artifacts import save_json
from ..v3.evaluate import summarize
from ..v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256
from ..v4.evaluate import read_candidates, score_candidates
from ..v4.model import ManukaV4
from ..v4.ranking import character_table
from .checkpoint import _check_parameters, _tokenizer, load_model
from .memory import load_memory


def _digest(rows) -> str:
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _baseline(directory, cfg, tokenizer, device):
    # Run v4 itself. Its original evaluator opens SentencePiece by filename,
    # which can fail on Korean Windows paths, so reuse the verified bytes.
    net = ManukaV4.from_config(cfg).float()
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if not torch.equal(state["tok_emb.weight"], state["head.weight"]):
        raise ValueError("Expected tied v4 token and head weights")
    net.load_state_dict(state, strict=True)
    _check_parameters(net)
    if net.ranking.character:
        net.character_table = character_table(tokenizer)
    return net.to(device).eval()


def _sample(candidates: dict, choices: int, limit: int, seed: int) -> dict:
    # Draw after constructing contrasts on all dev rows. Even a one-row pilot
    # then excludes every known positive and keeps the usual distractor pool.
    count = len(candidates["answers"]) // choices
    if limit >= count:
        return candidates
    indices = list(range(count))
    random.Random(f"dev-sample-{seed}").shuffle(indices)
    return {
        direction: [pair for i in indices[:limit] for pair in pairs[i * choices : (i + 1) * choices]]
        for direction, pairs in candidates.items()
    }


def evaluate(
    model: Path,
    base: Path,
    data: Path = DEFAULT_DATA,
    *,
    device: str | None = None,
    limit: int = 64,
    seed: int = 73,
    choices: int = 4,
    batch_size: int = 16,
    use_memory: bool = False,
) -> dict:
    """Score both FP32 decoders sequentially, with identical references in each direction."""
    if any(type(n) is not int or n < 1 for n in (limit, choices, batch_size)):
        raise ValueError("limit, choices and batch_size must be positive integers")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    paths = {"v4": base, "v5": model}
    manifest = manifest_id(data)
    configs = {}
    for version, directory in paths.items():
        if manifest_id(directory) != manifest:
            raise ValueError("Both checkpoints must match the prepared dev manifest")
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") != f"manuka_{version}":
            raise ValueError(f"Expected a Manuka {version} checkpoint at {directory}")
        if use_memory and not (directory / "memory.pt").is_file():
            raise ValueError("--memory requires memory.pt for both v4 and v5")
        configs[version] = cfg
    tokenizer = _tokenizer(base, configs["v4"])
    dev = checked_split(data, "dev", configs["v4"], base / configs["v4"]["tokenizer_model"])
    candidates = _sample(read_candidates(dev, configs["v4"], choices, seed), choices, limit, seed)
    scores, ranking, mixtures = {}, {}, {}
    for version, directory in paths.items():
        cfg = configs[version]
        if version == "v4":
            net = _baseline(directory, cfg, tokenizer, device)
        else:
            net, _ = load_model(directory, device=device)
            net.float().eval()
        ranking[version] = asdict(net.ranking)
        memory = load_memory(directory, device) if use_memory else None
        if use_memory:
            if memory is None:
                raise ValueError("--memory requires both token memories")
            mixtures[version] = {
                "scale": memory.scale,
                "weight": memory.weight,
                "temperature": memory.temperature,
            }
        raw = score_candidates(
            net, candidates, cfg["special_tokens"], choices=choices, batch_size=batch_size, memory=memory
        )
        del net, memory
        scores[version] = summarize(raw)
        if not all(math.isfinite(value) for value in scores[version].values()):
            raise FloatingPointError(f"Non-finite {version} dev metrics")
    # Hash references separately so a --choices 1 run can be matched to a
    # ranking run with the same sample but a different candidate list.
    references = candidates["answers"][::choices]
    return {
        "split": "dev",
        "scope": "Development diagnostics only. Selection and calibration may reuse these references.",
        "v4_calibration_split": configs["v4"].get("training", {}).get("calibration", {}).get("split"),
        "loop": configs["v5"]["loop"],
        "ranking": ranking if choices > 1 else {},
        "seed": seed,
        "limit": limit,
        "choices": choices,
        "device": device,
        "batch_size": batch_size,
        "memory": use_memory,
        "memory_mixture": mixtures,
        "manifest_sha256": manifest,
        "tokenizer_sha256": sha256(base / configs["v4"]["tokenizer_model"]),
        "split_sha256": sha256(dev),
        "references_sha256": _digest(references),
        "candidates_sha256": _digest(candidates),
        "model_sha256": {
            "v4": sha256(base / "model.pt"),
            "v5": configs["v5"]["training"]["model_sha256"],  # Verified by load_model.
        },
        "config_sha256": {k: sha256(p / "config.json") for k, p in paths.items()},
        "memory_sha256": {k: sha256(p / "memory.pt") for k, p in paths.items()} if use_memory else {},
        "scores": scores,
        "v5_minus_v4": {
            key: scores["v5"][key] - value
            for key, value in scores["v4"].items()
            if key not in ("pairs", "response_tokens")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Exported v5 model directory")
    parser.add_argument("--base", required=True, type=Path, help="Original v4 model directory")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--limit", type=int, default=64, help="Maximum number of dev references")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--choices", type=int, default=4, help="Use 1 for response metrics only")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--memory", action="store_true", dest="use_memory", help="Use both token memories")
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args())
    output = args.pop("output")
    report = evaluate(**args)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        save_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
