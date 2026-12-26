"""Combine independent fine-tunes of one backbone into a single inference model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..artifacts import copy_artifact, save_json
from ..engine import save_torch
from .model import model_from_config
from .prepare import manifest_id, sha256


def _read_member(path: Path):
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    run = cfg.pop("training", {})
    if run.get("phase") != "sft" or "seed" not in run.get("settings", {}):
        raise ValueError(f"Expected an individual SFT checkpoint in {path}")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if sha256(path / cfg["tokenizer_model"]) != manifest["tokenizer_sha256"]:
        raise ValueError(f"Tokenizer does not match the data manifest in {path}")
    member = {
        "seed": run["settings"].pop("seed"),
        "best_epoch": run.pop("best_epoch"),
        "best_val_loss": run.pop("best_val_loss"),
        "model_sha256": sha256(path / "model.pt"),
    }
    run.pop("history", None)
    if "matching" not in cfg:
        # Earlier control runs omitted the unused reverse-loss field.
        run.setdefault("reconstruction_weight", None)
    return cfg, run, member


@torch.no_grad()
def merge(output: Path, sources: list[Path]) -> dict:
    """Average aligned parameters. Independent projection axes are kept side by side."""
    if len(sources) < 2:
        raise ValueError("Merging requires at least two checkpoints")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a separate empty output directory: {output}")

    first = sources[0]
    manifest = manifest_id(first)
    cfg, run, member = _read_member(first)
    members = [member]
    for path in sources[1:]:
        other_cfg, other_run, other = _read_member(path)
        if other_cfg != cfg or other_run != run or manifest_id(path) != manifest:
            raise ValueError(
                "Checkpoints must share the architecture, base weights, data and training settings"
            )
        if any(m["seed"] == other["seed"] for m in members):
            raise ValueError("Use distinct training seeds")
        members.append(other)

    states = [torch.load(p / "model.pt", map_location="cpu", weights_only=True, mmap=True) for p in sources]
    if "matching" in cfg:
        cfg["matching"]["dimension"] *= len(states)
    with torch.random.fork_rng(devices=[]):
        model = model_from_config(cfg)
    expected = model.state_dict().keys()
    for state in states:
        if state.keys() != expected or not torch.equal(state["head.weight"], state["tok_emb.weight"]):
            raise ValueError("Expected a complete checkpoint with tied vocabulary weights")
    # Merge one parameter at a time. Copy into the tied embedding only once.
    for key, parameter in model.named_parameters():
        values = [s[key] for s in states]
        merged = torch.cat(values) if key == "projection.1.weight" else torch.stack(values).mean(0)
        if merged.shape != parameter.shape:
            raise ValueError(f"Checkpoint shape mismatch at {key}")
        parameter.copy_(merged)

    run.update(
        phase="merge",
        members=members,
        parameters=sum(p.numel() for p in model.parameters()),
        strategy="mean_concat_projection" if "matching" in cfg else "mean",
    )
    output.mkdir(parents=True, exist_ok=True)
    copy_artifact(first / cfg["tokenizer_model"], output)
    copy_artifact(first / "manifest.json", output)
    # Memory keys depend on the exact decoder weights. Rebuild them after merging.
    save_torch(model.state_dict(), output / "model.pt")
    save_json(output / "config.json", {**cfg, "training": run})
    save_json(output / "run.json", run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    result = merge(args.output, args.sources)
    print(f"{args.output} | {len(result['members'])} seeds | {result['parameters']:,} parameters")


if __name__ == "__main__":
    main()
