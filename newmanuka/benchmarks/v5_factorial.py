"""Isolate reader architecture and first-divergence supervision on a frozen v5.

Each cell starts at the same function. The pilot has no SFT or validation
selection. It records every fixed endpoint, including regressions.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch

from manuka.artifacts import save_json
from manuka.v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256
from manuka.v4.dialogues import data_digest
from manuka.v4.evaluate import read_candidates
from manuka.v4.scoring import score_pairs
from manuka.v5.alignment import _fingerprint
from manuka.v5.branch import BranchObjective
from manuka.v5.centered import CenteredReader
from manuka.v5.checkpoint import load_model
from manuka.v5.data import blocked_sides, checkpoint_holdout, checkpoint_tokenizer, replay_rows
from manuka.v5.evaluate import _sample
from manuka.v5.exclusion import guard_preferences
from manuka.v5.parameters import configure_training
from manuka.v5.preference import PairedPreferenceObjective
from manuka.v5.preferences import load_preferences, validate_pairs
from manuka.v5.reading import QuestionReader, validate_read_rank

from . import v5_sampling_probe, v5_sensitivity, v5_token_probe


def fit(net, pairs, specials, *, seed, steps, rank, lr, branch_weight, centered):
    """Replace only the experimental reader. Keep all backbone tensors fixed."""
    if type(steps) is not int or not 1 <= steps <= 16 or len(pairs) < steps * 4:
        raise ValueError("Use 1 to 16 steps with at least four rows per step")
    validate_read_rank(rank)
    if not rank or type(centered) is not bool:
        raise ValueError("Expected a positive read_rank and boolean centered flag")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected a nonnegative seed below 2**63")
    if type(lr) not in (float, int) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive finite learning rate")
    if type(branch_weight) not in (int, float) or not math.isfinite(branch_weight) or branch_weight < 0:
        raise ValueError("Expected a nonnegative finite branch_weight")
    validate_pairs(pairs)
    # Paired sampling, order, initialization and dropout all match within seed.
    starts = random.Random(seed).sample(range(0, len(pairs), 2), steps * 2)
    random.Random(seed + 1).shuffle(starts)
    indices = [j for i in starts for j in (i, i + 1)]
    device = net.head.weight.device
    torch.manual_seed(seed)
    cls = CenteredReader if centered else QuestionReader
    net.reader = cls(net.architecture.d_model, rank).to(net.head.weight)
    net.read_rank, net.centered_read = rank, centered
    initial = _fingerprint(net.reader.named_parameters())
    groups = configure_training(net, mode="read", reader_lr=lr)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    objective = BranchObjective(branch_weight=branch_weight) if branch_weight else PairedPreferenceObjective()
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(seed + 1)
    net.train()
    losses = []
    for offset in range(0, len(indices), 4):
        batch = [pairs[j] for j in indices[offset : offset + 4]]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = objective(net, batch, specials)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite pilot loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.reader.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach())
    optimizer.zero_grad(set_to_none=True)
    net.eval()
    return dict(
        seed=seed,
        centered=centered,
        rank=rank,
        reader_lr=lr,
        branch_weight=branch_weight,
        indices=indices,
        initial_sha256=initial,
        final_sha256=_fingerprint(net.reader.named_parameters()),
        losses=torch.stack(losses).tolist(),
        bf16=amp,
    )


def _evaluate(net, sp, cfg, references, suites):
    """Report fixed endpoints, never send validation scores into the optimizer."""
    dev = score_pairs(net, references, cfg["special_tokens"], batch_size=16, rank=False)
    results = {"dev_nll": float(dev["loss"].sum() / dev["tokens"].sum())}
    for name, (cases, _) in suites.items():
        rows = list(v5_sensitivity._pairs(cases, sp, cfg))
        results[name] = {
            "answer": v5_sensitivity._score(net, cfg, cases, rows, net.head.weight.device.type, 16),
            "tokens": v5_token_probe.measure(net, sp, cfg, cases),
            "sampling": v5_sampling_probe.measure(net, sp, cfg, cases),
        }
    return results


def run(
    base,
    output,
    *,
    device="cpu",
    steps=16,
    seeds=(42, 43, 44),
    rank=16,
    lr=5e-4,
    data=DEFAULT_DATA,
    dialogues=Path("data/v4-extended"),
    preferences=Path("data/v5-contrast"),
):
    if not 1 <= len(seeds) <= 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Choose one to three distinct seeds")
    if type(steps) is not int or not 1 <= steps <= 16:
        raise ValueError("This diagnostic only supports pilots of 1 to 16 steps")
    if output.exists():
        raise FileExistsError(output)
    if manifest_id(base) != manifest_id(data):
        raise ValueError("Replay manifest mismatch")
    net, cfg = load_model(base, device=device)
    if net.reader is not None or cfg["model_type"] != "manuka_v5":
        raise ValueError("Use a v5 checkpoint without a reader for all four conditions")
    sp = checkpoint_tokenizer(base, cfg)
    tp = base / cfg["tokenizer_model"]
    dev = replay_rows(data, "dev", cfg, tp)
    special = cfg["special_tokens"]
    refs = read_candidates(checked_split(data, "dev", cfg, tp), cfg, 1, 73)
    references = _sample(refs, 1, 64, 73)["answers"]
    blocked = blocked_sides(dialogues, sp, special, cfg["max_len"], dev, checkpoint_holdout(cfg))
    suites = {
        name: v5_sensitivity._read_cases(Path(f"benchmarks/v5_{name}.jsonl"))
        for name in ("sensitivity", "controls")
    }
    for cases, _ in suites.values():
        blocked.update(row[key] for row in cases for key in v5_sensitivity.TEXTS)
    digest = data_digest(preferences)
    pairs = load_preferences(preferences, sp, special, cfg["max_len"], blocked=blocked, paired=True)
    guard_preferences(pairs, sp, special)
    if data_digest(preferences) != digest or len(pairs) < steps * 4:
        raise ValueError("Changed preferences or insufficient paired examples")
    output.mkdir(parents=True)
    meta = {
        "pilot": True,
        "base_sha256": sha256(base / "model.pt"),
        "config_sha256": sha256(base / "config.json"),
        "tokenizer_sha256": sha256(tp),
        "manifest_sha256": manifest_id(data),
        "preferences_sha256": digest,
        "suites_sha256": {k: v[1] for k, v in suites.items()},
        "eligible_rows": len(pairs),
        "dev_examples": len(references),
        "steps_per_cell": steps,
        "batch_size": 4,
        "device": str(device),
        "torch": str(torch.__version__),
        "cells": {},
    }

    def record(name, training):
        results = _evaluate(net, sp, cfg, references, suites)
        save_json(output / f"{name}.json", {"training": training, "results": results})
        summary = {"dev_nll": results["dev_nll"]}
        for suite in suites:
            d = results[suite]
            branch = d["tokens"]["overall"]["branch"]
            answer = d["answer"]["overall"]
            summary[suite] = {
                "branch_wins": branch["questions"]["wins"],
                "branch_both": branch["both_correct"],
                "branch_logp": branch["correct_tokens"]["mean_logp"],
                "answer_wins": answer["questions"]["wins"],
                "answer_both": answer["both_correct"],
                "path_kept": d["sampling"]["overall"]["path_kept"],
            }
        meta["cells"][name] = summary
        save_json(output / "summary.json", meta)
        print(name, summary["dev_nll"], summary["sensitivity"], flush=True)

    record("base", None)
    for seed in seeds:
        for centered in (False, True):
            for weight in (0.0, 0.5):
                name = f"seed{seed}-{'centered' if centered else 'plain'}-{'branch' if weight else 'paired'}"
                training = fit(
                    net,
                    pairs,
                    special,
                    seed=seed,
                    steps=steps,
                    rank=rank,
                    lr=lr,
                    branch_weight=weight,
                    centered=centered,
                )
                record(name, training)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
