"""Tune a v4/v5 decoder, optionally compare responses, and export the selected v5.

The CLI defaults to a bounded pilot. Use --full explicitly on the training host.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..artifacts import save_json
from ..config import TrainConfig
from ..v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256
from ..v4.dialogues import data_digest
from .alignment import run_preference
from .branch import BranchObjective
from .checkpoint import export_model, load_model
from .data import blocked_sides, checkpoint_tokenizer, prepare_data, replay_rows, select_pilot
from .exclusion import guard_training
from .loop import LoopConfig
from .memory import build_memory, calibrate_memory
from .preference import PairedPreferenceObjective, PreferenceObjective
from .preferences import load_preferences
from .reading import validate_read_rank
from .response import fit_response
from .sft import run_sft
from .validation import make_validator

DEFAULT_BASE = Path("model/manuka-model-v4")
DEFAULT_DIALOGUES = Path("data/v4-extended")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_export(output: Path, inputs: dict):
    final = output / "model"
    files = _read(output / "export.json")
    cfg = _read(final / "config.json")
    required = {"config.json", "model.pt", "manifest.json", cfg["tokenizer_model"]}
    if inputs["rebuild"]:
        required.update(("memory.pt", "dialogue.pt"))
    if (
        cfg.get("model_type") != "manuka_v5"
        or cfg.get("training", {}).get("inputs") != inputs
        or set(files) != required
        or {p.name: sha256(p) for p in final.iterdir() if p.is_file()} != files
    ):
        raise ValueError("Incomplete or modified v5 export")
    return final


def _prepare(output, inputs, *, base, data, dialogues, settings, resume):
    prepared = output / "prepared"
    plan = output / "plan.json"

    def prepare(directory):
        info = prepare_data(base, data, dialogues, directory, seed=settings.seed)
        if inputs["pilot_steps"]:
            info = select_pilot(
                directory,
                info,
                train_size=inputs["pilot_steps"] * settings.batch_size * settings.accum,
                dev_size=min(64, 4 * settings.batch_size),
                seed=settings.seed,
            )
        return info

    if resume:
        saved = _read(plan)
        if saved["inputs"] != inputs:
            raise ValueError("Resume requires unchanged model, data and settings")
        info = saved["prepared"]
        # Split digests alone do not protect the held-out answers omitted from
        # the sampled rows. Reproduce the complete exclusion plan independently.
        with TemporaryDirectory(dir=output) as temp:
            if info != prepare(Path(temp)):
                raise ValueError("Prepared metadata or held-out intents changed")
        for name in ("train", "dev", "style_dev"):
            if sha256(prepared / f"{name}.jsonl.gz") != info["splits"][name]["file_sha256"]:
                raise ValueError(f"Modified prepared split: {name}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        info = prepare(prepared)
        save_json(plan, {"inputs": inputs, "prepared": info})
    if info["dialogues_sha256"] != inputs["dialogues_sha256"]:
        raise ValueError("Dialogues changed during preparation")
    return info


def train(
    output: Path,
    *,
    base: Path = DEFAULT_BASE,
    data: Path = DEFAULT_DATA,
    dialogues: Path = DEFAULT_DIALOGUES,
    preferences: Path | None = None,
    loop: LoopConfig | None = None,
    read_rank: int | None = None,
    centered_read: bool | None = None,
    reader_lr: float | None = None,
    device: str | None = None,
    mode: str = "tail",
    pilot_steps: int = 2,
    epochs: int = 1,
    batch_size: int = 4,
    accum: int = 1,
    lr: float = 5e-6,
    gate_lr: float = 1e-3,
    seed: int = 42,
    gradient_checkpointing: bool = False,
    loss_chunk_size: int = 256,
    reverse_weight: float = 0.2,
    max_dev_drift: float = 0.02,
    preference_epochs: int = 1,
    preference_lr: float = 1e-6,
    preference_batch_size: int = 4,
    beta: float = 2.0,
    margin: float = 0.5,
    sft_weight: float = 0.2,
    contrast_weight: float = 0.0,
    branch_weight: float = 0.0,
    rebuild: bool = False,
    resume: bool = False,
) -> Path:
    """Select on separate replay and style dev splits, keeping the input model eligible."""
    if not resume and output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use an empty run directory or --resume: {output}")
    if type(pilot_steps) is not int or pilot_steps < 0 or (pilot_steps and rebuild):
        raise ValueError("Use nonnegative pilot steps and reserve retrieval rebuild for --full")
    if pilot_steps and (epochs != 1 or preference_epochs != 1):
        raise ValueError("A pilot uses one bounded epoch per stage")
    if pilot_steps and max(pilot_steps * batch_size * accum, pilot_steps * preference_batch_size) > 256:
        raise ValueError("A pilot allows at most 256 examples per stage")
    if not all(math.isfinite(x) and x > 0 for x in (lr, gate_lr, preference_lr)):
        raise ValueError("Expected finite positive learning rates")
    if preference_batch_size < 1 or preference_epochs < 1:
        raise ValueError("Expected positive preference batch size and epochs")
    if not all(math.isfinite(x) and x >= 0 for x in (reverse_weight, max_dev_drift)):
        raise ValueError("Expected finite nonnegative reverse weight and maximum dev drift")
    if read_rank is not None:
        validate_read_rank(read_rank)
    if centered_read is not None and type(centered_read) is not bool:
        raise ValueError("centered_read must be boolean")
    if reader_lr is not None and (
        type(reader_lr) not in (int, float) or not math.isfinite(reader_lr) or reader_lr <= 0
    ):
        raise ValueError("reader_lr must be finite and positive")
    if mode not in ("gates", "read", "tail", "full"):
        raise ValueError("Invalid tuning mode")
    if type(seed) is not int or seed < 0 or seed + max(epochs, preference_epochs) >= 2**64:
        raise ValueError("Expected a nonnegative seed with room for the epoch offsets")
    settings = TrainConfig(
        batch_size=batch_size,
        accum=accum,
        epochs=epochs,
        base_lr=lr,
        min_lr=lr * 0.1,
        weight_decay=0.02,
        label_smoothing=0,
        seed=seed,
        gradient_checkpointing=gradient_checkpointing,
        loss_chunk_size=loss_chunk_size,
    )
    objective_args = dict(beta=beta, margin=margin, sft_weight=sft_weight, chunk_size=loss_chunk_size)
    if type(contrast_weight) not in (int, float) or not math.isfinite(contrast_weight) or contrast_weight < 0:
        raise ValueError("contrast_weight must be finite and nonnegative")
    if type(branch_weight) not in (int, float) or not math.isfinite(branch_weight) or branch_weight < 0:
        raise ValueError("branch_weight must be finite and nonnegative")
    if branch_weight and not contrast_weight:
        raise ValueError("branch_weight requires positive contrast_weight and paired preferences")
    if contrast_weight:
        if preferences is None or preference_batch_size % 2:
            raise ValueError("Paired contrast requires preferences and an even preference batch size")
        if branch_weight:
            objective = BranchObjective(
                **objective_args, contrast_weight=contrast_weight, branch_weight=branch_weight
            )
        else:
            objective = PairedPreferenceObjective(**objective_args, contrast_weight=contrast_weight)
    else:
        objective = PreferenceObjective(**objective_args)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _read(base / "config.json")
    if not isinstance(cfg, dict) or cfg.get("model_type") not in ("manuka_v4", "manuka_v5"):
        raise ValueError("Expected a complete v4 or v5 checkpoint")
    if cfg["model_type"] == "manuka_v5" and not isinstance(cfg.get("loop"), dict):
        raise ValueError("Expected the original v5 loop configuration")
    inherited_rank = cfg.get("read_rank", 0)
    validate_read_rank(inherited_rank)
    if inherited_rank and read_rank is not None and read_rank != inherited_rank:
        raise ValueError("Cannot override a trained read_rank")
    read_rank = inherited_rank if read_rank is None else read_rank
    inherited_centered = cfg.get("centered_read", False)
    centered_read = inherited_centered if centered_read is None else centered_read
    if type(inherited_centered) is not bool or (centered_read and not read_rank):
        raise ValueError("Invalid centered_read setting or missing read_rank")
    if inherited_rank and centered_read != inherited_centered:
        raise ValueError("Cannot override a trained centered_read mode")
    if reader_lr is not None and (mode == "gates" or not read_rank):
        raise ValueError("reader_lr requires a trainable reader")
    if mode == "read" and not read_rank:
        raise ValueError("Reader-only training requires a positive read_rank")
    effective_loop = loop or (
        LoopConfig(**cfg["loop"])
        if cfg["model_type"] == "manuka_v5"
        else LoopConfig.default(cfg["n_layers"], cfg["matching"]["layer"])
    )
    effective_loop.validate(cfg["n_layers"], cfg["matching"]["layer"])
    if cfg["model_type"] == "manuka_v5" and asdict(effective_loop) != cfg["loop"]:
        raise ValueError("Cannot override a trained loop")
    if mode == "gates" and effective_loop.passes == 1:
        raise ValueError("Gate tuning requires more than one pass")
    tokenizer = checkpoint_tokenizer(base, cfg)
    tokenizer_file = base / cfg["tokenizer_model"]
    if manifest_id(base) != manifest_id(data):
        raise ValueError("Replay manifest mismatch")
    for name in ("train", "dev"):
        checked_split(data, name, cfg, tokenizer_file)
    inputs = {
        "base_sha256": sha256(base / "model.pt"),
        "config_sha256": sha256(base / "config.json"),
        "manifest_sha256": manifest_id(data),
        "dialogues_sha256": data_digest(dialogues),
        "preferences_sha256": data_digest(preferences) if preferences else None,
        "settings": asdict(settings),
        "loop": asdict(effective_loop),
        "mode": mode,
        "gate_lr": gate_lr,
        "reverse_weight": reverse_weight,
        "max_dev_drift": max_dev_drift,
        "preference_epochs": preference_epochs,
        "preference_lr": preference_lr,
        "preference_batch_size": preference_batch_size,
        "objective": asdict(objective),
        "pilot_steps": pilot_steps,
        "rebuild": rebuild,
    }
    if read_rank:
        inputs["read_rank"] = read_rank
    if centered_read:
        inputs["centered_read"] = True
    if reader_lr is not None:
        inputs["reader_lr"] = reader_lr
    info = _prepare(
        output, inputs, base=base, data=data, dialogues=dialogues, settings=settings, resume=resume
    )
    if rebuild and info["response_intents"] < 2:
        raise ValueError("Rebuilding the response bank requires two training intents after holdout")
    if resume and (output / "model").exists():
        return _check_export(output, inputs)

    # Even a pilot must reserve the complete original dev set and every held-out answer.
    held_out = tuple(info["style_dev_names"])
    specials = cfg["special_tokens"]
    dev = replay_rows(data, "dev", cfg, tokenizer_file)
    pairs = []
    if preferences:
        blocked = blocked_sides(dialogues, tokenizer, specials, cfg["max_len"], dev, held_out)
        pairs = load_preferences(
            preferences, tokenizer, specials, cfg["max_len"], blocked=blocked, paired=bool(contrast_weight)
        )
        if data_digest(preferences) != inputs["preferences_sha256"]:
            raise ValueError("Preference files changed during preparation")
        if pilot_steps:
            n = min(len(pairs), pilot_steps * preference_batch_size)
            if contrast_weight:
                # Keep both directions of a situation together during sampling.
                starts = random.Random(seed).sample(range(0, len(pairs), 2), n // 2)
                pairs = [pair for i in starts for pair in pairs[i : i + 2]]
            else:
                pairs = random.Random(seed).sample(pairs, n)

    prepared = output / "prepared"
    guard_training(prepared, pairs, tokenizer, specials)
    # The new reader starts with random Q/K/V projections. Seed their
    # initialization as well as the sampling and dropout in each stage.
    torch.manual_seed(seed)
    model, cfg = load_model(
        base,
        loop=effective_loop,
        read_rank=read_rank,
        centered_read=centered_read,
        device=device,
        gradient_checkpointing=gradient_checkpointing,
    )
    sft = run_sft(
        model,
        prepared,
        output / "sft",
        settings=settings,
        mode=mode,
        gate_lr=gate_lr,
        reader_lr=reader_lr,
        reverse_weight=reverse_weight,
        max_dev_drift=max_dev_drift,
        resume=resume,
    )
    run = {
        "phase": "sft",
        "pilot": bool(pilot_steps),
        "inputs": inputs,
        "prepared": info,
        "sft": sft,
        "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    if preferences:
        validate = make_validator(
            model,
            prepared,
            batch_size=batch_size,
            chunk_size=loss_chunk_size,
            max_dev_nll=sft["history"][0]["dev_nll"] + max_dev_drift,
        )
        run["preference"] = run_preference(
            model,
            pairs,
            specials,
            output / "preference",
            objective=objective,
            mode=mode,
            lr=preference_lr,
            gate_lr=gate_lr,
            reader_lr=reader_lr,
            epochs=preference_epochs,
            batch_size=preference_batch_size,
            seed=seed,
            validate=validate,
            resume=resume,
        )
        run.update(phase="sft_preference", preferences_sha256=inputs["preferences_sha256"], pairs=len(pairs))
        print(json.dumps(run["preference"]["selected"]), flush=True)

    # No source retrieval files are valid after decoder updates. Publish only after
    # all requested auxiliary artifacts and the file inventory are complete.
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / "selected"
        meta = export_model(model, cfg, base, stage, training=run)
        if rebuild:
            build_memory(stage, data, seed=seed, device=device, model=model)
            meta["memory"] = calibrate_memory(stage, model, dev, specials, batch_size=batch_size)
            meta["dialogue"] = fit_response(
                model,
                tokenizer,
                dialogues,
                stage,
                held_out=held_out,
                dev=dev,
                intermediate_layer=cfg.get("dialogue", {}).get("intermediate_layer"),
            )
            if meta["dialogue"]["data_sha256"] != info["dialogues_sha256"]:
                raise ValueError("Dialogues changed before building the response bank")
            save_json(stage / "config.json", meta)
        save_json(output / "export.json", {p.name: sha256(p) for p in sorted(stage.iterdir())})
        stage.rename(output / "model")
    return output / "model"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--dialogues", type=Path, default=DEFAULT_DIALOGUES)
    parser.add_argument("--preferences", type=Path, help="Optional directory with preference JSONL files")
    parser.add_argument("--loop", nargs=3, type=int, metavar=("START", "END", "PASSES"))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--mode", choices=("gates", "read", "tail", "full"), default="tail")
    parser.add_argument(
        "--read-rank", type=int, help="Enable a four-head question reader (e.g. 64), or inherit from base"
    )
    parser.add_argument(
        "--centered-read",
        action="store_true",
        default=None,
        help="Center valid question values and normalize queries and keys per head",
    )
    parser.add_argument("--reader-lr", type=float, help="Override gate LR for the reader only")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--pilot-steps", type=int, default=2, help="Updates per stage, default 2")
    stage.add_argument("--full", action="store_true", help="Use all training rows on the training host")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--gate-lr", type=float, default=1e-3, help="Learning rate for loop gates and reader")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--loss-chunk-size", type=int, default=256)
    parser.add_argument("--reverse-weight", type=float, default=0.2)
    parser.add_argument("--max-dev-drift", type=float, default=0.02)
    parser.add_argument("--preference-epochs", type=int, default=1)
    parser.add_argument("--preference-lr", type=float, default=1e-6)
    parser.add_argument("--preference-batch-size", type=int, default=4)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--sft-weight", type=float, default=0.2)
    parser.add_argument(
        "--contrast-weight",
        type=float,
        default=0.0,
        help="Auxiliary weight for adjacent preference rows with swapped answers, e.g. data/v5-contrast",
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild token memory and the response bank")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--branch-weight",
        type=float,
        default=0.0,
        help="Target the first differing answer token, requires positive --contrast-weight",
    )
    args = vars(parser.parse_args())
    if args.pop("full"):
        args["pilot_steps"] = 0
    elif args["pilot_steps"] < 1:
        parser.error("Pass a positive --pilot-steps or use --full explicitly")
    if args["loop"] is not None:
        args["loop"] = LoopConfig(*args["loop"])
    print(train(**args))


if __name__ == "__main__":
    main()
