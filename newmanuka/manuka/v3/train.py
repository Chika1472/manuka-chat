"""Fine-tune 0611 with shared dialogue representations or train the matched control."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch

from ..artifacts import copy_artifact, save_json
from ..config import DEFAULTS, ModelConfig, TrainConfig
from ..data import load_rows, make_loaders
from ..engine import Trainer, language_model_loss, save_torch
from ..model import GPTScratch
from .matching import MatchingBatches, matching_loss
from .model import ManukaV3, MatchingConfig
from .prepare import DEFAULT_BASE, DEFAULT_DATA, checked_split, sha256

DEFAULT_TRAIN = replace(
    DEFAULTS["sft"], batch_size=64, accum=1, epochs=6, warmup_fraction=0.05, group_by_length=False
)


def train(
    output: Path,
    *,
    base: Path = DEFAULT_BASE,
    data: Path = DEFAULT_DATA,
    config: TrainConfig = DEFAULT_TRAIN,
    matching: MatchingConfig | None = MatchingConfig(),
    contrast_weight: float = 0.03,
    reconstruction_weight: float = 0.2,
    device: str | None = None,
):
    """Use matching=None to train the original architecture on the exact same split."""
    if output.resolve() in (base.resolve(), data.resolve()) or (output.exists() and any(output.iterdir())):
        raise FileExistsError(f"Choose a separate empty output directory: {output}")
    if matching and min(contrast_weight, reconstruction_weight) <= 0:
        raise ValueError("Contrastive and reconstruction weights must be positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    arch = ModelConfig.from_pretrain(cfg)
    tokenizer = base / cfg["tokenizer_model"]
    special = cfg["special_tokens"]

    def read_split(name):
        return load_rows(
            checked_split(data, name, cfg, tokenizer),
            "sft",
            max_len=arch.max_len,
            vocab_size=arch.vocab_size,
            pad_id=special["PAD"],
        )

    rows, dev = read_split("train"), read_split("dev")
    train_step = MatchingBatches(rows, config.batch_size, special) if matching else None
    batches, validation = make_loaders(
        rows, config, pin_memory=device.type == "cuda", validation=dev, train_step=train_step
    )
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    metadata = {
        **asdict(arch),
        "model_type": "manuka_v3" if matching else "gpt_scratch",
        "special_tokens": special,
        "tokenizer_model": tokenizer.name,
        "generation": {
            **cfg.get("generation", {}),
            "min_new_tokens": 1,
            "max_new_tokens": min(64, arch.max_len - 3),
            "eos_requires_sentence_end": False,
            "candidate_count": 4 if matching else 1,
        },
    }
    params = None
    loss_fn = language_model_loss
    if matching:
        metadata["matching"] = asdict(matching)
        model = ManukaV3.from_config(metadata, gradient_checkpointing=config.gradient_checkpointing)
        model.load_backbone(state)
        model.to(device)
        # The shared decoder is pretrained. The two new components start from scratch.
        params = [
            {"params": [p for k, p in model.named_parameters() if k in state]},
            {"params": model.projection.parameters(), "lr": 5e-4},
            {"params": [model.roles], "lr": 2e-3},
        ]
        loss_fn = partial(matching_loss, weight=contrast_weight, reverse_weight=reconstruction_weight)
    else:
        model = GPTScratch(**asdict(arch), gradient_checkpointing=config.gradient_checkpointing)
        model.load_state_dict(state)
        model.to(device)
    del state
    # Keep the initialization of additional modules independent of the dropout sequence.
    torch.manual_seed(config.seed)
    trainer = Trainer(model, config, len(batches), parameter_groups=params, loss_fn=loss_fn)
    output.mkdir(parents=True, exist_ok=True)
    copy_artifact(tokenizer, output)
    copy_artifact(data / "manifest.json", output)
    run = {
        "phase": "sft",
        "base": base.name,
        "base_sha256": sha256(base / "model.pt"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "settings": asdict(config),
        "initial_learning_rates": [g["initial_lr"] for g in trainer.optimizer.param_groups],
        "contrast_weight": contrast_weight if matching else None,
        "reconstruction_weight": reconstruction_weight if matching else None,
        "history": [],
    }
    print(f"{metadata['model_type']} | {run['parameters']:,} parameters | {len(batches)} updates/epoch")
    for _ in range(config.epochs):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        improved = trainer.run_epoch(batches, validation)
        entry = {
            "epoch": trainer.epoch,
            "dev_nll": trainer.last_val_loss,
            "seconds": time.perf_counter() - start,
        }
        if device.type == "cuda":
            entry["peak_bytes"] = torch.cuda.max_memory_allocated(device)
        run["history"].append(entry)
        if improved:
            run.update(best_epoch=trainer.epoch, best_val_loss=trainer.best)
            save_torch(model.state_dict(), output / "model.pt")
            save_json(output / "config.json", {**metadata, "training": run})
        save_json(output / "run.json", run)
        if trainer.bad_epochs >= config.patience:
            break
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN.base_lr)
    parser.add_argument("--matching-layer", type=int, default=MatchingConfig.layer)
    parser.add_argument("--contrast-weight", type=float, default=0.03)
    parser.add_argument("--reconstruction-weight", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN.seed)
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAIN.epochs)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN.batch_size)
    parser.add_argument("--accum", type=int, default=DEFAULT_TRAIN.accum)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    config = replace(
        DEFAULT_TRAIN,
        base_lr=args.lr,
        min_lr=args.lr / 10,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accum=args.accum,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    matching = None if args.baseline else MatchingConfig(layer=args.matching_layer)
    train(
        args.output,
        base=args.base,
        data=args.data,
        config=config,
        matching=matching,
        contrast_weight=args.contrast_weight,
        reconstruction_weight=args.reconstruction_weight,
    )


if __name__ == "__main__":
    main()
