"""Continue pretraining the v3 decoder on external documents before v4 fine-tuning.

Supply UTF-8 JSONL or JSONL.gz with one text field per record and an optional
doc_id to group related records. The selected decoder in model/ is a valid
--base for python -m manuka.v4.finetune. Use --mtp-weight 0 for next-token only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..artifacts import copy_artifact, save_json
from ..config import TrainConfig
from ..data import load_rows
from ..engine import Trainer, save_torch
from ..v3.prepare import checked_split, manifest_id, sha256
from .batching import make_token_loaders
from .model import training_decoder
from .objectives import PretrainObjective
from .pretrain_data import checked_tokenizer, prepare_corpus

DEFAULT_BASE = Path("model/manuka-model-v3")
DEFAULT_TRAIN = TrainConfig(
    batch_size=8,
    accum=8,
    epochs=3,
    base_lr=2e-5,
    min_lr=2e-6,
    weight_decay=0.02,
    label_smoothing=0.0,
    loss_chunk_size=1024,
)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_file(path: Path, expected: str):
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing or modified pretraining artifact: {path}")


def _load_corpus(corpus, base, cfg, train, inputs):
    manifest = _read(corpus / "manifest.json")
    expected = {
        "source_sha256": inputs["source_sha256"],
        "tokenizer_sha256": inputs["tokenizer_sha256"],
        "max_len": cfg["max_len"],
        "vocab_size": cfg["vocab_size"],
        "special_tokens": cfg["special_tokens"],
        "split_seed": train.seed,
        "dev_fraction": train.val_fraction,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Prepared documents do not match the source, tokenizer or split settings")

    def split(name):
        rows = load_rows(
            checked_split(corpus, name, cfg, base / cfg["tokenizer_model"]),
            "pretrain",
            max_len=cfg["max_len"],
            vocab_size=cfg["vocab_size"],
            pad_id=cfg["special_tokens"]["PAD"],
        )
        info = manifest["splits"][name]
        if (len(rows), rows.token_count, rows.target_count) != (
            info["rows"],
            info["tokens"],
            info["targets"],
        ):
            raise ValueError(f"The {name} row or token counts differ from the corpus manifest")
        return rows

    return split("train"), split("dev")


def _record_epoch(output, trainer, run, improved):
    """Publish run.json last so interruption leaves the previous epoch resumable."""
    epoch = trainer.epoch
    previous_best = run.get("best_epoch", 0)
    if improved:
        run.update(best_epoch=epoch, best_val_loss=trainer.best)
        if epoch:
            weights = output / f"best-{epoch}.pt"
            save_torch(
                {k: v for k, v in trainer.model.state_dict().items() if not k.startswith("mtp_head.")},
                weights,
            )
            run["model_sha256"] = sha256(weights)
        else:
            run["model_sha256"] = run["base_sha256"]
    checkpoint = output / f"checkpoint-{epoch}.pt"
    trainer.save_checkpoint(checkpoint)
    run["checkpoint_sha256"] = sha256(checkpoint)
    run["history"].append({"epoch": epoch, "dev_nll": trainer.last_val_loss})
    save_json(output / "run.json", run)
    if epoch:
        (output / f"checkpoint-{epoch - 1}.pt").unlink(missing_ok=True)
    if improved and previous_best:
        (output / f"best-{previous_best}.pt").unlink(missing_ok=True)


def _restore(output, trainer, run):
    history = run["history"]
    epoch = len(history) - 1
    checkpoint = output / f"checkpoint-{epoch}.pt"
    _check_file(checkpoint, run["checkpoint_sha256"])
    trainer.resume(checkpoint)
    best = min(history, key=lambda event: event["dev_nll"])
    if (
        [event["epoch"] for event in history] != list(range(epoch + 1))
        or not all(math.isfinite(event["dev_nll"]) for event in history)
        or not trainer.epoch == epoch <= trainer.config.epochs
        or not trainer.best == run["best_val_loss"] == best["dev_nll"]
        or not epoch - trainer.bad_epochs == run["best_epoch"] == best["epoch"]
    ):
        raise ValueError("The checkpoint and continued-pretraining history disagree")
    if run["best_epoch"]:
        _check_file(output / f"best-{run['best_epoch']}.pt", run["model_sha256"])


def _export(output, base, cfg, run):
    final = output / "model"
    metadata = {**cfg, "training": run}

    def verify(directory):
        _check_file(directory / "model.pt", run["model_sha256"])
        _check_file(directory / cfg["tokenizer_model"], run["tokenizer_sha256"])
        if manifest_id(directory) != run["manifest_sha256"]:
            raise ValueError("Modified v3 manifest")

    if final.exists():
        if _read(final / "config.json") != metadata or (final / "memory.pt").exists():
            raise ValueError("Unexpected pretraining export")
        verify(final)
        return
    best = run["best_epoch"]
    selected = output / f"best-{best}.pt" if best else base / "model.pt"
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        shutil.copyfile(selected, stage / "model.pt")
        # Downstream SFT replays the original dialogue splits.
        copy_artifact(base / "manifest.json", stage)
        copy_artifact(base / cfg["tokenizer_model"], stage)
        verify(stage)
        save_json(stage / "config.json", metadata)
        stage.rename(final)


def pretrain(
    output: Path,
    *,
    source: Path,
    base: Path = DEFAULT_BASE,
    config: TrainConfig = DEFAULT_TRAIN,
    mtp_weight: float = 0.1,
    device: str | None = None,
    resume: bool = False,
) -> dict:
    """Select by full dev forward NLL, including the unmodified starting decoder."""
    if output.resolve().is_relative_to(base.resolve()) or (
        not resume and output.exists() and (not output.is_dir() or any(output.iterdir()))
    ):
        raise FileExistsError(f"Choose a separate empty run directory or use --resume: {output}")
    if config.label_smoothing or config.eval_max_batches is not None:
        raise ValueError("Pretraining requires unsmoothed labels and full dev evaluation")
    if not math.isfinite(mtp_weight) or mtp_weight < 0:
        raise ValueError("mtp_weight must be finite and nonnegative")
    if (
        config.weight_decay < 0
        or not 0 <= config.warmup_fraction < 1
        or not all(
            math.isfinite(x)
            for x in (config.base_lr, config.min_lr, config.weight_decay, config.warmup_fraction)
        )
    ):
        raise ValueError("Invalid optimizer settings")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg, _, tokenizer_hash = checked_tokenizer(base)
    corpus = output / "corpus"
    inputs = {
        "phase": "continued_pretrain",
        "base_sha256": sha256(base / "model.pt"),
        "base_config_sha256": sha256(base / "config.json"),
        "manifest_sha256": manifest_id(base),
        "tokenizer_sha256": tokenizer_hash,
        "source_sha256": sha256(source),
        "settings": asdict(config),
        "mtp_weight": mtp_weight,
        "device": str(device),
    }
    if resume:
        run = _read(output / "run.json")
        for key, value in inputs.items():
            if run.get(key) != value:
                raise ValueError(f"Resume requires unchanged inputs and training settings: {key}")
        if manifest_id(corpus) != run["corpus_manifest_sha256"]:
            raise ValueError("Modified pretraining corpus manifest")
        if not run["history"] and "checkpoint_sha256" in run:
            raise ValueError("Missing continued-pretraining history")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = training_decoder(base, cfg, gradient_checkpointing=config.gradient_checkpointing)
    if not resume:
        output.mkdir(parents=True, exist_ok=True)
        # Leave the directory reusable if document parsing or splitting fails.
        with TemporaryDirectory(dir=output) as tmp:
            staged = Path(tmp) / "corpus"
            prepare_corpus(source, base, staged, dev_fraction=config.val_fraction, seed=config.seed)
            staged.rename(corpus)
        run = {**inputs, "corpus_manifest_sha256": manifest_id(corpus), "history": []}
        save_json(output / "run.json", run)

    train_rows, dev_rows = _load_corpus(corpus, base, cfg, config, inputs)
    training, dev = make_token_loaders(train_rows, dev_rows, config, pin_memory=device.type == "cuda")
    objective = PretrainObjective(model, mtp_weight=mtp_weight)
    trainer = Trainer(model.to(device), config, len(training), loss_fn=objective)
    print(
        f"{device} | train {train_rows.target_count:,} targets | dev {dev_rows.target_count:,} targets",
        flush=True,
    )
    if run["history"]:
        _restore(output, trainer, run)
    else:
        trainer.best = trainer.last_val_loss = trainer.evaluate(dev)
        if not math.isfinite(trainer.best):
            raise FloatingPointError("Non-finite initial validation NLL")
        print(f"[epoch 0] val_loss={trainer.best:.4f}", flush=True)
        _record_epoch(output, trainer, run, improved=True)
    while trainer.epoch < config.epochs and trainer.bad_epochs < config.patience:
        _record_epoch(output, trainer, run, trainer.run_epoch(training, dev))
    _export(output, base, cfg, run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN.base_lr)
    parser.add_argument("--dev-fraction", type=float, default=DEFAULT_TRAIN.val_fraction)
    parser.add_argument("--mtp-weight", type=float, default=0.1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    for name in ("epochs", "batch_size", "accum", "seed", "patience", "workers", "loss_chunk_size"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(DEFAULT_TRAIN, name))
    args = parser.parse_args()
    config = replace(
        DEFAULT_TRAIN,
        **{k: v for k, v in vars(args).items() if k in TrainConfig.__dataclass_fields__},
        base_lr=args.lr,
        min_lr=args.lr / 10,
        val_fraction=args.dev_fraction,
    )
    run = pretrain(
        args.output,
        base=args.base,
        source=args.source,
        config=config,
        mtp_weight=args.mtp_weight,
        device=args.device,
        resume=args.resume,
    )
    print(f"{args.output / 'model'} | epoch {run['best_epoch']} | dev NLL {run['best_val_loss']:.5f}")


if __name__ == "__main__":
    main()
