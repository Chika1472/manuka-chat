"""Training entry point for 0527, 0611 pretraining and 0611 SFT."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import sentencepiece as spm
import torch

from .artifacts import archive_model, copy_artifact, save_json
from .config import ARCHITECTURES, DEFAULTS, OUTPUT, ModelConfig, TrainConfig
from .corpus import PRETRAIN_KINDS, special_tokens
from .data import TokenRows, load_rows, make_loaders
from .dialogue import SFT_LIMIT, prepare_sft
from .engine import Trainer, save_torch
from .model import GPTScratch


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sft_info(prepared: Path, base: Path, info: dict, rows: TokenRows) -> dict:
    if len(rows) > SFT_LIMIT:
        raise ValueError(f"Expected at most {SFT_LIMIT:,} SFT examples, got {len(rows):,}")
    info.update(
        examples=len(rows),
        tokens_per_epoch_before_dynamic_padding=rows.token_count,
        response_tokens_per_epoch=rows.target_count,
        max_token_length=rows.longest,
        loaded_pair_kind_counts=dict(rows.pair_counts),
    )
    info["build_stats"]["selected_pairs"] = len(rows)
    save_json(prepared / "sft_data_manifest.json", info)
    return {
        "base_model": {"model_dir": str(base), "config": str(base / "config.json")},
        "sft_data": {
            "file": info["tokenized_file"],
            "pairs_file": info["pairs_file"],
            "kind": info["kind"],
            "pair_mode": info["pair_mode"],
            "source_zip": info["source_zip"],
            "examples": len(rows),
            "tokens_per_epoch_before_padding": rows.token_count,
            "response_tokens_per_epoch": rows.target_count,
        },
    }


def _load_data(
    phase: str,
    root: Path,
    dataset: Path,
    architecture: ModelConfig | None,
    rebuild_sft: bool,
):
    prepared = root / "prepared"
    manifest = _read_json(prepared / "data_manifest.json")
    tokenizer_dir = prepared
    name = manifest.get("tokenizer_model", "spm16k.model" if phase == "0527" else "spm32k.model")
    if phase == "sft":
        if architecture is not None:
            raise ValueError("SFT inherits its architecture from the pretrain checkpoint")
        tokenizer_dir = root / OUTPUT["pretrain"]
        base = _read_json(tokenizer_dir / "config.json")
        if not (tokenizer_dir / "model.pt").is_file():
            raise FileNotFoundError(tokenizer_dir / "model.pt")
        architecture = ModelConfig.from_pretrain(base)
        name = base.get("tokenizer_model", name)
    tokenizer = tokenizer_dir / name
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    special = special_tokens(sp)
    if architecture is None:
        architecture = ARCHITECTURES[phase]
        if phase == "0527":
            # The original pair-training notebook took both sizes from preparation.
            architecture = replace(
                architecture, vocab_size=sp.get_piece_size(), max_len=int(manifest["context_length"])
            )
    if sp.get_piece_size() != architecture.vocab_size:
        raise ValueError(f"Expected {architecture.vocab_size} tokenizer pieces, got {sp.get_piece_size()}")
    if int(manifest.get("context_length", architecture.max_len)) != architecture.max_len:
        raise ValueError("Prepared context_length does not match model max_len")
    if manifest.get("special_tokens", special) != special:
        raise ValueError("Prepared special token IDs do not match the tokenizer")

    row_file = manifest.get("tokenized_file", "tokenized_examples.jsonl.gz")
    artifacts = [tokenizer, prepared / "data_manifest.json"]
    if tokenizer.with_suffix(".vocab").exists():
        artifacts.append(tokenizer.with_suffix(".vocab"))
    if phase == "sft":
        info = prepare_sft(root, dataset, manifest, sp, architecture.max_len, rebuild=rebuild_sft)
        row_file = info["tokenized_file"]
        artifacts.append(prepared / "sft_data_manifest.json")
    rows = load_rows(
        prepared / row_file,
        phase,
        max_len=architecture.max_len,
        vocab_size=architecture.vocab_size,
        pad_id=special["PAD"],
    )
    print(f"{len(rows):,} examples | {rows.token_count:,} tokens | {dict(rows.kind_counts)}")
    metadata = {**asdict(architecture), "tokenizer_model": name, "special_tokens": special}
    if phase == "sft":
        metadata.update(_sft_info(prepared, tokenizer_dir, info, rows))
    elif phase == "pretrain":
        metadata["pretrain_data"] = {
            "kinds": sorted(PRETRAIN_KINDS),
            "examples": len(rows),
            "tokens_per_epoch_before_padding": rows.token_count,
        }
    return architecture, rows, artifacts, metadata


def _save_best(phase: str, output: Path, trainer: Trainer, metadata: dict, artifacts: list[Path]):
    cfg = trainer.config
    root = output.parent
    config = {
        **metadata,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "generation": {
            "max_new_tokens": 192 if phase == "sft" else 96,
            "temperature": 0.72,
            "top_p": 0.88,
            "top_k": 60,
            "repetition_penalty": 1.12,
            "no_repeat_ngram_size": 4,
        },
        "optimizer": {
            "base_lr": cfg.base_lr,
            "min_lr": cfg.min_lr,
            "weight_decay": cfg.weight_decay,
            "label_smoothing": cfg.label_smoothing,
        },
        "training": {
            "phase": phase,
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "accum": cfg.accum,
            "group_by_length": cfg.group_by_length,
            "warmup_steps": trainer.warmup,
            "val_fraction": cfg.val_fraction,
            "best_val_loss": trainer.best,
        },
        "paths": {"data_root": str(root), "prepared_dir": str(root / "prepared"), "model_dir": str(output)},
    }
    save_torch(trainer.model.state_dict(), output / "model.pt")
    for source in artifacts:
        copy_artifact(source, output)
    save_json(output / "config.json", config)
    print("Saved best model", output)


def train(
    phase: str,
    data_root: Path | str,
    *,
    config: TrainConfig | None = None,
    architecture: ModelConfig | None = None,
    dataset_root: Path | str | None = None,
    resume: bool = True,
    rebuild_sft: bool = False,
    device: str | None = None,
) -> Path:
    """Train one recipe from prepared files. Only pretraining resumes automatically."""
    root = Path(data_root)
    dataset = Path(dataset_root) if dataset_root else root.parent.parent / "dataset"
    cfg = config or DEFAULTS[phase]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    architecture, rows, artifacts, metadata = _load_data(phase, root, dataset, architecture, rebuild_sft)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.device(device).type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    model = GPTScratch(**asdict(architecture), gradient_checkpointing=cfg.gradient_checkpointing)
    if phase == "sft":
        weights = root / OUTPUT["pretrain"] / "model.pt"
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.to(device)
    train_loader, val_loader = make_loaders(rows, cfg, pin_memory=torch.device(device).type == "cuda")
    trainer = Trainer(model, cfg, len(train_loader))
    print(
        f"{device} | {sum(p.numel() for p in model.parameters()):,} parameters | "
        f"train {len(train_loader.dataset):,} | val {len(val_loader.dataset):,}"
    )
    output = root / OUTPUT[phase]
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "training_checkpoint_latest.pt"
    if phase == "pretrain" and resume:
        for path in (latest, output / "training_checkpoint_epoch1.pt"):
            if path.is_file():
                current = root / "prepared" / metadata["tokenizer_model"]
                saved = output / current.name
                if saved.is_file() and saved.read_bytes() != current.read_bytes():
                    raise ValueError(
                        "Pretraining tokenizer changed. Restore the original data or use --no-resume"
                    )
                trainer.resume(path)
                break
    while trainer.epoch < cfg.epochs and trainer.bad_epochs < cfg.patience:
        if trainer.run_epoch(train_loader, val_loader):
            _save_best(phase, output, trainer, metadata, artifacts)
        if phase == "pretrain":
            trainer.save_checkpoint(latest)
    if trainer.bad_epochs >= cfg.patience:
        print(f"Early stop after {cfg.patience} epochs without validation improvement")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Manuka model from DATA_ROOT/prepared")
    parser.add_argument("phase", choices=DEFAULTS)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--dataset-root", type=Path, help="directory containing the daily dialogue ZIP")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--no-resume", action="store_true", help="start pretraining from scratch")
    parser.add_argument("--rebuild-sft", action="store_true")
    parser.add_argument("--archive", action="store_true", help="also write the model ZIP")
    parser.add_argument(
        "--compress-weights",
        action="store_true",
        help="write a smaller, slower ZIP by compressing .pt files too",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true", default=None)
    parser.add_argument(
        "--no-group-by-length",
        dest="group_by_length",
        action="store_false",
        default=None,
        help="keep the original shuffled microbatches within each optimizer step",
    )
    for name in ("batch_size", "accum", "epochs", "workers", "loss_chunk_size"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    args = parser.parse_args()
    overrides = {
        k: v for k, v in vars(args).items() if v is not None and k in TrainConfig.__dataclass_fields__
    }
    directory = train(
        args.phase,
        args.data_root,
        config=replace(DEFAULTS[args.phase], **overrides),
        dataset_root=args.dataset_root,
        device=args.device,
        resume=not args.no_resume,
        rebuild_sft=args.rebuild_sft,
    )
    if args.archive or args.compress_weights:
        print("Saved ZIP", archive_model(directory, compress_weights=args.compress_weights))


if __name__ == "__main__":
    main()
