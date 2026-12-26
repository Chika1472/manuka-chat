"""Strict v4 migration and self-contained v5 decoder exports."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..artifacts import copy_artifact, save_json
from ..config import ModelConfig
from ..engine import save_torch
from ..v3.prepare import manifest_id, sha256
from ..v4.ranking import character_table
from .centered import CenteredReader
from .data import checkpoint_holdout
from .data import checkpoint_tokenizer as _tokenizer
from .loop import LoopConfig
from .model import ManukaV5
from .reading import validate_read_rank


def _reader_settings(rank: int, centered: bool) -> tuple[int, bool]:
    validate_read_rank(rank)
    if type(centered) is not bool or (centered and not rank):
        raise ValueError("centered_read must be a boolean and requires a positive read_rank when enabled")
    return rank, centered


def _saved_reader(cfg: dict) -> tuple[int, bool]:
    rank, centered = _reader_settings(cfg.get("read_rank", 0), cfg.get("centered_read", False))
    if rank and cfg.get("model_type") == "manuka_v4":
        raise ValueError("A v4 checkpoint cannot declare a read_rank")
    return rank, centered


def _decoder_digest(cfg: dict) -> str:
    # Weights alone cannot identify the repeated span, RoPE or role semantics.
    keys = {f.name for f in fields(ModelConfig)}
    keys.update(("model_type", "matching", "adapter", "special_tokens", "ranking", "prompt_rank", "loop"))
    # Plain and centered readers share every parameter shape. Bind the mode
    # while keeping both previous v5 digests byte-for-byte compatible.
    rank, centered = _saved_reader(cfg)
    if rank:
        keys.add("read_rank")
    if centered:
        keys.add("centered_read")
    if not keys.issubset(cfg):
        raise ValueError("Incomplete v5 decoder configuration")
    details = {k: cfg[k] for k in keys}
    return hashlib.sha256(json.dumps(details, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _check_parameters(model):
    if model.head.weight is not model.tok_emb.weight:
        raise ValueError("Expected tied token and head weights")
    # Rotary frequencies are derived from config, absent from the state dict.
    tensors = (*model.parameters(), *model.buffers())
    if not torch.stack([torch.isfinite(t).all() for t in tensors]).all():
        raise ValueError("Non-finite model weights or buffers")


def load_model(
    base: Path,
    *,
    loop: LoopConfig | None = None,
    read_rank: int | None = None,
    centered_read: bool | None = None,
    device="cpu",
    gradient_checkpointing: bool = False,
) -> tuple[ManukaV5, dict]:
    """Load a v5 or upgrade a complete v4 in memory. Return the source config alongside it."""
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    kind = cfg.get("model_type") if isinstance(cfg, dict) else None
    if kind not in ("manuka_v4", "manuka_v5"):
        raise ValueError("Expected a complete Manuka v4 or v5 checkpoint")
    saved_rank, saved_centered = _saved_reader(cfg)
    rank, centered = _reader_settings(
        saved_rank if read_rank is None else read_rank,
        saved_centered if centered_read is None else centered_read,
    )
    if saved_rank and rank != saved_rank:
        raise ValueError("Cannot override a saved read_rank")
    if saved_rank and centered != saved_centered:
        raise ValueError("Cannot override a saved centered_read mode")
    path = base / "model.pt"
    meta = cfg.get("training", {})
    if not isinstance(meta, dict):
        raise ValueError("Expected checkpoint training metadata")
    if kind == "manuka_v5":
        if not isinstance(cfg.get("loop"), dict) or set(cfg["loop"]) != {"start", "end", "passes"}:
            raise ValueError("Missing v5 loop specification")
        if loop is not None and asdict(loop) != cfg["loop"]:
            raise ValueError("Cannot override a trained loop")
        if (
            meta.get("decoder_sha256") != _decoder_digest(cfg)
            or meta.get("manifest_sha256") != manifest_id(base)
            or meta.get("model_sha256") != sha256(path)
        ):
            raise ValueError("Decoder configuration, manifest or model weights changed")
    elif "loop" in cfg or ("model_sha256" in meta and meta["model_sha256"] != sha256(path)):
        raise ValueError("Unexpected v4 configuration or model digest")
    tokenizer = _tokenizer(base, cfg)
    # Verify the source before adding the requested branch, and keep the
    # returned configuration unchanged for resume checks and export.
    build = {**cfg, "read_rank": rank, "centered_read": centered}
    if loop is not None:
        build["loop"] = asdict(loop)
    model = ManukaV5.from_config(build, gradient_checkpointing=gradient_checkpointing)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "manuka_v4":
        model.load_v4(state)
    else:
        if rank and not saved_rank:
            if any(k.startswith("reader.") for k in state):
                raise ValueError("Unexpected reader weights in a v5 checkpoint without read_rank")
            state.update(model.reader.state_dict(prefix="reader."))
        model.load_state_dict(state, strict=True)
    del state
    _check_parameters(model)
    if model.ranking.character:
        model.character_table = character_table(tokenizer)
    return model.to(device).eval(), cfg


def export_model(model: ManukaV5, cfg: dict, base: Path, output: Path, *, training: dict) -> dict:
    """Publish config last. Any memory and intent index must be freshly built."""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a separate empty output directory: {output}")
    # A changed RoPE scale can silently alter the decoder without changing
    # any tensor shape. Bind the exported architecture to the loaded model.
    source = json.loads((base / "config.json").read_text(encoding="utf-8"))
    saved_rank, saved_centered = _saved_reader(source)
    cfg_rank, cfg_centered = _saved_reader(cfg)
    rank, centered = _reader_settings(model.read_rank, model.centered_read)
    if rank != (model.reader.out.in_features if model.reader is not None else 0):
        raise ValueError("Reader weights and read_rank disagree")
    if centered != isinstance(model.reader, CenteredReader):
        raise ValueError("Reader implementation and centered_read disagree")
    if saved_rank != cfg_rank or (saved_rank and rank != saved_rank):
        raise ValueError("Source read_rank changed during export")
    if saved_centered != cfg_centered or (saved_rank and centered != saved_centered):
        raise ValueError("Source centered_read mode changed during export")
    # A copied config and the file can agree on an edited reader mode. Check
    # the saved decoder digest again before recording the new one.
    if source.get("model_type") == "manuka_v5":
        meta = source.get("training")
        if not isinstance(meta, dict) or meta.get("decoder_sha256") != _decoder_digest(source):
            raise ValueError("Source decoder configuration changed during export")
    if (
        ModelConfig.from_pretrain(cfg) != model.architecture
        or ModelConfig.from_pretrain(source) != model.architecture
        or source["tokenizer_model"] != cfg["tokenizer_model"]
        or source["special_tokens"] != cfg["special_tokens"]
        or any(getattr(model, k.lower()) != cfg["special_tokens"][k] for k in ("PAD", "BOS", "SEP", "EOS"))
    ):
        raise ValueError("Source configuration and live decoder disagree")
    # Dropping the old dialogue index must not expose its validation intents
    # to a later SFT or preference run, including after a cold conversion.
    inherited = checkpoint_holdout(source)
    selected = checkpoint_holdout({"training": training})
    if inherited != checkpoint_holdout(cfg) or (inherited and selected and selected != inherited):
        raise ValueError("Checkpoint holdout changed during export")
    if inherited and not selected:
        training = {**training, "style_dev_names": inherited}
    _check_parameters(model)
    _tokenizer(base, cfg)
    exported = {
        **asdict(model.architecture),
        **{k: cfg[k] for k in ("tokenizer_model", "special_tokens", "generation") if k in cfg},
        "model_type": model.model_type,
        "matching": asdict(model.matching),
        "adapter": asdict(model.adapter_config),
        "ranking": asdict(model.ranking),
        "prompt_rank": model.prompt_rank,
        "loop": asdict(model.loop_config),
    }
    if rank:
        exported["read_rank"] = rank
    if centered:
        exported["centered_read"] = True
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for name in (cfg["tokenizer_model"], "manifest.json"):
            copy_artifact(base / name, stage)
        save_torch(model.state_dict(), stage / "model.pt")
        exported["training"] = {
            **training,
            "decoder_sha256": _decoder_digest(exported),
            "manifest_sha256": manifest_id(stage),
            "model_sha256": sha256(stage / "model.pt"),
        }
        # A serialization error must leave the output retryable. Publish the
        # descriptor only after every dependency has landed in its final path.
        save_json(stage / "config.json", exported)
        for name in (cfg["tokenizer_model"], "manifest.json", "model.pt", "config.json"):
            (stage / name).replace(output / name)
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--loop", nargs=3, metavar=("START", "END", "PASSES"), type=int)
    parser.add_argument("--read-rank", type=int, help="Add a question reader with a rank divisible by 4")
    parser.add_argument(
        "--centered-read", action="store_true", default=None, help="Enable centering when adding a reader"
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for initializing a new reader")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model, cfg = load_model(
        args.base,
        loop=LoopConfig(*args.loop) if args.loop else None,
        read_rank=args.read_rank,
        centered_read=args.centered_read,
    )
    run = {"phase": "cold", "pilot": True, "base_sha256": sha256(args.base / "model.pt")}
    if model.read_rank and not cfg.get("read_rank"):
        run["seed"] = args.seed
    export_model(model, cfg, args.base, args.output, training=run)
    print(args.output)


if __name__ == "__main__":
    main()
