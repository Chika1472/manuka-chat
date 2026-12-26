"""Bind next-token retrieval to the selected v5 decoder and its loop schedule."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..config import ModelConfig
from ..corpus import batches
from ..engine import save_torch
from ..v3.prepare import DEFAULT_DATA, manifest_id, sha256
from ..v4 import calibration
from ..v4.memory import TokenMemory
from ..v4.memory import load_memory as load_previous
from .centered import CenteredReader
from .checkpoint import _decoder_digest, _tokenizer, load_model
from .data import replay_rows
from .exclusion import guard_training
from .model import ManukaV5


def _verify_live(directory, cfg, model):
    """Compare one parameter at a time without constructing another decoder on the GPU."""
    # Plain and centered readers have identical state layouts but different hidden states.
    if (
        model.read_rank != cfg.get("read_rank", 0)
        or model.centered_read is not cfg.get("centered_read", False)
        or model.centered_read != isinstance(model.reader, CenteredReader)
    ):
        raise ValueError("Question reader differs from the selected export")
    if (
        model.training
        or model.head.weight.dtype != torch.float32
        or model.architecture != ModelConfig.from_pretrain(cfg)
        or asdict(model.loop_config) != cfg["loop"]
        or any(getattr(model, k.lower()) != cfg["special_tokens"][k] for k in ("BOS", "SEP", "PAD", "EOS"))
    ):
        raise ValueError("Use the selected FP32 v5 decoder in eval mode")
    saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    live = model.state_dict()
    matches = live.keys() == saved.keys() and all(torch.equal(p.cpu(), saved[k]) for k, p in live.items())
    del saved  # Release the file mapping before a failed export cleans up its staging directory.
    if not matches:
        raise ValueError("Live decoder weights differ from the selected export")


def _read_memory(directory, cfg, device):
    path = directory / "memory.pt"
    if "memory" in cfg:
        meta = cfg["memory"]
        if not path.is_file() or not isinstance(meta, dict) or meta.get("artifact_sha256") != sha256(path):
            raise ValueError("Missing or modified v5 memory artifact")
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or artifact.get("model_sha256") != sha256(directory / "model.pt"):
        raise ValueError("Memory and model weights do not match")
    if artifact.get("manifest_sha256") != manifest_id(directory):
        raise ValueError("Memory and training data do not match")
    # Different loop spans can use the same weights and cache count.
    if artifact.get("decoder_sha256") != _decoder_digest(cfg):
        raise ValueError("Memory and decoder configuration do not match")
    _tokenizer(directory, cfg)
    state, mixture = artifact.get("state"), artifact.get("mixture")
    if not isinstance(state, dict) or state.keys() != {"center", "projection", "keys", "values"}:
        raise ValueError("Invalid memory state")
    if not isinstance(mixture, dict) or mixture.keys() != {"weight", "scale", "temperature"}:
        raise ValueError("Invalid memory mixture")
    if cfg.get("memory", {}).get("mixture", mixture) != mixture:
        raise ValueError("Published calibration and memory mixture disagree")
    memory = TokenMemory(**state, **mixture)
    if memory.center.numel() != cfg["d_model"] or memory.values.max() >= cfg["vocab_size"]:
        raise ValueError("Memory dimension or token IDs do not match the decoder")
    if torch.device(device).type == "cpu":
        memory.float()
    return artifact, memory.to(device).eval()


def load_memory(directory: Path, device: torch.device | str):
    """Allow decoder-only exports. A published memory descriptor requires its artifact."""
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != ManukaV5.model_type:
        return load_previous(directory, device)
    if "memory" not in cfg and not (directory / "memory.pt").exists():
        return None
    return _read_memory(directory, cfg, device)[1]


@torch.inference_mode()
def calibrate_memory(directory: Path, model: ManukaV5, rows, specials: dict, *, batch_size: int = 64):
    """Tune on dev before publication. Store the returned descriptor in config['memory']."""
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != ManukaV5.model_type or "memory" in cfg:
        raise ValueError("Expected an unpublished v5 memory")
    if specials != cfg["special_tokens"]:
        raise ValueError("Calibration requires the original v5 decoder configuration")
    artifact, memory = _read_memory(directory, cfg, model.head.weight.device)
    _verify_live(directory, cfg, model)
    report = calibration.calibrate_memory(model, memory, rows, specials, batch_size=batch_size)
    artifact["mixture"] = report["mixture"]
    path = directory / "memory.pt"
    save_torch(artifact, path)
    return {**report, "artifact_sha256": sha256(path)}


def _fit(model, rows, cfg, capacity, dimension, seed):
    """Keep v4's sample order and encode only rows containing selected response targets."""
    counts = np.array([len(r["input_ids"]) - r["input_ids"].index(model.sep) - 1 for r in rows])
    starts = counts.cumsum() - counts
    rng = np.random.default_rng(seed)
    total = int(counts.sum())
    size = min(capacity, total)
    selected = np.sort(rng.choice(total, size, replace=False))
    slots = np.full(total, -1, dtype=np.int64)
    slots[rng.permutation(selected)] = np.arange(size)
    active = np.flatnonzero(np.maximum.reduceat(slots, starts) >= 0)
    by_row = np.split(slots, starts[1:])
    hidden = model.head.weight.new_empty((size, cfg["d_model"]))
    values = torch.empty(size, device=hidden.device, dtype=torch.long)
    for ids in batches(sorted(active, key=lambda i: len(rows[i]["input_ids"])), 64):
        h, targets = calibration._features(model, [rows[i] for i in ids], cfg["special_tokens"])
        dest = np.concatenate([by_row[i] for i in ids])
        keep = dest >= 0
        to = torch.as_tensor(dest[keep], device=hidden.device)
        take = torch.as_tensor(np.flatnonzero(keep), device=hidden.device)
        hidden.index_copy_(0, to, h.index_select(0, take))
        values.index_copy_(0, to, targets.index_select(0, take))
    return TokenMemory.fit(hidden, values, dimension)


@torch.inference_mode()
def build_memory(
    directory: Path,
    data: Path = DEFAULT_DATA,
    *,
    capacity: int = 80_000,
    dimension: int = 128,
    seed: int = 42,
    device: str | None = None,
    model: ManukaV5 | None = None,
) -> Path:
    """Encode only train. Use the live export on its current device, or load it on device."""
    if any(type(x) is not int or x < 1 for x in (capacity, dimension)):
        raise ValueError("Capacity and dimension must be positive integers")
    target = directory / "memory.pt"
    if target.exists():
        raise FileExistsError(target)
    manifest = manifest_id(directory)
    if manifest_id(data) != manifest:
        raise ValueError("Use the same training data as the model")
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != ManukaV5.model_type or "memory" in cfg:
        raise ValueError("Expected a v5 checkpoint without a published memory")
    # A standalone rebuild can use the full replay even after a sampled pilot.
    guard_training(data, (), _tokenizer(directory, cfg), cfg["special_tokens"])
    if model is None:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, cfg = load_model(directory, device=device)
    else:
        meta = cfg["training"]
        if (
            meta.get("decoder_sha256") != _decoder_digest(cfg)
            or meta.get("manifest_sha256") != manifest
            or meta.get("model_sha256") != sha256(directory / "model.pt")
        ):
            raise ValueError("Decoder configuration, manifest or model weights changed")
        _verify_live(directory, cfg, model)
    rows = replay_rows(data, "train", cfg, directory / cfg["tokenizer_model"])
    memory = _fit(model.eval(), rows, cfg, capacity, dimension, seed)
    save_torch(
        {
            "model_sha256": cfg["training"]["model_sha256"],
            "manifest_sha256": manifest,
            "decoder_sha256": cfg["training"]["decoder_sha256"],
            "seed": seed,
            "mixture": {"scale": memory.scale, "weight": memory.weight, "temperature": memory.temperature},
            "state": memory.state_dict(),
        },
        target,
    )
    return target
