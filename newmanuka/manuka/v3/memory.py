"""Build an optional attention layer over next tokens in the training split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..corpus import batches
from ..data import load_rows
from ..engine import save_torch
from .model import model_from_config
from .prepare import DEFAULT_DATA, checked_split, manifest_id, sha256


class TokenMemory(nn.Module):
    """Mix the decoder with the next-token histogram of similar training contexts."""

    def __init__(self, center, projection, keys, values, *, scale=18.0, weight=0.28):
        super().__init__()
        if not 0 < weight < 1 or scale <= 0:
            raise ValueError("Invalid memory mixture")
        if projection.ndim != 2 or center.shape != (projection.size(0),):
            raise ValueError("The projected memory must match the decoder dimension")
        if values.ndim != 1 or keys.shape != (values.numel(), projection.size(1)) or not values.numel():
            raise ValueError("Keys and values must describe a non-empty memory")
        self.scale, self.weight = scale, weight
        self.register_buffer("center", center)
        self.register_buffer("projection", projection)
        self.register_buffer("keys", keys)
        self.register_buffer("values", values.long())

    def forward(self, hidden: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Return logits on the original scale, including for repetition penalties."""
        query = F.normalize((hidden.float() - self.center) @ self.projection, dim=-1)
        # Read every key. Accumulating by token avoids materializing one-hot values.
        # Limit each attention matrix to ~10M elements even with a larger memory.
        chunk = max(1, 10_240_000 // len(self.values))
        result = []
        for x, z in zip(query.split(chunk), logits.float().split(chunk), strict=True):
            scores = x.to(self.keys.dtype) @ self.keys.T
            weights = scores.float().mul_(self.scale).softmax(-1)
            retrieved = torch.zeros_like(z).scatter_add_(1, self.values.expand(len(x), -1), weights)
            probs = z.softmax(-1).lerp_(retrieved, self.weight)
            result.append(probs.clamp_min_(1e-38).log_() + z.logsumexp(1, keepdim=True))
        return torch.cat(result)

    @classmethod
    def fit(cls, hidden: torch.Tensor, values: torch.Tensor, dimension: int = 128):
        """Compress the final normalized states by PCA. No validation vectors enter the fit."""
        if dimension < 1 or not len(hidden):
            raise ValueError("Expected a positive projection dimension and training features")
        dimension = min(dimension, hidden.size(1))
        center = hidden.mean(0)
        x = hidden - center
        _, eig = torch.linalg.eigh((x.T @ x).cpu())
        projection = eig[:, -dimension:].flip(1).to(x.device)
        keys = F.normalize(x @ projection, dim=1).half()
        return cls(center.cpu(), projection.cpu(), keys.cpu(), values.cpu())


def load_memory(directory: Path, device: torch.device | str) -> TokenMemory | None:
    path = directory / "memory.pt"
    if not path.exists():
        return None
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact["model_sha256"] != sha256(directory / "model.pt"):
        raise ValueError("Memory and model weights do not match")
    if artifact["manifest_sha256"] != manifest_id(directory):
        raise ValueError("Memory and training data do not match")
    memory = TokenMemory(**artifact["state"], **artifact["mixture"])
    if torch.device(device).type == "cpu":
        memory.float()
    return memory.to(device).eval()


@torch.inference_mode()
def build_memory(
    directory: Path,
    data: Path = DEFAULT_DATA,
    *,
    capacity: int = 80_000,
    dimension: int = 128,
    seed: int = 42,
    device: str | None = None,
) -> Path:
    if capacity < 1 or dimension < 1:
        raise ValueError("Capacity and dimension must be positive")
    target = directory / "memory.pt"
    if target.exists():
        raise FileExistsError(target)
    manifest_hash = manifest_id(directory)
    if manifest_id(data) != manifest_hash:
        raise ValueError("Use the same training data as the model")
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    source = checked_split(data, "train", cfg, directory / cfg["tokenizer_model"])
    rows = load_rows(
        source,
        "sft",
        max_len=cfg["max_len"],
        vocab_size=cfg["vocab_size"],
        pad_id=cfg["special_tokens"]["PAD"],
    )
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model_from_config(cfg)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()

    # Sample supervised positions, including EOS, without ever storing question text.
    rng = np.random.default_rng(seed)
    keep = np.zeros(rows.target_count, dtype=bool)
    keep[rng.choice(len(keep), min(len(keep), capacity), replace=False)] = True
    features, targets = [], []
    start = 0
    for ids in batches(range(len(rows)), 64):
        batch = rows.batch(ids)
        end = start + len(batch.targets)
        selected = torch.from_numpy(keep[start:end])
        start = end
        if not selected.any():
            continue
        positions = batch.positions[selected].to(device)
        h, _ = model.forward_features(batch.inputs.to(device), positions=positions)
        features.append(h.cpu())
        targets.append(batch.targets[selected])
    # Shuffle before export so adjacent values do not encode dialogue order.
    order = torch.from_numpy(rng.permutation(min(rows.target_count, capacity)))
    memory = TokenMemory.fit(torch.cat(features)[order].to(device), torch.cat(targets)[order], dimension)
    save_torch(
        {
            "model_sha256": sha256(directory / "model.pt"),
            "manifest_sha256": manifest_hash,
            "seed": seed,
            "mixture": {"scale": memory.scale, "weight": memory.weight},
            "state": memory.state_dict(),
        },
        target,
    )
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--capacity", type=int, default=80_000)
    args = parser.parse_args()
    print(build_memory(args.model, args.data, capacity=args.capacity))


if __name__ == "__main__":
    main()
