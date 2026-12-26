"""Calibrated, full-key next-token retrieval for generation and scoring."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..corpus import batches
from ..data import load_rows
from ..engine import save_torch
from ..v3 import memory as v3
from ..v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256
from .model import model_from_config


class TokenMemory(v3.TokenMemory):
    """Mix all training keys with a temperature-calibrated decoder distribution."""

    # Bound both the attention and the vocabulary scratch matrices per block.
    _block_elements = 10_240_000

    def __init__(self, center, projection, keys, values, *, scale=18.0, weight=0.28, temperature=1.0):
        for value in (scale, weight, temperature):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid memory mixture")
        if not all(
            isinstance(t, torch.Tensor) and t.layout == torch.strided
            for t in (center, projection, keys, values)
        ):
            raise ValueError("Expected dense memory tensors")
        if values.dtype not in (torch.int32, torch.int64):
            raise ValueError("Memory values must be integer token IDs")
        if not projection.numel() or not all(
            t.is_floating_point() and torch.isfinite(t).all() for t in (center, projection, keys)
        ):
            raise ValueError("Expected finite floating point memory features")
        super().__init__(center.float(), projection.float(), keys, values, scale=scale, weight=weight)
        if self.values.min() < 0:
            raise ValueError("Negative token ID in memory")
        self.temperature = temperature

    def _blocks(self, hidden, logits):
        if hidden.ndim != 2 or logits.ndim != 2 or len(hidden) != len(logits):
            raise ValueError("Expected aligned hidden states and logits")
        query = F.normalize((hidden.float() - self.center) @ self.projection, dim=-1)
        chunk = max(1, self._block_elements // max(len(self.values), logits.size(1)))
        for start in range(0, len(query), chunk):
            rows = slice(start, start + chunk)
            yield rows, query[rows].to(self.keys.dtype), logits[rows].float()

    def _retrieve(self, query, probs):
        # Reuse the score buffer for attention, then sum duplicate token IDs.
        scores = (query @ self.keys.T).float().mul_(self.scale)
        torch.softmax(scores, dim=1, out=scores)
        return torch.zeros_like(probs).scatter_add_(1, self.values.expand(len(query), -1), scores)

    @torch.no_grad()
    def forward(self, hidden: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Preserve the calibrated decoder's logit scale for sign-sensitive penalties."""
        output = torch.empty_like(logits, dtype=torch.float32)
        for rows, query, z in self._blocks(hidden, logits):
            # A single shifted exponential supplies both softmax and logsumexp.
            if self.temperature != 1.0:
                z = torch.div(z, self.temperature, out=output[rows])
            peak = z.amax(1, keepdim=True)
            probs = torch.sub(z, peak, out=output[rows]).exp_()
            total = probs.sum(1, keepdim=True)
            probs.div_(total).lerp_(self._retrieve(query, probs), self.weight)
            probs.clamp_min_(1e-38).log_().add_(peak + total.log_())
        return output

    @torch.no_grad()
    def stats(
        self, hidden: torch.Tensor, logits: torch.Tensor, gold: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score target tokens directly, without taking logs over the vocabulary."""
        if gold.shape != (len(logits),):
            raise ValueError("Expected one target per logit row")
        nll = logits.new_empty(len(gold), dtype=torch.float32)
        hits = torch.empty_like(gold, dtype=torch.bool)
        for rows, query, z in self._blocks(hidden, logits):
            if self.temperature == 1.0:
                probs = z.softmax(1)
            else:
                probs = z / self.temperature
                torch.softmax(probs, dim=1, out=probs)
            probs.lerp_(self._retrieve(query, probs), self.weight)
            target = gold[rows]
            p = probs.gather(1, target[:, None]).squeeze(1)
            nll[rows] = p.clamp_min_(1e-38).log_().neg_()
            hits[rows] = probs.argmax(1).eq(target)
        return nll, hits


def load_memory(directory: Path, device: torch.device | str) -> v3.TokenMemory | None:
    """Load a v4 memory bound to its decoder and data, preserving older loaders."""
    path = directory / "memory.pt"
    if not path.exists():
        return None
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "manuka_v4":
        return v3.load_memory(directory, device)

    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or artifact.get("model_sha256") != sha256(directory / "model.pt"):
        raise ValueError("Memory and model weights do not match")
    if artifact.get("manifest_sha256") != manifest_id(directory):
        raise ValueError("Memory and training data do not match")
    state, mixture = artifact.get("state"), artifact.get("mixture")
    if not isinstance(state, dict) or state.keys() != {"center", "projection", "keys", "values"}:
        raise ValueError("Invalid memory state")
    if not isinstance(mixture, dict) or mixture.keys() != {"weight", "scale", "temperature"}:
        raise ValueError("Invalid memory mixture")
    memory = TokenMemory(**state, **mixture)
    if memory.center.numel() != cfg["d_model"] or memory.values.max() >= cfg["vocab_size"]:
        raise ValueError("Memory dimension or token IDs do not match the decoder")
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
    """Rebuild an uncalibrated v3-format memory from the decoder's original train split."""
    if capacity < 1 or dimension < 1:
        raise ValueError("Capacity and dimension must be positive")
    target = directory / "memory.pt"
    if target.exists():
        raise FileExistsError(target)
    manifest_hash = manifest_id(directory)
    if manifest_id(data) != manifest_hash:
        raise ValueError("Use the same training data as the model")
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") not in ("manuka_v3", "manuka_v4_decoder"):
        raise ValueError("Expected a v3 or v4 decoder checkpoint")
    source = checked_split(data, "train", cfg, directory / cfg["tokenizer_model"])
    rows = load_rows(
        source,
        "sft",
        max_len=cfg["max_len"],
        vocab_size=cfg["vocab_size"],
        pad_id=cfg["special_tokens"]["PAD"],
    )

    # v3 takes a sample in corpus order, then shuffles it. Assign each selected
    # response token (including EOS) its final slot before reordering the rows.
    rng = np.random.default_rng(seed)
    size = min(rows.target_count, capacity)
    sample = np.sort(rng.choice(rows.target_count, size, replace=False))
    slots = np.full(rows.target_count, -1, dtype=np.int64)
    slots[sample[rng.permutation(size)]] = np.arange(size)
    lengths, counts = rows.layout.numpy()[:, 2:].T
    starts = counts.cumsum(dtype=np.int64) - counts
    active = np.flatnonzero(np.maximum.reduceat(slots, starts) >= 0)
    ordered = active[lengths[active].argsort(kind="stable")]

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_hash = sha256(directory / "model.pt")
    model = model_from_config(cfg)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    hidden = torch.empty((size, cfg["d_model"]), device=device)
    values = torch.empty(size, dtype=torch.long)
    for ids in batches(ordered, 64):
        batch = rows.batch(ids)
        # TokenRows returns targets in row order, even when labels contain holes.
        dest = torch.from_numpy(np.concatenate([slots[starts[i] : starts[i] + counts[i]] for i in ids]))
        keep = dest >= 0
        dest = dest[keep]
        positions = batch.positions[keep].to(device)
        h, _ = model.forward_features(batch.inputs.to(device), positions=positions)
        hidden.index_copy_(0, dest.to(device), h)
        values[dest] = batch.targets[keep]
    del model
    memory = TokenMemory.fit(hidden, values, dimension)
    save_torch(
        {
            "model_sha256": model_hash,
            "manifest_sha256": manifest_hash,
            "seed": seed,
            "mixture": {"scale": memory.scale, "weight": memory.weight},
            "state": memory.state_dict(),
        },
        target,
    )
    return target
