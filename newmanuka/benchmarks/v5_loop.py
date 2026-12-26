"""Compare v4 and 1/2/3 passes through the v5 shared span on a small dev sample.

    python -m benchmarks.v5_loop --base dist/manuka-v4-pilot/intent --device cuda --steps 3

No checkpoint is written. The default cold check reads only dev. A pilot updates
only the repeat gates on identical train batches, with dropout disabled. These
are decoder-only response NLLs, not estimates of end-to-end dialogue quality.
At zero initialization each repeat receives the same gate gradient. To compare
similar first-order update sizes, contrast two passes at --gate-lr 0.001 with
three passes at --gate-lr 0.0005 in a second run with the same data and seed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from manuka.data import Batch, load_rows
from manuka.v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256
from manuka.v4.model import ManukaV4
from manuka.v4.sft_objective import SFTObjective
from manuka.v5.data import checkpoint_tokenizer
from manuka.v5.exclusion import guard_training
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5
from manuka.v5.parameters import configure_training


def _sample(path, cfg, size, batch_size, seed, device):
    rows = load_rows(
        path,
        "sft",
        max_len=cfg["max_len"],
        vocab_size=cfg["vocab_size"],
        pad_id=cfg["special_tokens"]["PAD"],
    )
    if size > len(rows):
        raise ValueError(f"Requested {size} distinct pairs, found only {len(rows)} in {path.name}")
    indices = random.Random(seed).sample(range(len(rows)), size)
    return [rows.batch(indices[i : i + batch_size]).to(device) for i in range(0, size, batch_size)]


_LOSS = SFTObjective(reverse_weight=0)


@torch.no_grad()
def _dev_token_nll(model: ManukaV4, batches: list[Batch]) -> torch.Tensor:
    # Keep the ordered answer and EOS losses. Equal means can mask opposite
    # token errors, and averaging batch means would overweight a partial batch.
    losses = []
    for batch in batches:
        hidden, _ = model.forward_features(batch.inputs, positions=batch.positions)
        for h, gold in zip(hidden.split(256), batch.targets.split(256), strict=True):
            losses.append(F.cross_entropy(model.head(h).float(), gold, reduction="none"))
    nll = torch.cat(losses).cpu().double()
    if not nll.isfinite().all():
        raise FloatingPointError("Non-finite dev NLL")
    return nll


def _update(model: ManukaV5, batches: list[Batch], gate_lr: float) -> list[float]:
    # Keep eval mode during the gradient steps. Extra passes would otherwise
    # advance dropout RNG differently even with identical seeds and cold gates.
    groups = configure_training(model, mode="gates", gate_lr=gate_lr)
    optimizer = torch.optim.AdamW(groups)
    norms = []
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = _LOSS(model, batch, 0, 256)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite pilot loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([model.loop_gates], 1.0, error_if_nonfinite=True)
        norms.append(float(norm))
        optimizer.step()
    return norms


def benchmark(
    base: Path,
    data: Path = DEFAULT_DATA,
    *,
    device: str = "cpu",
    seed: int = 42,
    steps: int = 0,
    batch_size: int = 4,
    dev_pairs: int = 16,
    gate_lr: float = 1e-3,
) -> dict:
    if not (0 <= steps <= 8 and 1 <= batch_size <= 8 and 1 <= dev_pairs <= 64):
        raise ValueError("Pilot limits: steps 0..8, batch_size 1..8 and dev_pairs 1..64")
    if not math.isfinite(gate_lr) or gate_lr <= 0:
        raise ValueError("gate_lr must be positive and finite")
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("model_type") != ManukaV4.model_type or "loop" in cfg:
        raise ValueError("A complete v4 checkpoint is required for a paired comparison")
    manifest = manifest_id(data)
    if manifest_id(base) != manifest:
        raise ValueError("Checkpoint and replay manifest differ")
    sp = checkpoint_tokenizer(base, cfg)
    tokenizer = base / cfg["tokenizer_model"]
    path = checked_split(data, "dev", cfg, tokenizer)
    loop = LoopConfig.default(cfg["n_layers"], cfg["matching"]["layer"])
    if loop.passes == 1:
        raise ValueError("This comparison needs a block after the matching layer")
    dev = _sample(path, cfg, dev_pairs, batch_size, seed, device)
    train = []
    if steps:
        path = checked_split(data, "train", cfg, tokenizer)
        guard_training(data, (), sp, cfg["special_tokens"])
        train = _sample(path, cfg, steps * batch_size, batch_size, seed + 1, device)

    # Load once on CPU. Only one copy of the decoder lives on the GPU at a time.
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    reference = ManukaV4.from_config(cfg).eval()
    reference.load_state_dict(state, strict=True)
    reference_nll = _dev_token_nll(reference.to(device), dev)
    baseline = reference_nll.mean().item()
    params = sum(p.numel() for p in reference.parameters())
    del reference
    runs = []
    for passes in (1, 2, 3):
        variant = replace(loop, passes=passes)
        net = ManukaV5.from_config({**cfg, "loop": asdict(variant)}).eval()
        net.load_v4(state)
        net.to(device)
        cold = _dev_token_nll(net, dev)
        error = (cold - reference_nll).abs().max().item()
        if error > 1e-6:
            raise AssertionError(f"Zero-gate {passes}-pass token NLL diverged from v4 by {error}")
        norms = _update(net, train, gate_lr) if passes > 1 and train else []
        final = _dev_token_nll(net, dev) if norms else cold
        runs.append(
            {
                "passes": passes,
                "executed_blocks": net.effective_depth,
                "parameters": sum(p.numel() for p in net.parameters()),
                "gate_parameters": net.loop_gates.numel(),
                "steps": len(norms),
                "gate_grad_norms": norms,
                "gate_mean_abs_by_repeat": net.loop_gates.detach().tanh().abs().mean(dim=1).tolist(),
                "cold_max_token_nll_error": error,
                "cold_dev_nll": cold.mean().item(),
                "dev_nll": final.mean().item(),
                "delta_vs_v4": (final - reference_nll).mean().item(),
            }
        )
        del net
    return {
        "mode": "gates_only_pilot" if steps else "cold",
        "model_sha256": sha256(base / "model.pt"),
        "manifest_sha256": manifest,
        "device": device,
        "seed": seed,
        "batch_size": batch_size,
        "gate_lr": gate_lr,
        "train_pairs_per_pilot": steps * batch_size,
        "dev_pairs": dev_pairs,
        "dev_response_tokens": sum(batch.targets.numel() for batch in dev),
        "span": [loop.start, loop.end],
        "v4": {"parameters": params, "executed_blocks": cfg["n_layers"], "dev_nll": baseline},
        "v5": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=0, help="0 for cold parity, 1..8 for the pilot")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dev-pairs", type=int, default=16)
    parser.add_argument("--gate-lr", type=float, default=1e-3)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
