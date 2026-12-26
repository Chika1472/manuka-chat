"""Select v5 decoder parameters for SFT or preference updates."""

from __future__ import annotations

import math

from .model import ManukaV5


def configure_training(
    model: ManukaV5,
    *,
    mode: str = "tail",
    lr: float = 5e-6,
    gate_lr: float = 1e-3,
    reader_lr: float | None = None,
) -> list[dict]:
    """Clear old gradients, set trainability and return ordered AdamW groups.

    Call before constructing each stage's optimizer. Gates alone can learn to
    use the repeated span. Read tuning updates only the optional reader.
    Tail tuning updates both additions, every post-matching block, prompt
    attention and final norm while preserving the v4 retrieval encoder.
    Full tuning includes roles and the tied embedding but excludes both
    retrieval heads. The reader inherits gate_lr unless explicitly overridden.
    Rebuild derived memory and dialogue artifacts after tuning.
    """
    if mode not in ("gates", "read", "tail", "full"):
        raise ValueError("Expected training mode gates, read, tail or full")
    rates = [("lr", lr), ("gate_lr", gate_lr)]
    if reader_lr is not None:
        rates.append(("reader_lr", reader_lr))
    for name, value in rates:
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    gates = model.loop_gates
    reader = getattr(model, "reader", None)
    reader_params = set(reader.parameters()) if reader is not None else set()
    if reader_lr is None:
        reader_lr = gate_lr
    elif mode == "gates" or not reader_params:
        raise ValueError("reader_lr requires a trainable reader")
    if mode == "gates" and not gates.numel():
        raise ValueError("Training gates requires at least two loop passes")
    if mode == "read" and not reader_params:
        raise ValueError("Training the reader requires a positive read_rank")
    if model.head.weight is not model.tok_emb.weight:
        raise ValueError("Expected tied token embedding and vocabulary head")

    # Trainer clips across all parameters, including previously trainable ones.
    model.zero_grad(set_to_none=True)
    model.requires_grad_(mode == "full")
    if mode == "tail":
        # Matching layers are one-based. Keep the whole role table frozen
        # since a single Parameter also contains the prefix's role offsets.
        model.blocks[model.matching.layer :].requires_grad_(True)
        model.ln_f.requires_grad_(True)
        if model.prompt_attention is not None:
            model.prompt_attention.requires_grad_(True)
    if reader is not None:
        reader.requires_grad_(mode != "gates")
    model.adapter.requires_grad_(False)
    model.projection.requires_grad_(False)
    gates.requires_grad_(mode != "read" and gates.numel() > 0)

    # Module.parameters() deduplicates tied weights and preserves optimizer
    # state order independently of how often each shared block executes.
    base, matrices, vectors = [], [], []
    for p in model.parameters():
        if not p.requires_grad or p is gates:
            continue
        if p not in reader_params:
            base.append(p)
        elif p.ndim >= 2:
            matrices.append(p)
        else:
            vectors.append(p)
    groups = [{"params": base, "lr": lr}] if base else []
    # Only reader matrices inherit the stage's weight decay at the reader LR.
    if matrices:
        groups.append({"params": matrices, "lr": reader_lr})
    if vectors:
        groups.append({"params": vectors, "lr": reader_lr, "weight_decay": 0.0})
    if gates.requires_grad:
        groups.append({"params": [gates], "lr": gate_lr, "weight_decay": 0.0})
    return groups
