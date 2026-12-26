"""Model shapes, optimization settings and defaults for the three training recipes."""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    accum: int
    epochs: int
    base_lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    label_smoothing: float = 0.02
    warmup_fraction: float = 0.06
    patience: int = 2
    val_fraction: float = 0.02
    seed: int = 42
    workers: int = 0
    loss_chunk_size: int = 4096
    gradient_checkpointing: bool = False
    use_compile: bool = False
    group_by_length: bool = True
    eval_max_batches: int | None = None

    def __post_init__(self) -> None:
        if min(self.batch_size, self.accum, self.epochs, self.patience) < 1:
            raise ValueError("batch_size, accum, epochs and patience must be positive")
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1")
        if self.workers < 0 or self.loss_chunk_size < 0:
            raise ValueError("workers and loss_chunk_size must be non-negative")
        if self.base_lr <= 0 or not 0 <= self.min_lr <= self.base_lr:
            raise ValueError("Expected 0 <= min_lr <= base_lr and base_lr > 0")


DEFAULTS = {
    "0527": TrainConfig(batch_size=768, accum=4, epochs=10, patience=5),
    "pretrain": TrainConfig(batch_size=128, accum=8, epochs=3),
    "sft": TrainConfig(
        batch_size=128,
        accum=4,
        epochs=1,
        base_lr=2e-5,
        min_lr=2e-6,
        weight_decay=0.02,
        label_smoothing=0.0,
        warmup_fraction=0.03,
    ),
}
OUTPUT = {"0527": "manuka-model", "pretrain": "manuka-pretrain-model", "sft": "manuka-sft-model"}


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    max_len: int = 512
    dropout: float = 0.08
    qk_norm: bool = True
    residual_scale: float = 1.0
    rope_theta: float = 1_000_000.0
    rope_scale: float = 1.0
    rope_scaling_type: str = "linear"

    @classmethod
    def from_pretrain(cls, config: dict) -> ModelConfig:
        values = {field.name: config[field.name] for field in fields(cls) if field.name in config}
        values.setdefault("n_kv_heads", config["n_heads"])
        values.setdefault("rope_theta", 10000.0)
        return cls(**values)


ARCHITECTURES = {
    "0527": ModelConfig(vocab_size=16000, d_model=512, n_layers=10, n_heads=8, n_kv_heads=8),
    "pretrain": ModelConfig(vocab_size=32000, d_model=640, n_layers=12, n_heads=10, n_kv_heads=10),
}
