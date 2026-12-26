"""Manuka v4 extends the v3 decoder and adapts its shared retrieval space."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ..config import ModelConfig
from ..model import GPTScratch
from ..v3.model import MatchingConfig
from ..v3.model import model_from_config as previous_model_from_config
from .prompt import PromptDecoder
from .ranking import RankingConfig


def training_decoder(
    base: Path, cfg: dict, *, gradient_checkpointing: bool = False, prompt_rank: int = 0
) -> PromptDecoder:
    """Restore a tied decoder for continued pretraining or supervised fine-tuning."""
    model = PromptDecoder.from_config(
        {**cfg, "prompt_rank": prompt_rank},
        gradient_checkpointing=gradient_checkpointing,
    )
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    if prompt_rank:
        if any(k.startswith("prompt_attention.") for k in state):
            raise ValueError("Expected a v3 decoder without prompt attention")
        state.update(model.prompt_attention.state_dict(prefix="prompt_attention."))
    model.load_state_dict(state, strict=True)
    # Strict loading checks names and shapes, but tied parameters are assigned twice.
    if not torch.equal(state["tok_emb.weight"], state["head.weight"]):
        raise ValueError("The v3 token embedding and vocabulary head must be tied")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite parameters in the v3 checkpoint")
    model.roles.requires_grad_(False)
    model.projection.requires_grad_(False)
    model.eos = cfg["special_tokens"]["EOS"]
    return model


@dataclass(frozen=True)
class AdapterConfig:
    rank: int = 128
    dropout: float = 0.1
    residual_scale: float = 1.0

    def __post_init__(self):
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("Adapter rank must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("Adapter dropout must be in [0, 1)")
        if not math.isfinite(self.residual_scale) or self.residual_scale < 0:
            raise ValueError("Adapter residual_scale must be finite and non-negative")


class ResidualAdapter(nn.Module):
    """Apply the same bias-free residual MLP to question and answer vectors."""

    def __init__(self, dimension: int, config: AdapterConfig):
        super().__init__()
        self.down = nn.Linear(dimension, config.rank, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.up = nn.Linear(config.rank, dimension, bias=False)
        nn.init.zeros_(self.up.weight)
        # Unit vectors have RMS 1/sqrt(d). Use unit RMS inside the nonlinearity.
        self.input_scale = math.sqrt(dimension)
        self.output_scale = config.residual_scale / self.input_scale

    def forward(self, unit: torch.Tensor) -> torch.Tensor:
        hidden = self.down((unit * self.input_scale).to(self.down.weight.dtype))
        delta = self.up(self.dropout(F.silu(hidden)))
        # Keep v3's float32 cosine scores and exact zeros for empty prefixes.
        return F.normalize(unit.float() + self.output_scale * delta.float(), dim=-1)


class ManukaV4(PromptDecoder):
    model_type = "manuka_v4"

    def __init__(
        self,
        architecture: ModelConfig,
        matching: MatchingConfig,
        adapter: AdapterConfig = AdapterConfig(),
        *,
        specials: dict,
        ranking: RankingConfig = RankingConfig(),
        gradient_checkpointing: bool = False,
        prompt_rank: int = 0,
    ):
        super().__init__(
            architecture,
            matching,
            specials=specials,
            gradient_checkpointing=gradient_checkpointing,
            prompt_rank=prompt_rank,
        )
        self.adapter_config = adapter
        self.adapter = ResidualAdapter(matching.dimension, adapter)
        self.ranking = ranking

    @classmethod
    def from_config(cls, cfg: dict, *, gradient_checkpointing: bool = False):
        """Initialize from a v3 configuration or restore the complete v4 architecture."""
        kind = cfg.get("model_type", "manuka_v3")
        if kind not in ("manuka_v3", "manuka_v4_decoder", cls.model_type):
            raise ValueError(f"Expected a v3 or v4 model_type, got {kind!r}")
        return cls(
            ModelConfig.from_pretrain(cfg),
            MatchingConfig(**cfg["matching"]),
            AdapterConfig(**cfg.get("adapter", {})),
            specials=cfg["special_tokens"],
            ranking=RankingConfig(**cfg.get("ranking", {})),
            gradient_checkpointing=gradient_checkpointing,
            prompt_rank=cfg.get("prompt_rank", 0),
        )

    def load_decoder(self, state: dict):
        """Require all selected decoder parameters, leaving the retrieval adapter untouched."""
        if any(name.startswith("adapter.") for name in state):
            raise ValueError("Expected v3 weights without an adapter")
        self.load_state_dict({**state, **self.adapter.state_dict(prefix="adapter.")}, strict=True)

    def load_v3(self, state: dict):
        """Initialize from a v3 checkpoint, retaining the zero-output prompt branch."""
        if any(name.startswith("prompt_attention.") for name in state):
            raise ValueError("Expected v3 weights without prompt attention")
        if self.prompt_rank:
            state = {
                **state,
                **self.prompt_attention.state_dict(prefix="prompt_attention."),
            }
        self.load_decoder(state)

    def _pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.adapter(super()._pool(h, mask))

    def enable_fast_inference(self):
        super().enable_fast_inference()
        from .kernels import pack_inference

        pack_inference(self)


def model_from_config(cfg: dict) -> GPTScratch:
    """Dispatch v4 and preserve the v3 and legacy checkpoint loaders."""
    if cfg.get("model_type") == ManukaV4.model_type:
        return ManukaV4.from_config(cfg)
    if cfg.get("model_type") == "manuka_v4_decoder":
        return PromptDecoder.from_config(cfg)
    return previous_model_from_config(cfg)
