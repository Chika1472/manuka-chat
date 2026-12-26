"""A role-conditioned causal LM with a shared question and answer encoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from ..config import ModelConfig
from ..model import GPTScratch, KVCache, RMSNorm, _attention_context


@dataclass(frozen=True)
class MatchingConfig:
    layer: int = 8
    dimension: int = 256
    scale: float = 20.0
    weight: float = 0.25
    reverse_weight: float = 0.5

    def validate(self, n_layers: int):
        if not 1 <= self.layer <= n_layers:
            raise ValueError("The matching layer must be inside the decoder")
        if self.dimension < 1 or self.scale <= 0 or min(self.weight, self.reverse_weight) < 0:
            raise ValueError("Invalid matching dimension, scale or weight")


def expand_cache(layers: KVCache, count: int) -> KVCache:
    """Share the encoded source until candidates start appending different tokens."""
    return [(k.expand(count, -1, -1, -1), v.expand(count, -1, -1, -1)) for k, v in layers]


class DialogueCache(NamedTuple):
    layers: KVCache
    responding: torch.Tensor

    def expand_candidates(self, count: int):
        return DialogueCache(expand_cache(self.layers, count), self.responding.expand(count, -1))


class ManukaV3(GPTScratch):
    def __init__(
        self,
        architecture: ModelConfig,
        matching: MatchingConfig,
        *,
        specials: dict,
        gradient_checkpointing: bool = False,
    ):
        matching.validate(architecture.n_layers)
        super().__init__(**asdict(architecture), gradient_checkpointing=gradient_checkpointing)
        self.matching = matching
        self.bos, self.sep, self.pad = (specials[k] for k in ("BOS", "SEP", "PAD"))
        d = architecture.d_model
        # The LM initially computes the same function as the pretrained model.
        self.roles = nn.Parameter(torch.zeros(self.n_layers + 1, 4, d))
        self.projection = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, matching.dimension, bias=False))

    @classmethod
    def from_config(cls, cfg: dict, *, gradient_checkpointing: bool = False):
        return cls(
            ModelConfig.from_pretrain(cfg),
            MatchingConfig(**cfg["matching"]),
            specials=cfg["special_tokens"],
            gradient_checkpointing=gradient_checkpointing,
        )

    def load_backbone(self, state: dict):
        """Only role vectors and the shared projection may be absent from a 0611 state dict."""
        new = {k: v for k, v in self.state_dict().items() if k == "roles" or k.startswith("projection.")}
        if new.keys() & state.keys():
            raise ValueError("Expected legacy weights, got a v3 state dict")
        self.load_state_dict({**state, **new}, strict=True)

    def enable_fast_inference(self):
        """Use the native CUDA reduction for interactive generation only."""
        for module in self.modules():
            if isinstance(module, RMSNorm):
                module.native_inference = True

    def _pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mean = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        projected = self.projection(mean).float()
        unit = F.normalize(projected, dim=-1)
        return unit * mask.any(1, keepdim=True)

    def _decode(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: DialogueCache | None = None,
        use_cache: bool = False,
        *,
        reverse_start: int | None = None,
        pool: bool = False,
    ):
        if past_kv is None:
            x = x[:, -self.max_len :]
            past, past_len = [None] * self.n_layers, 0
        else:
            past = past_kv.layers
            past_len = past[0][0].size(-2)
        context = _attention_context(self.rope_freqs, attention_mask, past_len, x.size(1))
        sep = x.eq(self.sep)
        if attention_mask is not None:
            sep &= attention_mask[:, -x.size(1) :].bool()
        # SEP itself predicts the first answer token. Never inspect a future separator.
        responding = sep.cumsum(1) > 0
        if past_kv is not None:
            responding |= past_kv.responding
        roles = responding.long()
        # Rows at and after reverse_start contain BOS answer SEP question.
        # Prefix and target have distinct offsets in each direction.
        if reverse_start is not None:
            roles[reverse_start:] += 2
        h = self.drop(self.emb_norm(self.tok_emb(x))) + self.roles[0][roles]
        presents = []
        embedding = None
        for i, (block, previous) in enumerate(zip(self.blocks, past, strict=True), 1):
            h, present = self._run_block(block, h, context, previous, use_cache)
            h = h + self.roles[i][roles]
            if use_cache:
                presents.append(present)
            if pool and i == self.matching.layer:
                # A prefix vector cannot depend on the paired text after SEP.
                embedding = self._pool(h, ~responding & x.ne(self.bos) & x.ne(self.pad))
        cache = DialogueCache(presents, responding[:, -1:]) if use_cache else None
        return h, cache, embedding

    def forward_features(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: DialogueCache | None = None,
        use_cache: bool = False,
        *,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, DialogueCache | None]:
        h, cache, _ = self._decode(x, attention_mask, past_kv, use_cache)
        if positions is not None:
            h = h.flatten(0, 1).index_select(0, positions)
        return self.ln_f(h), cache

    def pair_features(self, x: torch.Tensor, positions: torch.Tensor, *, reverse_start: int | None = None):
        """Use a single shared decoder for generation, reconstruction and retrieval."""
        h, _, embedding = self._decode(x, reverse_start=reverse_start, pool=True)
        return self.ln_f(h.flatten(0, 1).index_select(0, positions)), embedding


def model_from_config(cfg: dict) -> GPTScratch:
    """Build either published checkpoint or the v3 decoder for strict weight loading."""
    kind = cfg.get("model_type", "gpt_scratch")
    if kind == "manuka_v3":
        return ManukaV3.from_config(cfg)
    if kind != "gpt_scratch":
        raise ValueError(f"Unsupported model_type {kind!r}")
    return GPTScratch(**asdict(ModelConfig.from_pretrain(cfg)))
