"""Optional single-head attention from answer states to the encoded prompt."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from ..config import ModelConfig
from ..model import KVCache, RMSNorm
from ..v3.model import DialogueCache, ManukaV3, MatchingConfig, expand_cache


class PromptCache(NamedTuple):
    layers: KVCache
    responding: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor

    def expand_candidates(self, count: int) -> PromptCache:
        return PromptCache(
            expand_cache(self.layers, count),
            self.responding.expand(count, -1),
            self.keys.expand(count, -1, -1),
            self.values.expand(count, -1, -1),
            self.valid.expand(count, -1),
        )


class PromptAttention(nn.Module):
    def __init__(self, width: int, rank: int):
        super().__init__()
        self.norm = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * rank, bias=False)
        self.out = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, h, prefix, active, past):
        rank = self.out.in_features
        query, kv = self.qkv(self.norm(h)).split((rank, 2 * rank), dim=-1)
        # Retain only projected prompt content. Fixed-width rows avoid a host
        # synchronization to find the boundary when prompts differ in length.
        keys, values = kv.masked_fill(~prefix.unsqueeze(-1), 0).chunk(2, dim=-1)
        if past is not None:
            keys = torch.cat((past.keys, keys), dim=1)
            values = torch.cat((past.values, values), dim=1)
            prefix = torch.cat((past.valid, prefix), dim=1)

        # Empty prefixes attend to zeros, avoiding an all-masked softmax.
        allowed = prefix | ~prefix.any(dim=1, keepdim=True)
        context = F.scaled_dot_product_attention(
            query[:, None], keys[:, None], values[:, None], attn_mask=allowed[:, None, None, :]
        ).squeeze(1)
        # Every retained key precedes every active query, even across chunks.
        delta = self.out(context * active.unsqueeze(-1))
        return h + delta, keys, values, prefix


class PromptDecoder(ManukaV3):
    """Read prompt content once more just before the final decoder norm."""

    def __init__(
        self,
        architecture: ModelConfig,
        matching: MatchingConfig,
        *,
        specials: dict,
        gradient_checkpointing: bool = False,
        prompt_rank: int = 0,
    ):
        if type(prompt_rank) is not int or prompt_rank < 0:
            raise ValueError("prompt_rank must be a non-negative integer")
        super().__init__(
            architecture, matching, specials=specials, gradient_checkpointing=gradient_checkpointing
        )
        self.prompt_rank = prompt_rank
        self.prompt_attention = PromptAttention(architecture.d_model, prompt_rank) if prompt_rank else None

    @classmethod
    def from_config(cls, cfg: dict, *, gradient_checkpointing: bool = False):
        return cls(
            ModelConfig.from_pretrain(cfg),
            MatchingConfig(**cfg["matching"]),
            specials=cfg["special_tokens"],
            gradient_checkpointing=gradient_checkpointing,
            prompt_rank=cfg.get("prompt_rank", 0),
        )

    def _decode(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: PromptCache | DialogueCache | None = None,
        use_cache: bool = False,
        *,
        reverse_start: int | None = None,
        pool: bool = False,
    ):
        if self.prompt_attention is not None and past_kv is not None and not isinstance(past_kv, PromptCache):
            raise ValueError("Prompt attention requires a PromptCache for continuations")
        h, cache, embedding = super()._decode(
            x, attention_mask, past_kv, use_cache, reverse_start=reverse_start, pool=pool
        )
        if self.prompt_attention is None:
            return h, cache, embedding

        # v3 clips an uncached input to its last max_len tokens.
        x = x[:, -h.size(1) :]
        valid = x.ne(self.bos) & x.ne(self.pad)
        if attention_mask is not None:
            valid &= attention_mask[:, -x.size(1) :].bool()
        responding = (x.eq(self.sep) & valid).cumsum(dim=1) > 0
        if past_kv is not None:
            responding |= past_kv.responding
        h, keys, values, prefix = self.prompt_attention(h, valid & ~responding, valid & responding, past_kv)
        if cache is not None:
            cache = PromptCache(cache.layers, cache.responding, keys, values, prefix)
        return h, cache, embedding
