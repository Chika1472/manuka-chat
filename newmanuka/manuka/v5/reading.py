"""Gated cross-attention from the final loop pass to the question encoder."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from ..model import RMSNorm
from ..v3.model import DialogueCache
from ..v4.prompt import PromptCache


class ReadCache(NamedTuple):
    """Keep the new projections independent of an optional v4 prompt head."""

    decoder: DialogueCache | PromptCache
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor

    @property
    def layers(self):
        return self.decoder.layers

    @property
    def responding(self):
        return self.decoder.responding

    def expand_candidates(self, count: int) -> ReadCache:
        return ReadCache(
            self.decoder.expand_candidates(count),
            self.keys.expand(count, -1, -1, -1),
            self.values.expand(count, -1, -1, -1),
            self.valid.expand(count, -1),
        )


def validate_read_rank(rank: int) -> None:
    if type(rank) is not int or rank < 0 or rank % 4:
        raise ValueError("read_rank must be zero or a positive multiple of 4")


class QuestionReader(nn.Module):
    """Read contextual question tokens once at the exit of the shared span."""

    def __init__(self, width: int, rank: int):
        super().__init__()
        validate_read_rank(rank)
        if not rank:
            raise ValueError("A reader requires a positive read_rank")
        self.head_dim = rank // 4
        self.source_norm = RMSNorm(width)
        self.query_norm = RMSNorm(width)
        self.kv = nn.Linear(width, 2 * rank, bias=False)
        self.query_gate = nn.Linear(width, 2 * rank, bias=False)
        self.out = nn.Linear(rank, width, bias=False)
        # Preserve the pretrained function, with a gradient into out on step one.
        nn.init.zeros_(self.out.weight)

    def _heads(self, x):
        return x.unflatten(-1, (4, self.head_dim)).transpose(1, 2)

    def forward(self, query, source, prefix, active, past: ReadCache | None):
        q, gate = self.query_gate(self.query_norm(query)).chunk(2, dim=-1)
        kv = self.kv(self.source_norm(source)).masked_fill(~prefix.unsqueeze(-1), 0)
        keys, values = (self._heads(t) for t in kv.chunk(2, dim=-1))
        if past is not None:
            keys = torch.cat((past.keys, keys), dim=2)
            values = torch.cat((past.values, values), dim=2)
            prefix = torch.cat((past.valid, prefix), dim=1)

        # The first visible SEP is already an answer query. Every active
        # position follows all valid keys, including in split prefill. In a
        # row with no question, the fallback attends exclusively to zeros.
        allowed = prefix | ~prefix.any(dim=1, keepdim=True)
        read = F.scaled_dot_product_attention(
            self._heads(q), keys, values, attn_mask=allowed[:, None, None, :]
        )
        read = read.transpose(1, 2).flatten(2) * gate.sigmoid()
        delta = self.out(read.masked_fill(~active.unsqueeze(-1), 0))
        return query + delta, keys, values, prefix
