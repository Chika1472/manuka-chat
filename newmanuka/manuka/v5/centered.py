"""Question attention that suppresses the value component shared by all tokens."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .reading import QuestionReader, ReadCache


def _head_rms(x: torch.Tensor) -> torch.Tensor:
    """Scale each projected head independently, including zero and width-one heads."""
    y = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


class CenteredReader(QuestionReader):
    """Keep the original reader weights and cache raw K/V across split questions."""

    def forward(self, query, source, prefix, active, past: ReadCache | None):
        # SEP is the first active query. Once it appears, even an accidentally
        # marked later token must not alter the question mean for an earlier read.
        before_answer = ~active if active.size(1) == 1 else active.cumsum(1, dtype=torch.int32).eq(0)
        prefix = prefix & before_answer
        if past is not None:
            prefix &= ~past.responding

        q, gate = self.query_gate(self.query_norm(query)).chunk(2, dim=-1)
        kv = self.kv(self.source_norm(source)).masked_fill(~prefix.unsqueeze(-1), 0)
        keys, values = (self._heads(t) for t in kv.chunk(2, dim=-1))
        if past is not None:
            keys = torch.cat((past.keys, keys), dim=2)
            values = torch.cat((past.values, values), dim=2)
            prefix = torch.cat((past.valid, prefix), dim=1)

        # The bias-free value projection commutes with centering. Zeroed padding
        # contributes nothing to the sum. A singleton retains its entire value.
        count = prefix.sum(dim=1, keepdim=True)
        size = count[:, None, :, None]
        dtype = torch.float32 if values.dtype in (torch.float16, torch.bfloat16) else values.dtype
        mean = values.sum(dim=2, keepdim=True, dtype=dtype) / size.clamp_min(1)
        # Subtract before rounding back to the projected dtype. For nearby
        # bfloat16 values the mean may lie halfway between representable points.
        centered = (values - mean.masked_fill(size < 2, 0)).to(values.dtype)
        allowed = prefix | count.eq(0)
        read = F.scaled_dot_product_attention(
            _head_rms(self._heads(q)), _head_rms(keys), centered, attn_mask=allowed[:, None, None, :]
        )
        read = read.transpose(1, 2).flatten(2) * gate.sigmoid()
        delta = self.out(read.masked_fill(~active.unsqueeze(-1), 0))
        return query + delta, keys, values, prefix
