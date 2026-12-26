"""Pack decoder projections once while retaining the original checkpoint parameters."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..model import CausalSelfAttention, GPTScratch, KVPair, SwiGLU, _AttentionContext, _rotate


class _PackedProjections:
    """Reuse the decoder's modules and point their weights into a common allocation."""

    def __init__(self, source: nn.Module, *weights: nn.Parameter):
        # Adopt the existing submodules without initializing a second decoder.
        nn.Module.__init__(self)
        for name, child in source.named_children():
            self.add_module(name, child)
        self.training = source.training
        self._pack(weights)

    @torch.inference_mode()
    def _pack(self, weights):
        self._weight = torch.cat(weights)
        self._parts = self._weight.split([w.size(0) for w in weights])
        # Keep Parameter identities, optimizer references and in-place updates intact.
        for weight, part in zip(weights, self._parts, strict=True):
            weight.set_(part)

    def _apply(self, fn, recurse=True):
        # Release the shared allocation on device/dtype changes. Repack on first use.
        self._weight = self._parts = None
        return super()._apply(fn, recurse=recurse)

    def _project(self, x, *weights):
        # load_state_dict(assign=True) and replacing a Parameter can break aliasing.
        if self._parts is None or not all(w.is_set_to(v) for w, v in zip(weights, self._parts)):
            self._pack(weights)
        return F.linear(x, self._weight)


class _PackedAttention(_PackedProjections, CausalSelfAttention):
    def __init__(self, source: CausalSelfAttention):
        super().__init__(source, source.q_proj.weight, source.k_proj.weight, source.v_proj.weight)
        self.n_heads, self.n_kv_heads = source.n_heads, source.n_kv_heads
        self.head_dim, self.kv_repeat = source.head_dim, source.kv_repeat

    def _normalize_qk(self, qk: torch.Tensor) -> torch.Tensor:
        if isinstance(self.q_norm, nn.Identity):
            return qk
        # Each head uses the same RMS reduction but Q and K learn separate scales.
        eps = self.q_norm.eps
        if qk.is_cuda and self.q_norm.native_inference and hasattr(F, "rms_norm"):
            normed = F.rms_norm(qk, (self.head_dim,), eps=eps)
        else:
            x = qk.float()
            normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(qk.dtype)
        scales = torch.cat(
            (
                self.q_norm.weight.expand(self.n_heads, -1),
                self.k_norm.weight.expand(self.n_kv_heads, -1),
            )
        )
        return normed.mul_(scales.to(qk.dtype))

    def forward(
        self,
        x: torch.Tensor,
        context: _AttentionContext,
        past_kv: KVPair | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVPair | None]:
        if self.training or torch.is_grad_enabled():
            return super().forward(x, context, past_kv, use_cache)

        qkv = self._project(x, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
        heads = qkv.view(*x.shape[:2], self.n_heads + 2 * self.n_kv_heads, self.head_dim)
        qk, v = heads.split((self.n_heads + self.n_kv_heads, self.n_kv_heads), dim=2)
        qk = _rotate(self._normalize_qk(qk), context.cos.to(qk.dtype), context.sin.to(qk.dtype))
        q, k = qk.transpose(1, 2).split((self.n_heads, self.n_kv_heads), dim=1)
        v = v.transpose(1, 2)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=-2)
            v = torch.cat((past_kv[1], v), dim=-2)
        elif use_cache:
            # Avoid keeping the entire QKV projection and rotated queries in the cache.
            k, v = torch.stack((k, v)).unbind()

        y = F.scaled_dot_product_attention(
            q, self._repeat_kv(k), self._repeat_kv(v), attn_mask=context.mask, is_causal=context.causal
        )
        y = y.transpose(1, 2).reshape_as(x)
        return self.out_proj(y), (k, v) if use_cache else None


class _PackedSwiGLU(_PackedProjections, SwiGLU):
    def __init__(self, source: SwiGLU):
        super().__init__(source, source.w1.weight, source.w2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            return super().forward(x)
        gate, up = self._project(x, self.w1.weight, self.w2.weight).chunk(2, dim=-1)
        return self.w3(F.silu(gate).mul_(up))


def pack_inference(model: GPTScratch) -> None:
    """Enable one QKV and one gate/up projection per layer during no-grad evaluation."""
    for block in model.blocks:
        if not isinstance(block.attn, _PackedAttention):
            block.attn = _PackedAttention(block.attn)
        if not isinstance(block.mlp, _PackedSwiGLU):
            block.mlp = _PackedSwiGLU(block.mlp)
