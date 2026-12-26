"""Packed inference with one complex RoPE phase table per decoder call."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from ..model import CausalSelfAttention, GPTScratch, KVPair, _AttentionContext, _rotate
from ..v4.kernels import _PackedAttention as _V4Attention
from ..v4.kernels import _PackedSwiGLU as _V4SwiGLU


class _RotaryContext(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    mask: torch.Tensor | None
    causal: bool
    phase: torch.Tensor


def packed_context(context: _AttentionContext) -> _RotaryContext | _AttentionContext:
    """Share the same phase across all physical blocks and their loop passes."""
    if context.cos.device.type not in ("cpu", "cuda") or context.cos.dtype != torch.float32:
        return context
    # _rope_angles stores (-theta, +theta) at each adjacent pair of channels.
    phase = torch.complex(context.cos[..., ::2], context.sin[..., 1::2])
    return _RotaryContext(*context, phase)


def _prepare_backward(module, *weights):
    # Rebind stale aliases before autograd saves any weight. Otherwise a
    # no-grad validation call between forward and backward could repack
    # converted/reassigned weights and invalidate the outstanding graph.
    if module._parts is None or not all(w.is_set_to(p) for w, p in zip(weights, module._parts)):
        module._pack(weights)


class _PackedSwiGLU(_V4SwiGLU):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            _prepare_backward(self, self.w1.weight, self.w2.weight)
        return super().forward(x)


class _PackedAttention(_V4Attention):
    def __init__(self, source: CausalSelfAttention):
        super().__init__(source)
        if self.kv_repeat == 1 and not isinstance(self.q_norm, nn.Identity):
            self._pack_scales(self.q_norm.weight, self.k_norm.weight)

    @torch.inference_mode()
    def _pack_scales(self, q, k):
        if q.dtype != k.dtype or q.is_set_to(k):
            # A separately converted or intentionally tied pair cannot use
            # the same two independent rows. Let v4 expand it at run time.
            self._scales = self._q_scale = self._k_scale = None
            return
        # MHA can broadcast [Q/K, 1, width] across all heads. Alias the two
        # original Parameters so optimizer steps update the packed scales too.
        self._scales = torch.stack((q, k)).unsqueeze(1)
        self._q_scale, self._k_scale = self._scales[:, 0].unbind()
        q.set_(self._q_scale)
        k.set_(self._k_scale)

    def _apply(self, fn, recurse=True):
        self._scales = self._q_scale = self._k_scale = None
        return super()._apply(fn, recurse=recurse)

    def _live_scales(self):
        if self.kv_repeat != 1 or isinstance(self.q_norm, nn.Identity):
            return None
        q, k = self.q_norm.weight, self.k_norm.weight
        if self._scales is None or not q.is_set_to(self._q_scale) or not k.is_set_to(self._k_scale):
            self._pack_scales(q, k)
        return self._scales

    def _normalize_qk(self, qk: torch.Tensor) -> torch.Tensor:
        scales = self._live_scales()
        if scales is None:
            return super()._normalize_qk(qk)
        eps = self.q_norm.eps
        if qk.is_cuda and self.q_norm.native_inference and hasattr(F, "rms_norm"):
            normed = F.rms_norm(qk, (self.head_dim,), eps=eps)
        else:
            x = qk.float()
            normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(qk.dtype)
        normed.view(*qk.shape[:2], 2, self.n_heads, self.head_dim).mul_(scales.to(qk.dtype))
        return normed

    def forward(
        self,
        x: torch.Tensor,
        context: _RotaryContext | _AttentionContext,
        past_kv: KVPair | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVPair | None]:
        if torch.is_grad_enabled():
            _prepare_backward(self, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
            self._live_scales()
            return super().forward(x, context, past_kv, use_cache)
        # The retrieval encoder can also call blocks with a plain v4 context.
        if self.training or not isinstance(context, _RotaryContext):
            return super().forward(x, context, past_kv, use_cache)

        qkv = self._project(x, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
        heads = qkv.view(*x.shape[:2], self.n_heads + 2 * self.n_kv_heads, self.head_dim)
        qk, v = heads.split((self.n_heads + self.n_kv_heads, self.n_kv_heads), dim=2)
        qk = self._normalize_qk(qk)
        if qk.dtype == torch.float32 and self.head_dim % 2 == 0:
            # Q/K occupy fresh projection or normalization storage. Rotate pairs
            # in place with one multiply, without copying or flipping any heads.
            torch.view_as_complex(qk.unflatten(-1, (-1, 2))).mul_(context.phase)
        else:
            # Autocast can change the projection dtype independently of x.
            qk = _rotate(qk, context.cos.to(qk.dtype), context.sin.to(qk.dtype))
        q, k = qk.transpose(1, 2).split((self.n_heads, self.n_kv_heads), dim=1)
        v = v.transpose(1, 2)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=-2)
            v = torch.cat((past_kv[1], v), dim=-2)
        elif use_cache:
            # A compact cache must not retain the full projection or queries.
            k, v = torch.stack((k, v)).unbind()
        y = F.scaled_dot_product_attention(
            q, self._repeat_kv(k), self._repeat_kv(v), attn_mask=context.mask, is_causal=context.causal
        )
        return self.out_proj(y.transpose(1, 2).reshape_as(x)), (k, v) if use_cache else None


def pack_inference(model: GPTScratch) -> None:
    """Pack before building any training graph, retaining the original parameters."""
    for block in model.blocks:
        if not isinstance(block.attn, _PackedAttention):
            block.attn = _PackedAttention(block.attn)
        if not isinstance(block.mlp, _PackedSwiGLU):
            block.mlp = _PackedSwiGLU(block.mlp)
    model._packed_rotary = all(block.attn.head_dim % 2 == 0 for block in model.blocks)
    model._packed_roles = True
