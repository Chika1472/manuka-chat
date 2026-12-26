"""GPTScratch. Keep parameter names compatible with both published checkpoints."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

KVPair = tuple[torch.Tensor, torch.Tensor]
KVCache = list[KVPair | None]


def _rope_angles(dim: int, max_len: int, theta: float, scale: float, scaling_type: str) -> torch.Tensor:
    if scale <= 0 or scaling_type not in {"linear", "ntk"}:
        raise ValueError("RoPE needs a positive scale and 'linear' or 'ntk' scaling")
    dim += dim % 2
    fractions = torch.arange(0, dim, 2, dtype=torch.float32) / dim
    inv_freq = 1.0 / (theta**fractions)
    positions = torch.arange(max_len, dtype=torch.float32)
    if scaling_type == "ntk":
        inv_freq = inv_freq / (scale**fractions)
    else:
        positions = positions / scale
    angles = torch.outer(positions, inv_freq)
    # cos(-a) == cos(a). Signing the sine in advance leaves only a pair swap at runtime.
    return torch.stack((-angles, angles), dim=-1).view(max_len, 1, dim)


class _AttentionContext(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    mask: torch.Tensor | None
    causal: bool


def _attention_context(
    freqs: torch.Tensor, mask: torch.Tensor | None, past_len: int, seq_len: int
) -> _AttentionContext:
    """Compute the rotary factors and optional padding mask once for all layers."""
    key_len = past_len + seq_len
    if key_len > len(freqs):
        raise ValueError("Cached context and new tokens exceed max_len")
    angles = freqs[past_len:key_len].float()
    if mask is None and (past_len == 0 or seq_len == 1):
        return _AttentionContext(angles.cos(), angles.sin(), None, past_len == 0)

    # With a multi-token continuation the causal diagonal is offset by the cache length.
    allowed = torch.ones(seq_len, key_len, device=freqs.device, dtype=torch.bool).tril_(past_len)
    if mask is not None:
        if mask.ndim != 2 or mask.size(1) < key_len:
            raise ValueError("attention_mask must cover all cached and new tokens")
        allowed = allowed & mask[:, None, None, -key_len:].bool()
    return _AttentionContext(angles.cos(), angles.sin(), allowed, False)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dim = x.size(-1)
    if dim % 2:
        x = F.pad(x, (0, 1))
    swapped = x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
    rotated = x * cos + swapped * sin
    return rotated[..., :dim] if dim % 2 else rotated


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.native_inference = False
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Published checkpoints retain the original reduction order during inference.
        if (self.training or self.native_inference) and x.is_cuda and hasattr(F, "rms_norm"):
            return F.rms_norm(x, self.weight.shape, self.weight.to(dtype=x.dtype), self.eps)
        x_float = x.float()
        normed = x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        n_kv_heads: int | None = None,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.head_dim = d_model // n_heads
        self.kv_repeat = n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.kv_repeat == 1:
            return x
        return x.repeat_interleave(self.kv_repeat, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        context: _AttentionContext,
        past_kv: KVPair | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVPair | None]:
        batch_size, seq_len, channels = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Normalize contiguous heads before transposing to the SDPA layout.
        cos, sin = context.cos.to(q.dtype), context.sin.to(q.dtype)
        q = _rotate(self.q_norm(q), cos, sin).transpose(1, 2)
        k = _rotate(self.k_norm(k), cos, sin).transpose(1, 2)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=-2)
            v = torch.cat((past_kv[1], v), dim=-2)
        present = (k, v) if use_cache else None

        y = F.scaled_dot_product_attention(
            q,
            self._repeat_kv(k),
            self._repeat_kv(v),
            attn_mask=context.mask,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            is_causal=context.causal,
        )
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        y = self.resid_drop(self.out_proj(y))
        return y, present


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 8 / 3,
        dropout: float = 0.1,
        n_kv_heads: int | None = None,
        qk_norm: bool = True,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(mlp_ratio * d_model)
        hidden_dim = 256 * math.ceil(hidden_dim / 256)
        self.ln1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model,
            n_heads,
            dropout,
            n_kv_heads=n_kv_heads,
            qk_norm=qk_norm,
        )
        self.ln2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim, dropout)
        self.attn_res_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        self.mlp_res_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(
        self,
        x: torch.Tensor,
        context: _AttentionContext,
        past_kv: KVPair | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVPair | None]:
        attn_out, present = self.attn(
            self.ln1(x),
            context,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + self.attn_res_scale * attn_out
        x = x + self.mlp_res_scale * self.mlp(self.ln2(x))
        return x, present


class GPTScratch(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int | None,
        max_len: int,
        dropout: float,
        qk_norm: bool,
        residual_scale: float,
        rope_theta: float,
        rope_scale: float,
        rope_scaling_type: str,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.n_layers = n_layers
        self.gradient_checkpointing = gradient_checkpointing
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_norm = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    n_heads,
                    mlp_ratio=8 / 3,
                    dropout=dropout,
                    n_kv_heads=n_kv_heads,
                    qk_norm=qk_norm,
                    residual_scale=residual_scale,
                )
                for _ in range(n_layers)
            ]
        )
        angles = _rope_angles(d_model // n_heads, max_len, rope_theta, rope_scale, rope_scaling_type)
        self.register_buffer("rope_freqs", angles, persistent=False)
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init)
        self._scale_residual_projections()
        self.head.weight = self.tok_emb.weight

    def _init(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self) -> None:
        scale = 0.02 / math.sqrt(2 * self.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=scale)
            nn.init.normal_(block.mlp.w3.weight, mean=0.0, std=scale)

    def _run_block(self, block, h, context, layer_past, use_cache):
        if self.gradient_checkpointing and self.training and not use_cache:
            return checkpoint.checkpoint(block, h, context, layer_past, False, use_reentrant=False)
        return block(h, context, layer_past, use_cache)

    def forward_features(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
        *,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, KVCache | None]:
        """Optionally gather supervised tokens before the position-wise final norm."""
        if past_kv is None:
            x = x[:, -self.max_len :]
            past_kv = [None] * len(self.blocks)
        first = past_kv[0] if past_kv else None
        past_len = 0 if first is None else first[0].size(-2)
        context = _attention_context(self.rope_freqs, attention_mask, past_len, x.size(1))
        h = self.drop(self.emb_norm(self.tok_emb(x)))
        presents: KVCache | None = [] if use_cache else None
        for block, layer_past in zip(self.blocks, past_kv, strict=True):
            h, present = self._run_block(block, h, context, layer_past, use_cache)
            if presents is not None:
                presents.append(present)

        if positions is not None:
            h = h.flatten(0, 1).index_select(0, positions)
        return self.ln_f(h), presents

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        h, presents = self.forward_features(x, attention_mask, past_kv, use_cache)
        logits = self.head(h)
        if presents is not None:
            return logits, presents
        return logits
