"""Bounded vocabulary projection for per-response preference scores."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.function import once_differentiable

from ..v4.loss import _projection_dtype


def _subtract_target(probs, labels):
    # p - one_hot(y), reusing the [chunk, vocab] probability storage.
    probs.scatter_(1, labels, probs.gather(1, labels).sub_(1))


class _TokenLogps(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_size):
        ctx.chunk_size = chunk_size
        acc = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        scores = hidden.new_empty(len(hidden), dtype=acc)
        ignored = targets.eq(-100)
        labels = targets.masked_fill(ignored, 0)[:, None]
        # A detached projection keeps this no-grad operation out of the
        # autocast weight cache when the embedding table is tied to the head.
        projection = weight.detach()
        if hidden.is_cuda and torch.is_autocast_enabled():
            projection = projection.to(_projection_dtype(hidden))
        elif hidden.device.type == "cpu" and hidden.dtype != torch.float64 and weight.dtype == torch.float32:
            # Cast once for both the first GEMM and later use. Detached weights
            # are deliberately ineligible for autocast's parameter cache.
            if hasattr(torch, "get_autocast_dtype"):
                if torch.is_autocast_enabled("cpu"):
                    projection = projection.to(torch.get_autocast_dtype("cpu"))
            elif torch.is_autocast_cpu_enabled():  # PyTorch 2.2 and 2.3
                projection = projection.to(torch.get_autocast_cpu_dtype())
        dh = None
        for start in range(0, len(hidden), chunk_size):
            part = slice(start, start + chunk_size)
            logp = F.linear(hidden[part].detach(), projection)
            if start == 0:
                ctx.dtype = logp.dtype
                projection = projection.to(ctx.dtype)
                # With a frozen head each token has an independent hidden
                # gradient. Delay only the scalar per-token multiplier until
                # the pairwise loss supplies it. FP16 needs loss scaling first.
                if ctx.needs_input_grad[:2] == (True, False) and ctx.dtype != torch.float16:
                    dh = torch.empty_like(hidden)
            logp = logp.to(acc)
            torch.log_softmax(logp, dim=1, out=logp)
            scores[part] = logp.gather(1, labels[part]).flatten()
            if dh is not None:
                _subtract_target(logp.exp_(), labels[part])
                dh[part] = logp.to(ctx.dtype) @ projection
            del logp

        ctx.frozen_fast_path = dh is not None
        if dh is not None:
            ctx.save_for_backward(dh.masked_fill_(ignored[:, None], 0))
        else:
            ctx.save_for_backward(hidden, weight, targets)
        return scores.masked_fill_(ignored, 0)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        if ctx.frozen_fast_path:
            (dh,) = ctx.saved_tensors
            return dh * -upstream[:, None], None, None, None

        hidden, weight, targets = ctx.saved_tensors
        dh = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight, dtype=upstream.dtype) if ctx.needs_input_grad[1] else None
        ignored = targets.eq(-100)
        labels = targets.masked_fill(ignored, 0)[:, None]
        scale = -upstream.masked_fill(ignored, 0)
        # Different rows can have opposite upstream gradients. Recompute
        # logits in forward precision and accumulate one shared weight VJP.
        with torch.autocast(hidden.device.type, enabled=False):
            projection = weight.to(ctx.dtype)
            # Recent CUDA builds accept half-precision GEMM operands while
            # keeping the trainable tied table's gradient accumulator in FP32.
            mixed = (
                hidden.is_cuda
                and ctx.dtype in (torch.bfloat16, torch.float16)
                and hasattr(torch.ops.aten.addmm, "dtype_out")
            )
            for start in range(0, len(hidden), ctx.chunk_size):
                part = slice(start, start + ctx.chunk_size)
                x = hidden[part].to(ctx.dtype)
                grad = F.linear(x, projection).to(upstream.dtype)
                torch.softmax(grad, dim=1, out=grad)
                _subtract_target(grad, labels[part])
                grad.mul_(scale[part, None])
                if mixed:
                    grad = grad.to(ctx.dtype)
                if dw is not None:
                    beta = 0 if start == 0 else 1
                    if mixed:
                        torch.addmm(dw, grad.T, x, beta=beta, out_dtype=dw.dtype, out=dw)
                    else:
                        dw.addmm_(grad.T, x.to(dw.dtype), beta=beta)
                if dh is not None:
                    dh[part] = grad.to(ctx.dtype) @ projection
                del grad
        return dh, dw, None, None


def sequence_logps(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    rows: Tensor,
    n_rows: int,
    *,
    chunk_size: int = 256,
) -> Tensor:
    """Sum target log probabilities for each zero-based response row.

    Tokens need not be sorted. Ignored targets (-100) and empty rows contribute
    zero. Accumulation is FP32 (FP64 for double inputs). Positive chunks bound
    the number of projected tokens and support first-order gradients. Use zero
    for a dense PyTorch reference.
    """
    if type(chunk_size) is not int or chunk_size < 0:
        raise ValueError("chunk_size must be a non-negative integer")
    if type(n_rows) is not int or n_rows < 0:
        raise ValueError("n_rows must be a non-negative integer")
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.size(1) != weight.size(1) or not weight.numel():
        raise ValueError("Expected hidden [tokens, D] and non-empty weight [vocab, D]")
    if not hidden.is_floating_point() or not weight.is_floating_point():
        raise ValueError("Expected floating-point hidden states and weight")
    for name, ids in (("targets", targets), ("rows", rows)):
        if ids.shape != (len(hidden),) or ids.dtype != torch.long:
            raise ValueError(f"Expected int64 {name} with one entry per token")
    if any(x.device != hidden.device for x in (weight, targets, rows)):
        raise ValueError("All sequence score inputs must share a device")

    if not chunk_size or not len(hidden):
        logits = F.linear(hidden, weight)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        values = -F.cross_entropy(logits, targets, reduction="none")
    else:
        if not torch.is_grad_enabled():
            hidden, weight = hidden.detach(), weight.detach()
        values = _TokenLogps.apply(hidden, weight, targets, chunk_size)
    return values.new_zeros(n_rows).index_add_(0, rows, values)
