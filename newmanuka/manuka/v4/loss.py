"""Exact token cross entropy with bounded projection workspace."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.function import once_differentiable


def _projection_dtype(hidden: Tensor) -> torch.dtype:
    if hidden.dtype == torch.float64 or not torch.is_autocast_enabled():
        return hidden.dtype
    if hasattr(torch, "get_autocast_dtype"):
        return torch.get_autocast_dtype("cuda")
    return torch.get_autocast_gpu_dtype()


class _CudaLinearCE(torch.autograd.Function):
    """Compute first derivatives while each log-softmax block is still resident."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, weights, chunk_size):
        # FP16 gradients need the loss scale from backward. Use this path only
        # for FP32/BF16, where the unscaled derivatives have sufficient range.
        dh = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        dtype = _projection_dtype(hidden)
        # Never let a no-grad forward populate AMP's cache for a tied leaf.
        projection = weight.detach().to(dtype)
        features = hidden.detach().to(dtype)
        valid = targets.ne(-100)
        if weights is None:
            count = valid.sum()
            scale = valid.float() / count.clamp_min(1)
        else:
            scale = torch.where(valid, weights, 0.0)
        labels = targets.masked_fill(~valid, 0).unsqueeze(1)
        total = 0
        for start in range(0, len(targets), chunk_size):
            part = slice(start, start + chunk_size)
            logits = F.linear(features[part], projection)
            logp = logits.float()
            del logits
            torch.log_softmax(logp, dim=1, out=logp)
            index = labels[part]
            total = total - (logp.gather(1, index).flatten() * scale[part]).sum()
            # dL/dz uses the very same probabilities. No second vocabulary GEMM.
            grad = logp.exp_()
            grad.scatter_(1, index, grad.gather(1, index).sub_(1))
            grad.mul_(scale[part, None])
            with torch.autocast("cuda", enabled=False):
                g = grad.to(dtype)
                if dw is not None:
                    x = features[part]
                    beta = 0 if start == 0 else 1
                    if dtype == torch.float32:
                        dw.addmm_(g.T, x, beta=beta)
                    else:
                        torch.addmm(dw, g.T, x, beta=beta, out_dtype=torch.float32, out=dw)
                if dh is not None:
                    dh[part] = g @ projection
                del g, grad, logp
        ctx.save_for_backward(dh, dw)
        return total if weights is not None else total.masked_fill(count == 0, float("nan"))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        dh, dw = ctx.saved_tensors
        return (
            None if dh is None else dh * grad_output,
            None if dw is None else dw * grad_output,
            None,
            None,
            None,
        )


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, weights, chunk_size):
        ctx.chunk_size = chunk_size
        ctx.acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        projection = weight.detach()
        if hidden.is_cuda:
            projection = projection.to(_projection_dtype(hidden))
        total = 0
        for start in range(0, len(targets), chunk_size):
            part = slice(start, start + chunk_size)
            # Let autocast select the projection dtype, then reuse the score buffer.
            logits = F.linear(hidden[part].detach(), projection)
            ctx.proj_dtype = logits.dtype
            logits = logits.to(ctx.acc_dtype)
            torch.log_softmax(logits, dim=1, out=logits)
            if weights is None:
                total = total + F.nll_loss(logits, targets[part], reduction="sum")
            else:
                losses = F.nll_loss(logits, targets[part], reduction="none")
                total = total + (losses * weights[part]).sum()
            del logits

        count = targets.ne(-100).sum() if weights is None else None
        ctx.save_for_backward(hidden, weight, targets, weights, count)
        return total / count if count is not None else total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        hidden, weight, targets, weights, count = ctx.saved_tensors
        dh = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight, dtype=ctx.acc_dtype) if ctx.needs_input_grad[1] else None

        # Backward can run outside the forward's autocast context. Recompute at the
        # original projection precision, with one FP32 (or FP64) gradient accumulator.
        with torch.autocast(hidden.device.type, enabled=False):
            projection = weight.to(ctx.proj_dtype)
            valid = targets.ne(-100)
            scale = (
                grad_output / count.clamp_min(1)
                if weights is None
                else grad_output * weights.to(grad_output.dtype)
            )
            scale = torch.where(valid, scale, 0).to(ctx.acc_dtype)
            labels = targets.clamp_min(0).unsqueeze(1)
            for start in range(0, len(targets), ctx.chunk_size):
                part = slice(start, start + ctx.chunk_size)
                x = hidden[part].to(ctx.proj_dtype)
                gradient = F.linear(x, projection).to(ctx.acc_dtype)
                torch.softmax(gradient, dim=1, out=gradient)
                # dCE/dlogits = p - one_hot(target), without a dense one-hot buffer.
                index = labels[part]
                gradient.scatter_(1, index, gradient.gather(1, index).sub_(1))
                gradient.mul_(scale[part, None])
                if dw is not None:
                    dw.addmm_(gradient.T, x.to(ctx.acc_dtype))
                if dh is not None:
                    gradient = gradient.to(ctx.proj_dtype)
                    if dh.dtype == ctx.proj_dtype:
                        torch.mm(gradient, projection, out=dh[part])
                    else:
                        dh[part] = gradient @ projection
                del gradient

        return dh, dw, None, None, None


def linear_ce(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    chunk_size: int = 1024,
    weights: Tensor | None = None,
) -> Tensor:
    """Mean next-token loss, or the sum of losses times detached per-token weights.

    The last hidden dimension projects against the rows of weight. Targets of -100
    are ignored. Set chunk_size=0 to use ordinary PyTorch autograd and full logits.
    """
    if type(chunk_size) is not int or chunk_size < 0:
        raise ValueError("chunk_size must be a non-negative integer")
    if hidden.ndim < 1 or weight.ndim != 2 or hidden.shape[-1] != weight.size(1):
        raise ValueError("Expected hidden [..., D] and weight [vocab, D]")
    if targets.shape != hidden.shape[:-1] or targets.dtype != torch.long:
        raise ValueError("Expected one int64 target per hidden vector")
    if weights is not None:
        if weights.shape != targets.shape:
            raise ValueError("Expected one weight per target")
        weights = weights.detach().reshape(-1)

    hidden = hidden.reshape(-1, hidden.size(-1))
    targets = targets.reshape(-1)
    if chunk_size == 0 or not targets.numel():
        logits = F.linear(hidden, weight)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        if weights is None:
            return F.cross_entropy(logits, targets)
        return (F.cross_entropy(logits, targets, reduction="none") * weights).sum()
    if hidden.is_cuda and torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        dtype = _projection_dtype(hidden)
        # Mixed-input addmm with FP32 output is unavailable in older PyTorch.
        if dtype == torch.float32 or (
            dtype == torch.bfloat16 and hasattr(torch.ops.aten.addmm, "dtype_out")
        ):
            return _CudaLinearCE.apply(hidden, weight, targets, weights, chunk_size)
    return _LinearCE.apply(hidden, weight, targets, weights, chunk_size)
