"""Small CUDA comparisons against ordinary autograd using synthetic token batches."""

import pytest
import torch
import torch.nn.functional as F

from manuka.v4.loss import linear_ce

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
BF16 = pytest.param(
    torch.bfloat16,
    marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="BF16 unavailable"
    ),
    id="bf16",
)
AMP = [BF16, pytest.param(torch.float16, id="fp16")]
PRECISIONS = [pytest.param(torch.float32, id="fp32"), *AMP]


def inputs():
    rng = torch.Generator(device="cuda").manual_seed(79)
    h = torch.randn(13, 16, generator=rng, device="cuda").requires_grad_()
    w = (torch.randn(32, 16, generator=rng, device="cuda") * 0.15).requires_grad_()
    y = torch.tensor([2, 7, 2, 3, -100, 9, 7, 2, 2, 8, 0, 31, -100], device="cuda")
    return h, w, y


def reference(h, w, y, weights=None):
    # Match the loss contract: only the projection runs in reduced precision.
    logits = F.linear(h, w).float()
    if weights is None:
        return F.cross_entropy(logits, y)
    return (F.cross_entropy(logits, y, reduction="none") * weights.detach()).sum()


def check_gradients(actual, expected, dtype):
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=1e-5)
        return
    # AMP rounds the native GEMM result and the chunked FP32 accumulator differently.
    tolerance = 0.012 if dtype == torch.bfloat16 else 0.002
    for grad, ref in zip(actual, expected, strict=True):
        assert torch.isfinite(grad).all()
        assert (grad - ref).norm() <= tolerance * ref.norm()


@pytest.mark.parametrize("dtype", PRECISIONS)
@pytest.mark.parametrize("chunk", [1, 4, 13, 16])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_loss_chunks_and_repeated_backward(dtype, chunk, weighted):
    h, w, y = inputs()
    weights = None
    if weighted:
        weights = torch.linspace(-0.25, 0.75, len(y), device="cuda", requires_grad=True)
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        actual = linear_ce(h, w, y, chunk_size=chunk, weights=weights)
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        expected = reference(h, w, y, weights)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    for multiplier in (1.0, -0.37, 0.0, 2.0):
        grads = torch.autograd.grad(actual * multiplier, (h, w), retain_graph=True)
        baseline = torch.autograd.grad(expected * multiplier, (h, w), retain_graph=True)
        check_gradients(grads, baseline, dtype)
        assert grads[0][y == -100].count_nonzero() == 0
    if weighted:
        assert torch.autograd.grad(actual, weights, allow_unused=True)[0] is None


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_cuda_tied_embedding_accumulates_both_gradient_paths(dtype):
    _, table, targets = inputs()
    ids = torch.arange(len(targets), device="cuda") % 4
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        actual = linear_ce(F.embedding(ids, table), table, targets, chunk_size=5)
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        expected = reference(F.embedding(ids, table), table, targets)
    torch.testing.assert_close(actual, expected)
    check_gradients(torch.autograd.grad(actual, table), torch.autograd.grad(expected, table), dtype)


@pytest.mark.parametrize("dtype", PRECISIONS)
@pytest.mark.parametrize("train_hidden", [False, True])
def test_cuda_frozen_projection_or_hidden(dtype, train_hidden):
    h, w, y = inputs()
    h.requires_grad_(train_hidden)
    w.requires_grad_(not train_hidden)
    active = h if train_hidden else w
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        actual = linear_ce(h, w, y, chunk_size=5)
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        expected = reference(h, w, y)
    check_gradients(torch.autograd.grad(actual, active), torch.autograd.grad(expected, active), dtype)


@pytest.mark.parametrize("dtype", PRECISIONS)
@pytest.mark.parametrize("weighted", [True, False])
def test_cuda_ignored_batch_matches_native_value_and_zero_derivatives(dtype, weighted):
    h, w, y = inputs()
    y.fill_(-100)
    weights = torch.ones_like(y, dtype=torch.float32) if weighted else None
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        actual = linear_ce(h, w, y, chunk_size=5, weights=weights)
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        expected = reference(h, w, y, weights)
    torch.testing.assert_close(actual, expected, equal_nan=True)
    actual.backward()
    assert h.grad.count_nonzero() == w.grad.count_nonzero() == 0


def test_fp16_uses_upstream_scale_before_rounding_small_derivatives():
    h, w, y = inputs()
    # These weights would round to zero if dlogits were stored in FP16 before scaling.
    weights = torch.full((len(y),), 2.0**-28, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        actual = linear_ce(h, w, y, chunk_size=4, weights=weights)
    with torch.autocast("cuda", dtype=torch.float16):
        expected = reference(h, w, y, weights)
    scale = 65536.0
    grads = torch.autograd.grad(actual * scale, (h, w))
    baseline = torch.autograd.grad(expected * scale, (h, w))
    assert all(g.count_nonzero() for g in baseline)
    check_gradients(grads, baseline, torch.float16)


@pytest.mark.parametrize("dtype", AMP)
def test_cuda_autocast_next_use_of_projection_remains_differentiable(dtype):
    h, w, y = inputs()
    with torch.autocast("cuda", dtype=dtype):
        linear_ce(h, w, y, chunk_size=5)
        # The custom forward runs with grad disabled. Its cached weight cast must
        # not detach a later use of the same parameter in this autocast region.
        other_loss = reference(h, w, y)
    dh, dw = torch.autograd.grad(other_loss, (h, w))
    assert dh.count_nonzero() and dw.count_nonzero()


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_cuda_precomputes_gradients_only_for_supported_precisions(dtype, monkeypatch):
    h, w, y = inputs()
    calls = []
    linear = F.linear

    def track(features, weight):
        calls.append(len(features))
        return linear(features, weight)

    monkeypatch.setattr(F, "linear", track)
    with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
        loss = linear_ce(h, w, y, chunk_size=5)
    assert calls == [5, 5, 3]
    loss.backward()
    # FP16 needs the upstream loss scale. Older PyTorch builds also recompute
    # BF16 when mixed-precision addmm into a float32 buffer is unavailable.
    recompute = dtype == torch.float16 or (
        dtype == torch.bfloat16 and not hasattr(torch.ops.aten.addmm, "dtype_out")
    )
    assert calls == [5, 5, 3] * (2 if recompute else 1)
