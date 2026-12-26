"""Check the recomputed projection against native PyTorch on CPU."""

import pytest
import torch
import torch.nn.functional as F

from manuka.v4.loss import linear_ce


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("chunk_size", [0, 1, 5, 32])
@pytest.mark.parametrize("weighted", [False, True])
def test_values_and_gradients(dtype, chunk_size, weighted):
    torch.manual_seed(17)
    # Noncontiguous inputs, repeated targets, and a mixture of ignored and active positions.
    h = torch.randn(4, 3, 7, dtype=dtype).transpose(0, 1).requires_grad_()
    w = torch.randn(7, 13, dtype=dtype).T.requires_grad_()
    y = torch.tensor([[3, 3, 0, 12], [3, -100, 8, 5], [5, 3, 6, -100]])
    weights = torch.rand(y.shape, dtype=dtype, requires_grad=True) if weighted else None
    logits = F.linear(h, w).flatten(0, 1)
    expected = F.cross_entropy(logits, y.flatten(), reduction="none" if weighted else "mean")
    if weighted:
        expected = (expected * weights.detach().flatten()).sum()
    actual = linear_ce(h, w, y, chunk_size=chunk_size, weights=weights)
    torch.testing.assert_close(actual, expected)
    expected_grads = torch.autograd.grad(-0.37 * expected, (h, w))
    (-0.37 * actual).backward()
    torch.testing.assert_close((h.grad, w.grad), expected_grads)
    if weighted:
        assert weights.grad is None


def test_gradcheck_and_shared_embedding_gradient():
    torch.manual_seed(11)
    table = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([1, 1, 3, 1, 4])
    y = torch.tensor([3, 1, 1, 2, 2])

    def loss(w):
        return linear_ce(F.embedding(ids, w), w, y, chunk_size=2)

    assert torch.autograd.gradcheck(loss, (table,))
    expected = F.cross_entropy(F.linear(F.embedding(ids, table), table), y)
    torch.testing.assert_close(
        torch.autograd.grad(loss(table), table), torch.autograd.grad(expected, table)
    )


@pytest.mark.parametrize("train_hidden", [True, False])
def test_frozen_input_and_large_logits(train_hidden):
    # A power-of-two divisor isolates softmax stability from matmul cancellation at 1e5.
    h = torch.tensor([[1.0, 1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], requires_grad=train_hidden)
    w = torch.tensor([[1e5, 1e5], [-1e5, 1e5], [1e5, -1e5]], requires_grad=not train_hidden)
    y = torch.tensor([1, 0, 0, 2])
    active = h if train_hidden else w
    loss = linear_ce(h, w, y, chunk_size=2)
    reference = F.cross_entropy(F.linear(h, w), y)
    assert loss.isfinite()
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(torch.autograd.grad(loss, active), torch.autograd.grad(reference, active))


@pytest.mark.parametrize("count", [0, 5])
@pytest.mark.parametrize("weighted", [True, False])
def test_no_active_tokens_matches_native_reduction(count, weighted):
    h = torch.randn(count, 3, requires_grad=True)
    w = torch.randn(7, 3, requires_grad=True)
    y = torch.full((count,), -100)
    weights = torch.ones(count) if weighted else None
    loss = linear_ce(h, w, y, chunk_size=2, weights=weights)
    assert loss.item() == 0 if weighted else loss.isnan()
    loss.backward()
    assert h.grad.count_nonzero() == w.grad.count_nonzero() == 0


def test_cpu_autocast_recomputes_projection_at_forward_precision():
    torch.manual_seed(28)
    h = torch.randn(11, 8, requires_grad=True)
    w = torch.randn(13, 8, requires_grad=True)
    y = torch.arange(11) % 4
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = F.cross_entropy(F.linear(h, w), y)
        actual = linear_ce(h, w, y, chunk_size=3)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    # The weight gradient accumulates in FP32 instead of rounding every chunk.
    torch.testing.assert_close(
        torch.autograd.grad(actual, (h, w)),
        torch.autograd.grad(expected, (h, w)),
        atol=0.002,
        rtol=0.01,
    )


def test_workspace_recomputes_bounded_chunks_into_one_weight_gradient(monkeypatch):
    h = torch.randn(11, 8, requires_grad=True)
    w = torch.randn(23, 8, requires_grad=True)
    y = torch.arange(11)
    projected, buffers, saved = [], [], []
    linear, addmm = F.linear, torch.Tensor.addmm_

    def track_projection(x, weight):
        projected.append(len(x))
        return linear(x, weight)

    def track_gradient(buffer, *args, **kwargs):
        buffers.append(buffer.data_ptr())
        return addmm(buffer, *args, **kwargs)

    def track_saved(tensor):
        saved.append(tensor.shape)
        return tensor

    monkeypatch.setattr(F, "linear", track_projection)
    monkeypatch.setattr(torch.Tensor, "addmm_", track_gradient)
    with torch.autograd.graph.saved_tensors_hooks(track_saved, lambda x: x):
        loss = linear_ce(h, w, y, chunk_size=4)
    assert projected == [4, 4, 3]
    assert all(len(shape) < 2 or shape[-1] != len(w) for shape in saved)
    loss.backward()
    assert projected == [4, 4, 3] * 2
    assert len(buffers) == 3 and len(set(buffers)) == 1


def test_shape_and_chunk_errors_are_explicit():
    h, w, y = torch.randn(5, 3), torch.randn(8, 3), torch.arange(5)
    with pytest.raises(ValueError, match="chunk_size"):
        linear_ce(h, w, y, chunk_size=-1)
    with pytest.raises(ValueError, match="target"):
        linear_ce(h, w, y[:-1])
    with pytest.raises(ValueError, match="weight"):
        linear_ce(h, w, y, weights=torch.ones(5, 1))
