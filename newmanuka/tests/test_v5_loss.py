"""Cold checks for bounded, differentiable response log probabilities."""

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.loss import sequence_logps
from manuka.v5.model import ManukaV5
from manuka.v5.parameters import configure_training
from manuka.v5.preference import PreferenceObjective
from manuka.v5.preferences import Preference

AMP_CASES = [
    ("cpu", torch.bfloat16),
    pytest.param(
        "cuda",
        torch.float16,
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
    ),
    pytest.param(
        "cuda",
        torch.bfloat16,
        marks=pytest.mark.skipif(
            not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="no CUDA BF16"
        ),
    ),
]


def _batch(device="cpu"):
    rng = torch.Generator(device=device).manual_seed(89)
    h = torch.randn(8, 11, generator=rng, device=device).T
    w = (torch.randn(8, 17, generator=rng, device=device) * 0.25).T
    y = torch.tensor([0, 7, 7, -100, 2, 16, 0, 5, 2, -100, 11], device=device)
    rows = torch.tensor([0, 1, 3, 2, 1, 4, 4, 0, 0, 4, 3], device=device)
    return h, w, y, rows


def _reference(h, w, y, rows):
    logits = F.linear(h, w).float()
    tokens = -F.cross_entropy(logits, y, reduction="none")
    return tokens.new_zeros(6).index_add_(0, rows, tokens)


@pytest.mark.parametrize("chunk_size", [0, 1, 4, 32])
@pytest.mark.parametrize("train_h,train_w", [(True, False), (False, True), (True, True)])
def test_gradient_with_mixed_row_signs_and_repeated_backward(chunk_size, train_h, train_w):
    h, w, y, rows = _batch()
    h.requires_grad_(train_h)
    w.requires_grad_(train_w)
    params = [p for p in (h, w) if p.requires_grad]
    actual = sequence_logps(h, w, y, rows, 6, chunk_size=chunk_size)
    expected = _reference(h, w, y, rows)
    torch.testing.assert_close(actual, expected)
    assert actual[2] == actual[5] == 0  # one ignored row and one missing row
    for f in (lambda a: (a[::2] - a[1::2]).sigmoid().sum(), lambda a: -0.31 * a.mean()):
        got = torch.autograd.grad(f(actual), params, retain_graph=True)
        ref = torch.autograd.grad(f(expected), params, retain_graph=True)
        torch.testing.assert_close(got, ref)
        if train_h:
            assert not got[0][y == -100].count_nonzero()


def test_tied_embedding_numerical_gradient():
    rng = torch.Generator().manual_seed(92)
    w = torch.randn(5, 3, dtype=torch.float64, generator=rng, requires_grad=True)
    ids = torch.tensor([0, 1, 1, 4])
    labels, rows = torch.tensor([3, 3, 0, 2]), torch.tensor([0, 0, 0, 1])

    def scores(table):
        return sequence_logps(F.embedding(ids, table), table, labels, rows, 2, chunk_size=2)

    assert torch.autograd.gradcheck(scores, (w,))


@pytest.mark.parametrize("count", [0, 3])
def test_empty_or_fully_masked_rows(count):
    h, w = torch.randn(count, 2, requires_grad=True), torch.randn(5, 2, requires_grad=True)
    y = torch.full((count,), -100)
    output = sequence_logps(h, w, y, torch.zeros_like(y), 2, chunk_size=1)
    output.sum().backward()
    assert output.count_nonzero() == h.grad.count_nonzero() == w.grad.count_nonzero() == 0


@pytest.mark.parametrize("frozen", [True, False])
@pytest.mark.parametrize("amp", [False, True])
def test_projection_and_saved_tensor_bounds(monkeypatch, frozen, amp):
    h, w, y, rows = _batch()
    h.requires_grad_()
    w.requires_grad_(not frozen)
    projected, saved = [], []
    linear = F.linear

    def track(x, weight):
        # A detached FP32 table would be cast twice during the first chunk.
        assert weight.dtype == (torch.bfloat16 if amp else torch.float32)
        projected.append(len(x))
        return linear(x, weight)

    def save(tensor):
        saved.append(tensor.shape)
        return tensor

    monkeypatch.setattr(F, "linear", track)
    with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            result = sequence_logps(h, w, y, rows, 6, chunk_size=4)
    assert all(len(shape) < 2 or shape[-1] != len(w) for shape in saved)
    result.sum().backward()
    assert projected == [4, 4, 3] * (1 if frozen else 2)


@pytest.mark.parametrize("device,dtype", AMP_CASES)
@pytest.mark.parametrize("frozen", [True, False])
def test_amp_and_subsequent_projection(device, dtype, frozen):
    h, w, y, rows = _batch(device)
    h.requires_grad_()
    w.requires_grad_(not frozen)
    params = (h,) if frozen else (h, w)
    with torch.autocast(device, dtype=dtype):
        actual = sequence_logps(h, w, y, rows, 6, chunk_size=4)
        expected = _reference(h, w, y, rows)
    torch.testing.assert_close(actual, expected)
    # A small derivative times a large loss scale must survive FP16 rounding.
    weights = actual.new_tensor([1, -2, 0, 3, -4, 0]) * 2.0**-29
    got = torch.autograd.grad((actual * weights).sum() * 65536, params)
    ref = torch.autograd.grad((expected * weights).sum() * 65536, params)
    for g, r in zip(got, ref, strict=True):
        assert g.isfinite().all() and r.count_nonzero()
        assert (g - r).norm() <= (0.015 if dtype == torch.bfloat16 else 0.003) * r.norm()


@pytest.mark.parametrize("device,dtype", AMP_CASES)
@pytest.mark.parametrize("mode", ["gates", "full"])
def test_amp_no_grad_scoring_then_tied_or_frozen_training(device, dtype, mode):
    specials = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
    pairs = [
        Preference((7, 8, 9), (10, 7, 7, 13), (14, 15)),
        Preference((16,), (12, 8), (9, 19, 18, 17, 9)),
    ]
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(42)
        model = ManukaV5(
            ModelConfig(64, 32, 3, 4, 2, max_len=12, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=specials,
            prompt_rank=8,
        ).to(device)
        model.loop_gates.fill_(0.12)
    configure_training(model, mode=mode)
    assert model.head.weight is model.tok_emb.weight
    params = (model.loop_gates, model.head.weight) if mode == "full" else (model.loop_gates,)

    def run(size):
        objective = PreferenceObjective(chunk_size=size)
        with torch.no_grad(), torch.autocast(device, dtype=dtype):
            scores = objective.scores(model, pairs, specials)
            assert all(not x.requires_grad and x.dtype == torch.float32 for x in scores)
        with torch.autocast(device, dtype=dtype):
            loss = objective(model, pairs, specials)
        return scores, torch.autograd.grad(loss * 1024, params)

    expected, ref = run(0)
    actual, got = run(3)
    torch.testing.assert_close(actual, expected)
    for g, r in zip(got, ref, strict=True):
        assert g.isfinite().all() and r.count_nonzero()
        assert (g - r).norm() <= (0.015 if dtype == torch.bfloat16 else 0.003) * r.norm()


def test_invalid_shapes_and_settings():
    h, w, y, rows = _batch()
    with pytest.raises(ValueError, match="rows"):
        sequence_logps(h, w, y, rows.int(), 6)
    with pytest.raises(ValueError, match="targets"):
        sequence_logps(h, w, y[1:], rows, 6)
    with pytest.raises(ValueError, match="weight"):
        sequence_logps(h, w.T, y, rows, 6)
    with pytest.raises(ValueError, match="chunk_size"):
        sequence_logps(h, w, y, rows, 6, chunk_size=-1)
    with pytest.raises(ValueError, match="n_rows"):
        sequence_logps(h, w, y, rows, -1)
