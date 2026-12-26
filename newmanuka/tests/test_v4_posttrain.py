"""CPU checks for training only the shared retrieval adapter."""

import copy
import json

import pytest
import torch
import torch.nn.functional as F

from manuka.v4.model import AdapterConfig, ResidualAdapter
from manuka.v4.posttrain import PosttrainConfig, _batches, _KnownPairs, fit_adapter


def test_mask_uses_known_pairs_outside_the_batch():
    q = torch.tensor([-3, 18, -3, 18, 2**60])
    a = torch.tensor([4, 19, 19, 19, 6])
    pairs = _KnownPairs(q, a)
    # (-3, 19) is known from index 2, even when it is not in the batch.
    ids = torch.tensor([0, 1, 3, 4])
    assert pairs.ignore(ids).tolist() == [
        [False, True, True, False],
        [False, False, True, False],
        [False, True, False, False],
        [False, False, False, False],
    ]


def test_both_passes_cover_all_rows_and_avoid_singletons():
    labels = torch.arange(12) % 3
    batches = list(_batches(labels, 4))
    assert all(labels[batch].unique().numel() == 1 for batch in batches[1::2])
    for n in (2, 5, 9, 12):
        batches = list(_batches(labels[:n], 4))
        assert all(len(batch) >= 2 for batch in batches)
        for offset in (0, 1):
            assert torch.cat(batches[offset::2]).sort().values.tolist() == list(range(n))


def test_cached_embeddings_stay_frozen_and_adapter_learns_reproducibly():
    torch.manual_seed(8)
    adapter = ResidualAdapter(16, AdapterConfig(rank=32))
    replica = copy.deepcopy(adapter)
    # Initially every question is orthogonal to every answer.
    q, a = torch.eye(16).chunk(2)
    q, a = q.clone().requires_grad_(), a.clone().requires_grad_()
    ids = torch.arange(len(q))
    data = q, a, ids % 2, ids, ids
    config = PosttrainConfig(epochs=3, batch_size=4, lr=0.02)

    def run(model):
        def validate(epoch, entry):
            assert not model.training
            assert entry["epoch"] == epoch
            entry["evaluated"] = True

        return fit_adapter(model, *data, config=config, seed=42, on_epoch=validate)

    history, repeated = run(adapter), run(replica)
    assert json.loads(json.dumps(history, allow_nan=False)) == repeated
    assert [m["epoch"] for m in history] == [1, 2, 3]
    assert all(m["evaluated"] and m["steps"] == 4 for m in history)
    assert history[-1]["loss"] < history[0]["loss"]
    assert q.grad is None and a.grad is None
    assert torch.equal(torch.cat((q, a)), torch.eye(16))
    assert torch.equal((adapter(q) @ adapter(a).T).argmax(1), ids)
    for p, other in zip(adapter.parameters(), replica.parameters(), strict=True):
        assert torch.equal(p, other)


def test_symmetric_loss_and_regularization_with_inference_cache():
    with torch.inference_mode():
        q = torch.eye(3)
        a = F.normalize(torch.tensor([[1.0, 1, 0], [0, 1, -1], [0, 1, 0]]), dim=-1)
        ids = torch.arange(3)
    adapter = ResidualAdapter(3, AdapterConfig(rank=4, dropout=0))
    torch.nn.init.constant_(adapter.up.weight, 0.2)
    # Keep parameters unchanged at float32 precision during both passes.
    cfg = PosttrainConfig(epochs=1, scale=2, lr=1e-20, residual_weight=3)
    with torch.no_grad():
        v = torch.cat((q, a))
        adapted = adapter(v)
        x, y = adapted.chunk(2)
        scores = (x @ y.T) * cfg.scale
        expected = (F.cross_entropy(scores, ids) + F.cross_entropy(scores.T, ids)) / 2
        residual = (adapted - v).square().sum(dim=1).mean()
    (entry,) = fit_adapter(adapter, q, a, ids, ids, ids, config=cfg)
    assert entry["contrastive_loss"] == pytest.approx(expected.item())
    assert entry["residual_mse"] == pytest.approx(residual.item())
    assert entry["loss"] == pytest.approx((expected + cfg.residual_weight * residual).item())


def test_invalid_or_uninformative_caches_are_rejected():
    adapter = ResidualAdapter(3, AdapterConfig(rank=4))
    q, ids = torch.eye(3), torch.arange(3)
    with pytest.raises(ValueError, match="at least two"):
        fit_adapter(adapter, q[:1], q[:1], ids[:1], ids[:1], ids[:1])
    with pytest.raises(ValueError, match="no negative"):
        fit_adapter(adapter, q, q, ids, ids, torch.zeros_like(ids))
    with pytest.raises(ValueError, match="integer"):
        fit_adapter(adapter, q, q, ids, ids.float(), ids)
    with pytest.raises(ValueError, match="finite"):
        fit_adapter(adapter, q * torch.nan, q, ids, ids, ids)


@pytest.mark.parametrize(
    "kwargs",
    [dict(epochs=0), dict(batch_size=1), dict(lr=0), dict(scale=float("nan")), dict(residual_weight=-1)],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        PosttrainConfig(**kwargs)
