"""Check the v4 shortlist against the full-vocabulary v3 distribution."""

import pytest
import torch

from manuka.v4.sampling import sample_filtered


def dense_reference(scores, k, p):
    if 0 < k < scores.size(1):
        threshold = scores.topk(k).values[:, -1:]
        scores = scores.masked_fill(scores < threshold, -torch.inf)
    probs = scores.softmax(-1)
    if 0 < p < 1:
        sorted_probs, order = probs.sort(dim=-1, descending=True)
        remove = sorted_probs.cumsum(-1) > p
        remove[:, 0] = False
        sorted_probs.masked_fill_(remove, 0)
        probs.scatter_(1, order, sorted_probs / sorted_probs.sum(-1, keepdim=True))
    return probs


@pytest.mark.parametrize("k,p", [(3, 0.88), (3, 1), (1, 0), (4, 0.2), (0, 0.8), (7, 1), (20, 0)])
def test_distribution_including_ties_and_masked_tokens(monkeypatch, k, p):
    scores = torch.tensor(
        [
            [0.7, -torch.inf, 1.4, -1.5, 0.3, 1.0, 0.0],
            [1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 1.0],  # tied across k
            [0.0, 2.0, 2.0, -1.0, 1.0, 0.5, 0.0],  # tied across p
            [-torch.inf, -torch.inf, -torch.inf, 0.0, -torch.inf, -torch.inf, -torch.inf],
        ]
    )
    # Evenly spaced draws check every interval without a stochastic tolerance.
    n = 1024
    quantiles = ((torch.arange(n) + 0.5) / n).repeat_interleave(len(scores))
    monkeypatch.setattr(torch, "rand", lambda size, device: quantiles.reshape(size).to(device))
    samples = sample_filtered(scores.repeat(n, 1), [None] * len(quantiles), top_k=k, top_p=p)
    counts = torch.stack([torch.bincount(row, minlength=7) for row in torch.tensor(samples).view(n, -1).T])
    expected = dense_reference(scores, k, p)
    torch.testing.assert_close(counts / n, expected, rtol=0, atol=1 / n)
    assert not counts[expected == 0].any()


@pytest.mark.parametrize("k,p,expected", [(4, 0.95, [2, 1]), (4, 1, [2, 3]), (0, 1, [1, 3])])
def test_uniform_endpoints_skip_zero_mass_and_excluded_tail(monkeypatch, k, p, expected):
    scores = torch.tensor([[-torch.inf, -1.0, 0.0, -2.0, -torch.inf]]).expand(2, -1)
    endpoints = torch.tensor([0.0, 1.0 - 2**-24])
    monkeypatch.setattr(torch, "rand", lambda size, device: endpoints.reshape(size).to(device))
    assert sample_filtered(scores, [None, None], top_k=k, top_p=p) == expected


def test_seeded_candidates_are_independent_even_during_tie_fallback():
    scores = torch.tensor([[0.6, 0.8, 0.3, 1.0], [1.0, 1.0, 1.0, 1.0]])
    original = scores.clone()
    generators = [torch.Generator().manual_seed(seed) for seed in (42, 88)]
    solo = [torch.Generator().manual_seed(seed) for seed in (42, 88)]
    for _ in range(10):
        batch = sample_filtered(scores, generators, top_k=3, top_p=0.9)
        for i, rng in enumerate(solo):
            assert batch[i] == sample_filtered(scores[i : i + 1], [rng], top_k=3, top_p=0.9)[0]
            assert torch.equal(generators[i].get_state(), rng.get_state())
    torch.testing.assert_close(scores, original)
    with pytest.raises(ValueError, match="one generator"):
        sample_filtered(scores, [None], top_k=3, top_p=0.9)


def test_default_filter_samples_only_the_shortlist(monkeypatch):
    scores = torch.arange(32_000, dtype=torch.float32).div_(100).expand(4, -1)
    widths = []
    search = torch.searchsorted

    def record(cdf, *args, **kwargs):
        widths.append(cdf.size(-1))
        return search(cdf, *args, **kwargs)

    monkeypatch.setattr(torch, "searchsorted", record)
    tokens = sample_filtered(scores, [None] * 4, top_k=60, top_p=0.88)
    assert widths == [60]
    assert all(32_000 - 60 <= token < 32_000 for token in tokens)
