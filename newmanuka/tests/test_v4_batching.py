"""Numerical checks for v4 token-weighted updates on tiny CPU examples."""

import gzip
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from manuka.config import TrainConfig
from manuka.corpus import IGNORE
from manuka.data import Batch, load_rows
from manuka.engine import target_loss
from manuka.v4.batching import BidirectionalBatch, make_sft_loaders, make_token_loaders


def rows(tmp_path, lengths, name="train"):
    path = tmp_path / f"{name}.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for i, length in enumerate(lengths):
            ids = [5 + i, *range(20, 20 + length)]
            labels = ids.copy()
            if i % 2 and length > 2:
                # A hole and a target different from the input force the
                # explicit label path. Sequence length is not the denominator.
                labels[1], labels[-1] = IGNORE, 51
            print(json.dumps({"kind": "pretrain", "input_ids": ids, "labels": labels}), file=stream)
    return load_rows(path, "pretrain", max_len=24, vocab_size=64, pad_id=0)


def order(n, seed):
    return torch.randperm(n, dtype=torch.int32, generator=torch.Generator().manual_seed(seed)).tolist()


def indices(group):
    return [int(token) - 5 for batch in group for token in batch.inputs[:, 0]]


@pytest.mark.parametrize("group_by_length", [True, False])
@pytest.mark.parametrize("count", [7, 9])
def test_group_loss_and_gradient_match_single_token_mean(tmp_path, group_by_length, count):
    config = TrainConfig(batch_size=2, accum=3, epochs=1, group_by_length=group_by_length)
    train = rows(tmp_path, [1, 18, 8, 3, 10, 5, 2, 17, 9][:count])
    dev = rows(tmp_path, [9, 3, 1], "dev")
    loader, validation = make_token_loaders(train, dev, config, pin_memory=False)
    assert len(loader) == len(validation) == 2
    weight = torch.linspace(-1.0, 1.0, 64).view(64, 1).requires_grad_()
    model = SimpleNamespace(head=lambda features: F.linear(features, weight))

    def features(batch):
        return batch.inputs.flatten()[batch.positions].float().unsqueeze(1) / 32

    shuffled = order(count, config.seed)
    for step, group in enumerate(loader):
        ids = shuffled[step * 6 : step * 6 + 6]
        assert sorted(indices(group)) == sorted(ids)
        assert len(group) == (len(ids) + 1) // 2
        reference = train.batch(ids)
        targets = torch.cat([batch.targets for batch in group])
        assert torch.equal(targets.sort().values, reference.targets.sort().values)
        losses = []
        for batch in group:
            assert batch.weights.dtype == torch.float32
            expected = torch.full(batch.targets.shape, len(group) / reference.targets.numel())
            torch.testing.assert_close(batch.weights, expected)
            losses.append(target_loss(model, features(batch), batch, label_smoothing=0.1, chunk_size=5))
        actual = torch.stack(losses).mean()
        direct = F.cross_entropy(model.head(features(reference)), reference.targets, label_smoothing=0.1)
        torch.testing.assert_close(actual, direct)
        torch.testing.assert_close(torch.autograd.grad(actual, weight), torch.autograd.grad(direct, weight))

    for batch, ids in zip(validation, ([0, 1], [2]), strict=True):
        assert batch.weights is None
        torch.testing.assert_close(batch, dev.batch(ids))


def test_bucketing_saves_padded_tokens_and_leaves_a_better_tail_alone(tmp_path):
    config = TrainConfig(batch_size=2, accum=4, epochs=1, seed=73)

    def grouped(lengths, enabled):
        # Arrange for the same known lengths after the epoch shuffle.
        layout = [0] * len(lengths)
        for i, length in zip(order(len(lengths), config.seed), lengths, strict=True):
            layout[i] = length
        train = rows(tmp_path, layout)
        cfg = replace(config, group_by_length=enabled)
        loader, _ = make_token_loaders(train, train, cfg, pin_memory=False)
        return next(iter(loader))

    alternating = [1, 17] * 4
    original, packed = grouped(alternating, False), grouped(alternating, True)
    assert indices(original) == order(8, config.seed)
    assert sorted(indices(packed)) == sorted(indices(original))
    assert sum(b.inputs.numel() for b in packed) == 128 < sum(b.inputs.numel() for b in original)
    # Sorting would move one long row into the singleton and pad a short row.
    tail = grouped([17, 17, 1, 1, 1], True)
    assert indices(tail) == order(5, config.seed)
    assert [b.inputs.shape for b in tail] == [(2, 24), (2, 8), (1, 8)]


def test_sampler_reseeding_recreates_epoch_without_consuming_model_rng(tmp_path):
    config = TrainConfig(batch_size=2, accum=2, epochs=3, seed=107, group_by_length=False)
    train = rows(tmp_path, range(1, 12))
    state = torch.get_rng_state()
    loader, dev = make_token_loaders(train, train, config, pin_memory=False)
    assert [i for group in loader for i in indices(group)] == order(len(train), config.seed)
    list(dev)
    # Trainer.train_epoch seeds the sampler from config.seed + trainer.epoch.
    loader.sampler.generator.manual_seed(config.seed + 2)
    resumed, _ = make_token_loaders(train, train, config, pin_memory=False)
    resumed.sampler.generator.manual_seed(config.seed + 2)
    actual = [indices(group) for group in loader]
    assert actual == [indices(group) for group in resumed]
    assert [i for group in actual for i in group] == order(len(train), config.seed + 2)
    assert torch.equal(torch.get_rng_state(), state)


def sft_rows(tmp_path, pairs, name):
    path = tmp_path / f"{name}.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for question, answer in pairs:
            # Deliberately use nonstandard control IDs.
            prefix, target = [50, *question, 51], [*answer, 52]
            item = {"input_ids": prefix + target, "labels": [IGNORE] * len(prefix) + target}
            print(json.dumps(item), file=stream)
    return load_rows(path, "sft", max_len=24, vocab_size=64, pad_id=0)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_sft_aligned_directions_have_independent_token_means(tmp_path, batch_size):
    config = TrainConfig(batch_size=batch_size, accum=4 // batch_size, epochs=1)
    shuffled = order(7, config.seed)
    sizes = [(1, 1), (9, 3), (2, 1), (7, 4), (1, 4), (2, 3), (1, 2)]
    pairs = [None] * len(sizes)
    for i, (q, a) in zip(shuffled, sizes, strict=True):
        pairs[i] = ([5 + i, *range(30, 29 + q)], [20 + i, *range(40, 39 + a)])
    train = sft_rows(tmp_path, pairs, "train")
    reverse = sft_rows(tmp_path, [(a, q) for q, a in pairs], "reference")
    dev = sft_rows(tmp_path, pairs[:1], "dev")
    original = train.tokens.clone(), train.layout.clone()
    loader, validation = make_sft_loaders(train, dev, config, pin_memory=False)
    assert len(loader) == 2
    for step, group in enumerate(loader):
        subset = shuffled[step * 4 : step * 4 + 4]
        assert len(group) == (len(subset) + batch_size - 1) // batch_size
        observed = []
        for batch in group:
            assert isinstance(batch, BidirectionalBatch)
            lm, other = batch.to(torch.device("cpu"))
            assert lm.inputs.shape == other.inputs.shape
            ids = (lm.inputs[:, 1] - 5).tolist()
            observed.extend(ids)
            for actual, source in ((lm, train), (other, reverse)):
                # Compare inputs, padded positions, target order and EOS against
                # an independently encoded reference for these exact row IDs.
                expected = source.batch(ids)
                n = source.batch(subset).targets.numel()
                weights = torch.full(expected.targets.shape, len(group) / n)
                torch.testing.assert_close(actual, expected._replace(weights=weights))
        assert sorted(observed) == sorted(subset)
        if step == 0 and batch_size == 2:
            assert [batch.lm.inputs.size(1) for batch in group] == [8, 16]
    torch.testing.assert_close((train.tokens, train.layout), original)
    (plain,) = validation
    assert isinstance(plain, Batch) and plain.weights is None
    torch.testing.assert_close(plain, dev.batch([0]))


def test_disabling_reverse_uses_forward_loader_without_constructing_reverse_layout(tmp_path):
    config = TrainConfig(batch_size=2, accum=2, epochs=1)
    # These unmasked rows are valid for the forward loader only.
    train = rows(tmp_path, [1, 2, 9, 10, 3])
    expected, _ = make_token_loaders(train, train, config, pin_memory=False)
    actual, _ = make_sft_loaders(train, train, config, pin_memory=False, reverse_weight=0)
    torch.testing.assert_close(list(actual), list(expected))
    with pytest.raises(ValueError, match="masked question"):
        make_sft_loaders(train, train, config, pin_memory=False)
    for weight in (-0.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="reverse_weight"):
            make_sft_loaders(train, train, config, pin_memory=False, reverse_weight=weight)
