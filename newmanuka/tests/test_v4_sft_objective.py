"""Check bidirectional SFT against two independent, unchunked CPU passes."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.data import Batch
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v4.batching import BidirectionalBatch
from manuka.v4.sft_objective import SFTObjective


def _network():
    torch.manual_seed(23)
    net = ManukaV3(
        ModelConfig(32, 16, 2, 4, 2, max_len=16, dropout=0),
        MatchingConfig(layer=1, dimension=8),
        specials={"BOS": 1, "SEP": 2, "PAD": 0},
    )
    # The default all-zero roles would hide a missing reverse_start.
    torch.nn.init.normal_(net.roles, std=0.4)
    return net


def _batch(weighted=True):
    # Right-padded examples of different lengths, with 5 answer and 6 prompt targets.
    lm = Batch(
        torch.tensor([[1, 4, 5, 6, 2, 7, 0, 0], [1, 8, 2, 9, 10, 0, 0, 0]]),
        torch.tensor([4, 5, 10, 11, 12]),
        torch.tensor([7, 3, 9, 10, 3]),
        torch.linspace(0.1, 0.2, 5) if weighted else None,
    )
    reverse = Batch(
        torch.tensor([[1, 7, 2, 4, 5, 6, 0, 0], [1, 9, 10, 2, 8, 0, 0, 0]]),
        torch.tensor([2, 3, 4, 5, 11, 12]),
        torch.tensor([4, 5, 6, 3, 8, 3]),
        torch.linspace(0.2, 0.3, 6) if weighted else None,
    )
    return BidirectionalBatch(lm, reverse)


def _reference(net, batch, reverse=False):
    features, _ = net.pair_features(batch.inputs, batch.positions, reverse_start=0 if reverse else None)
    losses = F.cross_entropy(net.head(features), batch.targets, reduction="none")
    return losses.mean() if batch.weights is None else (losses * batch.weights).sum()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("chunk_size", [0, 3])
def test_two_directions_one_decode_matches_separate_values_and_gradients(weighted, chunk_size):
    net = _network()
    ref = copy.deepcopy(net)
    batch = _batch(weighted)
    objective = SFTObjective(reverse_weight=0.37)
    with patch.object(net, "_decode", wraps=net._decode) as decode, patch.object(net, "_pool") as pool:
        actual = objective(net, batch, 0, chunk_size)
    decode.assert_called_once()
    pool.assert_not_called()
    expected = _reference(ref, batch.lm) + 0.37 * _reference(ref, batch.reverse, reverse=True)
    assert actual.ndim == 0
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for p, q in zip(net.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    assert net.roles.grad[:, 2:].abs().sum() > 0
    assert all(p.grad is None for p in net.projection.parameters())


@pytest.mark.parametrize("weighted", [False, True])
def test_plain_batches_and_zero_weight_are_forward_only(weighted):
    net, batch = _network(), _batch(weighted)
    forward = _reference(net, batch.lm)
    torch.testing.assert_close(SFTObjective()(net, batch.lm, 0, 2), forward)
    disabled = SFTObjective(0)(net, batch, 0, 2)
    torch.testing.assert_close(disabled, forward)
    disabled.backward()
    assert net.roles.grad[:, 2:].count_nonzero() == 0


def test_reverse_roles_change_the_loss_even_when_roles_are_frozen():
    net, batch = _network(), _batch()
    net.roles.requires_grad_(False)
    objective = SFTObjective()
    correct = objective(net, batch, 0, 2)
    wrong = _reference(net, batch.lm) + 0.2 * _reference(net, batch.reverse)
    assert not torch.isclose(correct, wrong)
    correct.backward()
    assert net.roles.grad is None
    assert net.tok_emb.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf")])
def test_invalid_reverse_weight(weight):
    with pytest.raises(ValueError, match="reverse_weight"):
        SFTObjective(weight)


def test_invalid_objective_inputs():
    net, batch = _network(), _batch()
    with pytest.raises(ValueError, match="unsmoothed"):
        SFTObjective()(net, batch, 0.1, 2)
    reverse = batch.reverse._replace(inputs=batch.reverse.inputs[:, :-1])
    with pytest.raises(ValueError, match="shapes"):
        SFTObjective()(net, BidirectionalBatch(batch.lm, reverse), 0, 2)
