"""Isolate the direct effect of response length on first-branch supervision."""

import math

import pytest
import torch
from torch import nn

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.branch import BranchObjective
from manuka.v5.model import ManukaV5
from manuka.v5.preference import PairedPreferenceObjective, PreferenceObjective
from manuka.v5.preferences import Preference


SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}


def _reversals(prefix, suffix):
    left, right = (7,) * prefix, (8,) * suffix
    a, b = (*left, 9, *right), (*left, 10, *right)
    return [Preference((5,), a, b), Preference((6,), b, a)]


class _Probe(nn.Module):
    """One scalar controls only the first differing token, with no future inputs."""

    bos, sep, pad, eos, max_len = 1, 2, 0, 3, 72

    def __init__(self, prefix, gap=0.0, bias=0.0):
        super().__init__()
        self.step = 2 + prefix  # SEP predicts token zero for both one-token prompts.
        self.gap = nn.Parameter(torch.tensor(gap, dtype=torch.float64))
        self.bias = bias
        with torch.random.fork_rng(devices=[]):
            self.head = nn.Linear(1, 12, bias=False, dtype=torch.float64).requires_grad_(False)
        self.head.weight.zero_()
        self.head.weight[9], self.head.weight[10] = 0.5, -0.5

    def forward_features(self, x, *, positions):
        # The prompt controls the sign of the signal. The bias always favors token 9.
        sign = torch.where(x[:, 1:2] == 5, 1, -1)
        active = torch.arange(x.size(1)) == self.step
        hidden = (self.gap * sign + self.bias) * active
        return hidden.reshape(-1, 1).index_select(0, positions), None


def _signals(model, parameter, pairs, chunk=256):
    objectives = (
        PreferenceObjective(sft_weight=0, chunk_size=chunk),
        PreferenceObjective(chunk_size=chunk),
        PairedPreferenceObjective(chunk_size=chunk),
        BranchObjective(chunk_size=chunk),
    )
    return torch.stack(
        [-torch.autograd.grad(obj(model, pairs, SPECIALS), parameter)[0] for obj in objectives]
    )


def _slope(gap):
    return 2 / (1 + math.exp(2 * gap - 0.5))


@pytest.mark.parametrize("common", [0, 2, 6, 30, 62])
def test_same_dilution_before_and_after_branch(common):
    # L includes the distinguishing token and EOS. Compare dense and uneven
    # chunks with the same number of scored positions moved across the branch.
    length = common + 2
    k = _slope(0)
    simpo = k / length
    anchored = simpo + 0.1 / length
    paired = anchored + simpo
    expected = (simpo, anchored, paired, paired + k)
    for prefix in sorted({0, common // 2, common}):
        suffix = common - prefix
        model = _Probe(prefix)
        pairs = _reversals(prefix, suffix)
        for chunk in (0, 7):
            measured = _signals(model, model.gap, pairs, chunk).tolist()
            assert measured == pytest.approx(expected, rel=1e-11, abs=1e-12)
        print(f"p={prefix} s={suffix} L={length}", *(f"{v:.8f}" for v in measured))


@pytest.mark.parametrize("gap,bias", [(-4, 0), (0, 0), (4, 0), (0, 4), (1, 2)])
def test_branch_increment_depends_on_confidence(gap, bias):
    model = _Probe(3, gap, bias)
    pairs = _reversals(3, 9)
    length = len(pairs[0].chosen) + 1
    _, anchored, paired, branch = _signals(model, model.gap, pairs).tolist()
    # The fixed answer bias cancels in the paired terms only.
    assert paired - anchored == pytest.approx(_slope(gap / length) / length, abs=1e-12)
    signal = branch - paired
    expected = (_slope(gap + bias) + _slope(gap - bias) + 2 * _slope(gap)) / 4
    assert signal == pytest.approx(expected, abs=1e-12)

    def increment(value):
        model.gap.fill_(value)
        total = BranchObjective()(model, pairs, SPECIALS)
        return total - PairedPreferenceObjective()(model, pairs, SPECIALS)

    eps = 1e-5
    with torch.no_grad():
        difference = (increment(gap - eps) - increment(gap + eps)) / (2 * eps)
    assert signal == pytest.approx(difference.item(), abs=1e-9)
    print(f"gap={gap} bias={bias} branch increment={signal:.8f}")


def _tiny_decoder(seed):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        model = ManukaV5(
            ModelConfig(12, 16, 2, 4, 2, max_len=40, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
        ).eval().requires_grad_(False)
        model.loop_gates.fill_(0.1).requires_grad_(True)
    return model


def test_only_the_branch_increment_is_suffix_invariant_on_loop_gates():
    # Hold both neighbors of the divergent token fixed. Subtract gradients
    # before taking norms, and normalize each seed by its own shortest pair.
    cases = [(1, 1), (1, 29), (15, 15), (29, 1)]
    ratios = []
    for seed in (11, 17, 23, 31, 42):
        net = _tiny_decoder(seed)
        signals = torch.stack([_signals(net, net.loop_gates, _reversals(p, s)) for p, s in cases])
        extra = signals[:, 3] - signals[:, 2]
        torch.testing.assert_close(extra[0], extra[1], rtol=1e-4, atol=1e-8)
        assert not torch.allclose(signals[0, 2], signals[1, 2])
        assert not torch.allclose(extra[0], extra[3])
        norms = torch.cat((signals, extra[:, None]), dim=1).flatten(2).norm(dim=2)
        assert (norms[0] > 0).all() and norms.isfinite().all()
        ratios.append(norms / norms[0])
    medians = torch.stack(ratios).median(dim=0).values
    for (p, s), row in zip(cases, medians.tolist(), strict=True):
        print(f"gate ratios p={p} s={s}", *(f"{r:.6f}" for r in row))
