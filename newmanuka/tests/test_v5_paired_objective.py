"""Cold checks for contrasts where a changed prompt reverses the preferred reply."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.model import ManukaV5
from manuka.v5.preference import PairedPreferenceObjective, PreferenceObjective
from manuka.v5.preferences import Preference

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
PAIRS = [
    Preference((5, 6), (7,), (8, 9, 10)),
    Preference((5, 11, 6), (8, 9, 10), (7,)),
    Preference((12,), (13, 14), (15,)),
    Preference((12, 16), (15,), (13, 14)),
]


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(31)
        model = ManukaV5(
            ModelConfig(24, 16, 2, 4, 2, max_len=9, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
            prompt_rank=4,
        )
        model.prompt_attention.out.weight.normal_(std=0.05)
        model.loop_gates.fill_(0.1)
        return model


def _score(net, prompt, reply):
    tokens = torch.tensor([1, *prompt, 2, *reply, 3])
    logits = net(tokens[None, :-1])[0]
    # The final len(reply) + 1 predictions include the answer and EOS.
    return -F.cross_entropy(logits[-len(reply) - 1 :], tokens[-len(reply) - 1 :])


@pytest.mark.parametrize("chunk, anchor", [(0, 0.0), (3, 0.25)])
def test_one_decode_matches_unpadded_values_and_gradients(net, chunk, anchor):
    ref = copy.deepcopy(net)
    objective = PairedPreferenceObjective(
        beta=1.7, margin=0.4, sft_weight=anchor, contrast_weight=0.65, chunk_size=chunk
    )
    with patch.object(net, "_decode", wraps=net._decode) as decode:
        loss = objective(net, PAIRS, SPECIALS)
    decode.assert_called_once()
    chosen = torch.stack([_score(ref, p.prompt, p.chosen) for p in PAIRS])
    rejected = torch.stack([_score(ref, p.prompt, p.rejected) for p in PAIRS])
    gaps = chosen - rejected
    single = -F.logsigmoid(1.7 * gaps - 0.4).mean() - anchor * chosen.mean()
    contrast = -F.logsigmoid(1.7 * gaps.view(-1, 2).mean(1) - 0.4).mean()
    expected = single + 0.65 * contrast
    torch.testing.assert_close(loss, expected)
    loss.backward()
    expected.backward()
    for p, q in zip(net.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    assert net.loop_gates.grad.norm() > 0
    assert net.head.weight.grad.norm() > 0


def test_swapping_groups_and_prompt_order_preserves_loss_and_gradient(net):
    objective = PairedPreferenceObjective(chunk_size=3)
    assert objective.contrast_weight == 1.0

    def evaluate(rows):
        loss = objective(net, rows, SPECIALS)
        return loss, torch.autograd.grad(loss, (net.loop_gates, net.head.weight))

    expected = evaluate(PAIRS)
    torch.testing.assert_close(evaluate(PAIRS[2:] + PAIRS[:2]), expected)
    torch.testing.assert_close(evaluate([PAIRS[1], PAIRS[0], *PAIRS[2:]]), expected)


def test_only_contrast_cancels_prompt_independent_answer_bias():
    # Each reply receives exactly the same bias under both prompts. The two
    # groups have opposite means, so pooling all gaps before softplus is wrong.
    bias = torch.tensor([-0.5, 0.25, 0.5, -0.5], dtype=torch.float64, requires_grad=True)
    chosen = bias + torch.tensor([-2, -1, -5, -4])
    rejected = bias[[1, 0, 3, 2]] + torch.tensor([-4, -2, -3, -3])
    with patch.object(PreferenceObjective, "scores", return_value=(chosen, rejected)):
        base = PreferenceObjective()(None, PAIRS, SPECIALS)
        total = PairedPreferenceObjective()(None, PAIRS, SPECIALS)
    contrast = total - base
    expected = -F.logsigmoid(2 * bias.new_tensor([1.5, -1.5]) - 0.5).mean()
    torch.testing.assert_close(contrast, expected)
    assert torch.autograd.grad(base, bias, retain_graph=True)[0].norm() > 0
    torch.testing.assert_close(torch.autograd.grad(contrast, bias)[0], torch.zeros_like(bias))


def test_extreme_opposing_group_margins_keep_first_derivatives_finite():
    chosen = torch.tensor([-1000.0, -999.0, -1.0, -2.0], requires_grad=True)
    rejected = torch.tensor([-1.0, -2.0, -1000.0, -999.0], requires_grad=True)
    with patch.object(PreferenceObjective, "scores", return_value=(chosen, rejected)):
        loss = PairedPreferenceObjective()(None, PAIRS, SPECIALS)
    dc, dr = torch.autograd.grad(loss, (chosen, rejected))
    assert all(t.isfinite().all() for t in (loss, dc, dr))
    assert (dc < 0).all() and (dr[:2] > 0).all()


@pytest.mark.parametrize(
    "rows",
    [
        [],
        PAIRS[:3],
        [Preference((5,), (7,), (7,)), Preference((6,), (7,), (7,))],
        [PAIRS[0], Preference(PAIRS[0].prompt, PAIRS[0].rejected, PAIRS[0].chosen)],
        [PAIRS[0], Preference((17,), (8, 9), (7,))],
        [PAIRS[0], Preference((17,), (8, 9, 10), (7, 7))],
        [*PAIRS[:3], Preference((17,), (13, 14), (15,))],
        [PAIRS[0], PAIRS[2], PAIRS[1], PAIRS[3]],
    ],
)
def test_requires_adjacent_reversals_on_distinct_prompts(rows):
    objective = PairedPreferenceObjective()
    with pytest.raises(ValueError):
        objective.validate_pairs(rows)
    with pytest.raises(ValueError):
        objective(None, rows, SPECIALS)


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True])
def test_contrast_weight_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError, match="contrast_weight"):
        PairedPreferenceObjective(contrast_weight=bad)


def test_inherited_settings_still_validated():
    with pytest.raises(ValueError, match="beta"):
        PairedPreferenceObjective(beta=0)
