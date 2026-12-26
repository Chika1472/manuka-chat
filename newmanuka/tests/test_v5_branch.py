"""Cold checks of the first divergent answer token, including a shorter reply's EOS."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.branch import BranchObjective
from manuka.v5.model import ManukaV5
from manuka.v5.preferences import Preference

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
PAIRS = [
    Preference((5, 6), (8, 9, 10, 20), (8, 9, 11, 21, 22)),
    Preference((7,), (8, 9, 11, 21, 22), (8, 9, 10, 20)),
    Preference((12,), (13,), (13, 14, 15)),
    Preference((12, 16), (13, 14, 15), (13,)),
    Preference((16, 17, 18), (19,), (23,)),
    Preference((17, 18), (23,), (19,)),
]


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(125)
        model = ManukaV5(
            ModelConfig(31, 16, 2, 4, 2, max_len=10, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
            prompt_rank=4,
        )
        model.prompt_attention.out.weight.normal_(std=0.05)
        model.loop_gates.fill_(0.1)
        return model


def _reference(net, p):
    """Unpadded, independent full logits for each reply and the shared prefix."""
    prefix = (1, *p.prompt, 2)
    a, b = (*p.chosen, 3), (*p.rejected, 3)

    def score(ids):
        x = torch.tensor([[*prefix, *ids[:-1]]])
        return -F.cross_entropy(net(x)[0, -len(ids) :], torch.tensor(ids))

    pos = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    logits = net(torch.tensor([[*prefix, *a[:pos]]]))[0, -1]
    return score(a), score(b), logits[a[pos]] - logits[b[pos]]


@pytest.mark.parametrize("chunk, frozen", [(0, False), (3, False), (1, True)])
def test_one_decode_matches_independent_prefix_values_and_gradients(net, chunk, frozen):
    if frozen:
        net.requires_grad_(False)
        net.loop_gates.requires_grad_(True)
        net.gradient_checkpointing = True
    ref = copy.deepcopy(net)
    objective = BranchObjective(
        beta=1.7, margin=0.4, sft_weight=0.25, chunk_size=chunk, contrast_weight=0.6, branch_weight=0.8
    )
    with patch.object(net, "_decode", wraps=net._decode) as decode:
        actual = objective(net, PAIRS, SPECIALS)
    decode.assert_called_once()
    expected_scores = tuple(map(torch.stack, zip(*(_reference(ref, p) for p in PAIRS))))
    chosen, rejected, gaps = expected_scores
    torch.testing.assert_close(objective.scores_with_gaps(net, PAIRS, SPECIALS), expected_scores)
    torch.testing.assert_close(objective.scores(net, PAIRS, SPECIALS), (chosen, rejected))

    def ranking(diffs):
        return -F.logsigmoid(1.7 * diffs - 0.4).mean()

    def paired(diffs):
        return ranking((diffs[::2] + diffs[1::2]) / 2)

    expected = ranking(chosen - rejected) - 0.25 * chosen.mean() + 0.6 * paired(chosen - rejected)
    expected = expected + 0.4 * (ranking(gaps) + paired(gaps))
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for p, q in zip(net.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    assert net.loop_gates.grad.norm() > 0
    assert (net.head.weight.grad is None) == frozen


def test_group_order_is_irrelevant_but_reversing_answers_flips_the_gap(net):
    objective = BranchObjective()
    reordered = [PAIRS[3], PAIRS[2], *PAIRS[4:], *PAIRS[:2]]

    def evaluate(rows):
        loss = objective(net, rows, SPECIALS)
        return loss, torch.autograd.grad(loss, (net.loop_gates, net.head.weight))

    torch.testing.assert_close(evaluate(reordered), evaluate(PAIRS))
    swapped = [Preference(p.prompt, p.rejected, p.chosen) for p in PAIRS]
    a, b, diff = objective.scores_with_gaps(net, PAIRS, SPECIALS)
    torch.testing.assert_close(objective.scores_with_gaps(net, swapped, SPECIALS), (b, a, -diff))


def test_suffix_cannot_change_the_branch_score(net):
    objective = BranchObjective()
    x, y = (8, 9, 10, 27), (8, 9, 11, 26)
    changed = [Preference(PAIRS[0].prompt, x, y), Preference(PAIRS[1].prompt, y, x)]
    a, _, diff = objective.scores_with_gaps(net, PAIRS[:2], SPECIALS)
    b, _, other = objective.scores_with_gaps(net, changed, SPECIALS)
    torch.testing.assert_close(diff, other)
    assert not torch.allclose(a, b)


def test_dropout_uses_both_prefix_states_without_an_extra_vocabulary_projection(net):
    net.drop.p = 0.5
    objective = BranchObjective(chunk_size=3)
    states = []
    hook = net.ln_f.register_forward_hook(lambda _, __, out: states.append(out))
    try:
        with torch.random.fork_rng(devices=[]), patch.object(F, "linear", wraps=F.linear) as project:
            torch.random.default_generator.manual_seed(31)
            _, _, gaps = objective.scores_with_gaps(net, PAIRS[2:4], SPECIALS)
    finally:
        hook.remove()
    lengths = [len(c.args[0]) for c in project.call_args_list if c.args[1].shape == net.head.weight.shape]
    assert lengths == [3, 3, 3, 3]  # twelve supervised targets, including EOS
    (hidden,) = states
    # Response lengths with EOS are 2, 4, 4, 2. Both prompts branch after token 13.
    logits = net.head(hidden[[1, 3, 7, 11]])
    diff = logits[:, 3] - logits[:, 14]
    assert diff[0] != diff[1]
    torch.testing.assert_close(gaps, torch.stack((diff[:2].mean(), -diff[2:].mean())))


def test_branch_derivative_is_finite_at_extreme_and_opposing_gaps():
    gaps = torch.tensor([2.0, -2.0, -1000.0, -999.0, 1000.0, 999.0], requires_grad=True)
    fixed = torch.full_like(gaps, -3.0)
    with patch.object(BranchObjective, "scores_with_gaps", return_value=(fixed, fixed, gaps)):
        loss = BranchObjective()(None, PAIRS, SPECIALS)
    joint = gaps.view(-1, 2).mean(1).repeat_interleave(2)
    expected = -(torch.sigmoid(0.5 - 2 * gaps) + torch.sigmoid(0.5 - 2 * joint)) / len(gaps)
    assert loss.isfinite()
    torch.testing.assert_close(torch.autograd.grad(loss, gaps)[0], expected)


@pytest.mark.parametrize("bad", [0, -1, True, float("inf"), float("nan")])
def test_invalid_branch_weight(bad):
    with pytest.raises(ValueError, match="branch_weight"):
        BranchObjective(branch_weight=bad)


def test_paired_validation_precedes_scoring():
    with pytest.raises(ValueError, match="contrast_weight"):
        BranchObjective(contrast_weight=0)
    with pytest.raises(ValueError):
        BranchObjective()(None, [PAIRS[0], PAIRS[2]], SPECIALS)
