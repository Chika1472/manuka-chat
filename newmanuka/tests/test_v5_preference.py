"""Compare batched preferences to unpadded, independently scored continuations."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.model import ManukaV5
from manuka.v5.preference import PreferenceObjective
from manuka.v5.preferences import Preference

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
PAIRS = [
    Preference((5, 6, 7), (8,), (8, 10, 11, 12)),
    Preference((9,), (13, 14, 14), (15, 16)),
]


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(42)
        model = ManukaV5(
            ModelConfig(24, 16, 2, 4, 2, max_len=10, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
            prompt_rank=4,
        )
        model.prompt_attention.out.weight.normal_(std=0.03)
        model.loop_gates.fill_(0.1)
        return model


def _reference(model, prompt, answer):
    ids = torch.tensor([1, *prompt, 2, *answer, 3])
    logits = model(ids[None, :-1])[0]
    targets = ids[1:].clone()
    targets[: len(prompt) + 1] = -100
    return -F.cross_entropy(logits, targets)


@pytest.mark.parametrize(("chunk", "anchor"), [(0, 0.0), (3, 0.35), (256, 0.2)])
def test_values_and_gradients_match_independent_full_logits(net, chunk, anchor):
    ref = copy.deepcopy(net)
    objective = PreferenceObjective(beta=1.7, margin=0.4, sft_weight=anchor, chunk_size=chunk)
    with patch.object(net, "_decode", wraps=net._decode) as decode:
        loss = objective(net, PAIRS, SPECIALS)
    decode.assert_called_once()
    chosen = torch.stack([_reference(ref, p.prompt, p.chosen) for p in PAIRS])
    rejected = torch.stack([_reference(ref, p.prompt, p.rejected) for p in PAIRS])
    torch.testing.assert_close(objective.scores(net, PAIRS, SPECIALS), (chosen, rejected))
    expected = -F.logsigmoid(1.7 * (chosen - rejected) - 0.4).mean() - anchor * chosen.mean()
    assert loss.ndim == 0
    torch.testing.assert_close(loss, expected)
    loss.backward()
    expected.backward()
    for p, q in zip(net.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    assert net.loop_gates.grad.norm() > 0
    assert net.prompt_attention.qkv.weight.grad.norm() > 0
    assert all(p.grad is None for p in net.adapter.parameters())


def test_frozen_head_checkpointed_step_improves_preference_gap(net):
    net.requires_grad_(False)
    net.loop_gates.requires_grad_(True)
    net.gradient_checkpointing = True
    objective = PreferenceObjective(sft_weight=0, chunk_size=2)
    optimizer = torch.optim.AdamW([net.loop_gates], lr=0.001, weight_decay=0)
    before = objective(net, PAIRS, SPECIALS)
    before.backward()
    optimizer.step()
    with torch.no_grad():
        assert objective(net, PAIRS, SPECIALS) < before
    assert net.head.weight.grad is None


def test_chosen_anchor_adds_only_the_expected_likelihood_gradient(net):
    net.requires_grad_(False)
    net.loop_gates.requires_grad_(True)
    pure = PreferenceObjective(sft_weight=0, chunk_size=2)
    anchored = PreferenceObjective(sft_weight=0.2, chunk_size=2)
    chosen, rejected = pure.scores(net, PAIRS, SPECIALS)
    with patch.object(PreferenceObjective, "scores", return_value=(chosen, rejected)):
        losses = [objective(net, PAIRS, SPECIALS) for objective in (pure, anchored)]
    derivatives = [
        torch.autograd.grad(loss, (chosen, rejected, net.loop_gates), retain_graph=True) for loss in losses
    ]
    for dc, dr, dg in derivatives:
        assert all(torch.isfinite(t).all() for t in (dc, dr, dg))
        assert (dc < 0).all() and (dr > 0).all() and dg.norm() > 0
    (dc, dr, dg), (anchored_dc, anchored_dr, anchored_dg) = derivatives
    torch.testing.assert_close(anchored_dc, dc - 0.2 / len(PAIRS))
    torch.testing.assert_close(anchored_dr, dr)
    nll_grad = torch.autograd.grad(-chosen.mean(), net.loop_gates)[0]
    torch.testing.assert_close(anchored_dg, dg + 0.2 * nll_grad, atol=1e-9, rtol=1e-4)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("beta", 0),
        ("beta", float("inf")),
        ("margin", -1),
        ("margin", float("nan")),
        ("sft_weight", -0.1),
        ("sft_weight", True),
        ("chunk_size", -1),
        ("chunk_size", 1.5),
    ],
)
def test_invalid_settings(field, bad):
    with pytest.raises(ValueError, match=field):
        PreferenceObjective(**{field: bad})


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [Preference((5,), (6,), (6,))],
        [Preference((), (6,), (7,))],
        [Preference((5,), (6,), (7, 3))],
        [Preference((5,), (24,), (7,))],
        [Preference((5,), (6,), (7,) * 7)],
    ],
)
def test_bad_rows_fail_before_decoding(net, pairs):
    with pytest.raises(ValueError):
        PreferenceObjective()(net, pairs, SPECIALS)


def test_inconsistent_eos_is_rejected(net):
    with pytest.raises(ValueError, match="special"):
        PreferenceObjective()(net, PAIRS, {**SPECIALS, "EOS": 9})
