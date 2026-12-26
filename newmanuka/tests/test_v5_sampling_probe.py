"""Synthetic CPU logits only. Exercise the deployed v4 sampler without any weights."""

import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from benchmarks import v5_sampling_probe as probe
from benchmarks import v5_token_probe as raw
from manuka.v4.model import ManukaV4


class Pieces:
    def encode(self, texts, **kwargs):
        return [list(map(int, text.split())) for text in texts]

    def decode(self, tokens):
        return "끝." if tokens and tokens[-1] == 10 else "아직"

    def id_to_piece(self, token):
        return str(token)


def config(**settings):
    return {
        "max_len": 48,
        "special_tokens": {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4},
        "generation": {"min_new_tokens": 1, "eos_requires_sentence_end": False, **settings},
    }


def logits(scores, width=67):
    row = torch.full((width,), -50.0)
    for token, value in scores.items():
        row[token] = value
    return row


@pytest.mark.parametrize(
    "row,history,options",
    [
        (logits({0: 10, 3: 9, 5: 0, 6: -0.5, 7: -1, 8: -1.5}), [], {}),
        (logits({5: 8, 6: 7.5}), [5], {}),
        (logits({5: -8, 6: -8.5}), [5, 5], {}),
        (logits({8: 10, 9: 8}), [5, 6, 7, 8, 5, 6, 7], {}),
        (torch.zeros(70), [], {}),  # Ties through the top-k boundary.
        (logits({5: 0, 6: 0, 7: -0.1, 8: -0.1}), [], {"top_k": 3, "top_p": 1}),
        (logits({5: 0, 6: -0.25, 7: -1.04968714714}, 8), [], {}),  # Close to p=.88 in FP32.
        (torch.arange(19).float() / 7, [5, 7], {"temperature": 1.2, "top_p": 0, "top_k": 0}),
        (torch.arange(19).float() / 7, [5, 7], {"temperature": 0.5, "top_p": 0.75, "top_k": 3}),
        (torch.zeros(7), [5, 6], {"no_repeat_ngram_size": 1, "min_new_tokens": 3}),
    ],
)
def test_conditional_mass_matches_real_quantile_draws(monkeypatch, row, history, options):
    policy = probe._Policy(Pieces(), config(**options))
    expected = torch.tensor([policy.step(row, history, t, 32)[0] for t in range(len(row))])
    assert expected.sum().item() == pytest.approx(1)
    # Route the dashboard's actual filtering code through v4.sample_filtered.
    policy.model = Mock(spec=ManukaV4)
    n = 1024
    quantiles = (torch.arange(n) + 0.5) / n
    monkeypatch.setattr(torch, "rand", lambda size, device: quantiles.reshape(size).to(device))
    can_stop = len(history) >= policy.settings["min_new_tokens"]
    draws = policy._sample_batch(
        row.expand(n, -1), [history] * n, [can_stop] * n, [None] * n, **policy.settings
    )
    actual = torch.bincount(torch.tensor(draws), minlength=len(row)) / n
    torch.testing.assert_close(actual, expected, rtol=0, atol=1 / n)
    assert not actual[expected == 0].any()


def test_raw_probability_and_kept_flag_are_not_sampling_probabilities():
    policy = probe._Policy(Pieces(), config())
    row = logits({5: 0, 6: -0.5, 7: -1, 8: -1.5})
    info, _ = raw._distribution(row.numpy(), {"a": 5, "b": 7}, Pieces())
    assert math.exp(info["a"]["logp"]) == pytest.approx(0.455054, abs=1e-6)
    assert info["a"]["kept"] and not info["b"]["kept"]
    # At T=.72 the third token crosses p=.88, so only two masses remain.
    assert policy.step(row, [], 5, 32)[0] == pytest.approx(1 / (1 + math.exp(-0.5 / 0.72)))
    assert policy.step(row, [], 7, 32) == (0, "top_p")
    assert policy.step(torch.arange(70).float(), [], 5, 32) == (0, "top_k")


def test_logit_translation_leaves_raw_probe_unchanged_but_changes_repeat_penalty():
    policy = probe._Policy(Pieces(), config())
    row = logits({5: 0.5, 6: 0.0})
    for offset, selected in ((0, 5), (7.5, 6), (-8.5, 6)):
        shifted = row + offset
        info, _ = raw._distribution(shifted.numpy(), {"a": 5}, Pieces())
        assert math.exp(info["a"]["logp"]) == pytest.approx(0.622459, abs=1e-6)
        assert info["a"]["kept"]
        assert policy.step(shifted, [5], selected, 32) == (1, "kept")


def test_eos_mask_ngram_and_length_budget():
    policy = probe._Policy(Pieces(), config(eos_requires_sentence_end=True))
    row = logits({3: 10, 8: 9, 7: 1})
    assert policy.step(row, [], 3, 2) == (0, "min_new_tokens")
    assert policy.step(row, [9], 3, 2) == (0, "sentence_end")
    assert policy.step(row, [10], 3, 2) == (1, "kept")
    assert policy.step(row, [10], 3, 1) == (0, "max_new_tokens")
    assert policy.step(row, [5, 6, 7, 8, 5, 6, 7], 8, 32) == (0, "no_repeat")
    with pytest.raises(FloatingPointError):
        policy.step(row * torch.nan, [], 5, 32)


def test_prefix_reachability_is_separate_from_conditional_branch(monkeypatch):
    cases = [
        dict(id=name, category=group, prompt_a="5", prompt_b="6", answer_a=a, answer_b=b)
        for name, group, a, b in (
            ("lost", "shared", "7 8 9", "7 8 10"),
            ("strict", "shared", "10 11", "10 11 12"),
            ("empty", "distinct", "7", "9"),
        )
    ]

    def synthetic(net, batch, *, all_prefixes):
        assert all_prefixes
        for item in batch:
            scores = torch.stack(
                [torch.stack([logits({t: 5}) for t in (*item.prefix, target)]) for target in item.targets]
            )
            if item.case["id"] == "lost":
                scores[0, 1] = logits({13: 5})  # The second prefix token cannot be sampled.
                scores[1, 0] = logits({7: 0, 13: -0.5, 14: -1})
                scores[1, 2] = logits({10: -0.5, 13: 0, 14: -1})
            yield scores.numpy()

    monkeypatch.setattr(probe, "_logits", synthetic)
    net = SimpleNamespace(training=False)
    report = probe.measure(net, Pieces(), config(), cases, batch_size=2)
    assert report == probe.measure(net, Pieces(), config(), cases, batch_size=1)
    json.dumps(report, allow_nan=False)
    totals = report["overall"]
    assert (totals["tokens"], totals["branch_kept"], totals["path_kept"]) == (6, 6, 5)
    assert totals["both_path_kept"] == 2
    assert report["by_category"]["shared"]["prefix_kept"] == 3
    lost, strict, empty = report["rows"]
    assert lost["prompt_a"]["first_rejection"] == 1
    assert lost["prompt_a"]["branch"]["prob"] == 1 and lost["prompt_a"]["path_prob"] == 0
    p = 1 / (1 + math.exp(-0.5 / 0.72))
    assert lost["prompt_b"]["prefix_prob"] == pytest.approx(p)
    assert lost["prompt_b"]["branch"]["prob"] == pytest.approx(1 - p)
    assert lost["prompt_b"]["path_prob"] == pytest.approx(p * (1 - p))
    assert strict["prompt_a"]["branch"]["id"] == 3
    assert empty["prompt_b"]["prefix_prob"] == 1 and empty["prompt_b"]["prefix"] == []
    assert empty["prompt_b"]["branch"] == empty["prompt_b"]["first"]
