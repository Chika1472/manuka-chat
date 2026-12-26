"""Training-only calibration of the CPU intent classifier."""

import json

import pytest
import torch
import torch.nn.functional as F

from manuka.v4.intent import _solve, _thresholds, fit_intents, score_intents


def refit_each(kernel, targets, ridge):
    regularized = kernel + ridge * torch.eye(len(kernel), dtype=kernel.dtype)
    predictions = []
    for i in range(len(kernel)):
        train = torch.arange(len(kernel)) != i
        alpha = torch.linalg.solve(regularized[train][:, train], targets[train])
        predictions.append(kernel[i, train] @ alpha)
    return torch.stack(predictions)


def test_weight_selection_and_analytic_predictions_match_explicit_refits():
    rng = torch.Generator().manual_seed(73)
    labels = torch.arange(3).repeat_interleave(4)
    targets = F.one_hot(labels).double()
    semantic = F.normalize(targets + torch.randn(targets.shape, generator=rng) * 0.5)
    lexical = F.normalize(torch.randn(len(labels), 5, generator=rng))
    sem, lex = semantic @ semantic.T, lexical @ lexical.T
    state, report = fit_intents(sem, lex, labels)
    json.dumps(report, allow_nan=False)
    assert state["alpha"].dtype == torch.float32 and state["alpha"].shape == targets.shape
    assert [row["semantic_weight"] for row in report["grid"]] == [0.25, 0.45, 0.65, 0.85]
    for row in report["grid"]:
        gram = torch.lerp(lex.double(), sem, row["semantic_weight"])
        alpha, loo = _solve(gram, targets, state["ridge"])
        expected = refit_each(gram, targets, state["ridge"])
        torch.testing.assert_close(loo, expected, rtol=1e-10, atol=1e-10)
        assert row["loo_accuracy"] == int(expected.argmax(1).eq(labels).sum()) / len(labels)
        if row["semantic_weight"] == state["semantic_weight"]:
            torch.testing.assert_close(alpha.float(), state["alpha"])
            assert row["loo_accuracy"] == report["loo_accuracy"]
    assert report["loo_accuracy"] == max(row["loo_accuracy"] for row in report["grid"])


def test_duplicate_prototypes_support_batches_and_reject_ambiguous_or_weak_queries():
    labels = torch.arange(3).repeat_interleave(3)
    gram = (labels[:, None] == labels[None, :]).float()
    state, report = fit_intents(gram, gram, labels)
    assert report["loo_accuracy"] == report["loo_precision"] == report["loo_coverage"] == 1
    assert report["loo_accepted"] == len(labels)
    assert state["min_score"] > 0 and state["min_margin"] > 0
    queries = torch.stack([gram[6], gram[3] * 0.05, (gram[0] + gram[3]) / 2, gram[0] * 0])
    queries = queries.reshape(2, 2, -1)
    indices, accepted = score_intents(state, queries, queries.double())
    assert indices.shape == (2, 2) and indices.dtype == torch.long
    assert accepted.dtype == torch.bool and accepted.tolist() == [[True, False], [False, False]]
    assert indices[0, 0] == 2
    index, accept = score_intents(state, gram[3], gram[3])
    assert index.shape == accept.shape == () and int(index) == 1 and bool(accept)


def test_thresholds_prefer_coverage_at_target_then_best_available_precision():
    scores = torch.tensor([[0.45, 0.2]] * 9 + [[0.2, 0.35], [0.09, 0.25]])
    _, _, count, precision = _thresholds(scores, torch.zeros(len(scores), dtype=torch.long))
    assert (count, precision) == (10, 0.9)
    mixed = torch.tensor([[0.5, 0.2], [0.2, 0.5], [0.1, 0.25]])
    _, _, count, precision = _thresholds(mixed, torch.zeros(3, dtype=torch.long))
    assert (count, precision) == (2, 0.5)
    _, _, count, precision = _thresholds(torch.zeros_like(mixed), torch.zeros(3, dtype=torch.long))
    assert (count, precision) == (0, 0.0)


def test_invalid_training_data_and_queries_are_rejected():
    labels = torch.tensor([0, 0, 1, 1])
    gram = torch.eye(len(labels))
    with pytest.raises(ValueError, match="contiguous"):
        fit_intents(gram, gram, labels * 2)
    with pytest.raises(ValueError, match="long"):
        fit_intents(gram, gram, labels.float())
    with pytest.raises(ValueError, match="matching"):
        fit_intents(gram, gram[:-1], labels)
    with pytest.raises(ValueError, match="symmetric"):
        fit_intents(gram, gram.roll(1, 0), labels)
    with pytest.raises(ValueError, match="finite"):
        fit_intents(gram * torch.nan, gram, labels)
    state, _ = fit_intents(gram, gram, labels)
    with pytest.raises(ValueError, match="matching"):
        score_intents(state, gram[0, :-1], gram[0, :-1])
