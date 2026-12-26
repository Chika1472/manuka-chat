"""Compare the frozen-reader diagnostic with ordinary scalar-loss backpropagation."""

import json
import math
import sys
from dataclasses import asdict
from unittest.mock import patch

import pytest
import torch

from benchmarks import v5_gradient as diagnostic
from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.branch import BranchObjective
from manuka.v5.model import ManukaV5
from manuka.v5.preference import PairedPreferenceObjective
from manuka.v5.preferences import Preference

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3}
PAIRS = (
    Preference((4, 5), (7,), (7, 8)),  # EOS versus a longer reply
    Preference((4, 6), (7, 8), (7,)),
    Preference((8, 9, 10), (11, 12), (13,)),
    Preference((8, 14, 10), (13,), (11, 12)),
)


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _model(centered=False, rank=8):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = ManukaV5(
            ModelConfig(24, 16, 3, 4, 2, max_len=16, dropout=0.2),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
            read_rank=rank,
            centered_read=centered,
        )
    model.eval().requires_grad_(False)
    if rank:
        model.reader.requires_grad_(True)
    return model


def _reference(model, objective, pairs=PAIRS):
    loss = objective(model, pairs, SPECIALS)
    gradients = torch.autograd.grad(loss, tuple(model.reader.parameters()))
    return loss.item(), torch.cat([g.flatten() for g in gradients]).double()


@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize("nonzero", [False, True])
def test_joint_gradients_match_both_real_objectives_without_updates(centered, nonzero):
    model = _model(centered)
    if nonzero:
        with torch.no_grad():
            model.reader.out.weight.fill_(0.02)
    sentinel = torch.full_like(model.reader.out.weight, 3.0)
    model.reader.out.weight.grad = sentinel.clone()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    paired = PairedPreferenceObjective(beta=1.3, sft_weight=0.45, contrast_weight=0.6, chunk_size=2)
    branch = BranchObjective(**asdict(paired), branch_weight=1.4)
    with patch.object(model, "_decode", wraps=model._decode) as decode:
        report = diagnostic.diagnose(model, PAIRS, SPECIALS, objective=branch)
    assert decode.call_count == len(PAIRS) // 2
    assert torch.equal(model.reader.out.weight.grad, sentinel)
    assert all(p.grad is None for p in model.parameters() if p is not model.reader.out.weight)
    torch.testing.assert_close(model.state_dict(), initial, atol=0, rtol=0)
    assert not model.training
    json.dumps(report, allow_nan=False)

    refs = {}
    for name, objective in (("paired", paired), ("branch", branch)):
        loss, gradient = _reference(model, objective)
        refs[name] = gradient
        row = report["losses"][name]
        assert row["mean_group_loss"] == pytest.approx(loss)
        assert row["reader_grad_norm"] == pytest.approx(gradient.norm().item(), rel=2e-5)
        assert row["out_grad_norm"] > 0
        assert (row["other_grad_norm"] > 0) == nonzero
        assert 0 <= row["mean_group_retained"] <= 1
    extra = (refs["branch"] - refs["paired"]).norm()
    assert report["losses"]["branch_extra"]["reader_grad_norm"] == pytest.approx(extra.item(), rel=2e-5)
    expected = torch.cosine_similarity(refs["paired"], refs["branch"], dim=0)
    assert report["paired_branch_cosine"] == pytest.approx(expected.item(), abs=2e-6)


@pytest.mark.parametrize("rows", [PAIRS[:2], PAIRS[2:]])
def test_each_prompt_contribution_matches_masked_reader_backprop(rows):
    model = _model(centered=True, rank=16)
    with torch.no_grad():
        weight = model.reader.out.weight
        weight.copy_(torch.linspace(-0.1, 0.1, weight.numel()).view_as(weight))
    paired = PairedPreferenceObjective(contrast_weight=0.7, sft_weight=0.0)
    branch = BranchObjective(**asdict(paired), branch_weight=1.6)
    parts = diagnostic._group_gradients(model, rows, SPECIALS, branch)
    # Keep all four scores in each joint loss, but allow gradients through
    # only the two reply rows that belong to one prompt.
    for prompt in (0, 1):
        mask = (torch.arange(4) // 2 == prompt).view(-1, 1, 1)
        with model.reader.out.register_forward_hook(
            lambda _, inputs, out, mask=mask: torch.where(mask, out, out.detach())
        ):
            for name, objective in (("paired", paired), ("branch", branch)):
                _, expected = _reference(model, objective, rows)
                torch.testing.assert_close(parts[name][1][prompt], expected, atol=2e-7, rtol=2e-5)
    assert parts["chosen_anchor"][1].count_nonzero() == 0
    torch.testing.assert_close(
        parts["sequence_rank"][1] + parts["sequence_contrast"][1], parts["paired"][1]
    )
    torch.testing.assert_close(
        parts["branch_rank"][1] + parts["branch_contrast"][1], parts["branch_extra"][1]
    )


@pytest.mark.parametrize(
    ("vectors", "cosine", "retained"),
    [
        ([[2, 0], [1, 0]], 1, 1),
        ([[1, 0], [-1, 0]], -1, 0),
        ([[1, 0], [0, 1]], 0, math.sqrt(0.5)),
        ([[0, 0], [1, 0]], None, 1),
        ([[0, 0], [0, 0]], None, None),
    ],
)
def test_prompt_cancellation(vectors, cosine, retained):
    geometry = diagnostic._geometry(torch.tensor(vectors, dtype=torch.float64))
    assert geometry["prompt_cosine"] == cosine
    assert geometry["retained"] == pytest.approx(retained)


def test_zero_reader_signal_has_no_defined_alignment():
    model = _model()
    with torch.no_grad():
        model.reader.kv.weight.zero_()
    report = diagnostic.diagnose(model, PAIRS[:2], SPECIALS)
    assert report["paired_branch_cosine"] is report["paired_extra_cosine"] is None
    for loss in report["losses"].values():
        assert loss["reader_grad_norm"] == 0
        assert loss["mean_group_retained"] is loss["mean_group_prompt_cosine"] is None
    json.dumps(report, allow_nan=False)


def test_nonfinite_reader_signal_is_rejected():
    model = _model()
    with torch.no_grad():
        model.reader.out.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="Non-finite"):
        diagnostic.diagnose(model, PAIRS[:2], SPECIALS)


def test_bad_inputs_fail_before_decoding(tmp_path):
    for groups in (0, 9, True):
        with pytest.raises(ValueError, match="groups"):
            diagnostic.benchmark(tmp_path, groups=groups)
    for rank in (0, -4, 7, True):
        with pytest.raises(ValueError, match="read_rank"):
            diagnostic.benchmark(tmp_path, read_rank=rank)
    for model in (_model(rank=0), _model().train(), _model().requires_grad_(False)):
        with pytest.raises(ValueError, match="reader"):
            diagnostic.diagnose(model, PAIRS, SPECIALS)
    for rows in (PAIRS[:1], PAIRS[::2], PAIRS * 5):
        with pytest.raises(ValueError):
            diagnostic.diagnose(_model(), rows, SPECIALS)


def test_cli_uses_only_first_groups_and_never_replaces_results(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    model = _model(True, rank=16)

    def load(base, *, read_rank, centered_read, device):
        assert read_rank == 16 and centered_read and device == "cpu"
        return model, {"special_tokens": SPECIALS}

    def preferences(directory, tokenizer, specials, max_len, *, paired):
        assert directory.name == "v5-contrast" and paired
        return PAIRS

    monkeypatch.setattr(diagnostic, "load_model", load)
    monkeypatch.setattr(diagnostic, "load_preferences", preferences)
    monkeypatch.setattr(diagnostic, "checkpoint_tokenizer", lambda *_: None)
    monkeypatch.setattr(diagnostic, "sha256", lambda _: "weights")
    monkeypatch.setattr(diagnostic, "data_digest", lambda _: "training")
    args = ["bench", str(tmp_path), "--groups", "1", "--centered-read", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    diagnostic.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["groups"] == 1 and result["reader_out_zero"]
    assert result["losses"] == diagnostic.diagnose(model, PAIRS[:2], SPECIALS)["losses"]
    monkeypatch.setattr(diagnostic, "load_model", lambda *a, **kw: pytest.fail("reloaded model"))
    with pytest.raises(FileExistsError):
        diagnostic.main()
