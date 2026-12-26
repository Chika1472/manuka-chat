"""Tiny CPU preference updates, selection and reproducible epoch-boundary resume."""

import copy
import json
import math

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5 import validation
from manuka.v5.alignment import run_preference
from manuka.v5.model import ManukaV5
from manuka.v5.preference import PreferenceObjective
from manuka.v5.preferences import Preference

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
PAIRS = [
    Preference((5, 6), (8,), (9, 10, 11)),
    Preference((7,), (12, 13), (14,)),
    Preference((15, 16), (17,), (18,)),
]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield ManukaV5(
            ModelConfig(24, 16, 2, 4, 2, max_len=12, dropout=0.1),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
        )


def _run(model, output, *, validate, pairs=PAIRS, **kwargs):
    options = dict(
        objective=PreferenceObjective(chunk_size=3),
        mode="gates",
        lr=1e-4,
        gate_lr=0.01,
        epochs=2,
        batch_size=2,
        seed=11,
    )
    return run_preference(model, pairs, SPECIALS, output, validate=validate, **{**options, **kwargs})


@pytest.mark.parametrize("scores, selected", [([2, 1, 1], 1), ([2, math.inf, 3], 0), ([2, 3, 1], 2)])
def test_independent_selection_and_pair_weighted_diagnostics(net, tmp_path, scores, selected):
    states = []
    objective = PreferenceObjective(chunk_size=0)

    def validate(model):
        assert not model.training and not torch.is_grad_enabled()
        states.append(model.loop_gates.detach().clone())
        return scores[len(states) - 1]

    report = _run(net, tmp_path, validate=validate)
    assert report["selected"]["epoch"] == selected
    assert report["trainable_parameters"] == net.loop_gates.numel()
    assert report["pairs"] == len(PAIRS)
    assert [row["optimizer_steps"] for row in report["history"]] == [0, 2, 2]
    assert json.loads((tmp_path / "history.json").read_text(encoding="utf-8")) == report["history"]
    assert len(report["history"]) == 3 and not net.training
    assert not torch.equal(states[0], states[1])
    assert torch.equal(net.loop_gates, states[selected])
    assert all(p.grad is None for p in net.parameters())
    if math.inf in scores:
        assert report["history"][1]["score"] is None
        assert not report["history"][1]["eligible"]
    with torch.no_grad():
        chosen, rejected = objective.scores(net, PAIRS, SPECIALS)
    row = report["selected"]
    assert row["chosen_nll"] == pytest.approx(-chosen.mean().item())
    assert row["rejected_nll"] == pytest.approx(-rejected.mean().item())
    assert row["margin"] == pytest.approx((chosen - rejected).mean().item(), abs=1e-6)
    assert row["pair_accuracy"] == pytest.approx((chosen > rejected).float().mean().item())
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=True, map_location="cpu")
    assert set(checkpoint["current"]) == {"loop_gates"}
    assert (checkpoint["current"] is checkpoint["best"]["weights"]) == (selected == 2)


def test_replay_cap_is_inclusive_and_blocks_drift_before_style_scoring(net, tmp_path, monkeypatch):
    cap = 4.02
    replay = iter([4.0, cap, math.nextafter(cap, math.inf)])
    style = iter([4.0, 3.0])  # Epoch two must be rejected without a third style score.
    monkeypatch.setattr(validation, "_loader", lambda _p, _m, name, _b: name)
    monkeypatch.setattr(validation, "_nll", lambda _m, name, _c: next(replay if name == "dev" else style))
    validate = validation.make_validator(net, tmp_path, batch_size=2, max_dev_nll=cap, chunk_size=3)
    report = _run(net, tmp_path, validate=validate)
    assert [row["score"] for row in report["history"]] == [4.0, (cap + 3) / 2, None]
    assert report["selected"]["epoch"] == 1
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=True, map_location="cpu")
    assert torch.equal(net.loop_gates, checkpoint["best"]["weights"]["loop_gates"])


def test_epoch_restart_matches_uninterrupted_with_dropout_and_tied_weights(net, tmp_path):
    complete, partial = tmp_path / "complete", tmp_path / "partial"
    expected = copy.deepcopy(net)
    scores = iter([3, 2, 1])
    report = _run(expected, complete, validate=lambda _: next(scores), mode="full")

    def interrupt(model):
        try:
            return next(scores)
        except StopIteration:
            raise RuntimeError("interrupted")

    scores = iter([3, 2])
    with pytest.raises(RuntimeError, match="interrupted"):
        _run(copy.deepcopy(net), partial, mode="full", validate=interrupt)
    resumed = copy.deepcopy(net)
    scores = iter([1])
    assert _run(resumed, partial, mode="full", validate=interrupt, resume=True) == report
    assert resumed.tok_emb.weight is resumed.head.weight
    torch.testing.assert_close(resumed.state_dict(), expected.state_dict(), rtol=0, atol=0)
    assert _run(net, partial, mode="full", validate=interrupt, resume=True) == report
    torch.testing.assert_close(net.state_dict(), expected.state_dict(), rtol=0, atol=0)


def test_resume_detects_changed_inputs(net, tmp_path):
    options = dict(epochs=1, validate=lambda _: 2.0)
    _run(net, tmp_path, **options)
    with pytest.raises(FileExistsError):
        _run(net, tmp_path, **options)
    for changed in ({"pairs": PAIRS[::-1]}, {"seed": 12}, {"mode": "tail"}):
        with pytest.raises(ValueError, match="unchanged"):
            _run(net, tmp_path, **options, resume=True, **changed)
    changed = copy.deepcopy(net)
    changed.drop.p = 0.3
    with pytest.raises(ValueError, match="unchanged"):
        _run(changed, tmp_path, **options, resume=True)
    with torch.no_grad():
        net.tok_emb.weight[0, 0] += 1
    with pytest.raises(ValueError, match="unchanged"):
        _run(net, tmp_path, **options, resume=True)


@pytest.mark.parametrize("bad", [math.nan, -math.inf, math.inf])
def test_invalid_baseline_cannot_be_selected(net, tmp_path, bad):
    with pytest.raises(FloatingPointError, match="validation"):
        _run(net, tmp_path, validate=lambda _: bad)
    assert not (tmp_path / "last.pt").exists()


def test_resume_checks_saved_selection(net, tmp_path):
    opts = dict(epochs=1, validate=lambda _: 1)
    _run(net, tmp_path, **opts)
    path = tmp_path / "last.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    state["best"]["epoch"] = 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="disagree"):
        _run(net, tmp_path, **opts, resume=True)
    state["best"]["epoch"] = 0
    state["best"]["weights"]["loop_gates"].fill_(0.7)
    torch.save(state, path)
    with pytest.raises(ValueError, match="disagree"):
        _run(net, tmp_path, **opts, resume=True)
    path.unlink()
    with pytest.raises(ValueError, match="Missing preference checkpoint"):
        _run(net, tmp_path, **opts, resume=True)
