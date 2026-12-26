"""Keep counterfactual prompts together in every preference minibatch."""

import random
from dataclasses import asdict, replace

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.alignment import run_preference
from manuka.v5.model import ManukaV5
from manuka.v5.preference import PairedPreferenceObjective, PreferenceObjective
from manuka.v5.preferences import Preference

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3}
GROUPS = [
    (Preference((i,), (i + 2,), (i + 3,)), Preference((i + 1,), (i + 3,), (i + 2,)))
    for i in range(5, 25, 4)
]
ROWS = tuple(row for group in GROUPS for row in group)


@pytest.fixture
def net():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield ManukaV5(
            ModelConfig(32, 8, 2, 2, 1, max_len=8, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
        )
    torch.set_num_threads(previous)


def _run(model, output, objective, *, rows=ROWS, batch_size=4, resume=False):
    return run_preference(
        model,
        rows,
        SPECIALS,
        output,
        objective=objective,
        mode="gates",
        lr=1e-4,
        gate_lr=0.01,
        epochs=1,
        batch_size=batch_size,
        seed=42,
        validate=lambda _: 1.0,
        resume=resume,
    )


@pytest.mark.parametrize("objective", [PairedPreferenceObjective(), PreferenceObjective()])
def test_shuffle_and_resume_keep_the_objective_contract(net, tmp_path, monkeypatch, objective):
    batches = []
    cls = type(objective)
    score = cls.scores

    def record(self, model, pairs, specials):
        batches.append((model.training, tuple(pairs)))
        return score(self, model, pairs, specials)

    monkeypatch.setattr(cls, "scores", record)
    paired = isinstance(objective, PairedPreferenceObjective)
    size = 4 if paired else 3
    result = _run(net, tmp_path, objective, batch_size=size)
    order = list(GROUPS if paired else ROWS)
    random.Random(43).shuffle(order)
    expected = tuple(row for group in order for row in group) if paired else tuple(order)
    assert expected != ROWS
    training = [rows for train, rows in batches if train]
    assert training == [expected[i : i + size] for i in range(0, len(ROWS), size)]
    # The smaller final batch also keeps the two related prompts together.
    evaluation = [rows for train, rows in batches if not train]
    assert evaluation == [ROWS[i : i + size] for i in range(0, len(ROWS), size)] * 2
    state = torch.load(tmp_path / "last.pt", weights_only=True, map_location="cpu")
    assert state["inputs"]["objective"] == asdict(objective)
    assert _run(net, tmp_path, objective, batch_size=size, resume=True) == result
    if paired:
        with pytest.raises(ValueError, match="unchanged"):
            _run(net, tmp_path, replace(objective, contrast_weight=0.5), resume=True)


@pytest.mark.parametrize(
    ("rows", "batch_size"),
    [(ROWS, 3), (ROWS[:-1], 4), (ROWS[:-1] + (ROWS[1],), 4)],
)
def test_invalid_pairs_fail_before_training_or_writing(net, tmp_path, rows, batch_size):
    output = tmp_path / "paired"
    initial = [p.requires_grad for p in net.parameters()]
    with pytest.raises(ValueError):
        _run(net, output, PairedPreferenceObjective(), rows=rows, batch_size=batch_size)
    assert not output.exists()
    assert [p.requires_grad for p in net.parameters()] == initial
