"""Check dev calibration against full-vocabulary v3 mixture likelihoods."""

from itertools import product

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.evaluate import measure, summarize
from manuka.v3.memory import TokenMemory
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v4 import calibration
from manuka.v4.memory import TokenMemory as CalibratedMemory

SPECIAL = {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4}
ROWS = [
    {"input_ids": [1, 5, 2, 6, 3], "labels": [-100] * 3 + [6, 3], "pair_kind": "a"},
    {"input_ids": [1, 7, 8, 2, 9, 6, 11, 3], "labels": [-100] * 4 + [9, 6, 11, 3], "pair_kind": "a"},
    {"input_ids": [1, 10, 2, 6, 9, 3], "labels": [-100] * 3 + [6, 9, 3], "pair_kind": "b"},
]


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def tiny():
    torch.manual_seed(42)
    model = ManukaV3(
        ModelConfig(16, 16, 1, 4, 2, max_len=16, dropout=0),
        MatchingConfig(layer=1, dimension=8),
        specials=SPECIAL,
    ).eval()
    # Several votes for token 6, no votes for token 11.
    targets = torch.tensor([3, 3, 3, 5, 6, 6, 6, 9, 10])
    memory = TokenMemory.fit(torch.randn(len(targets), 16), targets, dimension=4).float()
    return model, memory


def _nll(model, memory):
    return summarize(measure(model, ROWS, SPECIAL, memory=memory, choices=1))["nll"]


def test_calibration_matches_full_distributions_and_counts_each_answer_token(tiny, monkeypatch):
    model, memory = tiny
    memory.scale, memory.weight = 16.5, 0.31
    monkeypatch.setattr(calibration, "_TEMPERATURES", (1.0, 0.9, 1.1))
    monkeypatch.setattr(calibration, "_SCALES", (12.0, 24.0))
    monkeypatch.setattr(calibration, "_WEIGHTS", (0.1, 0.4))
    # Force two supervised positions per block, including splits inside an answer.
    monkeypatch.setattr(calibration, "_BLOCK_ELEMENTS", 32)
    sizes = []
    with model.head.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0]))):
        result = calibration.calibrate_memory(model, memory, ROWS, SPECIAL, batch_size=2)
    assert result["tokens"] == sum(sizes) == 9
    assert max(sizes) == 2
    assert (memory.scale, memory.weight) == (16.5, 0.31)
    assert result["baseline_nll"] == pytest.approx(_nll(model, memory), abs=2e-6)
    candidates = {}
    for t, s, w in product((1.0, 0.9, 1.1), (16.5, 12.0, 24.0), (0.31, 0.1, 0.4)):
        candidate = TokenMemory(**memory.state_dict(), scale=s, weight=w)
        candidates[t, s, w] = _nll(model, lambda h, z, mem=candidate, temp=t: mem(h, z / temp))
    t, s, w = min(candidates, key=candidates.get)
    assert result["mixture"] == {"temperature": t, "scale": s, "weight": w}
    assert result["nll"] == pytest.approx(candidates[t, s, w], abs=2e-6)


def test_calibration_replays_with_exported_mixture_and_is_batch_independent(tiny):
    model, memory = tiny
    single = calibration.calibrate_memory(model, memory, ROWS, SPECIAL, batch_size=1)
    together = calibration.calibrate_memory(model, memory, ROWS, SPECIAL)
    assert single["mixture"] == together["mixture"]
    assert single["nll"] == pytest.approx(together["nll"], abs=2e-6)
    assert together["nll"] <= together["baseline_nll"]
    calibrated = CalibratedMemory(**memory.state_dict(), **together["mixture"])
    assert together["nll"] == pytest.approx(_nll(model, calibrated), abs=2e-6)


def test_calibration_keeps_v3_on_exact_tie(tiny):
    model, _ = tiny
    with torch.no_grad():
        model.head.weight.zero_()
    # Both components are uniform across all 16 tokens for every grid point.
    memory = TokenMemory(torch.zeros(16), torch.eye(16), torch.zeros(16, 16), torch.arange(16))
    result = calibration.calibrate_memory(model, memory, ROWS, SPECIAL)
    assert result["nll"] == result["baseline_nll"]
    assert result["mixture"] == {"scale": memory.scale, "weight": memory.weight, "temperature": 1.0}


def test_calibration_rejects_invalid_inputs(tiny):
    model, memory = tiny
    with pytest.raises(ValueError, match="development"):
        calibration.calibrate_memory(model, memory, [], SPECIAL)
    with pytest.raises(ValueError, match="batch size"):
        calibration.calibrate_memory(model, memory, ROWS, SPECIAL, batch_size=0)
    with pytest.raises(ValueError, match="masked"):
        calibration.calibrate_memory(model, memory, [dict(ROWS[0], labels=ROWS[0]["input_ids"])], SPECIAL)
    with pytest.raises(ValueError, match="eval"):
        calibration.calibrate_memory(model.train(), memory, ROWS, SPECIAL)
