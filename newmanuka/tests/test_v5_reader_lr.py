"""CPU checks for a separate reader rate and backward-compatible resumes."""

import json

import pytest
import torch

from manuka.config import ModelConfig, TrainConfig
from manuka.v3.model import MatchingConfig
from manuka.v4.sft_data import _pair, _write
from manuka.v5.alignment import run_preference
from manuka.v5.model import ManukaV5
from manuka.v5.parameters import configure_training
from manuka.v5.preference import PreferenceObjective
from manuka.v5.preferences import Preference
from manuka.v5.sft import run_sft

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
BASE, GATE, READER = 5e-6, 1e-3, 2.5e-4


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _model(rank=8, *, centered_read=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        return ManukaV5(
            ModelConfig(32, 16, 3, 4, 2, max_len=16, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
            read_rank=rank,
            centered_read=centered_read,
        )


def test_reader_rate_requires_positive_finite_value_and_trainable_reader():
    model = _model()
    configure_training(model, mode="read", reader_lr=READER)
    trainable = {p for p in model.parameters() if p.requires_grad}
    for invalid in (0, -0.1, float("nan"), float("inf"), True, "0.001"):
        with pytest.raises(ValueError, match="reader_lr"):
            configure_training(model, reader_lr=invalid)
    with pytest.raises(ValueError, match="reader_lr"):
        configure_training(model, mode="gates", reader_lr=READER)
    with pytest.raises(ValueError, match="reader_lr"):
        configure_training(_model(rank=0), reader_lr=READER)
    assert trainable == {p for p in model.parameters() if p.requires_grad}


@pytest.fixture(params=["sft", "preference"])
def stage(tmp_path, request):
    if request.param == "preference":
        return run_preference, dict(
            pairs=[Preference((5, 8), (11, 14), (17, 20))],
            specials=SPECIALS,
            objective=PreferenceObjective(chunk_size=2),
            lr=BASE,
            epochs=1,
            batch_size=1,
            seed=42,
            validate=lambda _: 1.0,
        )
    for i, split in enumerate(("train", "dev", "style_dev")):
        row = _pair(SPECIALS, [5 + i, 8 + i], [11 + i, 14 + i], split)
        _write(tmp_path / f"{split}.jsonl.gz", [row])
    return run_sft, dict(
        prepared=tmp_path,
        settings=TrainConfig(
            batch_size=1,
            accum=1,
            epochs=1,
            base_lr=BASE,
            min_lr=BASE / 10,
            label_smoothing=0,
            gradient_checkpointing=True,
            loss_chunk_size=2,
        ),
        reverse_weight=0.2,
        max_dev_drift=0.02,
    )


def _checkpoint(output):
    state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    if "scheduler" in state:
        state["inputs"] = json.loads((output / "inputs.json").read_text(encoding="utf-8"))
        state["current"] = state["model"]
    return state


def test_unused_rate_rejected_before_updating_model_or_writing(tmp_path, stage):
    run, settings = stage
    model = _model()
    output = tmp_path / "invalid"
    flags = [p.requires_grad for p in model.parameters()]
    with pytest.raises(ValueError, match="reader_lr"):
        run(model, output=output, mode="gates", gate_lr=GATE, reader_lr=READER, **settings)
    assert [p.requires_grad for p in model.parameters()] == flags
    assert not model.gradient_checkpointing
    assert not output.exists()


def test_only_reader_first_update_scales_with_override(tmp_path, stage):
    run, settings = stage
    options = dict(settings, mode="tail", gate_lr=GATE)
    baseline = run(_model(), output=tmp_path / "default", **options)
    run(_model(), output=tmp_path / "custom", reader_lr=READER, **options)
    default, custom = (_checkpoint(tmp_path / name) for name in ("default", "custom"))
    assert "reader_lr" not in default["inputs"] and "centered_read" not in default["inputs"]
    assert run(_model(), output=tmp_path / "default", resume=True, **options) == baseline
    assert custom["inputs"] == {**default["inputs"], "reader_lr": READER}
    rates = [BASE, READER, READER, GATE]
    if run is run_sft:
        assert custom["scheduler"]["base_lrs"] == rates
        rates = [lr / 10 for lr in rates]  # warmup floor
    assert [group["lr"] for group in custom["optimizer"]["param_groups"]] == pytest.approx(rates)
    # This zero-initialized weight has no first-step AdamW decay contribution.
    before, after = default["current"], custom["current"]
    assert before["reader.out.weight"].count_nonzero()
    torch.testing.assert_close(after["reader.out.weight"], before["reader.out.weight"] / 4, atol=0, rtol=1e-5)
    for name, value in before.items():
        if not name.startswith("reader."):
            assert torch.equal(after[name], value), name
    with pytest.raises(ValueError, match="unchanged"):
        run(_model(), output=tmp_path / "default", reader_lr=GATE, resume=True, **options)


def test_centered_reader_resume_checks_rate_and_semantics(tmp_path, stage):
    run, settings = stage
    output = tmp_path / "centered"
    options = dict(settings, output=output, mode="read", gate_lr=GATE, reader_lr=READER)
    model = _model(centered_read=True)
    result = run(model, **options)
    state = _checkpoint(output)
    assert state["inputs"]["centered_read"] is True
    assert state["inputs"]["reader_lr"] == READER
    rates = [group.get("initial_lr", group["lr"]) for group in state["optimizer"]["param_groups"]]
    assert rates == [READER, READER]
    assert state["current"]["reader.out.weight"].count_nonzero()
    restored = _model(centered_read=True)
    assert run(restored, resume=True, **options) == result
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="unchanged"):
        run(_model(), resume=True, **options)
    with pytest.raises(ValueError, match="unchanged"):
        run(_model(centered_read=True), resume=True, **{**options, "reader_lr": GATE})
