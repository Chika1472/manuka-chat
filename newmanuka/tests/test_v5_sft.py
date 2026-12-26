"""Tiny CPU SFT updates, rollback and interrupted epoch-boundary resume."""

import gzip
import json
import math
import shutil
from dataclasses import replace

import pytest
import torch

from manuka.artifacts import write_line
from manuka.config import ModelConfig, TrainConfig
from manuka.engine import Trainer
from manuka.v3.model import MatchingConfig
from manuka.v4.sft_data import _pair
from manuka.v5.model import ManukaV5
from manuka.v5.sft import run_sft
from manuka.v5.validation import make_validator

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3}


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _model():
    torch.manual_seed(9)
    return ManukaV5(
        ModelConfig(32, 8, 3, 2, 1, max_len=16, dropout=0.1),
        MatchingConfig(layer=1, dimension=8),
        specials=SPECIALS,
        prompt_rank=4,
    )


@pytest.fixture
def options(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    for split, start in (("train", 4), ("dev", 7), ("style_dev", 10)):
        with gzip.open(prepared / f"{split}.jsonl.gz", "wb") as stream:
            for token in range(start, start + 3):
                write_line(stream, _pair(SPECIALS, [token], [token + 10] * (1 + token % 3), split))
    settings = TrainConfig(
        batch_size=2,
        accum=2,
        epochs=1,
        label_smoothing=0,
        gradient_checkpointing=True,
        loss_chunk_size=2,
    )
    return dict(
        prepared=prepared,
        output=tmp_path / "sft",
        settings=settings,
        mode="tail",
        gate_lr=0.001,
        reverse_weight=0.2,
        max_dev_drift=0.02,
    )


def test_sft_one_update_and_resume(options):
    model = _model()
    result = run_sft(model, **options)
    assert not model.training and model.gradient_checkpointing
    assert [row["epoch"] for row in result["history"]] == [0, 1]
    assert [row["optimizer_steps"] for row in result["history"]] == [0, 1]
    assert [row["skipped_steps"] for row in result["history"]] == [0, 0]
    for row in result["history"]:
        assert math.isfinite(row["score"])
        assert row["score"] == (row["dev_nll"] + row["style_nll"]) / 2
    settings = options["settings"]
    validate = make_validator(
        model,
        options["prepared"],
        batch_size=settings.batch_size,
        max_dev_nll=result["selected"]["dev_nll"],
        chunk_size=settings.loss_chunk_size,
    )
    assert validate(model) == result["selected"]["score"]
    last = torch.load(options["output"] / "last.pt", map_location="cpu", weights_only=True)
    assert last["scheduler"]["last_epoch"] == 1
    assert last["model"]["loop_gates"].count_nonzero()
    assert last["model"]["prompt_attention.out.weight"].count_nonzero()
    assert torch.equal(last["model"]["tok_emb.weight"], _model().tok_emb.weight)
    restored = _model()
    assert run_sft(restored, **options, resume=True) == result
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        run_sft(restored, **options)
    with pytest.raises(ValueError, match="unchanged"):
        run_sft(restored, **{**options, "mode": "full"}, resume=True)
    selected = result["selected"]["epoch"]
    (options["output"] / f"best-{selected}.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="modified"):
        run_sft(restored, **options, resume=True)


@pytest.mark.parametrize(("drift", "expected"), [(0.02, 1), (0.021, 0)])
def test_sft_drift_guard_and_gate_only_snapshots(options, monkeypatch, drift, expected):
    losses = iter([4.0, 4.0, 4.0 + drift, 3.0])
    monkeypatch.setattr(Trainer, "evaluate", lambda *_: next(losses))
    model = _model()
    result = run_sft(model, **{**options, "mode": "gates", "reverse_weight": 0})
    assert result["selected"]["epoch"] == expected
    assert result["trainable_parameters"] == model.loop_gates.numel()
    assert bool(model.loop_gates.count_nonzero()) == bool(expected)
    initial = torch.load(options["output"] / "best-0.pt", map_location="cpu", weights_only=True)
    assert set(initial) == {"loop_gates"}
    assert model.head.weight is model.tok_emb.weight


def test_sft_interrupt_after_log_before_checkpoint(options, monkeypatch):
    options["settings"] = replace(options["settings"], epochs=2)
    expected = _model()
    baseline = options["output"].with_name("reference")
    reference = run_sft(expected, **{**options, "output": baseline})
    save = Trainer.save_checkpoint

    def interrupted(self, path):
        if self.epoch == 2:
            raise RuntimeError("interrupted")
        save(self, path)

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "save_checkpoint", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            run_sft(_model(), **options)
    # A different checkout may use different paths for the same files.
    for key in ("prepared", "output"):
        source = options[key]
        options[key] = shutil.copytree(source, source.parent / "relocated" / source.name)
    model = _model()
    result = run_sft(model, **options, resume=True)
    assert [row["score"] for row in result["history"]] == [row["score"] for row in reference["history"]]
    torch.testing.assert_close(model.state_dict(), expected.state_dict(), rtol=0, atol=0)
    # Resume from epoch 1, where AdamW moment buffers and dropout RNG have advanced.
    uninterrupted, resumed = (
        torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        for path in (baseline, options["output"])
    )
    assert uninterrupted["optimizer"]["state"]
    for key in ("model", "optimizer", "scheduler", "scaler", "python_rng_state", "torch_rng_state"):
        torch.testing.assert_close(resumed[key], uninterrupted[key], rtol=0, atol=0)


def test_nonfinite_eval_resumes_previous_epoch_then_respects_patience(options, monkeypatch):
    options["settings"] = replace(options["settings"], epochs=3, patience=1)
    losses = iter([4.0, 4.0, 4.1, math.nan, 4.1, 3.8])
    monkeypatch.setattr(Trainer, "evaluate", lambda *_: next(losses))
    with pytest.raises(FloatingPointError, match="Non-finite"):
        run_sft(_model(), **options)
    state = torch.load(options["output"] / "last.pt", map_location="cpu", weights_only=True)
    assert state["epoch"] == 0
    model = _model()
    result = run_sft(model, **options, resume=True)
    assert [row["epoch"] for row in result["history"]] == [0, 1]
    assert result["selected"]["epoch"] == 0
    torch.testing.assert_close(model.state_dict(), state["model"], rtol=0, atol=0)
    assert run_sft(_model(), **options, resume=True) == result


def test_sft_resume_rejects_changed_baseline_or_missing_optimizer(options):
    result = run_sft(_model(), **options)
    output = options["output"]
    log = output / "history.json"
    history = result["history"]
    history[0]["dev_nll"] += 1.0
    log.write_text(json.dumps(history), encoding="utf-8")
    with pytest.raises(ValueError, match="history"):
        run_sft(_model(), **options, resume=True)
    (output / "last.pt").unlink()
    with pytest.raises(ValueError, match="Missing SFT optimizer"):
        run_sft(_model(), **options, resume=True)
