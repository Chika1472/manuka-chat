"""The preference gate must use the same response-only development score as SFT."""

import gzip
import math

import pytest
import torch

from manuka.artifacts import write_line
from manuka.config import ModelConfig, TrainConfig
from manuka.corpus import pack_pair
from manuka.engine import Trainer
from manuka.v3.model import MatchingConfig
from manuka.v4.batching import make_sft_loaders
from manuka.v4.sft_objective import SFTObjective
from manuka.v5.model import ManukaV5
from manuka.v5.validation import load_split, load_style, make_validator


@pytest.fixture
def candidate(tmp_path):
    specials = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(99)
        model = ManukaV5(
            ModelConfig(32, 16, 3, 4, 2, max_len=32, dropout=0.4),
            MatchingConfig(layer=1, dimension=8),
            specials=specials,
        )
    # Different response lengths, split sizes and an incomplete final minibatch.
    for name, lengths in (("dev", [1, 2, 6]), ("style_dev", [2, 2])):
        with gzip.open(tmp_path / f"{name}.jsonl.gz", "wb") as stream:
            for i, n in enumerate(lengths):
                row = pack_pair({}, [5 + i, 12], [10 + n] * n, specials, model.max_len)
                write_line(stream, row)
    return model


@pytest.mark.parametrize("chunk_size", [0, 3])
def test_validator_matches_sft_at_threshold_and_preserves_dropout_rng(candidate, tmp_path, chunk_size):
    settings = TrainConfig(batch_size=2, accum=1, epochs=1, label_smoothing=0, loss_chunk_size=chunk_size)
    rows = load_split(tmp_path, candidate, "dev")
    _, dev = make_sft_loaders(rows, rows, settings, pin_memory=False)
    trainer = Trainer(candidate, settings, 1, loss_fn=SFTObjective())
    original = trainer.evaluate(dev)
    style = trainer.evaluate(load_style(tmp_path, candidate, settings.batch_size))
    candidate.train()
    rng = torch.get_rng_state()
    validate = make_validator(
        candidate, tmp_path, batch_size=settings.batch_size, max_dev_nll=original, chunk_size=chunk_size
    )
    modes = []
    hook = candidate.tok_emb.register_forward_hook(
        lambda module, *_: modes.append((module.training, torch.is_grad_enabled()))
    )
    try:
        assert validate(candidate) == (original + style) / 2
    finally:
        hook.remove()
    assert modes == [(False, False)] * 3
    assert candidate.training and torch.equal(rng, torch.get_rng_state())
    reject = make_validator(
        candidate, tmp_path, batch_size=2, max_dev_nll=original - 1e-5, chunk_size=chunk_size
    )
    assert reject(candidate.eval()) == math.inf
    assert not candidate.training


def test_validator_scores_supplied_weights_and_rejects_nonfinite_loss(candidate, tmp_path):
    validate = make_validator(candidate, tmp_path, batch_size=1, max_dev_nll=30, chunk_size=4)
    candidate.eval()
    baseline = validate(candidate)
    with torch.no_grad():
        candidate.loop_gates.fill_(0.6)
    assert baseline != validate(candidate)
    with torch.no_grad():
        candidate.loop_gates.fill_(math.nan)
    with pytest.raises(FloatingPointError, match="validation"):
        validate(candidate.train())
    assert candidate.training


def test_invalid_settings_are_rejected_before_loading(candidate, tmp_path):
    args = dict(batch_size=1, chunk_size=4, max_dev_nll=0)
    for key, value in (("batch_size", 0), ("chunk_size", -1), ("max_dev_nll", math.nan)):
        with pytest.raises(ValueError, match=key):
            make_validator(candidate, tmp_path, **{**args, key: value})
    with pytest.raises(ValueError, match="split"):
        load_split(tmp_path, candidate, "test")
