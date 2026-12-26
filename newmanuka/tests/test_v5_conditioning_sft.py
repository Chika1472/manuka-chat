"""Check the reader's SFT gradients against unpadded, individually shifted dialogues."""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig, TrainConfig
from manuka.v3.model import MatchingConfig
from manuka.v4.batching import make_sft_loaders
from manuka.v4.sft_data import _pair, _write
from manuka.v4.sft_objective import SFTObjective
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5
from manuka.v5.parameters import configure_training
from manuka.v5.validation import load_split


SPECIALS = {"BOS": 31, "SEP": 30, "EOS": 29, "PAD": 28, "UNK": 27}
# The longest row fills max_len including EOS. The last gives a singleton source.
EXAMPLES = [
    ((5, 6, 7, 8), (10, 11, 12, 13, 14)),
    ((5, 6, 9, 8), (10, 11, 15)),
    ((16,), (17,)),
]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(157)
        yield


def _model(*, centered, dropout=0):
    model = ManukaV5(
        ModelConfig(32, 16, 4, 4, 2, max_len=12, dropout=dropout),
        MatchingConfig(layer=1, dimension=8),
        specials=SPECIALS,
        loop=LoopConfig(2, 3, 3),
        read_rank=8,
        prompt_rank=4,
        centered_read=centered,
        gradient_checkpointing=True,
    )
    # Activate all branches. Neutral projections could hide missing gradients.
    with torch.no_grad():
        model.roles.normal_(std=0.1)
        model.reader.out.weight.normal_(std=0.1)
        model.prompt_attention.out.weight.normal_(std=0.1)
        model.loop_gates.uniform_(-0.25, 0.25)
    return model.train()


def _group(model, tmp_path, reverse_weight):
    rows = [_pair(SPECIALS, q, a, "synthetic") for q, a in EXAMPLES]
    _write(tmp_path / "train.jsonl.gz", rows)
    train = load_split(tmp_path, model, "train")
    config = TrainConfig(batch_size=2, accum=2, epochs=1, label_smoothing=0)
    loader, _ = make_sft_loaders(train, train, config, pin_memory=False, reverse_weight=reverse_weight)
    return next(iter(loader))


def _reference(model, *, reverse):
    losses = []
    for question, answer in EXAMPLES:
        source, target = (answer, question) if reverse else (question, answer)
        x = torch.tensor([[model.bos, *source, model.sep, *target]])
        h, _, _ = model._decode(x, reverse_start=0 if reverse else None)
        logits = model.head(model.ln_f(h))[0]
        # SEP predicts the first content token; the final content token predicts EOS.
        gold = torch.tensor([*target, model.eos])
        losses.append(F.cross_entropy(logits[len(source) + 1 :], gold, reduction="none"))
    return torch.cat(losses).mean()


@pytest.mark.parametrize("centered,reverse_weight", [(False, 0.37), (True, 0.37), (True, 0.0)])
def test_sft_mask_shift_and_directional_gradients(tmp_path, centered, reverse_weight):
    model = _model(centered=centered)
    configure_training(model, mode="full")
    ref = deepcopy(model)
    ref.gradient_checkpointing = False
    group = _group(model, tmp_path, reverse_weight)
    objective = SFTObjective(reverse_weight)
    actual = torch.stack([objective(model, batch, 0, 3) for batch in group]).mean()
    expected = _reference(ref, reverse=False)
    if reverse_weight:
        expected = expected + reverse_weight * _reference(ref, reverse=True)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for p, q in zip(model.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    assert model.roles.grad[:, :2].norm() > 0
    assert bool(model.roles.grad[:, 2:].count_nonzero()) == bool(reverse_weight)
    assert (model.loop_gates.grad.norm(dim=1) > 0).all()
    assert all(p.grad.norm() > 0 for p in model.reader.parameters())


def test_reverse_rows_exchange_reader_source_and_prediction_positions(tmp_path):
    model = _model(centered=True)
    configure_training(model, mode="read")
    batch = _group(model, tmp_path, 0.2)[0]
    expected = []
    for side in (batch.lm, batch.reverse):
        mask = torch.zeros_like(side.inputs, dtype=torch.bool)
        mask.flatten()[side.positions] = True
        expected.append(mask)
    predict = torch.cat(expected)
    tokens = torch.cat((batch.lm.inputs, batch.reverse.inputs))
    source = tokens.ne(model.bos) & tokens.ne(model.pad) & ~predict

    outputs = {}

    def retain(layer, _, tensor):
        tensor.retain_grad()
        outputs[layer] = tensor

    kv, query = model.reader.kv, model.reader.query_gate
    with kv.register_forward_hook(retain), query.register_forward_hook(retain):
        SFTObjective(0.2)(model, batch, 0, 2).backward()
    assert torch.equal(outputs[kv].grad.ne(0).any(-1), source)
    assert torch.equal(outputs[query].grad.ne(0).any(-1), predict)


def test_reader_only_dropout_checkpoint_replay(tmp_path):
    model = _model(centered=True, dropout=0.25)
    configure_training(model, mode="read")
    batch = _group(model, tmp_path, 0.2)[0]
    initial = torch.get_rng_state()
    results = []
    for checkpoint in (False, True):
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing = checkpoint
        torch.set_rng_state(initial)
        loss = SFTObjective(0.2)(model, batch, 0, 2)
        after_forward = torch.get_rng_state()
        loss.backward()
        assert not torch.equal(initial, after_forward)
        assert torch.equal(after_forward, torch.get_rng_state())
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        gradients = [p.grad for p in model.reader.parameters()]
        assert all(g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in gradients)
        results.append((loss.detach(), gradients))
    torch.testing.assert_close(*results)
