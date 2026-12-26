"""Verify that the four pilot cells differ only in reader and loss, using tiny CPU inputs."""

import copy
import math
from itertools import product

import pytest
import torch

from benchmarks.v5_factorial import fit
from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.alignment import _fingerprint
from manuka.v5.branch import BranchObjective
from manuka.v5.centered import CenteredReader
from manuka.v5.model import ManukaV5
from manuka.v5.preference import PairedPreferenceObjective
from manuka.v5.preferences import Preference
from manuka.v5.reading import QuestionReader

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
OPTIONS = dict(seed=41, steps=2, rank=8, lr=0.003, branch_weight=0.0, centered=False)


def _pairs():
    # The first prompt token identifies each row. Include strict prefixes (EOS
    # branches) and distinct first tokens, with enough rows to test the step cap.
    for token in range(5, 77, 2):
        a = (81, 82)
        b = (81, 82, 83) if token % 4 == 1 else (84, 85)
        yield Preference((token, 79), a, b)
        yield Preference((token + 1, 79), b, a)


ROWS = tuple(_pairs())


@pytest.fixture
def net():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(919)
            model = ManukaV5(
                ModelConfig(96, 16, 3, 4, 2, max_len=12, dropout=0.25),
                MatchingConfig(layer=1, dimension=8),
                specials=SPECIALS,
                prompt_rank=4,
            ).eval()
            with torch.no_grad():
                model.loop_gates.fill_(0.25)
                model.prompt_attention.out.weight.normal_(std=0.1)
            yield model
    finally:
        torch.set_num_threads(previous)


def _run(net, rows=ROWS, **changes):
    return fit(net, rows, SPECIALS, **{**OPTIONS, **changes})


def test_cells_share_initial_weights_batches_and_dropout_but_update_only_reader(net):
    base = copy.deepcopy(net).train()
    # Observe the actual input order and dropout, independently of the report.
    tokens, dropout, initial = [], [], []

    def observe(module, args):
        if not tokens:
            assert not net.reader.out.weight.count_nonzero()
            initial.append((_fingerprint(net.reader.named_parameters()), torch.get_rng_state()))
        tokens.append(args[0][::2, 1].tolist())

    def record_dropout(module, args, output):
        assert module.training
        dropout.append(output.detach().clone())

    token_hook = net.tok_emb.register_forward_pre_hook(observe)
    dropout_hook = net.drop.register_forward_hook(record_dropout)
    try:
        for centered, weight in product((False, True), (0.0, 0.75)):
            tokens.clear()
            dropout.clear()
            previous = net.reader
            result = _run(net, centered=centered, branch_weight=weight)
            assert net.reader is not previous
            assert type(net.reader) is (CenteredReader if centered else QuestionReader)
            assert net.centered_read is centered and net.read_rank == OPTIONS["rank"]
            assert not net.training and not net.reader.training
            assert len(result["losses"]) == 2 and all(map(math.isfinite, result["losses"]))
            assert initial[-1][0] == result["initial_sha256"] == initial[0][0]
            assert net.reader.out.weight.count_nonzero()
            assert result["final_sha256"] == _fingerprint(net.reader.named_parameters())
            for name, param in base.named_parameters():
                frozen = net.get_parameter(name)
                assert not frozen.requires_grad and frozen.grad is None
                assert torch.equal(frozen, param), name

            indices = result["indices"]
            assert len(indices) == len(set(indices)) == 8
            groups = zip(indices[::2], indices[1::2], strict=True)
            assert all(a % 2 == 0 and b == a + 1 for a, b in groups)
            assert tokens == [[i + 5 for i in indices[k : k + 4]] for k in (0, 4)]
            assert len(dropout) == 2
            if previous is None:
                first_order, first_dropout = indices, dropout.copy()
            else:
                assert indices == first_order
                torch.testing.assert_close(dropout, first_dropout, rtol=0, atol=0)

            # Replay step one on the reader-free decoder at the same dropout state.
            objective = BranchObjective(branch_weight=weight) if weight else PairedPreferenceObjective()
            torch.set_rng_state(initial[-1][1])
            with torch.no_grad():
                cold = objective(base, [ROWS[i] for i in indices[:4]], SPECIALS)
            assert result["losses"][0] == pytest.approx(cold.item(), abs=1e-6)
    finally:
        token_hook.remove()
        dropout_hook.remove()


def test_seed_reproduces_endpoint_after_other_cells(net):
    options = dict(centered=True, branch_weight=1.0, steps=1)
    first = _run(net, **options)
    other = _run(net, seed=17, **options)
    assert first["indices"] != other["indices"]
    assert first["initial_sha256"] != other["initial_sha256"]
    assert first == _run(net, **options)


@pytest.mark.parametrize(
    "changes",
    [
        {"steps": 0},
        {"steps": 17},
        {"steps": True},
        {"rank": 0},
        {"rank": 6},
        {"centered": 1},
        {"seed": -1},
        {"lr": float("nan")},
        {"branch_weight": -1},
    ],
)
def test_invalid_cell_rejected_before_attaching_reader(net, changes):
    with pytest.raises(ValueError):
        _run(net, **changes)
    assert net.reader is None


def test_incomplete_and_misaligned_groups_fail_before_sampling(net):
    for rows in (ROWS[:6], ROWS[:-1], (*ROWS[:-1], ROWS[0])):
        with pytest.raises(ValueError):
            _run(net, rows)
        assert net.reader is None
