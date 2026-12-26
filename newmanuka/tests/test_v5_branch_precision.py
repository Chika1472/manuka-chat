"""CPU cold checks of centered question reading and branch-level supervision."""

from dataclasses import replace

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.branch import BranchObjective
from manuka.v5.centered import CenteredReader
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5
from manuka.v5.parameters import configure_training
from manuka.v5.preferences import Preference

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
# The first group disagrees immediately. In the second, EOS itself competes
# with token 18 after three common tokens, in both possible directions.
PAIRS = [
    Preference((5, 6, 7), (8,), (9, 10, 11)),
    Preference((5, 12, 7), (9, 10, 11), (8,)),
    Preference((13, 14), (15, 16, 17), (15, 16, 17, 18, 19)),
    Preference((13, 20, 14), (15, 16, 17, 18, 19), (15, 16, 17)),
]
OBJECTIVE = BranchObjective(branch_weight=1, contrast_weight=1, chunk_size=3)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(179)
        yield


@pytest.fixture(params=[False, True], ids=["fp32", "bf16"])
def amp(request):
    return request.param


def _model(*, dropout=0, cold=False):
    net = ManukaV5(
        ModelConfig(32, 32, 4, 4, 2, max_len=11, dropout=dropout),
        MatchingConfig(layer=1, dimension=8),
        specials=SPECIALS,
        loop=LoopConfig(2, 3, passes=3),
        read_rank=16,
        centered_read=True,
        gradient_checkpointing=True,
    )
    assert isinstance(net.reader, CenteredReader)
    with torch.no_grad():
        net.loop_gates.uniform_(-0.25, 0.25)
        if not cold:
            net.reader.out.weight.normal_(std=0.08)
    return net


def test_dropout_gap_and_its_gradient_match_dense_first_branch_logits(amp):
    net = _model(dropout=0.25).train()
    states, projections = [], []
    observer = net.ln_f.register_forward_hook(lambda _, args, out: states.append(out))
    dtype_probe = net.reader.kv.register_forward_hook(
        lambda _, args, out: projections.append(out.dtype)
    )
    try:
        with torch.autocast("cpu", torch.bfloat16, enabled=amp):
            chosen, rejected, gaps = OBJECTIVE.scores_with_gaps(net, PAIRS, SPECIALS)
    finally:
        observer.remove()
        dtype_probe.remove()
    assert projections == [torch.bfloat16 if amp else torch.float32]
    for value in (chosen, rejected, gaps):
        assert value.dtype == torch.float32 and value.isfinite().all()
    # Score both dropout realizations with the complete FP32 vocabulary. The
    # row offsets below come from the literal fixture, counting one EOS per row.
    (hidden,) = states
    logits = net.head(hidden.float())
    expected = []
    for left, right, a, b in (
        (0, 2, 8, 9),
        (6, 10, 9, 8),
        (15, 19, 3, 18),
        (25, 31, 18, 3),
    ):
        assert not torch.equal(hidden[left], hidden[right])
        expected.append(
            (logits[left, a] - logits[left, b] + logits[right, a] - logits[right, b])
            / 2
        )
    expected = torch.stack(expected)
    torch.testing.assert_close(gaps, expected)
    # Only the two first-branch predictors per prompt receive this gradient.
    actual_grad = torch.autograd.grad(gaps.sum(), hidden)[0]
    reference_grad = torch.autograd.grad(expected.sum(), hidden)[0]
    torch.testing.assert_close(actual_grad, reference_grad)


@torch.no_grad()
def test_close_eos_and_continuation_logits_do_not_tie_under_autocast():
    net = _model().eval()
    prefix = torch.tensor([[1, 13, 14, 2, 15, 16, 17]])
    with torch.autocast("cpu", torch.bfloat16):
        hidden, _ = net.forward_features(prefix)
    state = hidden[0, -1]
    # Neither candidate appears in this prefix. Their FP32 weights are
    # distinct, but collapse to the same projection under a naive BF16 head.
    weight = net.head.weight
    weight[3].copy_(16.0 * state.sign())
    weight[18].copy_(15.99 * state.sign())
    with torch.autocast("cpu", torch.bfloat16):
        scores = net.head(state)
        _, _, gaps = OBJECTIVE.scores_with_gaps(net, PAIRS, SPECIALS)
    assert scores.dtype == torch.bfloat16 and scores[3] == scores[18]
    reference = weight.double() @ state.double()
    assert gaps[2] > 0.1
    torch.testing.assert_close(
        gaps[2], (reference[3] - reference[18]).float(), atol=1e-4, rtol=1e-3
    )


def test_checkpoint_replays_centered_reader_training_with_the_same_dropout(amp):
    net = _model(dropout=0.15).train()
    configure_training(net, mode="full")
    initial = torch.get_rng_state()

    def run(checkpoint):
        net.gradient_checkpointing = checkpoint
        net.zero_grad(set_to_none=True)
        torch.set_rng_state(initial)
        with torch.autocast("cpu", torch.bfloat16, enabled=amp):
            loss = OBJECTIVE(net, PAIRS, SPECIALS)
        loss.backward()
        grads = {}
        for name, p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all(), name
                grads[name] = p.grad.detach()
        assert (grads["loop_gates"].norm(dim=1) > 0).all()
        assert all(
            grads[name].norm() > 0
            for name in ("reader.kv.weight", "reader.query_gate.weight")
        )
        return loss.detach(), grads, torch.get_rng_state()

    eager = run(False)
    checkpointed = run(True)
    assert not torch.equal(initial, eager[2])
    torch.testing.assert_close(checkpointed, eager, rtol=0, atol=0)


def test_chunked_reader_gradient_tracks_dense_fp32(amp):
    net = _model().train()
    configure_training(net, mode="read")

    def evaluate(objective, mixed):
        with torch.autocast("cpu", torch.bfloat16, enabled=mixed):
            loss = objective(net, PAIRS, SPECIALS)
        grads = torch.autograd.grad(loss, tuple(net.reader.parameters()))
        return loss.detach(), torch.cat([g.flatten() for g in grads])

    expected, reference = evaluate(replace(OBJECTIVE, chunk_size=0), False)
    actual, gradient = evaluate(OBJECTIVE, amp)
    torch.testing.assert_close(actual, expected, atol=0.002 if amp else 1e-6, rtol=1e-6)
    # Bound the vector error separately from the scalar loss. Terms from
    # the two reversed prompts can cancel even when their gradients differ.
    assert reference.norm() > 0
    assert (gradient - reference).norm() <= (0.05 if amp else 1e-5) * reference.norm()


@pytest.mark.parametrize("sign", [-1, 1])
def test_extreme_eos_branch_keeps_reader_update_finite(amp, sign):
    net = _model(cold=True).train()
    groups = configure_training(net, mode="read", reader_lr=0.0005)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0)
    # EOS is a target only. Changing its tied embedding here alters the
    # vocabulary scores without changing the common causal prefix.
    with torch.no_grad():
        prefix = torch.tensor([[1, 13, 14, 2, 15, 16, 17]])
        hidden, _ = net.forward_features(prefix)
        net.head.weight[SPECIALS["EOS"]].copy_(sign * 64 * hidden[0, -1])
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        # Match the training loop's separate scoring and training regions.
        # Reusing no-grad casts here could detach cached BF16 projections.
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=amp):
            _, _, gaps = OBJECTIVE.scores_with_gaps(net, PAIRS, SPECIALS)
        with torch.autocast("cpu", torch.bfloat16, enabled=amp):
            loss = OBJECTIVE(net, PAIRS, SPECIALS)
        assert gaps[2] * sign > 1000 and gaps[3] * sign < -1000
        assert loss.dtype == torch.float32 and loss.isfinite()
        loss.backward()
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
        assert net.reader.out.weight.grad.norm() > 0
        assert bool(net.reader.kv.weight.grad.count_nonzero()) == bool(step)
        torch.nn.utils.clip_grad_norm_(
            net.reader.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        assert all(p.isfinite().all() for p in net.reader.parameters())
        assert net.reader.out.weight.count_nonzero()
