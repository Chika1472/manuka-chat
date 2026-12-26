"""Small CPU checks for the centered question reader, its gradients and raw cache."""

import pytest
import torch

from manuka.v3.model import DialogueCache
from manuka.v5.centered import CenteredReader
from manuka.v5.reading import QuestionReader, ReadCache


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(413)
        yield


def _reader(rank=16):
    net = CenteredReader(24, rank)
    with torch.no_grad():
        net.out.weight.normal_(std=0.2)
        net.source_norm.weight.uniform_(0.4, 1.4)
        net.query_norm.weight.uniform_(0.4, 1.4)
    return net


def _batch():
    # A question with a masked gap, a singleton, an empty source and an unfinished question.
    prefix = torch.tensor(
        [
            [0, 1, 1, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    active = torch.arange(8)[None] >= torch.tensor([[5], [3], [1], [8]])
    active[1, -1] = False
    return torch.randn(4, 8, 24), torch.randn(4, 8, 24), prefix, active


def _explicit(net, query, source, prefix, active):
    """Center normalized source states before V projection and sum per-head attention by hand."""

    def rms(x):
        return x / (x.square().sum(-1, keepdim=True) / x.size(-1) + 1e-6).sqrt()

    result = query.clone()
    wk, wv = net.kv.weight.chunk(2)
    for i in range(len(query)):
        if not prefix[i].any() or not active[i].any():
            continue
        s = rms(source[i, prefix[i]]) * net.source_norm.weight
        q = rms(query[i, active[i]]) * net.query_norm.weight
        q, gate = (q @ net.query_gate.weight.T).chunk(2, -1)
        k = s @ wk.T
        v = (s - s.mean(0) if len(s) > 1 else s) @ wv.T
        heads = []
        for a, b, c in zip(q.chunk(4, -1), k.chunk(4, -1), v.chunk(4, -1), strict=True):
            scores = (rms(a) @ rms(b).T) / a.size(-1) ** 0.5
            heads.append(scores.softmax(-1) @ c)
        result[i, active[i]] += (torch.cat(heads, -1) * gate.sigmoid()) @ net.out.weight.T
    return result


@pytest.mark.parametrize("rank", [4, 16, 32])
def test_manual_equation_and_gradients(rank):
    net = _reader(rank)
    q, s, prefix, active = _batch()
    variables = (q.requires_grad_(), s.requires_grad_(), *net.parameters())
    probe = torch.randn_like(q)
    expected = _explicit(net, q, s, prefix, active)
    actual = net(q, s, prefix, active, None)[0]
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad((actual * probe).sum(), variables)
    expected_grad = torch.autograd.grad((expected * probe).sum(), variables)
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-5, rtol=1e-4)
    assert not actual_grad[1][~prefix].count_nonzero()


def test_neutral_initialization_then_source_gradients():
    net = CenteredReader(24, 16)
    assert not net.out.weight.count_nonzero()
    q, s, prefix, active = _batch()
    probe = torch.randn_like(q)
    initial = net(q, s, prefix, active, None)[0]
    torch.testing.assert_close(initial, q, rtol=0, atol=0)
    (initial * probe).sum().backward()
    for param in net.parameters():
        assert torch.isfinite(param.grad).all()
        assert bool(param.grad.count_nonzero()) == (param is net.out.weight)
    with torch.no_grad():
        net.out.weight.normal_(std=0.1)
    net.zero_grad(set_to_none=True)
    (net(q, s, prefix, active, None)[0] * probe).sum().backward()
    for layer in (net.kv, net.query_gate):
        assert all(part.norm() > 0 for part in layer.weight.grad.chunk(2))


@torch.no_grad()
def test_common_value_cancels_without_erasing_singletons():
    net = _reader()
    q, s, prefix, active = _batch()
    # Every valid source token projects to the same value.
    s[:] = s[:, :1].clone()
    plain = QuestionReader(24, 16)
    plain.load_state_dict(net.state_dict(), strict=True)
    reference, *original = plain(q, s, prefix, active, None)
    result, *cache = net(q, s, prefix, active, None)
    torch.testing.assert_close(cache, original, rtol=0, atol=0)
    assert not torch.allclose(reference[0], q[0])
    torch.testing.assert_close(result[0], q[0])
    assert not torch.allclose(result[1], q[1])
    torch.testing.assert_close(result[1], reference[1])
    torch.testing.assert_close(result[2:], q[2:], rtol=0, atol=0)


def test_common_value_direction_is_ignored_while_token_contrasts_still_learn():
    net = _reader()
    q = torch.randn(1, 6, 24)
    # Equal source RMS and a constant first channel give every valid token
    # exactly the same additive change when only the first V column moves.
    s = torch.randn_like(q).sign()
    s[..., 0] = 1
    prefix = torch.tensor([[True, True, True, True, False, False]])
    original = net(q, s, prefix, ~prefix, None)[0]
    original[:, -1].sum().backward()
    value_grad = net.kv.weight.grad.chunk(2)[1]
    assert value_grad[:, 1:].norm() > 0.01
    assert value_grad[:, 0].abs().max() < 1e-6
    with torch.no_grad():
        net.kv.weight.chunk(2)[1][:, 0].add_(1.5)
        changed = net(q, s, prefix, ~prefix, None)[0]
    torch.testing.assert_close(changed, original)


@torch.no_grad()
def test_bfloat16_subtracts_the_midpoint_before_rounding():
    # Two adjacent representable values have an unrepresentable mean. A
    # uniform read should still cancel them exactly in the centered branch.
    net = CenteredReader(4, 4)
    net.out.weight.copy_(torch.eye(4))
    net.query_gate.weight.zero_()
    net.kv.weight.zero_()
    step = torch.finfo(torch.bfloat16).eps
    net.kv.weight[4:, 0] = 0.5
    net.kv.weight[4:, 1] = (1 + step) / 2
    source = torch.eye(4)[:3].unsqueeze(0) * 2
    prefix = torch.tensor([[True, True, False]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h, _, values, _ = net(torch.zeros_like(source), source, prefix, ~prefix, None)
    assert values.dtype == torch.bfloat16
    assert values[0, 0, :2, 0].tolist() == [1.0, 1.0 + step]
    assert not h.count_nonzero()


def _split(net, q, s, prefix, active, ends):
    parts, start, cache = [], 0, None
    for stop in ends:
        sl = slice(start, stop)
        h, k, v, valid = net(q[:, sl], s[:, sl], prefix[:, sl], active[:, sl], cache)
        decoder = DialogueCache([], active[:, :stop].any(1, keepdim=True))
        cache = ReadCache(decoder, k, v, valid)
        parts.append(h)
        start = stop
    return torch.cat(parts, 1), cache


@pytest.mark.parametrize("ends", [(2, 4, 5, 8), tuple(range(1, 9))])
@torch.no_grad()
def test_split_questions_and_future_tokens_do_not_change_earlier_reads(ends):
    net = _reader()
    q, s, prefix, active = _batch()
    expected, full = _split(net, q, s, prefix, active, [8])
    split, cache = _split(net, q, s, prefix, active, ends)
    torch.testing.assert_close(split, expected)
    torch.testing.assert_close(cache, full)
    # A stray prefix flag after the answer starts must not affect even its first token.
    bad_prefix = prefix.clone()
    bad_prefix[:3, 7] = True
    changed = s.masked_fill(~prefix.unsqueeze(-1), 100)
    for boundaries in ([8], ends):
        other, state = _split(net, q, changed, bad_prefix, active, boundaries)
        torch.testing.assert_close(other, expected)
        torch.testing.assert_close(state, full)
    # Appending more question tokens must not recenter the stored prefix.
    _, initial = _split(net, q, s, prefix, active, [2])
    for partial, complete in ((initial.keys, full.keys), (initial.values, full.values)):
        torch.testing.assert_close(partial, complete[:, :, :2])


def test_later_reads_backpropagate_through_raw_prefix_cache():
    net = _reader()
    q, s, prefix, active = _batch()
    variables = (q.requires_grad_(), s.requires_grad_(), *net.parameters())
    probe = torch.randn_like(q)
    full = net(q, s, prefix, active, None)[0]
    split, _ = _split(net, q, s, prefix, active, (2, 5, 6, 8))
    reference = torch.autograd.grad((full * probe).sum(), variables)
    actual = torch.autograd.grad((split * probe).sum(), variables)
    assert actual[1][0, 1].norm() > 0
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("autocast", [False, True])
def test_zero_qk_and_empty_rows_have_finite_backward(autocast):
    net = _reader()
    q, s, prefix, active = _batch()
    q.zero_().requires_grad_()
    s.requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        result = net(q, s, prefix, active, None)[0]
    assert torch.isfinite(result).all()
    assert not result[2:].count_nonzero()
    result.sum().backward()
    for param in (q, s, *net.parameters()):
        assert torch.isfinite(param.grad).all()
