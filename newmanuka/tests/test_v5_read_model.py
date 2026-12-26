"""Cold checks of the post-loop read from the matching layer, independent of caching."""

from copy import deepcopy

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v4.model import AdapterConfig, ManukaV4
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5


ARCH = ModelConfig(48, 24, 5, 4, 2, max_len=16, dropout=0)
MATCH = MatchingConfig(layer=2, dimension=12)
ADAPTER = AdapterConfig(rank=4, dropout=0)
SPECIALS = {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4}
TOKENS = torch.tensor([[1, 5, 6, 7, 2, 8, 9, 3], [1, 8, 9, 2, 5, 6, 7, 3]])
POSITIONS = torch.tensor([4, 5, 6, 11, 12, 13, 14])


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(139)
        yield


def _model(*, read=16, prompt=0, passes=3):
    return ManukaV5(
        ARCH,
        MATCH,
        ADAPTER,
        specials=SPECIALS,
        read_rank=read,
        prompt_rank=prompt,
        loop=LoopConfig(3, 4, passes),
    ).eval()


@torch.no_grad()
def _activate(net):
    net.roles.normal_(std=0.2)
    net.loop_gates.uniform_(-0.7, 0.7)
    net.reader.source_norm.weight.uniform_(0.5, 1.5)
    net.reader.query_norm.weight.uniform_(0.5, 1.5)
    net.reader.out.weight.normal_(std=0.1)
    if net.prompt_attention is not None:
        net.prompt_attention.out.weight.normal_(std=0.1)


@pytest.mark.parametrize("rank", [-4, 1, 6, True, 4.0])
def test_invalid_read_rank(rank):
    with pytest.raises(ValueError):
        _model(read=rank)


@pytest.mark.parametrize("prompt", [0, 8])
@torch.no_grad()
def test_zero_read_preserves_v4_and_active_v5_without_changing_retrieval(prompt):
    old = ManukaV4(ARCH, MATCH, ADAPTER, specials=SPECIALS, prompt_rank=prompt).eval()
    old.roles.normal_(std=0.1)
    old.adapter.up.weight.normal_(std=0.2)
    if prompt:
        old.prompt_attention.out.weight.normal_(std=0.2)
    plain = _model(read=0, prompt=prompt)
    augmented = _model(prompt=prompt)
    assert not any(name.startswith("reader.") for name in plain.state_dict())
    assert not augmented.reader.out.weight.count_nonzero()
    for net in (plain, augmented):
        net.load_v4(old.state_dict())
        torch.testing.assert_close(net(TOKENS), old(TOKENS), rtol=0, atol=0)

    def features(net):
        return net.pair_features(TOKENS, POSITIONS, reverse_start=1)

    plain.loop_gates.uniform_(-0.6, 0.6)
    augmented.loop_gates.copy_(plain.loop_gates)
    expected, pooled = features(plain)
    torch.testing.assert_close(features(augmented), (expected, pooled), rtol=0, atol=0)
    augmented.reader.out.weight.normal_(std=0.2)
    actual, after = features(augmented)
    assert not torch.allclose(actual, expected)
    torch.testing.assert_close(after, pooled, rtol=0, atol=0)
    # Upgrading the same instance again must also neutralize an active reader.
    augmented.load_v4(old.state_dict())
    assert not augmented.reader.out.weight.count_nonzero()
    torch.testing.assert_close(features(augmented), features(old), rtol=0, atol=0)


def _manual_read(reader, query, source, prefix, active):
    """Use only visible tokens, computing each head separately without SDPA."""

    def norm(x, layer):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + layer.eps) * layer.weight

    result = query.clone()
    for i in range(len(query)):
        if not prefix[i].any() or not active[i].any():
            continue
        q = norm(query[i, active[i]], reader.query_norm)
        s = norm(source[i, prefix[i]], reader.source_norm)
        q, gate = (q @ reader.query_gate.weight.T).chunk(2, dim=-1)
        k, v = (s @ reader.kv.weight.T).chunk(2, dim=-1)
        heads = []
        for qh, kh, vh in zip(q.chunk(4, -1), k.chunk(4, -1), v.chunk(4, -1), strict=True):
            scores = (qh @ kh.T) / qh.size(-1) ** 0.5
            heads.append(scores.softmax(-1) @ vh)
        result[i, active[i]] += (torch.cat(heads, dim=-1) * gate.sigmoid()) @ reader.out.weight.T
    return result


@pytest.mark.parametrize("passes,rank", [(1, 4), (2, 32), (3, 16)])
@torch.no_grad()
def test_read_once_between_last_span_and_tail_using_matching_states(passes, rank):
    net = _model(passes=passes, read=rank)
    _activate(net)
    baseline = deepcopy(net)
    baseline.reader.out.weight.zero_()
    x = torch.tensor(
        [
            [1, 5, 6, 7, 2, 8, 9, 3],
            [1, 2, 9, 2, 5, 6, 7, 0],  # Ignore masked SEP and trailing PAD.
            [1, 2, 7, 8, 9, 3, 0, 0],  # SEP with no source content.
            [1, 6, 7, 8, 9, 0, 0, 0],  # No SEP.
        ]
    )
    mask = x.ne(0)
    mask[1, 1] = False
    # Observe pre-role output at physical layer 2, then the input to layer 5.
    source, before, after, events = [], [], [], []
    baseline.blocks[1].register_forward_hook(lambda _, args, out: source.append(out[0]))
    baseline.blocks[4].register_forward_pre_hook(lambda _, args: before.append(args[0]))
    net.blocks[3].register_forward_hook(lambda *_: events.append("end"))
    net.reader.register_forward_hook(lambda *_: events.append("read"))
    net.blocks[4].register_forward_pre_hook(lambda _, args: after.append(args[0]))
    baseline._decode(x, mask, reverse_start=1)
    net._decode(x, mask, reverse_start=1)
    assert events == ["end"] * passes + ["read"]

    responding = torch.arange(x.size(1))[None] >= torch.tensor([[4], [3], [1], [8]])
    roles = responding.long()
    roles[1:] += 2
    matching = source[0] + net.roles[MATCH.layer][roles]
    content = mask & x.ne(net.bos)
    active = responding & content
    prefix = ~responding & content
    expected = _manual_read(net.reader, before[0], matching, prefix, active)
    torch.testing.assert_close(after[0], expected)
    changed = (after[0] != before[0]).any(-1)
    assert torch.equal(changed, active & prefix.any(1, keepdim=True))


@torch.no_grad()
def test_single_pass_control_waits_until_matching_states_exist():
    net = ManukaV5(
        ARCH, MATCH, ADAPTER, specials=SPECIALS, read_rank=16, loop=LoopConfig(1, 1, passes=1)
    ).eval()
    _activate(net)
    events = []
    net.blocks[1].register_forward_hook(lambda *_: events.append("matching"))
    net.reader.register_forward_hook(lambda *_: events.append("read"))
    net.blocks[2].register_forward_pre_hook(lambda *_: events.append("next"))
    net(TOKENS)
    assert events == ["matching", "read", "next"]


@torch.no_grad()
def test_future_separators_and_answers_never_affect_earlier_positions():
    net = _model(prompt=8)
    _activate(net)
    original, _, pooled = net._decode(TOKENS, reverse_start=1, pool=True)
    for cut in (3, 5):
        changed = TOKENS.clone()
        changed[:, cut:] = 23
        other, _, vectors = net._decode(changed, reverse_start=1, pool=True)
        torch.testing.assert_close(other[:, :cut], original[:, :cut])
        if cut == 5:
            torch.testing.assert_close(vectors, pooled)
    # Both role directions should also work when evaluated apart.
    for row, split in ((0, None), (1, 0)):
        single, _, _ = net._decode(TOKENS[row : row + 1], reverse_start=split)
        torch.testing.assert_close(single[0], original[row])


def test_zero_output_learns_first_then_unlocks_the_source_and_query_projections():
    net = _model().train()
    probe = torch.randn(len(POSITIONS), ARCH.d_model)
    for first in (True, False):
        net.zero_grad(set_to_none=True)
        hidden, _ = net.pair_features(TOKENS, POSITIONS, reverse_start=1)
        (hidden * probe).sum().backward()
        assert net.reader.out.weight.grad.norm() > 0
        for name, param in net.reader.named_parameters():
            if name.startswith("out."):
                continue
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
            if first:
                assert not param.grad.count_nonzero(), name
            else:
                assert param.grad.norm() > 0, name
        if first:
            with torch.no_grad():
                net.reader.out.weight.normal_(std=0.1)
        else:
            for layer in (net.reader.query_gate, net.reader.kv):
                assert all(chunk.norm() > 0 for chunk in layer.weight.grad.chunk(2))


def test_read_gradient_reaches_only_source_positions_when_main_path_is_detached():
    net = _model().train()
    _activate(net)
    states = []

    def retain(_, args, out):
        out[0].retain_grad()
        states.append(out[0])

    net.blocks[1].register_forward_hook(retain)
    net.blocks[2].register_forward_pre_hook(lambda _, args: (args[0].detach(), *args[1:]))
    hidden, _ = net.pair_features(TOKENS, POSITIONS, reverse_start=1)
    hidden[:, 0].sum().backward()
    prefix = (TOKENS != net.bos) & (TOKENS.eq(net.sep).cumsum(1) == 0)
    assert torch.equal(states[0].grad.ne(0).any(-1), prefix)


def test_active_read_and_prompt_branch_preserve_checkpointed_gradients():
    reference = _model(prompt=8).train()
    _activate(reference)
    checkpointed = deepcopy(reference)
    checkpointed.gradient_checkpointing = True
    results = []
    for net in (reference, checkpointed):
        hidden, _ = net.pair_features(TOKENS, POSITIONS, reverse_start=1)
        results.append(hidden.detach())
        net.head(hidden).square().mean().backward()
        assert net.reader.out.weight.grad.norm() > 0
        assert net.prompt_attention.out.weight.grad.norm() > 0
        assert (net.loop_gates.grad.norm(dim=1) > 0).all()
    torch.testing.assert_close(*results)
    for a, b in zip(reference.parameters(), checkpointed.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)
