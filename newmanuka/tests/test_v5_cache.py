"""Chunking and branching must preserve each execution's own causal history."""

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(517)
        net = ManukaV5(
            ModelConfig(32, 24, 4, 4, 2, max_len=12, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials={"BOS": 1, "SEP": 2, "PAD": 0, "EOS": 3},
            loop=LoopConfig(2, 3, passes=3),
            prompt_rank=8,
        ).eval()
        # Both gates and the prompt branch would otherwise be identity paths.
        net.loop_gates[0].fill_(0.8)
        net.loop_gates[1].fill_(-0.5)
        net.roles.normal_(std=0.2)
        net.prompt_attention.out.weight.normal_(std=0.2)
        return net


def _mixed_prompts():
    x = torch.tensor(
        [
            [1, 5, 0, 6, 2, 9, 10, 2, 3],  # Interior padding and a second SEP.
            [1, 2, 7, 8, 0, 9, 2, 11, 3],  # Ignore the first SEP.
            [1, 2, 14, 15, 16, 17, 3, 0, 0],  # Empty prompt.
        ]
    )
    mask = x.ne(0)
    mask[1, 1] = False
    return x, mask


@pytest.mark.parametrize("ends", [(1, 5, 8, 9), (4, 5, 6, 9), tuple(range(1, 10))])
@torch.inference_mode()
def test_recurrent_cache_is_independent_of_chunk_boundaries(model, ends):
    x, mask = _mixed_prompts()
    full, reference, _ = model._decode(x, mask, use_cache=True, reverse_start=1)
    # A weight-shared block sees a different input at each executed depth.
    for slot in (1, 2, 3, 4):
        for a, b in zip(reference.layers[slot], reference.layers[slot + 2], strict=True):
            assert not torch.allclose(a, b)

    start, cache = 0, None
    for end in ends:
        h, cache, _ = model._decode(x[:, start:end], mask[:, :end], cache, True, reverse_start=1)
        assert cache.responding[:, 0].tolist() == [end > 4, end > 6, end > 1]
        torch.testing.assert_close(h, full[:, start:end])
        start = end
    torch.testing.assert_close(cache, reference)


@torch.inference_mode()
def test_hidden_states_and_retrieval_ignore_masked_content_and_future(model):
    x, mask = _mixed_prompts()
    h, cache, pooled = model._decode(x, mask, use_cache=True, pool=True)
    changed = x.masked_fill(~mask, 20)
    new_h, new_cache, new_pool = model._decode(changed, mask, use_cache=True, pool=True)
    torch.testing.assert_close(new_h[mask], h[mask])
    torch.testing.assert_close(new_pool, pooled)
    torch.testing.assert_close(new_cache.valid, cache.valid)
    assert not pooled[2].count_nonzero()

    # Move the first real separator in two rows. Earlier prompt states cannot
    # know the boundary or which response tokens will follow it.
    changed = x.clone()
    changed[:, 4:] = torch.tensor([12, 13, 14, 2, 15])
    new_h, _, _ = model._decode(changed, mask)
    torch.testing.assert_close(new_h[:, :4], h[:, :4])


@torch.inference_mode()
def test_branching_before_sep_keeps_candidate_histories_separate(model):
    prefix = torch.tensor([[1, 5, 6]])
    tails = torch.tensor([[2, 7, 8, 9, 3], [10, 2, 11, 12, 3], [13, 14, 2, 15, 3]])
    _, shared = model(prefix, use_cache=True)
    cache = shared.expand_candidates(len(tails))
    first, cache = model(tails[:, :2], past_kv=cache, use_cache=True)
    assert cache.responding[:, 0].tolist() == [True, True, False]
    next_token, cache = model(tails[:, 2:3], past_kv=cache, use_cache=True)
    last = model(tails[:, 3:], past_kv=cache)
    actual = torch.cat((first, next_token, last), dim=1)
    for row, tail in enumerate(tails):
        full = model(torch.cat((prefix, tail[None]), dim=1))
        torch.testing.assert_close(actual[row], full[0, prefix.size(1) :])
    # Expanding and appending candidates must leave the shared prefix reusable.
    torch.testing.assert_close(model(tails[:1], past_kv=shared), actual[:1])


def _kv(cache):
    return [t for pair in cache.layers for t in pair] + [cache.keys, cache.values]


@torch.inference_mode()
def test_packed_prefill_shares_only_the_prefix_and_releases_query_storage(model, monkeypatch):
    prompt = torch.tensor([[1, 5, 6, 2]])
    token = torch.tensor([[7], [8], [9]])
    full = torch.cat((prompt.expand(len(token), -1), token), dim=1)
    expected, reference = model.forward_features(full, use_cache=True)

    model.enable_fast_inference()
    # Scale the role budget to three tokens. Four-token prefill falls back,
    # then three one-token continuations fit exactly, regardless of past length.
    model._role_buffer_bytes = token.numel() * model.roles[:, 0].numel() * model.roles.element_size()
    gathers = []
    select = model.roles.index_select

    def gather(dim, index):
        offsets = select(dim, index)
        gathers.append(offsets.untyped_storage().nbytes())
        return offsets

    monkeypatch.setattr(model.roles, "index_select", gather)
    last = torch.tensor([prompt.size(1) - 1])
    initial, prefix = model.forward_features(prompt, positions=last, use_cache=True)
    torch.testing.assert_close(initial, expected[:1, -2])
    expanded = prefix.expand_candidates(len(token))
    for original, view in zip(_kv(prefix), _kv(expanded), strict=True):
        assert original.data_ptr() == view.data_ptr() and view.stride(0) == 0

    hidden, appended = model.forward_features(token, past_kv=expanded, use_cache=True)
    assert gathers == [model._role_buffer_bytes]
    torch.testing.assert_close(hidden, expected[:, -1:])
    torch.testing.assert_close(appended, reference)
    for cache in (prefix, appended):
        # K and V can be views into one allocation. Count each backing store
        # once to detect retained QKV projections or duplicated history slots.
        buffers = [t.untyped_storage() for t in _kv(cache)]
        allocated = {s.data_ptr(): s.nbytes() for s in buffers}
        assert sum(allocated.values()) == sum(t.numel() * t.element_size() for t in _kv(cache))
