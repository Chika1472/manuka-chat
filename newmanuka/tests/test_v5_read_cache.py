"""Causal question rereading across cache boundaries and candidate branches."""

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5


@pytest.fixture(params=[0, 8], ids=["reader", "reader-with-prompt"])
def model(request):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(940)
        net = ManukaV5(
            ModelConfig(40, 32, 4, 4, 2, max_len=16, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials={"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0},
            loop=LoopConfig(2, 3, passes=3),
            prompt_rank=request.param,
            read_rank=16,
        ).eval()
        net.roles.normal_(std=0.15)
        net.loop_gates.uniform_(-0.6, 0.6)
        net.reader.out.weight.normal_(std=0.15)
        if net.prompt_rank:
            net.prompt_attention.out.weight.normal_(std=0.15)
        return net


@torch.inference_mode()
def test_mixed_reader_boundaries_ignore_masked_separator_and_padding(model):
    x = torch.tensor(
        [
            [1, 5, 2, 6, 7, 2, 8, 9, 10, 3],  # Mask the first SEP and final prompt token.
            [1, 11, 0, 12, 2, 13, 14, 2, 15, 3],  # Padding and another SEP in the answer.
            [1, 2, 16, 17, 18, 19, 20, 3, 0, 0],  # Empty prompt.
            [1, 21, 22, 23, 24, 25, 26, 27, 0, 0],  # No SEP yet.
        ]
    )
    mask = x.ne(0)
    mask[0, [2, 4]] = False
    full, reference, _ = model._decode(x, mask, use_cache=True, reverse_start=1)
    assert torch.isfinite(full).all()
    changed, _, _ = model._decode(x.masked_fill(~mask, 31), mask, reverse_start=1)
    torch.testing.assert_close(changed[mask], full[mask])

    start, cache = 0, None
    for end in (2, 4, 5, 7, 8, 10):
        part, cache, _ = model._decode(x[:, start:end], mask[:, :end], cache, True, reverse_start=1)
        assert cache.responding[:, 0].tolist() == [end > 5, end > 4, True, False]
        torch.testing.assert_close(part, full[:, start:end])
        start = end
    torch.testing.assert_close(cache, reference)
    kept = [row.nonzero().flatten().tolist() for row in cache.valid]
    assert kept == [[1, 3], [1, 3], [], list(range(1, 8))]
    for tensor in (cache.keys, cache.values):
        assert not tensor.transpose(1, 2)[~cache.valid].count_nonzero()

    # Compare against the exact same decoder with just the new branch muted.
    model.reader.out.weight.zero_()
    muted, _, _ = model._decode(x, mask, reverse_start=1)
    torch.testing.assert_close(full[0, :5], muted[0, :5])
    torch.testing.assert_close(full[2:], muted[2:])
    assert not torch.allclose(full[0, 5:], muted[0, 5:])


@pytest.mark.parametrize("split", [3, 6], ids=["before-sep", "after-sep"])
@torch.inference_mode()
def test_packed_reader_branches_from_partially_or_fully_encoded_question(model, split):
    x = torch.tensor(
        [
            [1, 5, 6, 7, 8, 2, 11, 12, 13, 3],
            [1, 5, 6, 7, 8, 2, 14, 15, 16, 3],
            [1, 5, 6, 7, 8, 2, 17, 18, 19, 3],
        ]
    )
    if split == 3:
        x[1, 3:6] = torch.tensor([20, 2, 21])
        x[2, 3:6] = torch.tensor([2, 22, 23])
    expected = model(x)
    model.enable_fast_inference()
    _, partial = model(x[:1, :2], use_cache=True)
    _, shared = model(x[:1, 2:split], past_kv=partial, use_cache=True)
    cache = shared.expand_candidates(len(x))
    assert len(cache.layers) == model.effective_depth
    assert cache.keys.stride(0) == cache.values.stride(0) == cache.valid.stride(0) == 0
    first, cache = model(x[:, split : split + 1], past_kv=cache, use_cache=True)
    middle, cache = model(x[:, split + 1 : -1], past_kv=cache, use_cache=True)
    last = model(x[:, -1:], past_kv=cache)
    torch.testing.assert_close(torch.cat((first, middle, last), dim=1), expected[:, split:])
    # Reusing the prefix for another branch must see the original question.
    torch.testing.assert_close(model(x[:1, split:], past_kv=shared), expected[:1, split:])


@torch.inference_mode()
def test_reader_clips_uncached_source_and_requires_its_own_history(model):
    # The first SEP is clipped. Of the two remaining separators, the first is masked.
    x = torch.tensor([[1, 2, 1, 5, 2, 6, 7, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16, 3]])
    mask = torch.ones_like(x)
    mask[0, 4] = 0
    logits, cache = model(x, mask, use_cache=True)
    assert cache.valid[0].nonzero().flatten().tolist() == [1, 3, 4]
    torch.testing.assert_close(logits, model(x[:, -model.max_len :], mask[:, -model.max_len :]))
    with pytest.raises(ValueError, match="max_len"):
        model(x[:, -1:], past_kv=cache)

    _, prefix = model(x[:, 2:4], use_cache=True)
    with pytest.raises(ValueError, match="ReadCache"):
        model(x[:, 4:5], past_kv=prefix.decoder)
