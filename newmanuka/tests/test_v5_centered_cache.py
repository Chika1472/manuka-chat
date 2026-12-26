"""Streaming and batch invariance for the centered question reader."""

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5


@pytest.fixture(params=[(1, 2, 8), (2, 4, 0), (3, 2, 8)], ids=["single", "double", "triple"])
def model(request):
    passes, kv_heads, prompt_rank = request.param
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(171 + passes)
        net = ManukaV5(
            ModelConfig(48, 32, 4, 4, kv_heads, max_len=16, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials={"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0},
            loop=LoopConfig(2, 3, passes),
            prompt_rank=prompt_rank,
            read_rank=16,
            centered_read=True,
        ).eval()
        net.roles.normal_(std=0.1)
        net.loop_gates.uniform_(-0.5, 0.5)
        net.reader.out.weight.normal_(std=0.2)
        if net.prompt_attention is not None:
            net.prompt_attention.out.weight.normal_(std=0.1)
        return net


@torch.inference_mode()
def test_centered_read_respects_row_boundaries_roles_and_future(model):
    x = torch.tensor(
        [
            [1, 5, 2, 6, 7, 2, 8, 9, 10, 3],  # Ignore the first SEP.
            [1, 2, 11, 12, 13, 3, 0, 0, 0, 0],  # No question to read.
            [1, 14, 0, 15, 2, 16, 17, 2, 18, 3],  # Reverse direction, internal gap.
            [1, 19, 20, 21, 22, 23, 24, 2, 25, 3],  # SEP still in the future at the cut.
        ]
    )
    mask = x.ne(0)
    mask[0, 2] = False
    # Decode unbatched so even cross-row leakage in the full path is visible.
    rows = []
    for i in range(len(x)):
        h, _, _ = model._decode(x[i : i + 1], mask[i : i + 1], reverse_start=0 if i >= 2 else None)
        rows.append(h)
    expected = torch.cat(rows)
    assert torch.isfinite(expected).all()

    altered = x.masked_fill(~mask, 30)
    altered[:, 6:] = torch.tensor([31, 32, 33, 34])
    h, _, _ = model._decode(altered, mask, reverse_start=2)
    before = mask[:, :6]
    torch.testing.assert_close(h[:, :6][before], expected[:, :6][before])

    model.enable_fast_inference()
    start, cache = 0, None
    for end in (2, 4, 6, 7, 10):
        h, cache, _ = model._decode(x[:, start:end], mask[:, :end], cache, True, reverse_start=2)
        torch.testing.assert_close(h, expected[:, start:end])
        start = end
    assert cache.valid.sum(1).tolist() == [3, 0, 2, 6]
    model.reader.out.weight.zero_()
    muted, _, _ = model._decode(x, mask, reverse_start=2)
    assert not torch.allclose(expected[0, 5:], muted[0, 5:])
    torch.testing.assert_close(expected[1], muted[1])


@pytest.mark.parametrize("amp", [False, True], ids=["float32", "bfloat16"])
@torch.inference_mode()
def test_centered_read_branches_finish_their_own_question(model, amp):
    x = torch.tensor(
        [
            [1, 5, 2, 6, 7, 8, 9, 10, 11, 3],
            [1, 5, 12, 2, 6, 13, 14, 15, 16, 3],
            [1, 5, 17, 18, 2, 6, 19, 20, 21, 3],
        ]
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        expected = torch.cat([model(row[None]) for row in x])
        model.enable_fast_inference()
        # One branch retains a singleton. The others must recompute the mean
        # with their own extra tokens and the original, uncentered first value.
        _, shared = model(x[:1, :2], use_cache=True)
        assert shared.values.dtype == (torch.bfloat16 if amp else torch.float32)
        original = shared.values.clone()
        cache = shared.expand_candidates(len(x))
        first, cache = model(x[:, 2:4], past_kv=cache, use_cache=True)
        assert cache.responding[:, 0].tolist() == [True, True, False]
        boundary, cache = model(x[:, 4:5], past_kv=cache, use_cache=True)
        assert cache.valid.sum(1).tolist() == [1, 2, 3]
        assert torch.equal(cache.values[:, :, :2], original.expand(len(x), -1, -1, -1))
        rest = model(x[:, 5:], past_kv=cache)
        actual = torch.cat((first, boundary, rest), dim=1)
        # Reuse the same prefill after the other branches have grown.
        replay = model(x[2:, 2:], past_kv=shared)
    tolerance = 4e-3 if amp else 1e-5
    torch.testing.assert_close(actual, expected[:, 2:], rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(replay, expected[2:, 2:], rtol=tolerance, atol=tolerance)


@torch.inference_mode()
def test_uniform_cached_read_cancels_only_after_an_extra_source_token(model):
    # Q=0 makes attention uniform even over unequal values. After centering
    # the two-token question cancels, but its singleton sibling keeps its value.
    model.reader.query_gate.weight.zero_()
    prefix = torch.tensor([[1, 8]])
    tails = torch.tensor([[2, 9, 10, 3], [11, 2, 12, 3]])
    _, shared = model(prefix, use_cache=True)
    out = model(tails, past_kv=shared.expand_candidates(2))
    model.reader.out.weight.zero_()
    muted = model(tails, past_kv=shared.expand_candidates(2))
    assert not torch.allclose(out[0], muted[0])
    torch.testing.assert_close(out[1], muted[1])
