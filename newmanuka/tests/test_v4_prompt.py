"""CPU checks of the optional source attention, including cache boundaries."""

from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.v3.model import DialogueCache, ManukaV3, MatchingConfig
from manuka.v4.kernels import pack_inference
from manuka.v4.model import ManukaV4, model_from_config
from manuka.v4.prompt import PromptCache, PromptDecoder

CFG = {
    **asdict(ModelConfig(32, 16, 2, 4, 2, max_len=12, dropout=0)),
    "matching": asdict(MatchingConfig(layer=1, dimension=8)),
    "special_tokens": {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4},
}


@pytest.fixture
def decoders():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        original = ManukaV3.from_config(CFG).eval()
        with torch.no_grad():
            original.roles.normal_(std=0.2)
        model = PromptDecoder.from_config({**CFG, "prompt_rank": 8}).eval()
        missing, unexpected = model.load_state_dict(original.state_dict(), strict=False)
        assert set(missing) == set(model.prompt_attention.state_dict(prefix="prompt_attention."))
        assert not unexpected
        yield original, model


def test_rank_zero_accepts_the_unmodified_v3_checkpoint_and_cache(decoders):
    original, _ = decoders
    model = PromptDecoder.from_config(CFG, gradient_checkpointing=True).eval()
    assert model.gradient_checkpointing and model.prompt_rank == 0
    assert model.prompt_attention is None
    model.load_state_dict(original.state_dict(), strict=True)
    x = torch.tensor([[1, 5, 2, 8]])
    logits, cache = model(x, use_cache=True)
    assert type(cache) is DialogueCache
    torch.testing.assert_close(logits, original(x), atol=0, rtol=0)


@pytest.mark.parametrize("rank", [-1, True, 1.5])
def test_invalid_rank(rank):
    with pytest.raises(ValueError, match="prompt_rank"):
        PromptDecoder.from_config({**CFG, "prompt_rank": rank})


def test_initial_identity_and_gradient_paths(decoders):
    original, model = decoders
    x = torch.tensor([[1, 5, 6, 2, 7, 8], [1, 7, 8, 2, 5, 6]])
    positions = torch.tensor([3, 4, 9, 10])
    torch.testing.assert_close(model(x), original(x), atol=0, rtol=0)
    hidden, embedding = model.pair_features(x, positions, reverse_start=1)
    expected = original.pair_features(x, positions, reverse_start=1)
    torch.testing.assert_close((hidden, embedding), expected, atol=0, rtol=0)
    branch = model.prompt_attention
    hidden[:, 0].sum().backward()
    assert branch.out.weight.grad.norm() > 0
    assert not branch.qkv.weight.grad.count_nonzero()
    with torch.no_grad():
        branch.out.weight.normal_(std=0.2)
    model.zero_grad(set_to_none=True)
    shifted, pooled = model.pair_features(x, positions, reverse_start=1)
    torch.testing.assert_close(pooled, embedding, atol=0, rtol=0)
    assert not torch.allclose(shifted, hidden)
    shifted[:, 0].sum().backward()
    assert all(g.norm() > 0 for g in branch.qkv.weight.grad.chunk(3))
    assert branch.norm.weight.grad.norm() > 0


def _inputs():
    x = torch.tensor(
        [
            [1, 5, 0, 6, 2, 9, 2, 3],  # PAD and a second SEP
            [1, 2, 7, 8, 6, 2, 9, 3],  # masked first SEP and a masked content token
            [1, 2, 6, 7, 8, 9, 3, 0],  # empty prefix
            [1, 6, 7, 8, 9, 0, 0, 0],  # no SEP yet
        ]
    )
    mask = x.ne(0)
    mask[1, [1, 3]] = False
    return x, mask


@torch.no_grad()
def test_only_source_content_contributes_in_both_directions(decoders):
    original, model = decoders
    branch = model.prompt_attention
    branch.out.weight.normal_(std=0.2)
    branch.norm.weight.uniform_(0.5, 1.5)
    x, mask = _inputs()
    raw, _, old_pool = original._decode(x, mask, reverse_start=1, pool=True)
    actual, cache, pooled = model._decode(x, mask, reverse_start=1, use_cache=True, pool=True)
    assert isinstance(cache, PromptCache)
    torch.testing.assert_close(pooled, old_pool, atol=0, rtol=0)
    assert torch.isfinite(actual).all()
    expected = raw.clone()
    normalized = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + branch.norm.eps)
    q, k, v = F.linear(normalized * branch.norm.weight, branch.qkv.weight).chunk(3, dim=-1)
    for i, (prefix, start) in enumerate([([1, 3], 4), ([2, 4], 5), ([], 1), ([1, 2, 3, 4], 8)]):
        assert cache.valid[i].nonzero().flatten().tolist() == prefix
        if prefix and start < x.size(1):
            weights = (q[i, start:] @ k[i, prefix].T / model.prompt_rank**0.5).softmax(-1)
            expected[i, start:] += F.linear(weights @ v[i, prefix], branch.out.weight)
            assert not torch.allclose(actual[i, start], raw[i, start])
    torch.testing.assert_close(actual, expected)
    assert not cache.keys[~cache.valid].count_nonzero()
    assert not cache.values[~cache.valid].count_nonzero()
    changed = x.clone()
    changed[:, 6:] = 15
    other, _, _ = model._decode(changed, mask, reverse_start=1)
    torch.testing.assert_close(other[:, :6], actual[:, :6])


@torch.no_grad()
def test_cache_across_prompt_separator_and_answer_chunks(decoders):
    original, model = decoders
    model.prompt_attention.out.weight.normal_(std=0.2)
    x, mask = _inputs()
    full, reference, _ = model._decode(x, mask, use_cache=True, reverse_start=1)
    cache, parts = None, []
    for start, end in ((0, 2), (2, 4), (4, 5), (5, 8)):
        part, cache, _ = model._decode(x[:, start:end], mask[:, :end], cache, True, reverse_start=1)
        assert cache.responding[:, 0].tolist() == [end >= 5, end >= 6, True, False]
        parts.append(part)
    torch.testing.assert_close(torch.cat(parts, 1), full)
    torch.testing.assert_close(cache, reference)
    _, plain = original(x[:, :2], use_cache=True)
    with pytest.raises(ValueError, match="PromptCache"):
        model(x[:, 2:4], past_kv=plain)


@pytest.mark.parametrize("autocast", [False, True])
@torch.inference_mode()
def test_packed_cache_can_branch_with_autocast(decoders, autocast):
    _, model = decoders
    model.prompt_attention.out.weight.normal_(std=0.2)
    model.enable_fast_inference()
    pack_inference(model)
    prefix = torch.tensor([[1, 5, 6, 2]])
    continuations = torch.tensor([[7, 8, 3], [9, 10, 3]])
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        _, cache = model(prefix, use_cache=True)
        expanded = cache.expand_candidates(2)
        assert expanded.keys.stride(0) == expanded.values.stride(0) == expanded.valid.stride(0) == 0
        assert expanded.keys.dtype == (torch.bfloat16 if autocast else torch.float32)
        actual = model(continuations, past_kv=expanded)
        expected = model(torch.cat((prefix.expand(2, -1), continuations), 1))[:, prefix.size(1) :]
    tolerance = 4e-3 if autocast else 2e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@torch.no_grad()
def test_prompt_mask_follows_v3_context_clipping(decoders):
    _, model = decoders
    model.prompt_attention.out.weight.normal_(std=0.2)
    x = torch.tensor([[1, 2, 7, 8, 9, 10, 11, 2, 13, 14, 15, 16, 17, 18]])
    full, cache = model(x, attention_mask=torch.ones_like(x), use_cache=True)
    torch.testing.assert_close(full, model(x[:, -model.max_len :]))
    assert cache.valid.sum() == 5
    with pytest.raises(ValueError, match="max_len"):
        model(x[:, -1:], past_kv=cache)


@torch.no_grad()
def test_v4_restores_prompt_branch_independently_of_retrieval_adapter(decoders):
    original, decoder = decoders
    cfg = {**CFG, "model_type": "manuka_v4", "prompt_rank": 8}
    model = ManukaV4.from_config(cfg).eval()
    model.load_v3(original.state_dict())
    x, mask = _inputs()
    torch.testing.assert_close(model(x, mask), original(x, mask), atol=0, rtol=0)
    decoder.prompt_attention.out.weight.normal_(std=0.2)
    model.adapter.up.weight.normal_(std=0.2)
    adapter = model.adapter.up.weight.detach().clone()
    model.load_decoder(decoder.state_dict())
    torch.testing.assert_close(model.adapter.up.weight, adapter)
    restored = model_from_config(cfg).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.enable_fast_inference()
    logits, cache = restored(x, mask, use_cache=True)
    assert isinstance(cache, PromptCache)
    torch.testing.assert_close(logits, decoder(x, mask))
    torch.testing.assert_close(
        restored.pair_features(x, torch.tensor([4, 13]), reverse_start=1),
        model.pair_features(x, torch.tensor([4, 13]), reverse_start=1),
    )
