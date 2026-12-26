"""CPU checks for the packed v4 decoder and its original training path."""

import io

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v4.model import ManukaV4


def tiny_model(kv_heads=2, head_dim=4, qk_norm=True):
    return ManukaV4(
        ModelConfig(32, 4 * head_dim, 2, 4, kv_heads, max_len=32, dropout=0, qk_norm=qk_norm),
        MatchingConfig(layer=1, dimension=8),
        specials={"BOS": 1, "SEP": 2, "PAD": 0},
    ).eval()


@pytest.mark.parametrize("kv_heads,head_dim,qk_norm", [(4, 4, True), (2, 4, False), (1, 5, True)])
@torch.inference_mode()
def test_packed_logits_and_kv_match_full_and_chunked_decode(kv_heads, head_dim, qk_norm):
    torch.manual_seed(73)
    model = tiny_model(kv_heads, head_dim, qk_norm)
    model.roles.normal_(std=0.1)
    if qk_norm:
        model.blocks[0].attn.k_norm.weight.normal_()
    tokens = torch.tensor([[1, 5, 2, 7, 9, 3], [1, 2, 6, 2, 8, 3]])
    mask = torch.ones_like(tokens)
    mask[1, 1] = 0
    full = model(tokens)
    masked, expected_cache = model(tokens, attention_mask=mask, use_cache=True)
    model.enable_fast_inference()
    torch.testing.assert_close(model(tokens), full)
    cache, pieces = None, []
    for start, end in [(0, 3), (3, 5), (5, 6)]:
        output, cache = model(
            tokens[:, start:end], attention_mask=mask[:, :end], past_kv=cache, use_cache=True
        )
        pieces.append(output)
    torch.testing.assert_close(torch.cat(pieces, dim=1), masked)
    torch.testing.assert_close(cache, expected_cache)
    _, cache = model(tokens[:1, :3], use_cache=True)
    suffix = tokens[:, 3:]
    logits, _ = model(suffix, past_kv=cache.expand_candidates(2), use_cache=True)
    together = torch.cat((tokens[:1, :3].expand(2, -1), suffix), dim=1)
    torch.testing.assert_close(logits, model(together)[:, 3:])


@torch.no_grad()
def test_one_qkv_and_gate_up_per_block_with_no_extra_parameters(monkeypatch):
    model = tiny_model()
    params = dict(model.named_parameters())
    original = {key: value.clone() for key, value in model.state_dict().items()}
    model.enable_fast_inference()
    pointers = [p.data_ptr() for p in model.parameters()]
    model.enable_fast_inference()
    assert pointers == [p.data_ptr() for p in model.parameters()]
    assert all(p is params[name] for name, p in model.named_parameters())
    torch.testing.assert_close(model.state_dict(), original, atol=0, rtol=0)
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = tiny_model()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    torch.testing.assert_close(restored.state_dict(), original, atol=0, rtol=0)
    assert model.head.weight is model.tok_emb.weight
    assert restored.head.weight is restored.tok_emb.weight
    calls = []
    linear = F.linear

    def track(x, weight, bias=None):
        calls.append(tuple(weight.shape))
        return linear(x, weight, bias)

    monkeypatch.setattr(F, "linear", track)
    model.forward_features(torch.tensor([[1, 5, 2]]))
    assert calls == [(32, 16), (16, 16), (512, 16), (16, 256)] * model.n_layers


@pytest.mark.parametrize("assign", [False, True])
@torch.no_grad()
def test_packed_weights_follow_loads_and_dtype_changes(assign):
    model, reference = tiny_model(), tiny_model()
    tokens = torch.tensor([[1, 5, 2, 7]])
    model.enable_fast_inference()
    model.load_state_dict(reference.state_dict(), assign=assign)
    torch.testing.assert_close(model(tokens), reference(tokens))
    torch.testing.assert_close(model.double()(tokens), reference.double()(tokens))


@torch.no_grad()
def test_partial_assignment_and_child_conversion_repack_only_affected_projections():
    model, reference = tiny_model(), tiny_model()
    model.enable_fast_inference()
    tokens = torch.tensor([[1, 5, 2, 7]])
    untouched = model.blocks[1].attn.q_proj.weight.data_ptr()
    updates = {
        "blocks.0.attn.k_proj.weight": torch.randn_like(model.blocks[0].attn.k_proj.weight),
        "blocks.1.mlp.w2.weight": torch.randn_like(model.blocks[1].mlp.w2.weight),
    }
    model.load_state_dict(updates, strict=False, assign=True)
    # Converting a single child bypasses its parent's _apply invalidation.
    model.blocks[0].mlp.w1.double().float().weight.neg_()
    reference.load_state_dict(model.state_dict())
    torch.testing.assert_close(model(tokens), reference(tokens))
    assert model.blocks[1].attn.q_proj.weight.data_ptr() == untouched
    assert model.head.weight is model.tok_emb.weight


def test_training_and_eval_with_grad_use_live_parameters():
    model, reference = tiny_model(), tiny_model()
    reference.load_state_dict(model.state_dict())
    optimizers = [torch.optim.SGD(net.parameters(), lr=0.01) for net in (model, reference)]
    tokens = torch.tensor([[1, 5, 2, 7]])
    with torch.inference_mode():
        model.enable_fast_inference()
        torch.testing.assert_close(model(tokens), reference(tokens))
    for train in (False, True):
        for net in (model, reference):
            net.train(train).zero_grad()
            net(tokens).square().sum().backward()
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad)
        for optimizer in optimizers:
            optimizer.step()
        with torch.inference_mode():
            torch.testing.assert_close(model.eval()(tokens), reference.eval()(tokens))
            assert model.head.weight is model.tok_emb.weight
