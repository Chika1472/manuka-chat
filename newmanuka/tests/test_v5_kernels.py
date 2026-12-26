"""Compare rotary packing with the same recurrent decoder and v4 projections."""

import copy
import io

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v4.embeddings import intent_vectors
from manuka.v4.model import ManukaV4
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5


def _model(dim=6, kv=2, norm=True):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(97)
        net = ManukaV5(
            ModelConfig(32, 4 * dim, 3, 4, kv, max_len=24, dropout=0, qk_norm=norm),
            MatchingConfig(layer=1, dimension=8),
            specials={"BOS": 1, "SEP": 2, "PAD": 0},
            loop=LoopConfig(2, 3, 3),
            prompt_rank=8,
        ).eval()
        net.loop_gates.uniform_(-0.5, 0.5)
        net.roles.normal_(std=0.1)
        net.prompt_attention.out.weight.normal_(std=0.1)
        if norm:
            net.blocks[1].attn.k_norm.weight.normal_()
        return net


@pytest.mark.parametrize("dim,kv,norm", [(6, 4, True), (8, 2, True), (4, 1, False), (5, 1, True)])
@torch.inference_mode()
def test_one_phase_table_per_chunk_and_independent_loop_cache(monkeypatch, dim, kv, norm):
    net = _model(dim, kv, norm)
    reference = copy.deepcopy(net)
    ManukaV4.enable_fast_inference(reference)
    net.enable_fast_inference()
    phases = []
    complex_tensor = torch.complex

    def record(real, imag):
        phases.append(real.shape)
        return complex_tensor(real, imag)

    monkeypatch.setattr(torch, "complex", record)
    tokens = torch.tensor([[1, 6, 2, 7, 9, 3], [1, 2, 7, 2, 8, 3]])
    mask = torch.ones_like(tokens)
    mask[1, 1] = 0
    actual = expected = None
    for start, end in [(0, 3), (3, 5), (5, 6)]:
        x, valid = tokens[:, start:end], mask[:, :end]
        left, actual = net(x, valid, actual, use_cache=True)
        right, expected = reference(x, valid, expected, use_cache=True)
        torch.testing.assert_close(left, right)
        torch.testing.assert_close(actual, expected)
        # Each execution gets independent keys. A K/V view into a larger QKV
        # allocation would pin the query projection for every future token.
        assert len({k.data_ptr() for k, _ in actual.layers}) == net.effective_depth
        for key, value in actual.layers:
            limit = 2 * key.numel() * key.element_size()
            assert max(t.untyped_storage().nbytes() for t in (key, value)) <= limit
        # Each execution gets independent keys. A K/V view into a larger QKV
        # allocation would pin the query projection for every future token.
        assert len({k.data_ptr() for k, _ in actual.layers}) == net.effective_depth
        for key, value in actual.layers:
            limit = 2 * key.numel() * key.element_size()
            assert max(t.untyped_storage().nbytes() for t in (key, value)) <= limit
    assert phases == ([] if dim % 2 else [(size, 1, dim // 2) for size in (3, 2, 1)])
    # Prefix-only retrieval supplies the original four-field context.
    prompts = [(7, 8), (9,)]
    torch.testing.assert_close(intent_vectors(net, prompts), intent_vectors(reference, prompts))


@torch.no_grad()
def test_autocast_and_dtype_conversion_use_real_rotations(monkeypatch):
    net = _model(kv=4)
    reference = copy.deepcopy(net)
    ManukaV4.enable_fast_inference(reference)
    net.enable_fast_inference()
    tokens = torch.tensor([[1, 5, 2, 8]])

    def unexpected(*args):
        pytest.fail("low precision or float64 Q/K should use the v4 real-valued rotation")

    monkeypatch.setattr(torch, "view_as_complex", unexpected)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(net(tokens), reference(tokens))
    torch.testing.assert_close(net.double()(tokens), reference.double()(tokens))


@torch.no_grad()
def test_mha_scale_packing_survives_child_conversion_and_partial_assignment(monkeypatch):
    net = _model(kv=4)
    reference = copy.deepcopy(net)
    tokens = torch.tensor([[1, 5, 2, 8]])
    net.enable_fast_inference()
    net.blocks[0].attn.q_norm.double().float().weight.neg_()
    net.load_state_dict(
        {"blocks.2.attn.k_norm.weight": torch.arange(6, dtype=torch.float32)},
        strict=False,
        assign=True,
    )
    reference.load_state_dict(net.state_dict())
    expected = reference(tokens)
    cat = torch.cat

    def check(tensors, *args, **kwargs):
        assert not (len(tensors) == 2 and tensors[0].shape == (4, 6)), "expanded Q/K scale allocation"
        return cat(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "cat", check)
    torch.testing.assert_close(net(tokens), expected)
    torch.testing.assert_close(net(tokens), expected)


@torch.no_grad()
def test_mixed_norm_dtypes_and_intentionally_tied_scales_preserve_storage():
    net = _model(kv=4)
    net.blocks[0].attn.q_norm.double()
    pair = net.blocks[1].attn
    pair.k_norm.weight = pair.q_norm.weight
    original = pair.q_norm.weight.data_ptr()
    tokens = torch.tensor([[1, 5, 2, 8]])
    expected = net(tokens)
    net.enable_fast_inference()
    net.blocks[2].attn.k_norm.double()
    torch.testing.assert_close(net(tokens), expected)
    assert net.blocks[0].attn.q_norm.weight.dtype == torch.float64
    assert net.blocks[2].attn.k_norm.weight.dtype == torch.float64
    pair = net.blocks[1].attn
    assert pair.k_norm.weight is pair.q_norm.weight and pair.q_norm.weight.data_ptr() == original


@torch.no_grad()
def test_packed_copy_and_checkpoint_do_not_share_live_storage():
    net = _model(kv=4)
    tokens = torch.tensor([[1, 5, 2, 8]])
    net.enable_fast_inference()
    original = net(tokens)
    clone = copy.deepcopy(net)
    clone.blocks[1].attn.q_norm.weight.zero_()
    clone.blocks[2].attn.k_proj.weight.neg_()
    changed = clone(tokens)
    assert not torch.allclose(original, changed)
    torch.testing.assert_close(net(tokens), original, atol=0, rtol=0)
    buffer = io.BytesIO()
    torch.save(clone.state_dict(), buffer)
    buffer.seek(0)
    restored = _model(kv=4)
    restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
    torch.testing.assert_close(restored(tokens), changed)
    restored.enable_fast_inference()
    restored.blocks[1].attn.q_norm.weight.fill_(10)
    torch.testing.assert_close(clone(tokens), changed, atol=0, rtol=0)


def test_pack_is_idempotent_preserves_parameters_and_accepts_optimizer_updates():
    net = _model(kv=4)
    reference = copy.deepcopy(net)
    params = dict(net.named_parameters())
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.001) for m in (net, reference)]
    net.enable_fast_inference()
    addresses = [p.data_ptr() for p in net.parameters()]
    net.enable_fast_inference()
    assert addresses == [p.data_ptr() for p in net.parameters()]
    assert all(p is params[name] for name, p in net.named_parameters())
    assert net.head.weight is net.tok_emb.weight
    torch.testing.assert_close(net.state_dict(), reference.state_dict(), atol=0, rtol=0)
    tokens = torch.tensor([[1, 5, 2, 8]])
    for train in (True, False):
        for model in (net, reference):
            model.train(train).zero_grad()
            model(tokens).square().sum().backward()
        for left, right in zip(net.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(left.grad, right.grad)
        for optimizer in optimizers:
            optimizer.step()
        with torch.inference_mode():
            torch.testing.assert_close(net.eval()(tokens), reference.eval()(tokens))


@pytest.mark.parametrize("convert", [False, True])
def test_validation_between_forward_and_backward_after_storage_change(convert):
    net = _model(kv=4)
    net.enable_fast_inference()
    if convert:
        net.double()
    else:
        net.load_state_dict(
            {"blocks.1.attn.k_norm.weight": torch.arange(6, dtype=torch.float32)},
            strict=False,
            assign=True,
        )
    reference = _model(kv=4).to(net.roles.dtype)
    reference.load_state_dict(net.state_dict())
    tokens = torch.tensor([[1, 5, 2, 8]])
    loss = net.train()(tokens).square().sum()
    with torch.inference_mode():
        torch.testing.assert_close(net.eval()(tokens), reference(tokens))
    loss.backward()
    reference.train()(tokens).square().sum().backward()
    for left, right in zip(net.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_cuda_rotations_match_v4_packed_at_nonzero_offset():
    net = _model(dim=64, kv=4).cuda()
    reference = copy.deepcopy(net)
    ManukaV4.enable_fast_inference(reference)
    net.enable_fast_inference()
    tokens = torch.tensor([[1, 5, 6, 2, 8, 9, 3]], device="cuda")
    actual = expected = None
    for x in tokens.split((4, 2, 1), dim=1):
        left, actual = net(x, past_kv=actual, use_cache=True)
        right, expected = reference(x, past_kv=expected, use_cache=True)
        torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
