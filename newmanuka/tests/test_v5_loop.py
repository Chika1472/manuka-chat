"""Check loop execution order, retrieval boundaries and the cost of shared depth."""

from copy import deepcopy
from dataclasses import asdict

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v4.model import ManukaV4
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5


ARCH = ModelConfig(32, 16, 4, 4, 2, max_len=16, dropout=0)
CFG = {
    **asdict(ARCH),
    "model_type": "manuka_v4",
    "matching": {"layer": 1, "dimension": 8},
    "special_tokens": {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4},
}


@pytest.fixture
def v4():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(274)
        yield ManukaV4.from_config(CFG).eval()


def test_default_and_short_decoders():
    assert LoopConfig.default(12, 8) == LoopConfig(9, 10, 2)
    assert LoopConfig.default(9, 8) == LoopConfig(9, 9, 2)
    disabled = LoopConfig.default(1, 1)
    assert disabled == LoopConfig(1, 1, 1)
    disabled.validate(1, 1)
    assert disabled.schedule(1) == ((1, 0),)


def test_repeated_span_preserves_block_order_and_indexes_each_cache_slot():
    loop = LoopConfig(3, 4, passes=3)
    loop.validate(5, 2)
    steps = LoopConfig(**asdict(loop)).schedule(5)
    assert [s.layer for s in steps] == [1, 2, 3, 4, 3, 4, 3, 4, 5]
    assert [s.pass_index for s in steps] == [0, 0, 0, 0, 1, 1, 2, 2, 0]
    assert len(set(steps)) == len(steps)
    assert LoopConfig(3, 4, 1).schedule(5) == tuple((i, 0) for i in range(1, 6))


@pytest.mark.parametrize("fields", [(0, 2, 1), (3, 2, 1), (1, 2, 0), (True, 2, 1), (1, 2.0, 2), (1, 2, True)])
def test_invalid_span(fields):
    with pytest.raises(ValueError):
        LoopConfig(*fields)


def test_invalid_boundaries():
    loop = LoopConfig(2, 3)
    for n, layer in [(2, 1), (3, 2), (3, 3), (3, 0), (3, True), (3.0, 1)]:
        with pytest.raises(ValueError):
            loop.validate(n, layer)
    with pytest.raises(ValueError):
        loop.schedule(2)
    with pytest.raises(ValueError):
        LoopConfig.default(2, 3)


@pytest.mark.parametrize("passes", [1, 2, 3])
def test_added_parameters_and_cache_payload(v4, passes):
    loop = LoopConfig(2, 3, passes)
    model = ManukaV5.from_config({**CFG, "loop": asdict(loop)}).eval()
    extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in v4.parameters())
    assert extra == (passes - 1) * ARCH.d_model
    x = torch.tensor([[1, 5, 2, 9], [1, 6, 2, 7]])
    with torch.inference_mode():
        _, cache = model(x, use_cache=True)
    slots = ARCH.n_layers + (passes - 1) * 2
    assert len(cache.layers) == slots
    # GQA caches hold compact KV heads, independently for each execution slot.
    kv_width = ARCH.n_kv_heads * (ARCH.d_model // ARCH.n_heads)
    assert sum(t.numel() for kv in cache.layers for t in kv) == 2 * x.numel() * slots * kv_width


def test_repeating_final_block_matches_independent_copies_at_full_gate(v4):
    # In the limit tanh(g) = 1, a one-block loop should match a deeper v4.
    model = ManukaV5.from_config({**CFG, "loop": asdict(LoopConfig(4, 4, 3))}).eval()
    with torch.no_grad():
        v4.roles.normal_(std=0.1)
        model.load_v4(v4.state_dict())
        model.loop_gates.fill_(100)
        v4.blocks.extend([deepcopy(v4.blocks[-1]) for _ in range(2)])
        v4.n_layers += 2
        v4.roles = torch.nn.Parameter(v4.roles[[0, 1, 2, 3, 4, 4, 4]])
    x = torch.tensor([[1, 5, 2, 9]])
    actual, cache = model(x, use_cache=True)
    expected, slots = v4(x, use_cache=True)
    torch.testing.assert_close((actual, cache), (expected, slots))
    actual.square().mean().backward()
    expected.square().mean().backward()
    # One shared weight receives the sum of all three independent gradients.
    gradient = sum(block.attn.v_proj.weight.grad for block in v4.blocks[-3:])
    assert gradient.norm() > 0
    torch.testing.assert_close(model.blocks[-1].attn.v_proj.weight.grad, gradient)
