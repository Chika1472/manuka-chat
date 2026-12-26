"""CPU checks of v4 migration, recurrent residuals and shared gradients."""

from dataclasses import asdict

import pytest
import torch

from manuka.config import ModelConfig
from manuka.model import _attention_context
from manuka.v3.model import MatchingConfig
from manuka.v4.model import AdapterConfig, ManukaV4
from manuka.v4.ranking import RankingConfig
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5, model_from_config


CFG = {
    **asdict(ModelConfig(32, 16, 4, 4, 2, max_len=12, dropout=0)),
    "model_type": "manuka_v4",
    "matching": asdict(MatchingConfig(layer=1, dimension=8)),
    "adapter": asdict(AdapterConfig(rank=4, dropout=0)),
    "ranking": asdict(RankingConfig(reverse=0.4, similarity=0.3)),
    "special_tokens": {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4},
}


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        yield


@pytest.fixture
def v4():
    model = ManukaV4.from_config({**CFG, "prompt_rank": 8}).eval()
    with torch.no_grad():
        model.roles.normal_(std=0.1)
        model.adapter.up.weight.normal_(std=0.2)
        model.prompt_attention.out.weight.normal_(std=0.2)
    return model


def test_upgrade_preserves_logits_retrieval_and_learnable_gates(v4):
    cfg = {**CFG, "prompt_rank": 8}
    assert type(model_from_config(cfg)) is ManukaV4
    model = ManukaV5.from_config(cfg).eval()
    model.load_v4(v4.state_dict())
    assert model.loop_config == LoopConfig(2, 3)
    assert model.head.weight is model.tok_emb.weight
    assert model.adapter_config == v4.adapter_config and model.ranking == v4.ranking
    assert model.effective_depth == 6 and model.loop_gates.shape == (1, 16)
    assert set(model.state_dict()) - set(v4.state_dict()) == {"loop_gates"}
    x = torch.tensor([[1, 6, 7, 2, 8, 3], [1, 8, 2, 6, 7, 3]])
    pos = torch.tensor([3, 4, 8, 9])
    expected = v4.pair_features(x, pos, reverse_start=1)
    actual = model.pair_features(x, pos, reverse_start=1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(model(x), v4(x), atol=0, rtol=0)
    actual[0][:, 0].sum().backward()
    assert model.loop_gates.grad.norm() > 0
    with torch.no_grad():
        model.loop_gates.normal_(std=0.3)
        hidden, vector = model.pair_features(x, pos, reverse_start=1)
        assert not torch.allclose(hidden, expected[0])
        torch.testing.assert_close(vector, expected[1], atol=0, rtol=0)
        model.load_v4(v4.state_dict())
        assert not model.loop_gates.count_nonzero()


def test_only_complete_tied_v4_weights_can_be_upgraded(v4):
    model = ManukaV5.from_config({**CFG, "prompt_rank": 8})
    with pytest.raises(ValueError, match="model_type"):
        ManukaV5.from_config({**CFG, "model_type": "manuka_v3"})
    with pytest.raises(ValueError, match="loop"):
        model_from_config({**CFG, "model_type": "manuka_v5"})
    with pytest.raises(ValueError, match="v4"):
        model.load_v4(model.state_dict())
    state = v4.state_dict()
    with pytest.raises(ValueError, match="tied"):
        model.load_v4({**state, "head.weight": state["head.weight"] + 1})
    with pytest.raises(RuntimeError, match="extra"):
        model.load_v4({**state, "extra": torch.ones(1)})
    del state["adapter.down.weight"]
    with pytest.raises(RuntimeError, match="adapter.down.weight"):
        model.load_v4(state)


def test_cache_rejects_missing_slots_and_missing_prompt_state(v4):
    x = torch.tensor([[1, 7, 2, 8, 3]])
    model = ManukaV5.from_config({**CFG, "prompt_rank": 8}).eval()
    _, original = v4(x, use_cache=True)
    with pytest.raises(ValueError, match="KV cache"):
        model(x, past_kv=original)
    _, plain = ManukaV5.from_config(CFG).eval()(x, use_cache=True)
    with pytest.raises(ValueError, match="PromptCache"):
        model(x, past_kv=plain)
    _, prompt = model(x, use_cache=True)
    with pytest.raises(ValueError, match="DialogueCache"):
        ManukaV5.from_config(CFG)(x, past_kv=prompt)
    with pytest.raises(ValueError, match="batch"):
        model(x.expand(2, -1), past_kv=prompt)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_three_pass_forward_and_backward_equal_explicit_residuals(checkpoint):
    # Independent unroll of 1, (2,3), (2,3), (2,3), 4. Reverse examples
    # use role vectors 2 and 3, including on subsequent visits to 2 and 3.
    cfg = {**CFG, "model_type": "manuka_v5", "loop": asdict(LoopConfig(2, 3, 3))}
    model = ManukaV5.from_config(cfg, gradient_checkpointing=checkpoint).train()
    with torch.no_grad():
        model.loop_gates[0].uniform_(0.3, 0.7)
        model.loop_gates[1].uniform_(-0.3, -0.1)
        model.roles.normal_(std=0.2)
    reference = model_from_config(cfg).train()
    reference.load_state_dict(model.state_dict(), strict=True)
    x = torch.tensor([[1, 7, 8, 2, 9], [1, 9, 2, 7, 8]])
    roles = torch.tensor([[0, 0, 0, 1, 1], [2, 2, 3, 3, 3]])
    context = _attention_context(reference.rope_freqs, None, 0, x.size(1))

    def step(i, h):
        return reference.blocks[i - 1](h, context)[0] + reference.roles[i][roles]

    h = reference.emb_norm(reference.tok_emb(x)) + reference.roles[0][roles]
    h = step(3, step(2, step(1, h)))
    for gate in reference.loop_gates:
        h = h + gate.tanh() * (step(3, step(2, h)) - h)
    expected = step(4, h)
    actual, _, _ = model._decode(x, reverse_start=1)
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for lhs, rhs in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(lhs.grad, rhs.grad)
    assert model.loop_gates.grad.norm(dim=-1).min() > 0


@torch.no_grad()
def test_single_pass_ablation_preserves_v4_cache_and_clipping(v4):
    cfg = {**CFG, "prompt_rank": 8, "loop": asdict(LoopConfig(2, 3, passes=1))}
    model = ManukaV5.from_config(cfg).eval()
    model.load_v4(v4.state_dict())
    assert model.loop_gates.numel() == 0
    x = torch.tensor([[1, 2, 6, 7, 2, 9, 10, 11, 2, 13, 14, 15, 16, 17]])
    mask = torch.ones_like(x)
    mask[0, 4] = 0
    actual = model(x, mask, use_cache=True)
    torch.testing.assert_close(actual, v4(x, mask, use_cache=True), atol=0, rtol=0)
    with pytest.raises(ValueError, match="max_len"):
        model(x[:, -1:], past_kv=actual[1])


def test_mask_and_role_boundary_checks():
    model = ManukaV5.from_config({**CFG, "prompt_rank": 8}).eval()
    x = torch.tensor([[1, 5, 2, 6], [1, 7, 2, 8]])
    with pytest.raises(ValueError, match="non-empty"):
        model(x[:, :0])
    for bad in (-1, 3, True):
        with pytest.raises(ValueError, match="reverse_start"):
            model._decode(x, reverse_start=bad)
    with pytest.raises(ValueError, match="attention_mask"):
        model(x, torch.ones(3, 4))
    _, cache = model(x[:, :2], use_cache=True)
    with pytest.raises(ValueError, match="attention_mask"):
        model(x[:, 2:], torch.ones(2, 2), past_kv=cache)


def test_export_metadata_cannot_drift_from_the_compiled_schedule():
    model = ManukaV5.from_config(CFG)
    assert model.architecture == ModelConfig.from_pretrain(CFG)
    with pytest.raises(AttributeError):
        model.loop_config = LoopConfig(3, 4)
    with pytest.raises(AttributeError):
        model.architecture = ModelConfig.from_pretrain({**CFG, "rope_scale": 2.0})


def test_raw_assignment_keeps_one_embedding_parameter_for_both_roles():
    model = ManukaV5.from_config(CFG)
    state = ManukaV5.from_config(CFG).state_dict()
    model.load_state_dict(state, assign=True)
    assert model.head.weight is model.tok_emb.weight
    for key in ("head.weight", "tok_emb.weight"):
        fresh = torch.randn_like(model.head.weight)
        model.load_state_dict({key: fresh}, strict=False, assign=True)
        assert model.head.weight is model.tok_emb.weight
        assert model.head.weight.is_set_to(fresh)
    with pytest.raises(ValueError, match="tied"):
        model.load_state_dict({**state, "head.weight": fresh}, assign=True)


def test_checkpoint_replays_same_dropout_and_bfloat16_gradients():
    cfg = {**CFG, "dropout": 0.15, "prompt_rank": 8}
    baseline = ManukaV5.from_config(cfg).train()
    optimized = ManukaV5.from_config(cfg, gradient_checkpointing=True).train()
    with torch.no_grad():
        baseline.loop_gates.fill_(0.5)
        baseline.prompt_attention.out.weight.normal_(std=0.1)
    optimized.load_state_dict(baseline.state_dict())
    optimized.enable_fast_inference()
    x = torch.tensor([[1, 5, 6, 2, 7], [1, 7, 2, 5, 6]])
    for model in (baseline, optimized):
        torch.random.default_generator.manual_seed(59)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            features, _ = model.pair_features(x, torch.tensor([3, 7, 8]), reverse_start=1)
            loss = model.head(features).float().square().mean()
        loss.backward()
        assert torch.isfinite(model.loop_gates.grad).all() and model.loop_gates.grad.norm() > 0
    for first, second in zip(baseline.parameters(), optimized.parameters(), strict=True):
        torch.testing.assert_close(first.grad, second.grad)


@torch.inference_mode()
def test_packed_role_offsets_are_gathered_once_with_a_memory_limit(v4, monkeypatch):
    model = ManukaV5.from_config({**CFG, "prompt_rank": 8}).eval()
    model.load_v4(v4.state_dict())
    model.enable_fast_inference()
    model.loop_gates.fill_(0.6)
    x = torch.tensor([[1, 7, 8, 2, 9], [1, 9, 2, 7, 8]])
    calls = []
    select = torch.Tensor.index_select

    def record(tensor, dim, index):
        if tensor is model.roles:
            calls.append((dim, index.tolist()))
        return select(tensor, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", record)
    packed = model._decode(x, use_cache=True, reverse_start=1, pool=True)
    assert calls == [(1, [0, 0, 0, 1, 1, 2, 2, 3, 3, 3])]
    model._role_buffer_bytes = 0
    fallback = model._decode(x, use_cache=True, reverse_start=1, pool=True)
    assert len(calls) == 1
    torch.testing.assert_close(packed, fallback, atol=0, rtol=0)


@pytest.mark.parametrize("native_bfloat16", [False, True])
@torch.inference_mode()
def test_packed_low_precision_at_context_limit(v4, native_bfloat16):
    model = ManukaV5.from_config({**CFG, "prompt_rank": 8}).eval()
    model.load_v4(v4.state_dict())
    if native_bfloat16:
        model.bfloat16()
        v4.bfloat16()
    model.enable_fast_inference()
    v4.enable_fast_inference()
    x = torch.tensor([[1, 2, 6, 7, 8, 9, 10, 11, 2, 13, 14, 15]])
    mask = torch.ones_like(x)
    mask[:, 1] = 0
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=not native_bfloat16):
        expected = v4(x, mask)
        torch.testing.assert_close(model(x, mask), expected, atol=0, rtol=0)
        model.loop_gates.fill_(0.3)
        actual = model(x, mask)
        assert torch.isfinite(actual).all() and not torch.equal(actual, expected)
        _, cache = model(x[:, :-1], mask[:, :-1], use_cache=True)
        last, cache = model(x[:, -1:], mask, cache, True)
        torch.testing.assert_close(last, actual[:, -1:], atol=4e-3, rtol=4e-3)
        with pytest.raises(ValueError, match="max_len"):
            model(x[:, -1:], past_kv=cache)
