"""CPU checks for v3 checkpoint compatibility and the shared v4 adapter."""

from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.model import GPTScratch
from manuka.v3.model import DialogueCache, ManukaV3, MatchingConfig
from manuka.v4.model import AdapterConfig, ManukaV4, ResidualAdapter, model_from_config
from manuka.v4.ranking import RankingConfig


TINY = ModelConfig(32, 16, 2, 4, 2, max_len=16, dropout=0)
V3 = {
    **asdict(TINY),
    "model_type": "manuka_v3",
    "matching": asdict(MatchingConfig(layer=1, dimension=8)),
    "special_tokens": {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4},
}
V4 = {
    **V3,
    "model_type": "manuka_v4",
    "adapter": asdict(AdapterConfig(rank=4, dropout=0, residual_scale=0.75)),
    "ranking": asdict(RankingConfig(reverse=0.2, similarity=0.3, lexical=0.1)),
}


@pytest.fixture
def models():
    torch.manual_seed(83)
    v3 = ManukaV3.from_config(V3).eval()
    with torch.no_grad():
        v3.roles.normal_(std=0.1)
    v4 = ManukaV4.from_config(V4).eval()
    v4.load_v3(v3.state_dict())
    return v3, v4


def test_checkpoint_dispatch_and_strict_upgrade(models):
    v3, v4 = models
    assert type(model_from_config(asdict(TINY))) is GPTScratch
    assert type(model_from_config(V3)) is ManukaV3
    with pytest.raises(ValueError, match="model_type"):
        model_from_config({**V4, "model_type": "unknown"})
    upgraded = ManukaV4.from_config(V3, gradient_checkpointing=True)
    assert upgraded.adapter_config == AdapterConfig()
    assert upgraded.ranking == RankingConfig()
    assert upgraded.gradient_checkpointing
    assert v4.head.weight is v4.tok_emb.weight
    with pytest.raises(ValueError, match="v3"):
        v4.load_v3(v4.state_dict())
    with pytest.raises(RuntimeError, match="roles"):
        v4.load_v3({k: v for k, v in v3.state_dict().items() if k != "roles"})
    with pytest.raises(RuntimeError, match="extra"):
        v4.load_v3({**v3.state_dict(), "extra": torch.ones(1)})
    with pytest.raises(RuntimeError, match="adapter"):
        v4.load_state_dict(v3.state_dict())


@torch.no_grad()
def test_shared_adapter_only_changes_retrieval_and_round_trips(models):
    v3, v4 = models
    x = torch.tensor([[1, 6, 7, 2, 9, 3], [1, 2, 7, 3, 0, 0], [1, 9, 2, 6, 7, 3]])
    positions = torch.tensor([3, 7, 14])
    hidden, original = v3.pair_features(x, positions, reverse_start=2)
    initial, unit = v4.pair_features(x, positions, reverse_start=2)
    torch.testing.assert_close(initial, hidden, atol=0, rtol=0)
    torch.testing.assert_close(unit, original, atol=2e-7, rtol=0)
    assert not v4.adapter.up.weight.count_nonzero()
    v4.adapter.up.weight.normal_(std=0.3)
    after, adapted = v4.pair_features(x, positions, reverse_start=2)
    torch.testing.assert_close(after, hidden, atol=0, rtol=0)
    torch.testing.assert_close(adapted, v4.adapter(original))
    torch.testing.assert_close(adapted.norm(dim=-1), torch.tensor([1.0, 0.0, 1.0]))
    assert not torch.allclose(adapted[0], original[0])
    assert not torch.allclose(adapted[2], original[2])
    changed = x.clone()
    changed[0, 4:] = 11
    changed[2, 3:] = 12
    _, other = v4.pair_features(changed, positions, reverse_start=2)
    torch.testing.assert_close(other, adapted)

    restored = model_from_config(V4).eval()
    restored.load_state_dict(v4.state_dict(), strict=True)
    assert asdict(restored.adapter_config) == V4["adapter"]
    assert asdict(restored.ranking) == V4["ranking"]
    restored_hidden, restored_unit = restored.pair_features(x, positions, reverse_start=2)
    torch.testing.assert_close(restored_hidden, hidden, atol=0, rtol=0)
    torch.testing.assert_close(restored_unit, adapted, atol=0, rtol=0)


@torch.no_grad()
def test_cached_generation_bypasses_adapter(models, monkeypatch):
    v3, v4 = models
    monkeypatch.setattr(
        v4.adapter, "forward", lambda _: pytest.fail("Unexpected retrieval during generation")
    )
    x = torch.tensor([[1, 7, 2, 8, 9], [1, 2, 7, 2, 9]])
    mask = torch.ones_like(x)
    mask[1, 1] = 0
    torch.testing.assert_close(v4(x, mask), v3(x, mask), atol=0, rtol=0)
    v4.enable_fast_inference()
    assert v4.ln_f.native_inference
    cache = None
    parts = []
    for start, end in ((0, 2), (2, 3), (3, 5)):
        logits, cache = v4(x[:, start:end], mask[:, :end], cache, use_cache=True)
        assert isinstance(cache, DialogueCache)
        assert cache.responding[:, 0].tolist() == [end >= 3, end >= 4]
        parts.append(logits)
    torch.testing.assert_close(torch.cat(parts, dim=1), v3(x, mask), atol=2e-6, rtol=1e-5)


def test_frozen_base_allows_adapter_training(models):
    _, model = models
    model.requires_grad_(False)
    model.adapter.requires_grad_(True).train()
    optim = torch.optim.SGD(model.adapter.parameters(), lr=0.3)
    x = torch.tensor([[1, 6, 2, 9], [1, 9, 2, 6]])
    for step in range(2):
        optim.zero_grad(set_to_none=True)
        _, unit = model.pair_features(x, torch.tensor([2, 6]), reverse_start=1)
        loss = 1 - unit[0] @ unit[1]
        loss.backward()
        assert model.adapter.up.weight.grad.norm() > 0
        if step:
            assert model.adapter.down.weight.grad.norm() > 0
        assert all(p.grad is None for p in model.blocks.parameters())
        optim.step()


def test_half_adapter_accepts_float32_embeddings():
    adapter = ResidualAdapter(8, AdapterConfig(rank=4)).half().eval()
    x = F.normalize(torch.randn(3, 8), dim=-1)
    x[0].zero_()
    out = adapter(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x)


@pytest.mark.parametrize(
    "invalid",
    [{"rank": 0}, {"rank": 1.5}, {"dropout": 1}, {"dropout": -0.01}, {"residual_scale": float("nan")}],
)
def test_reject_invalid_adapter_settings(invalid):
    with pytest.raises(ValueError, match="Adapter"):
        AdapterConfig(**invalid)
