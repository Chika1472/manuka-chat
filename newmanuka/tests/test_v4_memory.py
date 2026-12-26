"""Reference checks for calibrated, full-key v4 inference."""

import json

import pytest
import torch
import torch.nn.functional as F

from manuka.v3 import memory as v3
from manuka.v3.prepare import manifest_id, sha256
from manuka.v4.memory import TokenMemory, load_memory


def state():
    return {
        "center": torch.tensor([0.5, -1.0, 0.0]),
        "projection": torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]]),
        "keys": torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
        "values": torch.tensor([1, 1, 2, 0]),
    }


@pytest.mark.parametrize("temperature", [1.0, 0.75, 1.4])
def test_blocked_memory_matches_full_attention_and_direct_scores(temperature):
    memory = TokenMemory(**state(), temperature=temperature, scale=7.0, weight=0.37)
    memory._block_elements = 10  # Two rows per block, including a partial tail.
    rng = torch.Generator().manual_seed(54)
    hidden = torch.randn(7, 3, generator=rng)
    hidden[0] = memory.center
    logits = torch.randn(7, 5, generator=rng).half()
    logits[1] = torch.tensor([500, 499, 499, 498, -500])
    original = logits.clone()
    gold = torch.tensor([1, 4, 0, 2, 1, 3, 4])

    z = logits.float() / temperature
    query = F.normalize((hidden - memory.center) @ memory.projection, dim=1)
    attention = ((query @ memory.keys.T) * memory.scale).softmax(1)
    retrieved = attention @ F.one_hot(memory.values, 5).float()
    probs = z.softmax(1) * (1 - memory.weight) + retrieved * memory.weight
    expected = probs.clamp_min(1e-38).log() + z.logsumexp(1, keepdim=True)
    actual = memory(hidden, logits)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(actual.logsumexp(1), z.logsumexp(1))
    if temperature == 1:
        old = v3.TokenMemory(**state(), scale=memory.scale, weight=memory.weight)
        torch.testing.assert_close(actual, old(hidden, logits))

    nll, hits = memory.stats(hidden, logits, gold)
    torch.testing.assert_close(nll, F.cross_entropy(expected, gold, reduction="none"), atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(hits, expected.argmax(1).eq(gold))
    assert nll.dtype == actual.dtype == torch.float32 and hits.dtype == torch.bool
    assert logits.equal(original)


def test_memory_fit_supports_empty_batches_and_noncontiguous_inputs():
    memory = TokenMemory.fit(torch.eye(3), torch.arange(3), dimension=2).float()
    assert isinstance(memory, TokenMemory) and memory.temperature == 1
    z = torch.tensor([[-1.0, 0.0, 2.0]]).expand(4, 3)
    h = torch.eye(3)[:1].expand(4, 3)
    torch.testing.assert_close(memory(h, z), memory(h[:1], z[:1]).expand(4, 3))
    assert memory(h[:0], z[:0]).shape == (0, 3)
    assert all(t.shape == (0,) for t in memory.stats(h[:0], z[:0], torch.empty(0, dtype=torch.long)))


@pytest.fixture
def artifact(tmp_path):
    (tmp_path / "model.pt").write_bytes(b"sample weights")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    cfg = {"model_type": "manuka_v4", "vocab_size": 5, "d_model": 3}
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return {
        "model_sha256": sha256(tmp_path / "model.pt"),
        "manifest_sha256": manifest_id(tmp_path),
        "state": state(),
        "mixture": {"scale": 16.0, "weight": 0.28, "temperature": 0.92},
    }


def test_memory_load_and_checkpoint_binding(tmp_path, artifact):
    assert load_memory(tmp_path, "cpu") is None
    artifact["state"]["keys"] = artifact["state"]["keys"].half()
    torch.save(artifact, tmp_path / "memory.pt")
    loaded = load_memory(tmp_path, "cpu")
    assert isinstance(loaded, TokenMemory) and not loaded.training
    assert loaded.temperature == 0.92 and loaded.keys.dtype == torch.float32
    (tmp_path / "manifest.json").write_text('{"source":"other"}', encoding="utf-8")
    with pytest.raises(ValueError, match="training data"):
        load_memory(tmp_path, "cpu")
    (tmp_path / "model.pt").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="weights"):
        load_memory(tmp_path, "cpu")


@pytest.mark.parametrize("cfg", [{}, {"model_type": "manuka_v3"}])
def test_older_checkpoints_keep_v3_memory(tmp_path, artifact, cfg):
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    del artifact["mixture"]["temperature"]
    torch.save(artifact, tmp_path / "memory.pt")
    assert type(load_memory(tmp_path, "cpu")) is v3.TokenMemory


@pytest.mark.parametrize(
    "part,field,value",
    [
        ("mixture", "scale", float("nan")),
        ("mixture", "weight", 1.0),
        ("mixture", "temperature", 0),
        ("mixture", "temperature", float("inf")),
        ("mixture", "temperature", None),
        ("state", "center", torch.tensor([0.0, 0.0, float("nan")])),
        ("state", "keys", torch.ones(4, 3)),
        ("state", "projection", torch.eye(3, 0)),
        ("state", "values", torch.tensor([1, 1, 2, -1])),
        ("state", "values", torch.tensor([1, 1, 2, 5])),
        ("state", "values", torch.tensor([1.0, 1.0, 2.0, 0.5])),
        ("state", "unknown", torch.zeros(1)),
    ],
)
def test_invalid_memory_rejected(tmp_path, artifact, part, field, value):
    artifact[part][field] = value
    torch.save(artifact, tmp_path / "memory.pt")
    with pytest.raises(ValueError):
        load_memory(tmp_path, "cpu")
