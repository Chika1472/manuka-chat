"""Regression tests for masking, numerical parity and checkpoint continuation."""

import gzip
import json
import random
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from manuka.data import load_rows, make_loaders
from manuka.engine import TrainConfig, Trainer, language_model_loss, make_schedule
from manuka.model import GPTScratch

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    ),
]


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def read_rows(tmp_path, rows, phase="pretrain"):
    path = tmp_path / "examples.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    return load_rows(path, phase, max_len=19, vocab_size=32, pad_id=0)


def model(dropout=0.0, checkpoint=False):
    return GPTScratch(32, 16, 2, 4, 2, 19, dropout, True, 1.0, 1e6, 1.0, "linear", checkpoint)


def examples(count):
    return [{"kind": "pretrain", "input_ids": [1, *range(5, 7 + i % 11), 3]} for i in range(count)]


def test_plain_rows_reuse_labels_and_exclude_messenger(tmp_path):
    rows = read_rows(
        tmp_path,
        [
            {"kind": "messenger_sft", "input_ids": [1, 31, 3]},
            {"kind": "pretrain", "input_ids": [1, 6, 3], "labels": [1, 6, 3]},
            {"kind": "daily_dialog", "input_ids": [1, 19, 9, 3]},
            {"kind": "pretrain", "input_ids": [1]},
        ],
    )
    assert len(rows) == 2 and rows.target_count == 5
    assert rows.tokens.element_size() == 2 and rows.tokens.numel() == 7
    batch = rows.batch([1, 0])
    assert batch.inputs.tolist() == [[1, 19, 9, 0, 0, 0, 0, 0], [1, 6, 0, 0, 0, 0, 0, 0]]
    assert batch.positions.tolist() == [0, 1, 2, 8, 9]
    assert batch.targets.tolist() == [19, 9, 3, 6, 3]


def test_masked_prompts_ignore_padding_and_keep_eos(tmp_path):
    rows = read_rows(
        tmp_path,
        [
            {"input_ids": [1, 2, 3], "labels": [1, -100, -100]},
            {"input_ids": [1, 6, 2, 7, 3], "labels": [-100, -100, -100, 7, 3]},
            {"input_ids": [1, 2, 3], "labels": [-100, -100, 3], "kind": "messenger_sft"},
        ],
        "sft",
    )
    assert len(rows) == 1 and rows.target_count == 2
    assert rows.tokens.numel() == rows.token_count == 5
    batch = rows.batch([0])
    assert batch.positions.tolist() == [2, 3]
    assert batch.targets.tolist() == [7, 3]


def test_arbitrary_labels_and_holes_can_share_a_batch_with_suffixes(tmp_path):
    rows = read_rows(
        tmp_path,
        [
            {"input_ids": [1, 6, 2, 7, 3], "labels": [-100, -100, -100, 7, 3]},
            {"input_ids": [1, 5, 6, 2, 3], "labels": [-100, 28, -100, 2, -100]},
            {"input_ids": [1, 8, 3], "labels": [1, 8, 3]},
        ],
        "sft",
    )
    assert rows.tokens.numel() == rows.token_count + 5
    assert rows.target_count == 6
    batch = rows.batch([2, 1, 0])
    assert batch.positions.tolist() == [0, 1, 8, 10, 18, 19]
    assert batch.targets.tolist() == [8, 3, 28, 2, 7, 3]


def test_input_validation_and_context_truncation(tmp_path):
    with pytest.raises(ValueError, match="length mismatch"):
        read_rows(tmp_path, [{"kind": "pretrain", "input_ids": [1, 2], "labels": [1]}])
    with pytest.raises(ValueError, match="invalid input token"):
        read_rows(tmp_path, [{"kind": "pretrain", "input_ids": [1, 32]}])
    with pytest.raises(ValueError, match="invalid label"):
        read_rows(tmp_path, [{"kind": "pretrain", "input_ids": [1, 5, 3], "labels": [-1, 5, 3]}])
    with pytest.raises(ValueError, match="No usable"):
        read_rows(tmp_path, [])
    rows = read_rows(tmp_path, [{"kind": "pretrain", "input_ids": list(range(25))}])
    batch = rows.batch([0])
    assert batch.inputs.size(1) <= 19
    assert batch.targets.tolist() == list(range(1, 19))
    with pytest.raises(ValueError, match="at least two"):
        make_loaders(rows, TrainConfig(1, 1, 1), pin_memory=False)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim,scaling,masked", [(16, "linear", False), (20, "ntk", True)])
@torch.inference_mode()
def test_cached_continuation_matches_full_attention(device, dim, scaling, masked):
    torch.manual_seed(7)
    net = GPTScratch(32, dim, 2, 4, 2, 9, 0.0, True, 1.0, 1e6, 1.5, scaling).to(device).eval()
    x = torch.tensor([[1, 5, 6, 2, 7, 8, 3], [1, 9, 2, 10, 11, 12, 3]], device=device)
    mask = None
    if masked:
        mask = torch.ones_like(x)
        mask[0, 2] = 0
    full = net(x, attention_mask=mask)
    cache = None
    outputs = []
    for start, end in [(0, 3), (3, 6), (6, 7)]:
        logits, cache = net(
            x[:, start:end],
            attention_mask=mask[:, :end] if masked else None,
            past_kv=cache,
            use_cache=True,
        )
        outputs.append(logits)
    torch.testing.assert_close(torch.cat(outputs, dim=1), full, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="exceed max_len"):
        net(x[:, :3], past_kv=cache)


@pytest.mark.parametrize("smoothing,chunk_size", [(0.0, 0), (0.02, 3), (0.0, 2)])
@pytest.mark.parametrize("device", DEVICES)
def test_loss_and_gradients_match_original_padded_loss(tmp_path, smoothing, chunk_size, device):
    torch.manual_seed(42)
    ids = [[1, 5, 2, 6, 7, 3], [1, 8, 9, 2, 10, 3], [1, 5, 3]]
    labels = [[-100, -100, -100, 6, 7, 3], [-100, -100, -100, -100, 10, 3], [1, 5, 3]]
    rows = read_rows(
        tmp_path,
        [{"input_ids": x, "labels": y, "kind": "next_1"} for x, y in zip(ids, labels, strict=True)],
        "0527",
    )
    # Original notebooks projected every padded position and shifted after the head.
    x = torch.tensor([seq + [0] * (8 - len(seq)) for seq in ids], device=device)
    y = torch.tensor([seq + [-100] * (8 - len(seq)) for seq in labels], device=device)
    reference = model().to(device).eval()
    candidate = model(checkpoint=True).to(device)
    candidate.load_state_dict(reference.state_dict(), strict=True)
    logits = reference(x, attention_mask=(x != 0).long())
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 32), y[:, 1:].reshape(-1), label_smoothing=smoothing)
    actual = language_model_loss(
        candidate, rows.batch([0, 1, 2]).to(torch.device(device)), smoothing, chunk_size
    )
    torch.testing.assert_close(actual, loss)
    loss.backward()
    actual.backward()
    for old, new in zip(reference.parameters(), candidate.parameters(), strict=True):
        torch.testing.assert_close(old.grad, new.grad, atol=1e-6, rtol=1e-5)


def test_seeded_split_and_token_weighted_validation(tmp_path):
    rows = read_rows(tmp_path, examples(20))
    cfg = TrainConfig(3, 2, 1, val_fraction=0.25)
    train, val = make_loaders(rows, cfg, pin_memory=False)
    expected = list(range(20))
    random.Random(42).shuffle(expected)
    assert list(val.dataset) == expected[:5] and train.dataset.tolist() == expected[5:]
    train.sampler.generator.manual_seed(cfg.seed)
    order = torch.randperm(len(train.dataset), generator=torch.Generator().manual_seed(cfg.seed))
    assert torch.equal(torch.cat(list(train.sampler)), order)
    trainer = Trainer(model(), cfg, len(train))
    together = language_model_loss(trainer.model, rows.batch(expected[:5]), cfg.label_smoothing)
    assert trainer.evaluate(val) == pytest.approx(together.item(), rel=1e-6)


def test_short_accumulation_group_has_full_weight(tmp_path):
    torch.manual_seed(42)
    rows = read_rows(tmp_path, examples(6))
    cfg = TrainConfig(2, 2, 1)
    train, _ = make_loaders(rows, cfg, pin_memory=False)
    actual = Trainer(model(), cfg, len(train))
    expected = Trainer(model(), cfg, len(train))
    expected.model.load_state_dict(actual.model.state_dict())
    actual.train_epoch(train)
    train.sampler.generator.manual_seed(cfg.seed)
    (first, second), (last,) = list(train)
    for group in ((first, second), (last,)):
        expected.optimizer.zero_grad(set_to_none=True)
        losses = [language_model_loss(expected.model, b, cfg.label_smoothing) for b in group]
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(expected.model.parameters(), 1.0)
        expected.optimizer.step()
        expected.scheduler.step()
    assert actual.scheduler.last_epoch == 2
    torch.testing.assert_close(actual.model.state_dict(), expected.model.state_dict())


def test_sorting_is_skipped_when_the_last_small_batch_would_increase_padding(tmp_path):
    items = [{"kind": "pretrain", "input_ids": list(range(n))} for n in (18, 19, 4)]
    rows = read_rows(tmp_path, items)
    first, last = rows.training_step(torch.arange(3), TrainConfig(2, 2, 1))
    assert first.weights is last.weights is None
    assert first.inputs.shape == (2, 19)
    assert last.inputs.shape == (1, 8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk_size,n_rows", [(0, 6), (3, 5)])
def test_length_grouping_saves_padding_and_preserves_update(tmp_path, device, chunk_size, n_rows):
    torch.manual_seed(42)
    items = []
    for size, start in [(19, 2), (4, 3), (18, 6), (5, 3), (6, 4), (19, 10)][:n_rows]:
        ids = list(range(1, size + 1))
        items.append({"input_ids": ids, "labels": [-100] * start + ids[start:]})
    rows = read_rows(tmp_path, items, "sft")
    cfg = TrainConfig(2, 3, 1, loss_chunk_size=chunk_size)
    indices = torch.arange(len(items))
    grouped = rows.training_step(indices, cfg)
    shuffled = rows.training_step(indices, replace(cfg, group_by_length=False))
    assert len(grouped) == len(shuffled) == 3
    assert sum(b.inputs.numel() for b in grouped) < sum(b.inputs.numel() for b in shuffled)
    assert all(b.weights is not None for b in grouped)
    assert all(b.weights is None for b in shuffled)
    assert all(sum(b.targets.numel() for b in step) == rows.target_count for step in (grouped, shuffled))
    net = model().to(device)

    def update(group):
        net.zero_grad(set_to_none=True)
        loss = torch.stack(
            [
                language_model_loss(net, batch.to(torch.device(device)), cfg.label_smoothing, chunk_size)
                for batch in group
            ]
        ).mean()
        loss.backward()
        return loss.detach(), [p.grad for p in net.parameters()]

    torch.testing.assert_close(update(grouped), update(shuffled), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_epoch_resume_restores_full_state(tmp_path, device):
    torch.manual_seed(42)
    rows = read_rows(tmp_path, examples(15))
    cfg = TrainConfig(3, 3, 2, loss_chunk_size=7, val_fraction=0.2)

    def loaders():
        return make_loaders(rows, cfg, pin_memory=False)

    train, val = loaders()
    uninterrupted = Trainer(model(0.08).to(device), cfg, len(train))
    uninterrupted.run_epoch(train, val)
    path = tmp_path / "training_checkpoint_latest.pt"
    uninterrupted.save_checkpoint(path)
    uninterrupted.run_epoch(train, val)

    restored = Trainer(model(0.08).to(device), cfg, len(train))
    restored.resume(path)
    restored.run_epoch(*loaders())
    assert restored.epoch == uninterrupted.epoch == 2
    assert restored.best == pytest.approx(uninterrupted.best)
    assert restored.bad_epochs == uninterrupted.bad_epochs
    assert restored.scheduler.state_dict() == uninterrupted.scheduler.state_dict()
    torch.testing.assert_close(
        restored.model.state_dict(), uninterrupted.model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(restored.optimizer.state_dict(), uninterrupted.optimizer.state_dict())


def test_cosine_and_warmup_match_experiment():
    cfg = TrainConfig(768, 4, 10)
    optimizer = torch.optim.AdamW(model().parameters(), lr=cfg.base_lr)
    schedule, warmup = make_schedule(optimizer, cfg, 29670)
    assert warmup == 1780
    assert schedule.get_last_lr()[0] == pytest.approx(cfg.min_lr)
    assert schedule.lr_lambdas[0](warmup) == pytest.approx(1)
    assert schedule.lr_lambdas[0](29670) == pytest.approx(cfg.min_lr / cfg.base_lr)
    _, warmup = make_schedule(optimizer, replace(cfg, warmup_fraction=0.03), 575)
    assert warmup == 25
