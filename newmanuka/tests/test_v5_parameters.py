"""Cold checks for v5's optimizer groups and a single tiny SFT update."""

import pytest
import torch

from manuka.config import ModelConfig, TrainConfig
from manuka.data import Batch
from manuka.engine import make_schedule
from manuka.v3.model import MatchingConfig
from manuka.v4.sft_objective import SFTObjective
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5
from manuka.v5.parameters import configure_training


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _model(*, passes=3, prompt_rank=4):
    torch.manual_seed(89)
    return ManukaV5(
        ModelConfig(32, 16, 4, 4, 2, max_len=16, dropout=0),
        MatchingConfig(layer=1, dimension=8),
        specials={"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3},
        prompt_rank=prompt_rank,
        loop=LoopConfig(3, 3, passes),
        gradient_checkpointing=True,
    )


@pytest.mark.parametrize("mode", ["gates", "tail", "full"])
def test_only_selected_weights_receive_gradients_and_updates(mode):
    model = _model().requires_grad_(False)
    original = {name: p.detach().clone() for name, p in model.named_parameters()}
    groups = configure_training(model, mode=mode, lr=1e-4, gate_lr=1e-2)
    assert groups[-1]["params"] == [model.loop_gates]
    assert groups[-1]["lr"] == 1e-2
    assert groups[-1]["weight_decay"] == 0.0
    if mode != "gates":
        assert groups[0]["lr"] == 1e-4
    selected = [p for group in groups for p in group["params"]]
    assert len(selected) == len(set(selected))
    assert set(selected) == {p for p in model.parameters() if p.requires_grad}
    assert model.tok_emb.weight is model.head.weight
    assert model.head.weight.requires_grad == (mode == "full")

    optimizer = torch.optim.AdamW(groups, weight_decay=0.1)
    batch = Batch(torch.tensor([[1, 7, 2, 9]]), torch.tensor([2, 3]), torch.tensor([9, 3]))
    loss = SFTObjective()(model, batch, smoothing=0, chunk_size=1)
    loss.backward()
    assert (model.loop_gates.grad.norm(dim=1) > 0).all()
    optimizer.step()

    for name, p in model.named_parameters():
        expected = name == "loop_gates"
        if mode == "tail":
            expected |= name.startswith(("blocks.1.", "blocks.2.", "blocks.3.", "ln_f.", "prompt_attention."))
        elif mode == "full":
            expected = not name.startswith(("adapter.", "projection."))
        assert p.requires_grad == expected, name
        if expected:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        else:
            assert p.grad is None and torch.equal(p, original[name]), name
    assert torch.count_nonzero(model.loop_gates)
    if mode == "full":
        assert not torch.equal(model.head.weight, original["tok_emb.weight"])


def test_switch_modes_clears_stale_gradients_and_preserves_group_order():
    model = _model(prompt_rank=0).eval()
    groups = configure_training(model)
    assert [group["lr"] for group in groups] == [5e-6, 1e-3]
    model.blocks[-1].ln1.weight.grad = torch.ones_like(model.ln_f.weight)
    gate_only = configure_training(model, mode="gates")
    assert len(gate_only) == 1
    assert all(p.grad is None for p in model.parameters())
    assert configure_training(model) == groups
    assert not model.training


def test_sft_warmup_scales_both_groups_and_preserves_gate_decay_override():
    settings = TrainConfig(batch_size=4, accum=1, epochs=1, base_lr=5e-6, min_lr=5e-7, weight_decay=0.02)
    optimizer = torch.optim.AdamW(configure_training(_model()), weight_decay=settings.weight_decay)
    scheduler, warmup = make_schedule(optimizer, settings, total_steps=2)
    assert warmup == 25
    assert [g["weight_decay"] for g in optimizer.param_groups] == [0.02, 0.0]
    for _ in range(2):
        assert scheduler.get_last_lr() == pytest.approx([5e-7, 1e-4])
        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize("mode", ["tail", "full"])
def test_single_pass_omits_empty_gate_group(mode):
    model = _model(passes=1)
    groups = configure_training(model, mode=mode)
    assert len(groups) == 1
    assert not model.loop_gates.requires_grad
    assert all(p.numel() for p in groups[0]["params"])
    with pytest.raises(ValueError, match="passes"):
        configure_training(model, mode="gates")
    assert model.ln_f.weight.requires_grad


@pytest.mark.parametrize(
    "invalid", [{"mode": "last"}, {"lr": 0}, {"lr": True}, {"gate_lr": float("nan")}, {"gate_lr": -1}]
)
def test_invalid_configuration_leaves_model_unchanged(invalid):
    model = _model()
    with pytest.raises(ValueError):
        configure_training(model, **invalid)
    assert all(p.requires_grad for p in model.parameters())


def test_untied_checkpoint_is_rejected():
    model = _model()
    model.head.weight = torch.nn.Parameter(model.tok_emb.weight.detach().clone())
    with pytest.raises(ValueError, match="tied"):
        configure_training(model, mode="full")
