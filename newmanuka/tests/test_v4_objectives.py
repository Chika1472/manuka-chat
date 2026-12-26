"""Tiny CPU checks of causal second-token pretraining and export boundaries."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig, TrainConfig
from manuka.data import Batch
from manuka.engine import Trainer, language_model_loss
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v4.loss import linear_ce
from manuka.v4.objectives import PretrainObjective


def decoder():
    model = ManukaV3(
        ModelConfig(32, 16, 2, 4, 2, max_len=16, dropout=0),
        MatchingConfig(layer=1, dimension=8),
        specials={"BOS": 20, "PAD": 22, "SEP": 23},
    )
    model.eos = 21
    return model


@pytest.fixture
def batch():
    # One missing position, adjacent flattened rows, an interior EOS/BOS and right padding.
    return Batch(
        torch.tensor([[20, 1, 3, 4, 5, 6], [7, 8, 9, 21, 20, 10], [20, 11, 12, 22, 22, 22]]),
        torch.tensor([0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]),
        torch.tensor([1, 3, 5, 6, 7, 8, 9, 21, 20, 10, 21, 11, 12, 21]),
    )


@pytest.mark.parametrize("weighted,chunk_size", [(False, 0), (True, 3)])
def test_mtp_uses_only_adjacent_supervised_targets_and_tied_logits(batch, weighted, chunk_size):
    model = decoder()
    objective = PretrainObjective(model, mtp_weight=0.25)
    if weighted:
        batch = batch._replace(weights=torch.arange(1, 15).float() / 100)
    logits = model(batch.inputs).flatten(0, 1)[batch.positions]
    main = F.cross_entropy(logits, batch.targets, reduction="none")
    # At initialization the residual is zero, so the auxiliary logits equal the causal logits.
    source = torch.tensor([0, 2, 3, 5, 6, 9, 11, 12])
    aux = F.cross_entropy(logits[source], batch.targets[source + 1], reduction="none")
    weights = batch.weights if weighted else torch.full_like(main, 1 / len(main))
    expected = (main * weights).sum() + 0.25 * (aux * weights[source + 1]).sum()
    loss = objective(model, batch, 0, chunk_size)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.head.weight is model.tok_emb.weight
    assert model.mtp_head.up.weight.grad.abs().sum() > 0
    assert model.blocks[0].attn.q_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("chunk_size", [0, 3])
def test_joint_projection_matches_two_losses_and_gradients(batch, chunk_size):
    model = decoder()
    objective = PretrainObjective(model, mtp_weight=0.17)
    with torch.no_grad():
        model.mtp_head.up.weight.normal_(std=0.05)
    weights = torch.linspace(0.01, 0.1, len(batch.targets))
    batch = batch._replace(weights=weights)
    hidden, _ = model.forward_features(batch.inputs, positions=batch.positions)
    source = torch.tensor([0, 2, 3, 5, 6, 9, 11, 12])
    main = linear_ce(hidden, model.head.weight, batch.targets, chunk_size=chunk_size, weights=weights)
    aux = linear_ce(
        model.mtp_head(hidden[source]),
        model.head.weight,
        batch.targets[source + 1],
        chunk_size=chunk_size,
        weights=weights[source + 1],
    )
    reference = main + objective.mtp_weight * aux
    params = tuple(model.parameters())
    gradients = torch.autograd.grad(reference, params, allow_unused=True)
    with patch("manuka.v4.objectives.linear_ce", wraps=linear_ce) as projection:
        joint = objective(model, batch, 0, chunk_size)
        projection.assert_called_once()
        assert len(projection.call_args.args[0]) == len(batch.targets) + len(source)
        torch.testing.assert_close(joint, reference)
        actual = torch.autograd.grad(joint, params, allow_unused=True)
        torch.testing.assert_close(actual, gradients, atol=2e-6, rtol=1e-5)
        projection.reset_mock()
        validation = objective(model.eval(), batch, 0, chunk_size)
        projection.assert_called_once()
        assert len(projection.call_args.args[0]) == len(batch.targets)
        torch.testing.assert_close(validation, main)


def test_uneven_microbatches_preserve_full_loss_and_gradient(batch):
    model = decoder()
    objective = PretrainObjective(model)
    with torch.no_grad():
        model.mtp_head.up.weight.normal_(std=0.05)
    params = [model.head.weight, model.mtp_head.down.weight, model.blocks[0].attn.q_proj.weight]
    full = objective(model, batch, 0, 3)
    expected = torch.autograd.grad(full, params)
    pieces = []
    for rows, ids, offset in [(slice(0, 2), slice(0, 11), 0), (slice(2, 3), slice(11, 14), 12)]:
        part = Batch(
            batch.inputs[rows],
            batch.positions[ids] - offset,
            batch.targets[ids],
            torch.full((len(batch.targets[ids]),), 2 / len(batch.targets)),
        )
        pieces.append(objective(model, part, 0, 3))
    split = torch.stack(pieces).mean()
    torch.testing.assert_close(split, full)
    torch.testing.assert_close(torch.autograd.grad(split, params), expected, atol=2e-6, rtol=1e-5)


def test_future_tokens_do_not_enter_auxiliary_hidden_state():
    model = decoder()
    objective = PretrainObjective(model)
    observed = []
    model.mtp_head.register_forward_pre_hook(lambda _, args: observed.append(args[0].detach()))
    for middle, last in [(5, 6), (7, 8)]:
        batch = Batch(torch.tensor([[20, middle]]), torch.arange(2), torch.tensor([middle, last]))
        objective(model, batch)
    torch.testing.assert_close(observed[0], observed[1])


@pytest.mark.parametrize(
    "inputs,labels",
    [
        ([20], [21]),
        ([20, 22], [4, 5]),
        ([21, 6], [6, 7]),
        ([20, 4], [21, 7]),
        ([20, 4], [4, 20]),
        ([20, 4], [4, 22]),
        ([20, 4], [4, -100]),
        ([20, 4], [-100, 5]),
        ([20, 4], [-100, -100]),
    ],
)
def test_no_valid_second_target_is_exactly_main_loss(inputs, labels):
    model = decoder()
    objective = PretrainObjective(model)
    batch = Batch(torch.tensor([inputs]), torch.arange(len(labels)), torch.tensor(labels))
    logits = model(batch.inputs)[0]
    count = max(1, len(labels) - labels.count(-100))
    expected = F.cross_entropy(logits, batch.targets, reduction="sum") / count
    torch.testing.assert_close(objective(model, batch), expected)


def test_trainer_owns_auxiliary_parameters_and_validates_only_primary_nll(batch):
    model = decoder()
    objective = PretrainObjective(model)
    config = TrainConfig(3, 1, 1, label_smoothing=0, loss_chunk_size=3)
    trainer = Trainer(model, config, 1, loss_fn=objective)
    assert set(model.mtp_head.parameters()) <= set(trainer.optimizer.param_groups[0]["params"])
    assert trainer.evaluate([batch]) == pytest.approx(language_model_loss(model, batch).item(), abs=1e-6)
    checkpoint = model.state_dict()
    resumed = decoder()
    PretrainObjective(resumed)
    resumed.load_state_dict(checkpoint, strict=True)
    decoder().load_state_dict({k: v for k, v in checkpoint.items() if not k.startswith("mtp_head.")})


def test_disabled_objective_and_invalid_configuration(batch):
    model = decoder()
    for bad in (float("inf"), float("nan"), -0.1):
        with pytest.raises(ValueError, match="mtp_weight"):
            PretrainObjective(model, mtp_weight=bad)
    plain = PretrainObjective(model, mtp_weight=0)
    assert not hasattr(model, "mtp_head")
    torch.testing.assert_close(plain(model, batch), language_model_loss(model, batch))
    with pytest.raises(ValueError, match="smoothing"):
        plain(model, batch, 0.1, 0)
