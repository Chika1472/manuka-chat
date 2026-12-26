"""Check reader-specific optimizer groups and one tiny CPU update per stage."""

import pytest
import torch

from manuka.config import ModelConfig, TrainConfig
from manuka.v3.model import MatchingConfig
from manuka.v4.sft_data import _pair, _write
from manuka.v5.alignment import run_preference
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5
from manuka.v5.parameters import configure_training
from manuka.v5.preference import PreferenceObjective
from manuka.v5.preferences import Preference
from manuka.v5.sft import run_sft

SPECIALS = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _model(*, rank=8, passes=2, prompt_rank=0):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        return ManukaV5(
            ModelConfig(32, 16, 3, 4, 2, max_len=16, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
            loop=LoopConfig(2, 2, passes),
            read_rank=rank,
            prompt_rank=prompt_rank,
        )


def test_read_requires_reader_and_leaves_existing_groups_intact_on_error():
    model = _model(rank=0)
    original = configure_training(model)
    before = [p for p in model.parameters() if p.requires_grad]
    with pytest.raises(ValueError, match="read_rank"):
        configure_training(model, mode="read")
    assert [p for p in model.parameters() if p.requires_grad] == before
    assert configure_training(model) == original
    assert [group["lr"] for group in original] == [5e-6, 1e-3]


@pytest.mark.parametrize("mode", ["gates", "read", "tail", "full"])
def test_reader_groups_are_disjoint_and_use_high_lr_with_matrix_decay(mode):
    model = _model()
    model.loop_gates.grad = torch.ones_like(model.loop_gates)
    groups = configure_training(model, mode=mode, lr=5e-6, gate_lr=0.001)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.02)
    lookup = {p: group for group in optimizer.param_groups for p in group["params"]}
    assert len(lookup) == sum(len(group["params"]) for group in groups)
    assert model.tok_emb.weight is model.head.weight
    for name, p in model.named_parameters():
        reader = name.startswith("reader.")
        gate = name == "loop_gates"
        if mode == "gates":
            trainable = gate
        elif mode == "read":
            trainable = reader
        elif mode == "tail":
            trainable = gate or reader or name.startswith(("blocks.1.", "blocks.2.", "ln_f."))
        else:
            trainable = not name.startswith(("adapter.", "projection."))
        assert p.grad is None
        assert (p in lookup) == p.requires_grad == trainable, name
        if trainable:
            assert lookup[p]["lr"] == (0.001 if reader or gate else 5e-6)
            no_decay = gate or (reader and p.ndim < 2)
            assert lookup[p]["weight_decay"] == (0.0 if no_decay else 0.02)


@pytest.mark.parametrize("passes,prompt_rank", [(1, 4), (2, 0)])
def test_reader_updates_are_isolated_in_sft_and_preference(tmp_path, passes, prompt_rank):
    model = _model(passes=passes, prompt_rank=prompt_rank)
    reader = {name for name, _ in model.named_parameters() if name.startswith("reader.")}
    assert reader
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    for i, split in enumerate(("train", "dev", "style_dev")):
        row = _pair(SPECIALS, [5 + i, 8 + i], [11 + i, 14 + i], split)
        _write(prepared / f"{split}.jsonl.gz", [row])

    def snapshot():
        return {name: p.detach().clone() for name, p in model.named_parameters()}

    before = snapshot()
    settings = TrainConfig(
        batch_size=1, accum=1, epochs=1, label_smoothing=0, gradient_checkpointing=True, loss_chunk_size=2
    )
    result = run_sft(
        model,
        prepared,
        tmp_path / "sft",
        settings=settings,
        mode="read",
        gate_lr=0.001,
        reverse_weight=0.2,
        max_dev_drift=0.02,
    )
    assert result["history"][1]["optimizer_steps"] == 1
    # The initial model is eligible to win. Inspect the actual optimizer step.
    state = torch.load(tmp_path / "sft/last.pt", map_location="cpu", weights_only=True)
    changed = {k for k, p in before.items() if not torch.equal(p, state["model"][k])}
    # A zero-initialized output cannot change from weight decay alone.
    assert "reader.out.weight" in changed and changed <= reader
    assert all(torch.isfinite(state["model"][k]).all() for k in reader)
    assert [g["weight_decay"] for g in state["optimizer"]["param_groups"]] == [settings.weight_decay, 0.0]

    before = snapshot()
    scores = iter((2.0, 1.0))
    result = run_preference(
        model,
        [Preference((5, 8), (11, 14), (17, 20))],
        SPECIALS,
        tmp_path / "pref",
        objective=PreferenceObjective(chunk_size=2),
        mode="read",
        lr=1e-6,
        gate_lr=0.001,
        epochs=1,
        batch_size=1,
        seed=42,
        validate=lambda _: next(scores),
    )
    assert result["selected"]["optimizer_steps"] == 1
    state = torch.load(tmp_path / "pref/last.pt", map_location="cpu", weights_only=True)
    assert state["current"].keys() == reader
    changed = {k for k, p in before.items() if not torch.equal(p, model.get_parameter(k))}
    assert "reader.out.weight" in changed and changed <= reader
    assert all(g["lr"] == 0.001 and g["weight_decay"] == 0 for g in state["optimizer"]["param_groups"])
    assert all(torch.isfinite(p).all() for p in model.reader.parameters())
