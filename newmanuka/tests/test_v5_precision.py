"""Mixed-precision gradients through shared decoder blocks and the language head."""

import pytest
import torch
from torch.utils.data import DataLoader

from manuka.config import ModelConfig, TrainConfig
from manuka.data import Batch
from manuka.engine import Trainer
from manuka.v3.model import MatchingConfig
from manuka.v4.batching import BidirectionalBatch
from manuka.v4.sft_objective import SFTObjective
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5
from manuka.v5.parameters import configure_training
from manuka.v5.preference import PreferenceObjective
from manuka.v5.preferences import Preference

SPECIALS = {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4}


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _model(dropout=0):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(718)
        net = ManukaV5(
            ModelConfig(32, 32, 4, 4, 2, max_len=16, dropout=dropout),
            MatchingConfig(layer=1, dimension=8),
            specials=SPECIALS,
            prompt_rank=8,
            loop=LoopConfig(2, 3, passes=3),
        )
        net.loop_gates[0].fill_(0.3)
        net.loop_gates[1].fill_(-0.1)
        net.prompt_attention.out.weight.normal_(std=0.03)
        net.roles.normal_(std=0.1)
    return net


def _loss(net, stage, chunk):
    if stage == "preference":
        pairs = [Preference((5, 6), (7,), (8, 9)), Preference((10,), (11, 12), (13,))]
        return PreferenceObjective(chunk_size=chunk)(net, pairs, SPECIALS)
    batch = BidirectionalBatch(
        Batch(torch.tensor([[1, 5, 6, 2, 7]]), torch.tensor([3, 4]), torch.tensor([7, 3])),
        Batch(torch.tensor([[1, 7, 2, 5, 6]]), torch.tensor([2, 3, 4]), torch.tensor([5, 6, 3])),
    )
    return SFTObjective()(net, batch.to(net.roles.device), smoothing=0, chunk_size=chunk)


def _backward(net, stage, dtype, *, checkpoint=False, chunk=0):
    net.zero_grad(set_to_none=True)
    net.gradient_checkpointing = checkpoint
    calls = []
    # A disabled autocast or a skipped repeat should fail even if both losses agree.
    handle = net.blocks[1].attn.q_proj.register_forward_hook(
        lambda module, inputs, output: calls.append(output.dtype)
    )
    try:
        with torch.autocast(net.roles.device.type, dtype=dtype, enabled=dtype != torch.float32):
            loss = _loss(net, stage, chunk)
    finally:
        handle.remove()
    assert calls == [dtype] * net.loop_config.passes
    assert loss.dtype == torch.float32 and loss.isfinite()
    # Backward happens outside autocast. Scale first to exercise CUDA FP16 derivatives.
    scale = 1024 if dtype == torch.float16 else 1
    (loss * scale).backward()
    grads = {}
    for name, param in net.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, name
            grads[name] = param.grad.detach() / scale
        else:
            assert param.grad is None, name
    assert (grads["loop_gates"].norm(dim=1) > 0).all()
    all_grads = torch.cat([g.flatten() for g in grads.values()])
    assert all_grads.isfinite().all()
    return loss.detach(), grads["loop_gates"], all_grads


@pytest.mark.parametrize("mode", ["tail", "full"])
@pytest.mark.parametrize("stage", ["sft", "preference"])
@pytest.mark.parametrize(
    "device,dtype",
    [("cpu", torch.bfloat16), ("cuda", torch.bfloat16), ("cuda", torch.float16)],
    ids=["cpu-bf16", "cuda-bf16", "cuda-fp16"],
)
def test_checkpointed_amp_matches_dense_training(device, dtype, stage, mode):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA BF16 unavailable")
    net = _model().to(device).train()
    configure_training(net, mode=mode)
    reference = _backward(net, stage, torch.float32)
    dense = _backward(net, stage, dtype)
    actual = _backward(net, stage, dtype, checkpoint=True, chunk=2)
    torch.testing.assert_close(actual[0], dense[0], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(actual[0], reference[0], atol=0.005, rtol=0.001)
    for got, amp, fp32 in zip(actual[1:], dense[1:], reference[1:], strict=True):
        # Reductions mix tiny and large derivatives. Bound relative L2 error for
        # the gates separately so tied embedding gradients cannot dominate it.
        assert (got - amp).norm() <= (0.02 if dtype == torch.bfloat16 else 0.005) * amp.norm()
        assert (got - fp32).norm() <= (0.05 if dtype == torch.bfloat16 else 0.01) * fp32.norm()


def test_checkpointed_dropout_replays_each_shared_block_without_advancing_rng():
    net = _model(dropout=0.2).train()
    configure_training(net, mode="tail")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(27)
        start = torch.get_rng_state()
        eager = _backward(net, "sft", torch.bfloat16, chunk=2)
        after = torch.get_rng_state()
        torch.set_rng_state(start)
        replay = _backward(net, "sft", torch.bfloat16, checkpoint=True, chunk=2)
        assert not torch.equal(start, after)
        assert torch.equal(after, torch.get_rng_state())
    torch.testing.assert_close(replay, eager)


@pytest.mark.skipif(not hasattr(torch.amp, "GradScaler"), reason="CPU GradScaler unavailable")
def test_sft_overflow_skips_the_update_and_resumes_at_the_lower_scale(tmp_path):
    # Inject an overflow to exercise the FP16 scaler protocol on a CPU runner.
    config = TrainConfig(batch_size=1, accum=1, epochs=2, label_smoothing=0, loss_chunk_size=1)
    batch = Batch(torch.tensor([[1, 5, 2, 6]]), torch.tensor([2, 3]), torch.tensor([6, 3]))
    loader = DataLoader([batch], shuffle=True, generator=torch.Generator(), collate_fn=lambda group: group)

    def new_trainer():
        net = ManukaV5(
            ModelConfig(16, 8, 2, 2, 1, max_len=8, dropout=0),
            MatchingConfig(layer=1, dimension=4),
            specials=SPECIALS,
            gradient_checkpointing=True,
        )
        groups = configure_training(net, mode="gates")
        trainer = Trainer(net, config, 1, parameter_groups=groups, loss_fn=SFTObjective())
        trainer.scaler = torch.amp.GradScaler("cpu", init_scale=1024)
        return trainer

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(97)
        trainer = new_trainer()
        hook = trainer.model.loop_gates.register_hook(lambda g: torch.full_like(g, torch.inf))
        trainer.train_epoch(loader)
        hook.remove()
        assert trainer.scaler.get_scale() == 512
        assert trainer.scheduler.last_epoch == 0
        assert not trainer.optimizer.state and not trainer.model.loop_gates.count_nonzero()
        trainer.epoch += 1
        trainer.save_checkpoint(tmp_path / "overflow.pt")
        resumed = new_trainer()
        resumed.resume(tmp_path / "overflow.pt")
        assert resumed.epoch == 1 and resumed.scaler.get_scale() == 512
        resumed.train_epoch(loader)
        assert resumed.scheduler.last_epoch == 1
        assert resumed.model.loop_gates.isfinite().all() and resumed.model.loop_gates.count_nonzero()
