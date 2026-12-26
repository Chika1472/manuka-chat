"""Synthetic CUDA checks for v4 prompt attention during decoding and SFT."""

import copy
from dataclasses import asdict

import pytest
import torch

from manuka.config import ModelConfig
from manuka.data import Batch
from manuka.v3.model import MatchingConfig
from manuka.v4.batching import BidirectionalBatch
from manuka.v4.model import ManukaV4
from manuka.v4.prompt import PromptCache
from manuka.v4.sft_objective import SFTObjective

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
requires_bf16 = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="BF16 unavailable"
)
AMP_MODES = [pytest.param(False, id="fp32"), pytest.param(True, marks=requires_bf16, id="bf16")]
CFG = {
    **asdict(ModelConfig(64, 32, 2, 4, 2, max_len=16, dropout=0)),
    "model_type": "manuka_v4",
    "prompt_rank": 8,
    "matching": asdict(MatchingConfig(layer=1, dimension=8)),
    "special_tokens": {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4},
}


def model_on_cuda(checkpoint=False):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(41)
        net = ManukaV4.from_config(CFG, gradient_checkpointing=checkpoint)
        assert net.prompt_rank == 8 and net.prompt_attention.out.in_features == 8
        assert not net.prompt_attention.out.weight.count_nonzero()
        net.prompt_attention.out.weight.normal_(std=0.2)
        net.roles.normal_(std=0.1)
    return net.cuda()


@pytest.mark.parametrize("amp", AMP_MODES)
@torch.inference_mode()
def test_packed_prompt_attention_only_affects_answers_with_a_valid_prefix(amp):
    net = model_on_cuda().eval()
    tokens = torch.tensor(
        [[1, 5, 6, 2, 7, 8, 3], [1, 2, 8, 9, 7, 2, 3], [1, 2, 7, 8, 3, 0, 0]], device="cuda"
    )
    mask = tokens.ne(0)
    mask[1, 1] = False  # The masked separator must not start the response.
    disabled = copy.deepcopy(net)
    disabled.prompt_attention.out.weight.zero_()
    with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
        plain = disabled(tokens, attention_mask=mask)
        expected, cache = net(tokens, attention_mask=mask, use_cache=True)
        net.enable_fast_inference()
        packed, fast_cache = net(tokens, attention_mask=mask, use_cache=True)
    assert isinstance(fast_cache, PromptCache)
    assert fast_cache.valid.nonzero().tolist() == [[0, 1], [0, 2], [1, 2], [1, 3], [1, 4]]
    torch.testing.assert_close(fast_cache.valid, cache.valid)
    torch.testing.assert_close(expected[2], plain[2])
    for row, sep in enumerate((3, 5)):
        torch.testing.assert_close(expected[row, :sep], plain[row, :sep])
        assert not torch.allclose(expected[row, sep], plain[row, sep])
    tol = 0.005 if amp else 1e-5
    torch.testing.assert_close(packed, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("amp", AMP_MODES)
@torch.inference_mode()
def test_cuda_shared_prompt_cache_branches_after_separator(amp):
    net = model_on_cuda().eval()
    prefix = torch.tensor([[1, 5, 6, 7, 2]], device="cuda")
    suffix = torch.tensor([[10, 11, 3], [20, 21, 3], [22, 2, 7]], device="cuda")
    combined = torch.cat((prefix.expand(len(suffix), -1), suffix), dim=1)
    with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
        expected = net(combined)
        net.enable_fast_inference()
        _, prompt = net(prefix[:, :3], use_cache=True)
        assert not prompt.responding.any()
        _, source = net(prefix[:, 3:], past_kv=prompt, use_cache=True)
        assert source.responding.all()
        branched = source.expand_candidates(len(suffix))
        assert branched.keys.stride(0) == branched.values.stride(0) == branched.valid.stride(0) == 0
        assert branched.keys.dtype == (torch.bfloat16 if amp else torch.float32)
        first, state = net(suffix[:, :1], past_kv=branched, use_cache=True)
        last, final = net(suffix[:, 1:], past_kv=state, use_cache=True)
    assert final.valid.sum(1).tolist() == [3, 3, 3]
    torch.testing.assert_close(final.keys[:, : prefix.size(1)], branched.keys)
    torch.testing.assert_close(final.values[:, : prefix.size(1)], branched.values)
    tol = 0.005 if amp else 1e-5
    torch.testing.assert_close(
        torch.cat((first, last), 1), expected[:, prefix.size(1) :], atol=tol, rtol=tol
    )


def sft_batch():
    forward = Batch(
        torch.tensor([[1, 5, 6, 7, 2, 9, 10, 0], [1, 11, 12, 2, 13, 0, 0, 0]]),
        torch.tensor([4, 5, 6, 11, 12]),
        torch.tensor([9, 10, 3, 13, 3]),
    )
    reverse = Batch(
        torch.tensor([[1, 9, 10, 2, 5, 6, 7, 0], [1, 13, 2, 11, 12, 0, 0, 0]]),
        torch.tensor([3, 4, 5, 6, 10, 11, 12]),
        torch.tensor([5, 6, 7, 3, 11, 12, 3]),
    )
    return BidirectionalBatch(forward, reverse).to(torch.device("cuda"))


@requires_bf16
@pytest.mark.parametrize("checkpoint", [False, True])
def test_cuda_bf16_prompt_sft_matches_unchunked_autograd(checkpoint):
    net = model_on_cuda(checkpoint).train()
    assert net.gradient_checkpointing is checkpoint
    net.roles.requires_grad_(False)
    baseline = copy.deepcopy(net)
    baseline.gradient_checkpointing = False
    batch = sft_batch()
    objective = SFTObjective(reverse_weight=0.25)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = objective(net, batch, smoothing=0, chunk_size=5)
        expected = objective(baseline, batch, smoothing=0, chunk_size=0)
    assert actual.dtype == torch.float32 and actual.isfinite()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    assert net.head.weight is net.tok_emb.weight
    assert net.roles.grad is None
    branch = net.prompt_attention
    assert all(part.norm() > 0 for part in branch.qkv.weight.grad.chunk(3))
    assert branch.out.weight.grad.norm() > 0 and branch.norm.weight.grad.norm() > 0
    for name, param in net.named_parameters():
        ref = baseline.get_parameter(name).grad
        if ref is None:
            assert param.grad is None
        else:
            assert torch.isfinite(param.grad).all(), name
            assert (param.grad - ref).norm() <= 0.02 * ref.norm(), name
