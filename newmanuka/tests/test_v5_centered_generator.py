"""Cold-test the dashboard's cached centered reader against an unpacked full prefix."""

import sys
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
import sentencepiece as spm
import torch

from manuka.artifacts import save_json
from manuka.config import ModelConfig
from manuka.corpus import special_tokens
from manuka.v3.model import MatchingConfig
from manuka.v3.prepare import sha256
from manuka.v4.model import AdapterConfig
from manuka.v5.centered import CenteredReader
from manuka.v5.checkpoint import export_model
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5
from manuka.v5.reading import ReadCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit-dashboard"))
from manuka_inference import ManukaGenerator, score_pairs  # noqa: E402


@pytest.fixture(scope="module", params=[(4, 0), (2, 8)], ids=["mha", "gqa-with-prompt"])
def deployment(tmp_path_factory, request):
    # A fixed character inventory lets the real tokenizer produce empty, singleton
    # and multi-token questions. No model weights or dialogue corpus are needed.
    base = tmp_path_factory.mktemp("centered_generator")
    chars = BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["가나다라마바사아 자차카타파하.?!"]),
        model_writer=chars,
        model_type="char",
        vocab_size=64,
        hard_vocab_limit=False,
        normalization_rule_name="identity",
        add_dummy_prefix=False,
        num_threads=1,
        pad_id=0,
        bos_id=1,
        control_symbols=["<sep>"],
        eos_id=3,
        unk_id=4,
        minloglevel=1,
    )
    sp = spm.SentencePieceProcessor(model_proto=chars.getvalue())
    path = base / "char.model"
    path.write_bytes(chars.getvalue())
    kv_heads, prompt_rank = request.param
    arch = ModelConfig(sp.get_piece_size(), 32, 4, 4, kv_heads, max_len=32, dropout=0)
    cfg = {
        **asdict(arch),
        "model_type": "manuka_v4",
        "tokenizer_model": path.name,
        "special_tokens": special_tokens(sp),
    }
    save_json(base / "config.json", cfg)
    save_json(
        base / "manifest.json",
        {"tokenizer_sha256": sha256(path), "max_len": arch.max_len},
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(340)
        reference = ManukaV5(
            arch,
            MatchingConfig(layer=1, dimension=8),
            AdapterConfig(rank=4),
            specials=cfg["special_tokens"],
            loop=LoopConfig(2, 3, 3),
            prompt_rank=prompt_rank,
            centered_read=True,
            read_rank=16,
        ).eval()
        # All new branches are neutral at initialization. Exercise active reads.
        reference.loop_gates.uniform_(-0.7, 0.7)
        reference.roles.normal_(std=0.1)
        reference.reader.out.weight.normal_(std=0.25)
        if prompt_rank:
            reference.prompt_attention.out.weight.normal_(std=0.1)
        output = base / "export"
        export_model(reference, cfg, base, output, training={"pilot": True})
        gen = ManukaGenerator(output, device="cpu", decoder_only=True)
    assert isinstance(gen.model.reader, CenteredReader) and gen.model.read_rank == 16
    assert gen.memory is gen.response is None
    return gen, reference


def _trace(gen, prompt, count, seed, *, steps=5):
    """Observe the real sampler before masking, penalties, temperature and truncation."""
    sample = gen._sample_batch
    logits, tokens, caches = [], [], []

    def observe(scores, histories, allow_stop, generators, **options):
        logits.append(scores.clone())
        drawn = sample(scores, histories, allow_stop, generators, **options)
        tokens.append(drawn)
        return drawn

    def record_read(module, args, output):
        query, _, _, _, past = args
        if past is not None:
            caches.append(past)
            # A disabled reader would also pass a cached/full equivalence test.
            # In these fixtures only the empty question should leave every
            # answer query unchanged. A singleton must keep its original value.
            assert torch.equal(query, output[0]) == (not prompt)

    with (
        gen.model.reader.register_forward_hook(record_read),
        patch.object(gen, "_sample_batch", observe),
    ):
        result = gen.generate_reply(
            prompt,
            candidate_count=count,
            seed=seed,
            min_new_tokens=steps,
            max_new_tokens=steps,
            top_k=9,
            top_p=0.84,
            temperature=0.71,
            repetition_penalty=1.4,
            no_repeat_ngram_size=2,
        )
    assert result.source == "decoder" and len(tokens) == steps
    return torch.stack(logits, dim=1), torch.tensor(tokens).T, caches


@pytest.mark.parametrize("prompt", ["", "가", "가나다 라마"])
@torch.inference_mode()
def test_prefilter_logits_match_each_unpacked_prefix(deployment, prompt):
    gen, reference = deployment
    actual, tokens, caches = _trace(gen, prompt, 3, 69)
    prefix = [gen.bos, *gen.encode_text(prompt), gen.sep]
    batch = torch.tensor([prefix] * len(tokens))
    for step in range(tokens.size(1)):
        full = torch.cat((batch, tokens[:, :step]), dim=1)
        expected = reference(full)[:, -1]
        torch.testing.assert_close(actual[:, step], expected, atol=1e-6, rtol=1e-5)

    assert len(caches) == tokens.size(1) - 1
    for step, cache in enumerate(caches):
        assert isinstance(cache, ReadCache)
        assert len(cache.layers) == reference.effective_depth
        assert cache.responding.all()
        valid = [False] + [True] * (len(prefix) - 2) + [False] * (1 + step)
        assert cache.valid.tolist() == [valid] * len(tokens)
    assert caches[0].keys.stride(0) == caches[0].values.stride(0) == 0


@torch.inference_mode()
def test_branch_streams_match_independent_seeded_calls(deployment):
    gen, _ = deployment
    prompt, count, seed = "사아자차", 4, 2**64 - 2
    logits, tokens, _ = _trace(gen, prompt, count, seed)
    assert len(tokens.unique(dim=0)) > 1
    for row in range(count):
        single, draws, _ = _trace(gen, prompt, 1, (seed + row) % 2**64)
        torch.testing.assert_close(single[0], logits[row], atol=1e-6, rtol=1e-5)
        assert torch.equal(draws[0], tokens[row])
    repeated, draws, _ = _trace(gen, prompt, count, seed)
    assert torch.equal(repeated, logits) and torch.equal(draws, tokens)


@torch.inference_mode()
def test_one_completed_candidate_does_not_change_live_logits(deployment):
    gen, reference = deployment
    prompt = "바자카파"
    prefix = [gen.bos, *gen.encode_text(prompt), gen.sep]
    a, b, c, end = gen.encode_text("가나마다")
    # Force different stopping times. The generator keeps feeding EOS to finished
    # rows while the remaining candidates continue on the expanded prompt cache.
    script = [
        [a, b, c],
        [end, a, b],
        [gen.eos, end, a],
        [a, gen.eos, end],
        [b, c, gen.eos],
    ]
    checks = []
    nll = torch.zeros(3, dtype=torch.float64)

    def step(scores, histories, *args, **kwargs):
        drawn = script[len(checks)]
        for row, history in enumerate(histories):
            # Frozen histories omit the extra EOS inputs sent to inactive rows.
            padding = [gen.eos] * (len(checks) - len(history))
            full = torch.tensor([[*prefix, *history, *padding]])
            expected = reference(full)[0, -1]
            torch.testing.assert_close(scores[row], expected, atol=1e-6, rtol=1e-5)
            if gen.eos not in history:
                nll[row] -= scores[row].double().log_softmax(-1)[drawn[row]]
        checks.append([len(ids) for ids in histories])
        return drawn

    def rank(*args, **kwargs):
        # The real reranker runs a second pass including reverse and prior rows.
        # It should recover each branch's forward NLL up to its first EOS.
        scores = score_pairs(*args, **kwargs)
        torch.testing.assert_close(
            torch.as_tensor(scores["loss"]), nll, atol=2e-6, rtol=1e-6
        )
        return scores

    with (
        patch.object(gen, "_sample_batch", step),
        patch("manuka_inference.score_pairs", side_effect=rank) as rerank,
    ):
        gen.generate_reply(
            prompt,
            candidate_count=3,
            seed=13,
            min_new_tokens=1,
            eos_requires_sentence_end=False,
        )
    assert checks == [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [3, 4, 4]]
    rerank.assert_called_once()
