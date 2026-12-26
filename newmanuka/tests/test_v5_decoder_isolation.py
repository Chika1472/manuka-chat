"""Cross-check serving, null-prompt scores and retrieval with a cold CPU decoder."""

import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from manuka.artifacts import save_json
from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v4.memory import TokenMemory
from manuka.v4.scoring import score_pairs
from manuka.v5.model import ManukaV5
from manuka.v5.response import ResponseHead

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit-dashboard"))
import manuka_inference as dashboard  # noqa: E402

SPECIAL = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
PIECES = ("<pad>", "<s>", "<sep>", "</s>", "<unk>", *"산강바람달별빛이에요.")
PROMPTS = ("산바람", "강바람")
ANSWERS = ("달빛이에요.", "별이요.")


def _ids(text, **_):
    return [PIECES.index(char) for char in text]


@pytest.fixture(params=[(0, False), (8, False), (8, True)], ids=["base", "reader", "centered"])
def serving(tmp_path, monkeypatch, request):
    # Stand in for file loading only. No tokenizer fitting, trained weights or
    # training data. Keep the actual reader, cached decoder, memory and ranker.
    rank, centered = request.param
    sp = SimpleNamespace(
        encode=_ids, decode=lambda seq: "".join(PIECES[i] for i in seq),
        get_piece_size=lambda: len(PIECES), piece_to_id=PIECES.index,
        pad_id=lambda: 0, bos_id=lambda: 1, eos_id=lambda: 3, unk_id=lambda: 4,
    )
    cfg = dict(
        model_type="manuka_v5", vocab_size=len(PIECES), max_len=24, special_tokens=SPECIAL,
        tokenizer_model="toy.model", dialogue={"enabled": True},
        generation={"min_new_tokens": 1, "max_new_tokens": 8, "eos_requires_sentence_end": False},
    )
    save_json(tmp_path / "config.json", cfg)
    (tmp_path / "toy.model").write_bytes(b"synthetic")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(172)
        net = ManukaV5(
            ModelConfig(len(PIECES), 16, 4, 4, 2, max_len=24, dropout=0),
            MatchingConfig(layer=1, dimension=8), specials=SPECIAL,
            prompt_rank=4 if rank else 0, read_rank=rank, centered_read=centered,
        ).eval()
        net.loop_gates.fill_(0.45)
        net.roles.normal_(std=0.1)
        if rank:
            net.reader.out.weight.normal_(std=0.2)
            net.prompt_attention.out.weight.normal_(std=0.1)
        memory = TokenMemory(
            torch.zeros(16), torch.eye(16), F.normalize(torch.randn(4, 16), dim=1),
            torch.tensor([*_ids("달별달"), 3]), scale=3.0, weight=0.45, temperature=0.8,
        ).eval()
    bank = dict(
        enabled=True, texts=PROMPTS, jamo_weight=0.25, intermediate_layer=None,
        keys=torch.zeros(2, 24), answers=[[_ids(text)] for text in ANSWERS],
        classifier=dict(alpha=torch.eye(2), semantic_weight=0.0, min_score=0.9, min_margin=0.1),
    )
    monkeypatch.setattr(dashboard.spm, "SentencePieceProcessor", lambda **kw: sp)
    monkeypatch.setattr("manuka.v5.checkpoint.load_model", lambda *a, **kw: (deepcopy(net), cfg))
    monkeypatch.setattr("manuka.v5.memory.load_memory", lambda *a: memory)
    monkeypatch.setattr("manuka.v5.response.load_response", lambda _, m: ResponseHead(bank, m, sp, SPECIAL))
    return net, dashboard.ManukaGenerator(tmp_path, "cpu", decoder_only=True), dashboard.ManukaGenerator(
        tmp_path, "cpu"
    )


def _trace(gen, text):
    """Force two unequal-length continuations after capturing both sides of filtering."""
    raw, filtered = [], []
    original = gen._sample_batch
    replies = [(*_ids(a), gen.eos) for a in ANSWERS]

    def record(scores, *args, **kwargs):
        raw.append(scores.clone())
        return original(scores, *args, **kwargs)

    def draw(scores, *args, **kwargs):
        step = len(filtered)
        filtered.append(scores.clone())
        return [seq[min(step, len(seq) - 1)] for seq in replies]

    with (
        patch.object(gen, "_sample_batch", record),
        patch.object(dashboard, "sample_filtered", draw),
        patch.object(dashboard, "score_pairs", wraps=score_pairs) as rerank,
    ):
        result = gen.generate_reply(
            text, candidate_count=2, use_dialogue=False, seed=71, temperature=0.5,
            repetition_penalty=1.0, no_repeat_ngram_size=0,
        )
    prefix = (gen.bos, *_ids(text), gen.sep)
    pairs = [(prefix, answer) for answer in replies]
    rerank.assert_called_once_with(gen.model, pairs, SPECIAL, memory=gen.memory)
    return pairs, torch.stack(raw), torch.stack(filtered), result.text


def _oracle(model, prefix, answer, memory=None, *, reverse=False):
    """Unpacked, unpadded, uncached reference, explicitly summing duplicate memory votes."""
    x = torch.tensor([[*prefix, *answer[:-1]]])
    hidden, _, _ = model._decode(x, reverse_start=0 if reverse else None)
    h = model.ln_f(hidden[0, len(prefix) - 1 :])
    z = model.head(h)
    if memory is not None:
        q = F.normalize((h - memory.center) @ memory.projection, dim=1)
        attention = ((q @ memory.keys.T) * memory.scale).softmax(1)
        votes = attention @ F.one_hot(memory.values, len(PIECES)).float()
        z = z / memory.temperature
        z = z.softmax(1).lerp(votes, memory.weight).log() + z.logsumexp(1, keepdim=True)
    total = z.log_softmax(1)[torch.arange(len(answer)), answer].double().sum().item()
    return z, total


@pytest.mark.parametrize("with_memory", [False, True])
@torch.inference_mode()
def test_cached_generation_and_pmi_share_the_same_unfiltered_conditionals(serving, with_memory):
    net, bare, deployed = serving
    gen = deployed if with_memory else bare
    pairs, raw, filtered, answer = _trace(gen, PROMPTS[0])
    scores = score_pairs(gen.model, pairs, SPECIAL, batch_size=1, memory=gen.memory)
    assert answer == ANSWERS[(scores["combined"] + 3 * scores["likelihood"]).argmax()]
    for row, (prefix, reply) in enumerate(pairs):
        n = len(reply)
        expected, logp = _oracle(net, prefix, reply, gen.memory)
        _, prior = _oracle(net, (gen.bos, gen.sep), reply, gen.memory)
        # Reverse roles reconstruct the question and never use answer-token memory.
        question = (*prefix[1:-1], gen.eos)
        _, reverse = _oracle(net, (gen.bos, *reply[:-1], gen.sep), question, reverse=True)
        _, baseline = _oracle(net, (gen.bos, gen.sep), question, reverse=True)
        torch.testing.assert_close(raw[:n, row], expected, atol=2e-6, rtol=1e-5)
        assert scores["tokens"][row] == n
        assert scores["likelihood"][row] == pytest.approx(logp / n, abs=2e-6)
        assert scores["pmi"][row] == pytest.approx((logp - prior) / n, abs=2e-6)
        assert scores["forward"][row] == pytest.approx((logp - prior) / n**0.5, abs=4e-6)
        assert scores["reverse"][row] == pytest.approx((reverse - baseline) / len(question)**0.5, abs=4e-6)
    # Sampling masks and temperature occur after projection. The teacher-forced
    # likelihood is not a probability under the user-facing sampling policy.
    assert raw.isfinite().all() and filtered[0, :, gen.eos].isneginf().all()
    assert filtered[1, :, gen.eos].isfinite().all()
    torch.testing.assert_close(filtered[:, :, 5:], raw[:, :, 5:] * 2)


@torch.inference_mode()
def test_first_token_uses_current_question_not_a_previous_cache_or_null_prior(serving):
    _, bare, deployed = serving
    for gen in (bare, deployed):
        _, first, _, _ = _trace(gen, PROMPTS[0])
        _, second, _, _ = _trace(gen, PROMPTS[1])
        pairs, empty, _, _ = _trace(gen, "")
        _, again, _, _ = _trace(gen, PROMPTS[0])
        torch.testing.assert_close(first, again, atol=0, rtol=0)
        assert not torch.allclose(first[0], second[0])
        assert not torch.allclose(first[0], empty[0])
        scores = score_pairs(gen.model, pairs, SPECIAL, memory=gen.memory)
        assert not scores["pmi"].any() and not scores["similarity"].any()
        assert (scores["likelihood"] < 0).all()


@torch.inference_mode()
def test_native_greedy_sampling_matches_full_prefix_recomputation(serving):
    net, bare, deployed = serving
    for gen in (bare, deployed):
        # No forced continuations here. Independently apply the masks for
        # top-1 sampling to an unpacked forward pass at each generated token.
        prefix = (gen.bos, *_ids(PROMPTS[0]), gen.sep)
        expected = []
        for step in range(6):
            logits, _ = _oracle(net, prefix, (*expected, gen.eos), gen.memory)
            logits[-1, [gen.bos, gen.pad, gen.sep, gen.unk]] = -torch.inf
            if step < 2:
                logits[-1, gen.eos] = -torch.inf
            token = int(logits[-1].argmax())
            if token == gen.eos:
                break
            expected.append(token)
        result = gen.generate_reply(
            PROMPTS[0], seed=9, candidate_count=1, min_new_tokens=2, max_new_tokens=6,
            top_k=1, top_p=1.0, repetition_penalty=1.0, no_repeat_ngram_size=0,
        )
        assert result.text == gen.decode_text(expected)
        assert result.token_count == len(expected)


@torch.inference_mode()
def test_matching_greedy_answers_do_not_prove_identical_question_conditioning(serving):
    _, bare, _ = serving
    for context in (5, 6):
        with patch.object(bare, "_sample_batch", wraps=bare._sample_batch) as sample:
            answers = [
                bare.generate_reply(
                    q, max_ctx=context, max_new_tokens=1, candidate_count=1, top_k=1, seed=9
                ).text
                for q in PROMPTS
            ]
        first, second = (call.args[0] for call in sample.call_args_list)
        # Only the context of five clips the distinct first character.
        assert torch.equal(first, second) == (context == 5)
        assert answers[0] and answers[0] == answers[1]


@torch.inference_mode()
def test_bank_bypasses_token_memory_but_disabling_the_bank_does_not(serving):
    _, bare, deployed = serving
    assert bare.memory is bare.response is None
    with patch.object(deployed.memory, "forward", wraps=deployed.memory.forward) as project:
        for question, answer in zip(PROMPTS, ANSWERS, strict=True):
            result = deployed.generate_reply(question, candidate_count=2, seed=3)
            assert (result.source, result.text) == ("dialogue", answer)
        project.assert_not_called()
        with patch.object(deployed.response, "reply", side_effect=AssertionError("unexpected bank lookup")):
            for count, enabled in ((1, True), (2, False)):
                project.reset_mock()
                result = deployed.generate_reply(
                    PROMPTS[0], candidate_count=count, use_dialogue=enabled, seed=3
                )
                assert result.source == "decoder"
                assert project.called
