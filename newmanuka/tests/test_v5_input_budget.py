"""Long v5 prompts should lose one token at a time as the context fills up."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from manuka.config import ModelConfig
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v4.model import ManukaV4
from manuka.v5.model import ManukaV5

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit-dashboard"))
from manuka_inference import ManukaGenerator  # noqa: E402


def _generator(kind=ManukaV5):
    # A one-character codec gives exact lengths while exercising the real decoder.
    alphabet = "가나다라마바사아자차카타파하"
    specials = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
    gen = ManukaGenerator.__new__(ManukaGenerator)
    gen.cfg = {"special_tokens": specials}
    for key, value in specials.items():
        setattr(gen, key.lower(), value)
    gen.device = torch.device("cpu")
    gen.max_len = 12
    gen.response = gen.memory = None
    gen.encode_text = lambda text: [alphabet.index(c) + 5 for c in text]
    gen.decode_text = lambda ids: "".join(alphabet[i - 5] for i in ids if i >= 5)
    # Disable early EOS so the generated token count measures the allocated budget.
    gen.generation_defaults = dict(max_new_tokens=7, min_new_tokens=12, eos_requires_sentence_end=False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        gen.model = kind(
            ModelConfig(len(alphabet) + 5, 16, 2, 4, 2, max_len=gen.max_len, dropout=0),
            MatchingConfig(layer=1, dimension=8),
            specials=specials,
        ).eval()
    return gen


@pytest.mark.parametrize(
    "ctx,limit,prompt,kept,generated",
    [
        (10, 7, "가나다라마바", 6, 2),
        (10, 7, "가나다라마바사", 7, 1),
        (10, 7, "가나다라마바사아", 7, 1),
        (10, 2, "가나다", 3, 2),
        (4, 20, "가나다", 1, 1),
        (100, 20, "가나다라마바사아자차카타파하", 9, 1),
    ],
)
def test_v5_keeps_the_longest_fitting_suffix(ctx, limit, prompt, kept, generated):
    gen = _generator()
    seen = []
    gen.model.tok_emb.register_forward_pre_hook(lambda _, args: seen.append(args[0].tolist()))
    result = gen.generate_reply(prompt, max_ctx=ctx, max_new_tokens=limit, candidate_count=1, seed=7)
    assert seen[0] == [[gen.bos, *gen.encode_text(prompt[-kept:]), gen.sep]]
    assert (result.prompt_token_count, result.token_count) == (kept, generated)


def test_v5_single_remaining_slot_allows_decoding_but_not_a_ranked_reply():
    gen = _generator()

    def reply(ids, *, max_new_tokens, seed):
        # A curated token needs an additional slot for scoring its EOS.
        return [5] if max_new_tokens >= 1 else None

    gen.response = SimpleNamespace(reply=reply)
    opts = dict(max_ctx=10, candidate_count=2, seed=7)
    short = gen.generate_reply("가나다라마바", **opts)
    long = gen.generate_reply("가나다라마바사", **opts)
    assert (short.source, short.prompt_token_count, short.token_count) == ("dialogue", 6, 1)
    assert (long.source, long.prompt_token_count, long.token_count) == ("decoder", 7, 1)


@pytest.mark.parametrize("kind", [ManukaV3, ManukaV4])
def test_previous_decoders_keep_their_long_prompt_policy(kind):
    gen = _generator(kind)
    result = gen.generate_reply("가나다라마바사", max_ctx=10, max_new_tokens=7, seed=7)
    assert (result.prompt_token_count, result.token_count) == (1, 7)
