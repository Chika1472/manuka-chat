"""Scoring parity, role boundaries and batching checks for Manuka v4."""

from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.model import GPTScratch
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v3.scoring import score_pairs as previous_score_pairs
from manuka.v4.memory import TokenMemory
from manuka.v4.model import ManukaV4
from manuka.v4.ranking import RankingConfig, character_table
from manuka.v4.scoring import score_pairs

SPECIAL = {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4}
TINY = ModelConfig(32, 16, 2, 4, 2, max_len=32, dropout=0)
MATCHING = MatchingConfig(layer=1, dimension=8, scale=7.0)
PAIRS = [
    ((1, 5, 2), (6, 3)),
    ((1, 5, 2), (7, 8, 3)),
    ((1, 6, 2), (5, 3)),
    ((1, 5, 2), (6, 3)),
]


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        net = ManukaV4(TINY, MATCHING, specials=SPECIAL).eval()
        with torch.no_grad():
            net.roles.normal_(std=0.2)
        return net


def mixed_logits(hidden, logits):
    return logits.roll(1, dims=1)


class StatsOnly:
    def __init__(self):
        self.gold = []

    def stats(self, hidden, logits, gold):
        self.gold.extend(gold.tolist())
        mixed = mixed_logits(hidden, logits)
        return F.cross_entropy(mixed, gold, reduction="none"), mixed.argmax(1).eq(gold)


@pytest.mark.parametrize("batch_size", [1, 4, 64])
@pytest.mark.parametrize("rank", [False, True])
def test_unique_rows_preserve_v3_scores_and_memory_direction(model, rank, batch_size):
    reference = previous_score_pairs(model, PAIRS, SPECIAL, rank=rank, memory=mixed_logits)
    memory = StatsOnly()
    actual = score_pairs(model, PAIRS, SPECIAL, batch_size=batch_size, rank=rank, memory=memory)
    assert actual.keys() == reference.keys() | ({"forward"} if rank else set())
    for key, expected in reference.items():
        np.testing.assert_allclose(actual[key], expected, atol=2e-5)
        assert actual[key][0] == actual[key][-1]
    if rank:
        np.testing.assert_allclose(actual["forward"], actual["pmi"] * np.sqrt(actual["tokens"]))
    # Three distinct pairs, plus three distinct answer priors only when ranking.
    assert Counter(memory.gold) == Counter([6, 3, 7, 8, 3, 5, 3] * (2 if rank else 1))


def test_mixed_batch_spans_logit_chunks_without_retrieving_for_reversals(model):
    pairs = [((1, 5 + i // 10, 5 + i % 10, 2), (16,) * 27 + (3,)) for i in range(40)]
    memory = StatsOnly()
    actual = score_pairs(model, pairs, SPECIAL, batch_size=128, memory=memory)
    reference = previous_score_pairs(model, pairs, SPECIAL, batch_size=128, memory=mixed_logits)
    assert Counter(memory.gold) == {16: 41 * 27, 3: 41}
    for field in reference:
        np.testing.assert_allclose(actual[field], reference[field], atol=3e-5)


def test_memory_stats_match_calibrated_generation_logits(model):
    memory = TokenMemory(
        torch.zeros(16),
        torch.eye(16, 3),
        torch.eye(3),
        torch.tensor([5, 5, 6]),
        temperature=0.8,
    )
    expected = previous_score_pairs(model, PAIRS, SPECIAL, memory=memory)
    actual = score_pairs(model, PAIRS, SPECIAL, memory=memory)
    for field in expected:
        np.testing.assert_allclose(actual[field], expected[field], atol=2e-5)


def test_length_buckets_and_nondefault_ranking_preserve_candidate_order(model, monkeypatch):
    model.ranking = RankingConfig(reverse=0.0, similarity=0.0, lexical=2.0)
    pairs = [((1, 5, 2), (5,) * 10 + (3,)), ((1, 2), (3,)), *PAIRS]
    original = model.pair_features
    shapes = []

    def record(x, positions, *, reverse_start):
        shapes.append(x.shape)
        return original(x, positions, reverse_start=reverse_start)

    monkeypatch.setattr(model, "pair_features", record)
    result = score_pairs(model, pairs, SPECIAL, batch_size=3, memory=mixed_logits)
    assert sum(n for n, _ in shapes) == 16  # 5 pairs per role and 6 additional distinct priors.
    assert [w for _, w in shapes] == sorted(w for _, w in shapes)
    assert max(w for _, w in shapes) == 13  # Final EOS is scored without decoding it.
    np.testing.assert_allclose(result["combined"] - result["forward"], [2, 0, 0, 0, 0, 0])


def test_character_ranking_matches_text_reference_without_changing_checkpoint(model):
    class Tokenizer:
        pieces = ["<pad>", "<경계>", "<경계>", "<경계>", "<unk>", "▁우산!", "등산1", "우우", "산", "?!"]

        def get_piece_size(self):
            return len(self.pieces)

        def id_to_piece(self, index):
            return self.pieces[index]

    def syllables(ids):
        text = "".join(Tokenizer.pieces[i] for i in ids)
        return {char for char in text if "가" <= char <= "힣"}

    pairs = [*PAIRS, ((1, 5, 5, 2), (7, 8, 8, 3)), ((1, 9, 2), (9, 3)), ((1, 2), (3,))]
    model.ranking = RankingConfig(character=1.75)
    with pytest.raises(ValueError, match="character table"):
        score_pairs(model, pairs, SPECIAL)
    reference = previous_score_pairs(model, pairs, SPECIAL)
    expected = reference["combined"].copy()
    for i, (q, a) in enumerate(pairs):
        left, right = syllables(q[1:-1]), syllables(a[:-1])
        if left or right:
            expected[i] += model.ranking.character * 2 * len(left & right) / (len(left) + len(right))

    checkpoint_keys = model.state_dict().keys()
    model.character_table = character_table(Tokenizer())
    assert model.state_dict().keys() == checkpoint_keys
    assert "character_table" not in model.state_dict()
    for packed in (False, True):
        if packed:
            model.enable_fast_inference()
        scores = score_pairs(model, pairs, SPECIAL, batch_size=3)
        np.testing.assert_allclose(scores["combined"], expected, atol=2e-5)
        np.testing.assert_allclose(scores["loss"], reference["loss"], atol=2e-5)


@pytest.mark.parametrize("v3", [True, False])
def test_previous_models_keep_their_original_fields_and_values(v3):
    net = ManukaV3(TINY, MATCHING, specials=SPECIAL) if v3 else GPTScratch(**asdict(TINY))
    net.eval()
    expected = previous_score_pairs(net, PAIRS, SPECIAL, batch_size=3)
    actual = score_pairs(net, PAIRS, SPECIAL, batch_size=3)
    assert actual.keys() == expected.keys()
    for field in expected:
        np.testing.assert_array_equal(actual[field], expected[field])


def test_reject_invalid_inputs_and_training_mode(model):
    with pytest.raises(ValueError, match="batch size"):
        score_pairs(model, PAIRS, SPECIAL, batch_size=0)
    with pytest.raises(ValueError, match="prefix and a response"):
        score_pairs(model, [((1, 2), ())], SPECIAL)
    with pytest.raises(ValueError, match="context"):
        score_pairs(model, [((1, 2), (7,) * 30 + (3,))], SPECIAL)
    with pytest.raises(ValueError, match="eval"):
        score_pairs(model.train(), PAIRS, SPECIAL)
