"""Pair scores are local. Only dev calibration sees groups of candidates."""

from dataclasses import asdict

import numpy as np
import pytest

from manuka.v4.ranking import RankingConfig, calibrate, character_table, combine


PAIRS = [
    ((1, 6, 7, 2), (6, 6, 3)),
    ((1, 6, 7, 2), (8, 3)),
    ((1, 6, 7, 2), (9, 3)),
    ((1, 6, 7, 2), (10, 3)),
]


def test_defaults_match_v3_and_scores_follow_the_pair():
    forward = np.array([-3.0, 1.0, 0.25, 2.0])
    reverse = np.array([1.0, 0.5, 0.0, -1.0])
    similarity = np.array([10, 5, -6, 2], dtype=np.float32)
    expected = forward + 0.5 * reverse + 0.25 * similarity
    np.testing.assert_array_equal(combine(RankingConfig(), forward, reverse, similarity, PAIRS), expected)

    config = RankingConfig(lexical=3.0)
    assert RankingConfig(**asdict(config)) == config
    expected[0] += 2  # Distinct content sets {6, 7} and {6} have Dice overlap 2/3.
    indices = [2, 0, 1, 3, 0]
    result = combine(
        config, forward[indices], reverse[indices], similarity[indices], [PAIRS[i] for i in indices]
    )
    np.testing.assert_allclose(result, expected[indices])
    empty = np.zeros(1)
    assert combine(config, empty, empty, empty, [((1, 2), (3,))])[0] == 0


def dev(reverse, *, forward=None, similarity=None, pairs=None):
    zeros = np.zeros(len(reverse))
    scores = {
        "forward": zeros if forward is None else np.asarray(forward, dtype=float),
        "reverse": np.asarray(reverse, dtype=float),
        "similarity": zeros if similarity is None else np.asarray(similarity, dtype=float),
    }
    return scores, pairs if pairs is not None else [PAIRS[1]] * len(reverse)


def test_constant_features_retain_defaults_even_for_extreme_logits():
    tied = dev([42] * 8, forward=[1e4] * 4 + [-1e4] * 4)
    assert calibrate(tied, tied) == RankingConfig()


def test_calibration_uses_both_directions_with_equal_weight():
    many = dev([4, 0] * 20)
    few = dev([0, 4])
    assert calibrate(many, many, choices=2) == RankingConfig()
    balanced = calibrate(many, few, choices=2)
    assert balanced.reverse == 0
    assert calibrate(few, many, choices=2) == balanced


def test_calibration_prefers_three_correct_choices_over_one_confident_win():
    data = dev([6, 0, -0.2, 0, -0.2, 0], forward=[-2.9, 0, 0.15, 0, 0.15, 0])
    config = calibrate(data, data, choices=2)
    assert config == RankingConfig()
    scores, pairs = data
    result = combine(config, **scores, pairs=pairs)
    assert (result[::2] > result[1::2]).all()


def test_reference_first_ties_count_less_than_two_of_three_correct():
    # The default ties every pair. Choosing the first maximum would report 100%.
    data = dev([1, 0, 1, 0, -1, 0], forward=[-0.5, 0, -0.5, 0, 0.5, 0])
    assert calibrate(data, data, choices=2).reverse == 0.75


def test_calibration_can_match_hangul_across_token_boundaries():
    class Tokenizer:
        pieces = ["<pad>", "<s>", "<sep>", "</s>", "▁한국!", "한", "국국", "ABC!", "▁한글", "123"]

        def get_piece_size(self):
            return len(self.pieces)

        def id_to_piece(self, index):
            return self.pieces[index]

    table = character_table(Tokenizer())
    assert table[4:] == ("한국", "한", "국국", "", "한글", "")
    pairs = [((1, 4, 2), a) for a in ((5, 6, 3), (7, 3), (8, 3), (9, 3))]
    data = dev([0] * 4, pairs=pairs)
    assert calibrate(data, data) == RankingConfig()
    config = calibrate(data, data, character_table=table)
    assert config == RankingConfig(character=1.0)
    result = combine(config, **data[0], pairs=pairs, character_table=table)
    np.testing.assert_array_equal(result, [1, 0, 0.5, 0])
    with pytest.raises(ValueError, match="character table"):
        combine(config, **data[0], pairs=pairs)


def test_calibration_can_recover_useful_lexical_and_similarity_signals():
    answers = dev([0, 1, 1, 1], forward=[0, 1, 1, 1], pairs=PAIRS)
    prompts = dev([0, 1, 1, 1], forward=[0, 1, 1, 1], similarity=[2, 0, 0, 0])
    config = calibrate(answers, prompts)
    assert config.lexical > 0 and config.similarity > RankingConfig().similarity
    for scores, pairs in (answers, prompts):
        baseline = combine(RankingConfig(), **scores, pairs=pairs)
        assert baseline[0] < max(baseline[1:])
        result = combine(config, **scores, pairs=pairs)
        assert result[0] > max(result[1:])


def test_invalid_calibration_inputs_are_rejected():
    valid = dev([1] * 4)
    with pytest.raises(ValueError, match="two choices"):
        calibrate(valid, valid, choices=1)
    with pytest.raises(ValueError, match="complete"):
        calibrate(valid, dev([1, 2, 3]))
    with pytest.raises(ValueError, match="per pair"):
        calibrate(dev([1] * 4, forward=[2]), valid)
    with pytest.raises(ValueError, match="finite"):
        calibrate(valid, dev([np.nan] * 4))
    for weight in (np.nan, np.inf, -1):
        with pytest.raises(ValueError, match="nonnegative"):
            RankingConfig(lexical=weight)
