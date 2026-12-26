"""Combine pair-local evidence and calibrate a single set of weights on dev."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..v3.evaluate import accuracy

if TYPE_CHECKING:
    from ..v3.scoring import Pair

    ScoredPairs = tuple[dict[str, np.ndarray], Sequence[Pair]]


@dataclass(frozen=True)
class RankingConfig:
    """The forward score sets the unit. Defaults reproduce v3."""

    forward: ClassVar[float] = 1.0
    reverse: float = 0.5
    similarity: float = 0.25
    lexical: float = 0.0
    character: float = 0.0

    def __post_init__(self):
        for weight in (self.reverse, self.similarity, self.lexical, self.character):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Ranking weights must be finite and nonnegative")


def character_table(tokenizer) -> tuple[str, ...]:
    """Extract Hangul syllables once per tokenizer, indexed by SentencePiece ID."""
    other = re.compile("[^가-힣]")
    return tuple(other.sub("", tokenizer.id_to_piece(i)) for i in range(tokenizer.get_piece_size()))


def _agreement(pair: Pair, table: Sequence[str] | None = None) -> float:
    """Dice overlap of distinct token IDs or Hangul syllables without BOS, SEP or EOS."""
    question, answer = pair
    if table is None:
        left, right = set(question[1:-1]), set(answer[:-1])
    else:
        left = {char for token in question[1:-1] for char in table[token]}
        right = {char for token in answer[:-1] for char in table[token]}
    return 2 * len(left & right) / max(1, len(left) + len(right))


def _features(forward, reverse, similarity, pairs, *, lexical=True, character_table=None):
    if any(x.shape != (len(pairs),) for x in (forward, reverse, similarity)):
        raise ValueError("Expected one forward, reverse and similarity score per pair")
    overlap = np.fromiter(map(_agreement, pairs), dtype=float, count=len(pairs)) if lexical else 0.0
    characters = 0.0
    if character_table is not None:
        characters = np.fromiter(
            (_agreement(p, character_table) for p in pairs), dtype=float, count=len(pairs)
        )
    return forward, reverse, similarity, overlap, characters


def _weighted(config, forward, reverse, similarity, overlap, characters):
    return (
        forward
        + config.reverse * reverse
        + config.similarity * similarity
        + config.lexical * overlap
        + config.character * characters
    )


def combine(
    config: RankingConfig,
    forward: np.ndarray,
    reverse: np.ndarray,
    similarity: np.ndarray,
    pairs: Sequence[Pair],
    *,
    character_table: Sequence[str] | None = None,
) -> np.ndarray:
    """Score each pair independently of its position or other candidates."""
    if config.character and character_table is None:
        raise ValueError("Character ranking needs a tokenizer character table")
    features = _features(
        forward,
        reverse,
        similarity,
        pairs,
        lexical=config.lexical > 0,
        character_table=character_table if config.character else None,
    )
    return _weighted(config, *features)


def calibrate(
    answers: ScoredPairs,
    prompts: ScoredPairs,
    choices: int = 4,
    *,
    character_table: Sequence[str] | None = None,
) -> RankingConfig:
    """Fit weights from cached dev contrasts, with the reference first in each group."""
    if not isinstance(choices, (int, np.integer)) or choices < 2:
        raise ValueError("Calibration needs at least two choices")
    directions = []
    for scores, pairs in (answers, prompts):
        if not pairs or len(pairs) % choices:
            raise ValueError("Calibration needs complete nonempty groups of choices")
        features = _features(
            scores["forward"],
            scores["reverse"],
            scores["similarity"],
            pairs,
            character_table=character_table,
        )
        if not all(np.isfinite(x).all() for x in features):
            raise ValueError("Calibration scores must be finite")
        directions.append(features)

    def objective(config):
        # Use the evaluator's fractional credit on ties and give the weaker
        # direction more weight, regardless of example counts.
        a, p = (accuracy(_weighted(config, *features), choices).mean() for features in directions)
        balanced = 2 * a * p / (a + p) if a + p else 0.0
        # Prefer v3 on near-ties. A change of 1 reverse, 0.5 similarity or
        # 4 overlap units costs 0.1 percentage points of top-1 credit.
        penalty = (
            (config.reverse - RankingConfig.reverse) ** 2
            + ((config.similarity - RankingConfig.similarity) / 0.5) ** 2
            + ((config.lexical + config.character) / 4) ** 2
        )
        return balanced - 0.001 * penalty

    overlap = (0.0, 1.0, 2.0, 4.0)
    grid = product(
        (0.0, 0.25, 0.5, 0.75, 1.0, 1.5),
        (0.0, 0.125, 0.25, 0.375, 0.5, 1.0),
        overlap,
        overlap if character_table is not None else (0.0,),
    )
    # Token and syllable agreement often describe the same evidence.
    return max((RankingConfig(r, s, t, c) for r, s, t, c in grid if t + c <= 4), key=objective)
