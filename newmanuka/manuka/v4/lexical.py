"""Character TF-IDF kernel for short Korean utterances."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

import torch

from ..v3.prepare import normalize


def _counts(text: str) -> Counter[str]:
    s = normalize(text).strip()
    return Counter(s[i : i + n] for n in (1, 2, 3) for i in range(len(s) - n + 1))


class LexicalIndex:
    """Keep only the nonzero coordinates of the normalized training vectors."""

    def __init__(self, texts: list[str]):
        self._size = len(texts)
        rows = [_counts(text) for text in texts]
        frequencies = Counter(term for row in rows for term in row)
        self._idf = {term: 1 + math.log((self._size + 1) / (df + 1)) for term, df in frequencies.items()}
        self._unknown_idf = 1 + math.log(self._size + 1)
        self._postings = {term: [] for term in frequencies}
        for i, row in enumerate(rows):
            for term, value in self._unit(row):
                self._postings[term].append((i, value))

    def _unit(self, counts: Counter[str]):
        # Unseen n-grams have document frequency zero. Include their mass in
        # the query norm even though they cannot contribute to the dot product.
        weights = {term: tf * self._idf.get(term, self._unknown_idf) for term, tf in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        return ((term, w / norm) for term, w in weights.items())

    def _scores(self, vector: Iterable[tuple[str, float]]) -> torch.Tensor:
        scores = [0.0] * self._size
        for term, value in vector:
            for i, weight in self._postings.get(term, ()):
                scores[i] += value * weight
        return torch.tensor(scores, dtype=torch.float32, device="cpu")

    def query(self, text: str) -> torch.Tensor:
        """Return one cosine per training text in input order."""
        return self._scores(self._unit(_counts(text)))

    def gram(self) -> torch.Tensor:
        """Materialize the training kernel on demand without retaining a dense matrix."""
        rows = [[] for _ in range(self._size)]
        for term, postings in self._postings.items():
            for i, weight in postings:
                rows[i].append((term, weight))
        result = torch.empty((self._size, self._size), dtype=torch.float32, device="cpu")
        for i, row in enumerate(rows):
            result[i] = self._scores(row)
        return result
