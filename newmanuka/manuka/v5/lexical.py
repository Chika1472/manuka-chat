"""Blend v4 syllable similarity with an ordered Hangul jamo TF-IDF kernel."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter

import numpy as np
import torch

from ..v3.prepare import normalize
from ..v4.lexical import _counts as _syllable_counts

JAMO_VERSION = "jamo-v1"
DEFAULT_JAMO_WEIGHT = 0.25


def _jamo_counts(text: str) -> Counter[str]:
    # NFKC in normalize() would recompose the decomposed syllables if applied last.
    text = normalize(text).strip()
    s = "".join(unicodedata.normalize("NFD", c) if "가" <= c <= "힣" else c for c in text)
    # Exclude isolated consonants and vowels, which occur across unrelated words.
    # For non-Hangul text keep the original character features, even one letter.
    sizes = (2, 3) if s != text else (1, 2, 3)
    return Counter(s[i : i + n] for n in sizes for i in range(len(s) - n + 1))


class _Index:
    """Keep row IDs and unit TF-IDF weights contiguous for each n-gram."""

    def __init__(self, texts, counts):
        self.texts = texts
        self._counts = counts
        rows = [counts(text) for text in texts]
        df = Counter(term for row in rows for term in row)
        self._idf = {term: 1 + math.log((len(texts) + 1) / (count + 1)) for term, count in df.items()}
        self._unseen = 1 + math.log(len(texts) + 1)
        postings = {term: ([], []) for term in df}
        for i, row in enumerate(rows):
            for term, value in self._unit(row):
                ids, values = postings[term]
                ids.append(i)
                values.append(value)
        self._postings = {
            term: (np.asarray(ids, dtype=np.intp), np.asarray(values))
            for term, (ids, values) in postings.items()
        }

    def _unit(self, counts: Counter[str]):
        # Unknown grams still contribute to a query's length.
        weights = {term: tf * self._idf.get(term, self._unseen) for term, tf in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        return ((term, w / norm) for term, w in weights.items())

    def query(self, text: str) -> torch.Tensor:
        query = self._unit(self._counts(text))
        hits = [(*self._postings[t], w) for t, w in query if t in self._postings]
        if not hits:
            return torch.zeros(len(self.texts), dtype=torch.float32, device="cpu")
        # Scale each posting by its query term and sum shared document IDs once.
        ids, weights, scales = zip(*hits, strict=True)
        products = np.concatenate(weights) * np.repeat(scales, [len(row) for row in ids])
        scores = np.bincount(np.concatenate(ids), weights=products, minlength=len(self.texts))
        return torch.from_numpy(scores.astype(np.float32))

    def gram(self) -> torch.Tensor:
        n = len(self.texts)
        result = torch.empty((n, n), dtype=torch.float32, device="cpu")
        for i, text in enumerate(self.texts):
            result[i] = self.query(text)
        return result


class LexicalIndex:
    """A convex sum of two cosine kernels with independent, training-only IDFs."""

    def __init__(self, texts: list[str], *, jamo_weight: float = DEFAULT_JAMO_WEIGHT):
        if type(jamo_weight) not in (float, int) or not 0 <= jamo_weight <= 1:
            raise ValueError("jamo_weight must be in [0, 1]")
        self.jamo_weight = float(jamo_weight)
        self.base = _Index(tuple(texts), _syllable_counts)
        self._jamo = _Index(self.base.texts, _jamo_counts) if self.jamo_weight else None

    def query(self, text: str) -> torch.Tensor:
        """Return CPU float32 similarities in training order."""
        scores = self.base.query(text)
        if self._jamo is not None:
            scores.lerp_(self._jamo.query(text), self.jamo_weight)
        return scores

    def gram(self, *, base_gram: torch.Tensor | None = None) -> torch.Tensor:
        """Reuse the v4 calibration matrix if supplied, without modifying it."""
        if base_gram is None:
            result = self.base.gram()
        else:
            n = len(self.base.texts)
            if (
                base_gram.shape != (n, n)
                or base_gram.dtype != torch.float32
                or base_gram.device.type != "cpu"
                or base_gram.layout != torch.strided
            ):
                raise ValueError("Expected a CPU float32 syllable Gram matrix of shape [N, N]")
            result = base_gram.clone()
        if self._jamo is not None:
            # Blend one row at a time to avoid allocating another dense N x N matrix.
            for i, text in enumerate(self.base.texts):
                result[i].lerp_(self._jamo.query(text), self.jamo_weight)
        return result
