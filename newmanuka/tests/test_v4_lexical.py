"""Small, independent checks of the character kernel and its query normalization."""

import math

import pytest
import torch

from manuka.v4.lexical import LexicalIndex


def test_overlapping_counts_and_document_frequency():
    index = LexicalIndex(["가가가", "가나", "다"])
    shared = 1 + math.log(4 / 3)
    rare = 1 + math.log(4 / 2)
    # The first vector has three 가, two 가가 and one 가가가.
    first = math.sqrt(9 * shared**2 + 5 * rare**2)
    second = math.sqrt(shared**2 + 2 * rare**2)
    cosine = 3 * shared**2 / (first * second)
    expected = torch.tensor([[1.0, cosine, 0.0], [cosine, 1.0, 0.0], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(index.gram(), expected)

    # Appending X creates unseen x, 가x and 가가x without losing any known term.
    unseen = 1 + math.log(4)
    penalty = first / math.sqrt(first**2 + 3 * unseen**2)
    torch.testing.assert_close(index.query("가가가X"), expected[0] * penalty)
    assert 0 < index.query("가가가XYZ")[0] < index.query("가가가X")[0] < 1
    assert not index.query("미등록").any()


def test_korean_spacing_normalization_and_train_query_parity():
    texts = ["면접 봐요", "면접봐요!", "면접 결과", "ＡＢＣ", "나", "오늘은 좋은 날"]
    index = LexicalIndex(texts)
    gram = index.gram()
    assert gram.dtype == torch.float32 and gram.device.type == "cpu"
    assert gram.shape == (len(texts), len(texts))
    torch.testing.assert_close(gram, gram.T)
    torch.testing.assert_close(gram.diagonal(), torch.ones(len(texts)))
    torch.testing.assert_close(gram, torch.stack([index.query(text) for text in texts]))
    torch.testing.assert_close(index.query("  면 접\t봐 요?  "), gram[0])
    assert gram[0, 1] == 1 and 0 < gram[0, 2] < 1
    assert index.query("abc")[3] == 1
    assert index.query("나")[4] == 1
    assert torch.linalg.eigvalsh(gram).min() >= -1e-6
    gram.zero_()
    assert index.gram()[0, 0] == 1


@pytest.mark.parametrize("texts", [[], [""], [" ", "\t\n", "가"]])
def test_empty_input_has_zero_similarity(texts):
    index = LexicalIndex(texts)
    gram = index.gram()
    assert gram.shape == (len(texts), len(texts))
    assert torch.isfinite(gram).all()
    for text in ("", "  ", "\t", "없는글자"):
        scores = index.query(text)
        assert scores.dtype == torch.float32 and scores.device.type == "cpu"
        assert scores.shape == (len(texts),)
        assert not scores.any()
    for i, text in enumerate(texts):
        if not text.strip():
            assert not gram[i].any() and not gram[:, i].any()
