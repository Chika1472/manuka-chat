"""Cold tests for training and online Korean lexical kernels."""

import json
import math
import unicodedata

import pytest
import torch

from benchmarks.v5_lexical import benchmark
from manuka.v4.lexical import LexicalIndex as SyllableIndex
from manuka.v5.lexical import DEFAULT_JAMO_WEIGHT, LexicalIndex


def test_coda_typo_preserves_the_ordered_initial_and_vowel():
    # 각 shares exactly one bigram with 가. Its other bigram and trigram
    # have document frequency zero and still contribute to the query norm.
    index = LexicalIndex(["가", "다"])
    assert not index.base.query("각").any()
    known, unseen = 1 + math.log(3 / 2), 1 + math.log(3)
    expected = DEFAULT_JAMO_WEIGHT * known / math.sqrt(known**2 + 2 * unseen**2)
    torch.testing.assert_close(index.query("각"), torch.tensor([expected, 0.0]))
    assert not index.query("거").any()  # A shared consonant alone is insufficient.


def test_training_and_online_kernels_agree_after_normalization():
    texts = ["면접 볼 거야", "면접볼거야!", "면접 봤어", "합격", "불합격", "Ａ", "a", "", "ㅋㅋ", "한글ABC"]
    index = LexicalIndex(texts)
    gram = index.gram()
    assert gram.dtype == torch.float32 and gram.device.type == "cpu"
    torch.testing.assert_close(gram, gram.T)
    torch.testing.assert_close(gram, torch.stack([index.query(t) for t in texts]))
    torch.testing.assert_close(gram.diagonal(), torch.tensor([1.0] * 7 + [0.0, 1.0, 1.0]))
    torch.testing.assert_close(index.query(unicodedata.normalize("NFD", "면 접볼 거야?")), gram[0])
    assert gram[0, 1] == gram[5, 6] == 1
    assert gram[3, 4] < 1 and index.query("불합격!").argmax() == 4
    assert not gram[7].any() and not index.query(" \t ").any()
    assert torch.linalg.eigvalsh(gram).min() >= -1e-6


def test_ablation_endpoints_and_reused_syllable_gram():
    texts = ["나", "낭", "나나", "너", "잘 자", "잘 자요"]
    v4 = SyllableIndex(texts)
    baseline = v4.gram()
    off = LexicalIndex(texts, jamo_weight=0)
    assert torch.equal(off.gram(), baseline)
    assert torch.equal(off.query("난"), v4.query("난"))
    jamo = LexicalIndex(texts, jamo_weight=1)
    mixed = LexicalIndex(texts, jamo_weight=0.4)
    expected = torch.lerp(baseline, jamo.gram(), 0.4)
    torch.testing.assert_close(mixed.gram(), expected)
    reused = mixed.gram(base_gram=baseline)
    torch.testing.assert_close(reused, expected)
    reused.zero_()
    assert torch.equal(v4.gram(), baseline)


def test_empty_corpus_and_bad_reuse():
    index = LexicalIndex([])
    assert index.gram().shape == (0, 0)
    assert index.query("안녕").shape == (0,)
    for matrix in (torch.ones(1, 1), torch.empty(0, 0, dtype=torch.float64)):
        with pytest.raises(ValueError, match="Gram"):
            index.gram(base_gram=matrix)


@pytest.mark.parametrize("weight", [-0.1, 1.1, math.nan, math.inf, False, "0"])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match="jamo_weight"):
        LexicalIndex(["나"], jamo_weight=weight)


def test_lexical_pilot_splits_prompts_and_gives_fractional_tie_credit(tmp_path):
    # All five intents tie on the same unknown query.
    prompts = ["가"] * 5 + ["문"] * 5
    records = [json.dumps({"intent": i, "prompts": prompts}) for i in range(10)]
    (tmp_path / "topic.jsonl").write_text("\n".join(records), encoding="utf-8")
    result = benchmark(tmp_path)
    assert result["indexed"] == result["queries"] == result["perturbed"] == 25
    assert result["normalized_overlap"] == 0
    assert result["clean"]["improved"] == result["clean"]["regressed"] == 0
    for key in ("v4", "v5"):
        assert result["clean"][key]["accuracy"] == pytest.approx(0.2)
