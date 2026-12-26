"""Regression checks for filtering and recovering generated Korean replies."""

import pytest

from manuka.v4.quality import shortlist

EOS = 3


def tokens(text):
    return list(map(ord, text))


def complete(text):
    return (*tokens(text), EOS)


def decode(ids):
    assert isinstance(ids, list)
    return "".join(chr(i) for i in ids if i != EOS)


def test_valid_eos_precedes_recovery_and_preserves_order():
    first, second = complete("잠시 쉬어 가셔도 돼요"), complete("어디로 가실래요？")
    rows = [tokens("산책은 어때요? 오늘은"), first, complete("음"), second, first]
    assert shortlist(tokens("시간이 남아"), rows, EOS, decode) == [first, second]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "…?!",
        "ㅋㅋㅋㅋ!",
        "OK!",
        "그런데 제가 오늘은",
        "잘못 깨진 � 글자예요.",
        "좋아요. 좋아요!",
        "같이 가 보실래요? 오늘 같이가보실래요!",
    ],
)
def test_rejects_empty_unfinished_broken_or_repetitive_text(text):
    assert shortlist([], [[], [EOS], complete(text)], EOS, decode) == []


def test_echo_filter_is_a_preference_when_every_answer_overlaps():
    prompt = tokens("오늘은 산책하기 좋은 날이에요")
    echo = complete("오늘은 산책하기 좋은 날이에요.")
    similar = complete("산책하기 좋은 날이에요!")
    distinct = complete("어디까지 걸어가실 생각이세요?")
    assert shortlist(prompt, [echo, distinct, similar], EOS, decode) == [distinct]
    assert shortlist(prompt, [echo, similar], EOS, decode) == [echo, similar]


def test_last_complete_prefix_is_recovered_once_without_changing_inputs():
    prefix = "재미있겠네요. “언제 만날까요?”"
    first = tokens(prefix + " 그런데")
    rows = [first, tokens(prefix + " 또"), complete("...")]
    assert shortlist([], rows, EOS, decode) == [complete(prefix)]
    assert first == tokens(prefix + " 그런데")


def test_only_token_boundaries_with_room_for_eos_can_be_scored():
    pieces = {5: "이건", 6: " 어때요?", 7: " 혹시", 8: " 좋아요. 하지만", 9: " 또 봐요.", 10: " 어때요? "}

    def decode_pieces(ids):
        assert isinstance(ids, list)
        return "".join(pieces[i] for i in ids)

    # A question mark at the very end leaves no slot for the scoring target.
    assert shortlist([], [[5, 6]], EOS, decode_pieces) == []
    assert shortlist([], [[5, 6, 7]], EOS, decode_pieces) == [(5, 6, EOS)]
    assert shortlist([], [[5, 6, 9]], EOS, decode_pieces) == [(5, 6, EOS)]
    assert shortlist([], [[5, 8, 7]], EOS, decode_pieces) == []
    assert shortlist([], [[5, 10, 7]], EOS, decode_pieces) == [(5, 10, EOS)]


def test_no_false_stop_inside_a_decimal_or_after_an_internal_eos():
    rows = [tokens("기온은 15.7도라서"), [*complete("안녕하세요."), 42]]
    assert shortlist([], rows, EOS, decode) == []
