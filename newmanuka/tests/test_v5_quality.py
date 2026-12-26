"""Check v5's experimental short-format candidates alongside ordinary Korean."""

import pytest

from manuka.v4.quality import shortlist as previous
from manuka.v5.quality import shortlist

EOS = 3


def tokens(text):
    return tuple(map(ord, text))


def decode(ids):
    return "".join(chr(i) for i in ids if i != EOS)


def complete(text):
    return (*tokens(text), EOS)


@pytest.mark.parametrize(
    "prompt,text",
    [
        ("일주일은 며칠이야? 숫자만.", "7"),
        ("온도를 숫자로만 알려 주세요.", "-1.5"),
        ("오늘 날씨를 영어로 알려 줘", "It is clear."),
        ("영어로 대답해", "Of course!"),
        ("Reply in English", "All right"),
        ("일정표에 쓸 이름 두 개만 골라 줘", "등교, 하교"),
        ("폴더 이름을 두 개 제안해 줘", "프로젝트, 자료"),
        ("쇼핑 목록 만들어 줘", "오이, 딸기, 사과"),
        ("이름 목록을 줘", "휴식, 산책"),
    ],
)
def test_requested_format_can_compete_with_an_unrelated_sentence(prompt, text):
    question = tokens(prompt)
    reply = complete(text)
    other = complete("즐거운 하루 보내세요.")
    rows = [reply, other, reply]
    assert previous(question, rows, EOS, decode) == [other]
    assert shortlist(question, rows, EOS, decode) == [other, reply]


@pytest.mark.parametrize(
    "prompt,text",
    [
        ("시간을 숫자로만", "12."),
        ("숫자만 부탁해요.", "1.2.3"),
        ("숫자만 부탁해요.", "24�"),
        ("영어만 써 줘요", "!!!"),
        ("영어로 바꿔줘", "hey hey"),
        ("영어로만 답해 줘", "aaaaaaaaab"),
        ("영어로만 답해 줘", "id="),
        ("목록 부탁해", "학교, "),
        ("목록 부탁해", "친구, 친구"),
        ("제목 두 개만", "가을, (봄"),
        ("빨강, 파랑 목록", "빨강, 파랑 목록"),
        ("In English", "in English"),
        ("개만 집에 남아서 걱정이야", "준비, 완료"),
        ("너무 속상해", "7"),
        ("너무 속상해", "Thank you"),
        ("너무 속상해", "오늘은, 그래서"),
        ("숫자만 보면 머리가 아파", "9"),
        ("숫자로만 답하지 마", "99"),
        ("영어로 쓰지 말고 한국어로", "I know"),
        ("목록은 싫으니 한 문장으로", "준비, 완료"),
    ],
)
def test_fragments_do_not_displace_recovered_korean_sentences(prompt, text):
    rows = [complete(text), tokens("산책할까요? 그러면")]
    assert shortlist(tokens(prompt), rows, EOS, decode) == [complete("산책할까요?")]


def test_short_format_needs_a_single_terminal_eos_and_keeps_ordinary_echo_guard():
    prompt = "숫자만 부탁해요."
    sentence = complete("어떤 내용을 원하시나요?")
    rows = [tokens("500"), (*complete("1"), *complete("2")), [EOS], complete(prompt), sentence]
    assert shortlist(tokens(prompt), rows, EOS, decode) == [sentence]
