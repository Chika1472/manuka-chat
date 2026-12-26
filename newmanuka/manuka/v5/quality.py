"""Experimental support for concise, explicitly requested formats in Korean chat."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from ..v3.prepare import normalize
from ..v4.quality import _valid
from ..v4.quality import shortlist as sentence_shortlist

# A mention in ordinary conversation ("숫자만 보면…") is not a format request.
# Keep these cues narrow. Unrecognized instructions retain v4's sentence checks.
_REQUEST = re.compile(
    r"(?:(?P<number>숫자(?:로)?만|\b(?:numbers?|digits?) only)"
    r"|(?P<english>영어로만?|영어만|영문으로만?|\bin english|\benglish only)"
    r"|(?P<labels>목록을?|리스트를?|(?:두|세|네|\d+)\s*(?:개|가지)만?))"
    r"(?=\s*(?:[.!?~]*$|(?:대?답|답변)해|알려|말해|써|줘|부탁|바꿔|번역해|만들어|추천해|제안해|골라))"
)


def _requested_format(formats: set[str], text: str) -> bool:
    """Recognize response shapes only. Correctness is left to the decoder."""
    if "number" in formats and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
        return True
    if "english" in formats and re.fullmatch(r"[A-Za-z][A-Za-z0-9 .,!?'-]+", text):
        key = normalize(text)
        return len(set(re.findall("[a-z]", key))) >= 2 and not (
            re.fullmatch(r"(.+)\1+", key) or re.search(r"([a-z])\1{3}|(.{6}).*\2", key)
        )
    if "labels" in formats and re.fullmatch(r"[\w -]+(?:,[\w -]+)+", text):
        # Keep the Korean repetition and corruption checks for a list of labels.
        return all(re.search("[가-힣]", item) for item in text.split(",")) and _valid(text + ".")
    return False


def shortlist(
    prompt_ids: Sequence[int],
    candidates: Sequence[Sequence[int]],
    eos: int,
    decode: Callable[[list[int]], str],
) -> list[tuple[int, ...]]:
    """Keep v4 sentence recovery and let complete short answers compete on score."""
    selected = sentence_shortlist(prompt_ids, candidates, eos, decode)
    prompt = decode(list(prompt_ids)).casefold()
    formats = {match.lastgroup for match in _REQUEST.finditer(prompt)}
    if not formats:
        return selected
    for row in candidates:
        ids = tuple(row)
        if len(ids) < 2 or ids[-1] != eos or eos in ids[:-1] or ids in selected:
            continue
        text = decode(list(ids[:-1])).strip()
        # A valid sentence absent from the shortlist was excluded as a prompt echo.
        if not _valid(text) and _requested_format(formats, text) and normalize(text) != normalize(prompt):
            selected.append(ids)
    return selected
