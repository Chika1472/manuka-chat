"""Lightweight checks on decoded replies before the v4 ranking pass."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from ..v3.prepare import normalize
from ..v3.scoring import character_f1

_CLOSERS = r"""[)\]}"'”’」』]*"""
_BOUNDARY = re.compile(r"(?:[!?。！？…~]|\.(?!\d))+" + _CLOSERS)
_ENDING = re.compile(r"[.!?。！？…~요다죠까네지어야해니래자돼]" + _CLOSERS + "$")


def _valid(text: str) -> bool:
    if "\ufffd" in text or not _ENDING.search(text):
        return False
    key = normalize(text)
    if len(set(re.findall("[가-힣]", key))) < 2:
        return False
    # Catch both short loops and longer repeated passages despite spacing changes.
    return not (re.fullmatch(r"(.+)\1+", key) or re.search(r"(.{6}).*\1", key))


def _recover(
    ids: tuple[int, ...], eos: int, decode: Callable[[list[int]], str]
) -> tuple[tuple[int, ...], str] | None:
    full = decode(list(ids)).rstrip()
    ends = {match.end() for match in _BOUNDARY.finditer(full)}
    if not ends:
        return None
    # Only cut at an original token boundary. Reserve one of the sampled slots
    # for the EOS target required by both directions of the scoring model.
    recovered = None
    for end in range(len(ids) - 1, 0, -1):
        rendered = decode(list(ids[:end]))
        prefix = rendered.rstrip()
        if recovered and prefix != recovered[1]:
            break
        if len(prefix) in ends and full.startswith(prefix):
            recovered = (*ids[:end], eos), prefix
            # Discard separate whitespace tokens, but keep a space in the same piece.
            if rendered == prefix:
                break
    return recovered


def shortlist(
    prompt_ids: Sequence[int],
    candidates: Sequence[Sequence[int]],
    eos: int,
    decode: Callable[[list[int]], str],
) -> list[tuple[int, ...]]:
    """Prefer complete samples, then intact sentence prefixes, preserving input order."""
    unique = dict.fromkeys(tuple(ids) for ids in candidates if ids and eos not in ids[:-1])
    replies = {}
    for ids in unique:
        if ids[-1] == eos and len(ids) > 1:
            text = decode(list(ids)).strip()
            if _valid(text):
                replies[ids] = text

    if not replies:
        for ids in unique:
            if ids[-1] != eos:
                recovered = _recover(ids, eos, decode)
                if recovered and _valid(recovered[1]):
                    replies[recovered[0]] = recovered[1]

    if len(replies) > 1:
        prompt = decode(list(prompt_ids))
        distinct = [ids for ids, text in replies.items() if character_f1(prompt, text) <= 0.6]
        if distinct:
            return distinct
    return list(replies)
