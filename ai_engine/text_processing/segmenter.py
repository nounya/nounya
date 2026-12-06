"""Split normalized text into segments that are synthesized one at a time.

Habibi/F5 generates at most a few seconds per pass and has no pause control, so the
studio controls rhythm itself: each sentence is its own generation, and the silence
placed between segments depends on the punctuation that ended them. This is also
what makes "regenerate only this sentence" possible.

The upstream chunker only splits on Latin and CJK punctuation; Arabic "،" and "؟"
are handled here.
"""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel

Boundary = Literal["clause", "sentence", "paragraph", "end"]

_SENTENCE_END = re.compile(r"(?<=[.!?؟…])\s+")
_CLAUSE_END = re.compile(r"(?<=[،,؛;:])\s+")
_PARAGRAPH = re.compile(r"\n\s*\n|\n")


class Segment(BaseModel):
    index: int
    text: str
    # What follows this segment; the assembler turns it into a silence duration.
    boundary: Boundary


def utf8_len(text: str) -> int:
    """Length in UTF-8 bytes, the unit the upstream duration estimate works in."""
    return len(text.encode("utf-8"))


def max_segment_bytes(
    ref_text: str, ref_seconds: float, *, speed: float = 1.0, budget_seconds: float = 22.0
) -> int:
    """How much text fits in one generation next to a given reference clip.

    Mirrors the upstream rule: reference and generated audio share one window, and the
    reference speaking rate (bytes per second) estimates how much text fills the rest.
    """
    if ref_seconds <= 0 or ref_seconds >= budget_seconds:
        raise ValueError(f"reference clip must be between 0 and {budget_seconds} seconds")
    return max(20, int(utf8_len(ref_text) / ref_seconds * (budget_seconds - ref_seconds) * speed))


def _pack(pieces: list[str], limit: int) -> list[str]:
    """Greedily merge consecutive pieces while they fit in ``limit`` bytes."""
    packed: list[str] = []
    for piece in pieces:
        if packed and utf8_len(packed[-1]) + 1 + utf8_len(piece) <= limit:
            packed[-1] = f"{packed[-1]} {piece}"
        else:
            packed.append(piece)
    return packed


def _balanced_split(text: str, limit: int) -> list[str]:
    """Cut an over-long clause into parts of similar length, never leaving a stub."""
    words = text.split()
    target = utf8_len(text) / math.ceil(utf8_len(text) / limit)
    parts: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and (utf8_len(candidate) > limit or utf8_len(" ".join(current)) >= target):
            parts.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        parts.append(" ".join(current))
    return parts


def _split_long(sentence: str, limit: int) -> list[str]:
    if utf8_len(sentence) <= limit:
        return [sentence]
    clauses = _pack([c for c in _CLAUSE_END.split(sentence) if c.strip()], limit)
    out: list[str] = []
    for clause in clauses:
        out.extend(_balanced_split(clause, limit) if utf8_len(clause) > limit else [clause])
    return out


def segment_text(text: str, *, max_bytes: int = 200) -> list[Segment]:
    """Split text on sentence boundaries, falling back to clauses then words."""
    segments: list[tuple[str, Boundary]] = []
    paragraphs = [p.strip() for p in _PARAGRAPH.split(text) if p.strip()]
    for paragraph in paragraphs:
        sentences = [s.strip() for s in _SENTENCE_END.split(paragraph) if s.strip()]
        for sentence in sentences:
            parts = _split_long(sentence, max_bytes)
            segments.extend((part, "clause") for part in parts[:-1])
            segments.append((parts[-1], "sentence"))
        if segments:
            segments[-1] = (segments[-1][0], "paragraph")
    if segments:
        segments[-1] = (segments[-1][0], "end")
    return [Segment(index=i, text=t, boundary=b) for i, (t, b) in enumerate(segments)]
