"""Tokenisation shared by every channel, plus a small chunker."""
from __future__ import annotations

import re

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOP = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its of on or "
    "that the their there this to was we were what when where which who why will with you your".split()
)


def stem(word: str) -> str:
    """Very light English stemmer: enough to merge plurals and -ing/-ed forms."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokens(text: str, *, keep_stop: bool = False) -> list[str]:
    words = [w.lower() for w in _WORD.findall(text)]
    if not keep_stop:
        words = [w for w in words if w not in STOP]
    return [stem(w) for w in words]


def terms(text: str) -> set[str]:
    return set(tokens(text))


def chunk_text(text: str, max_chars: int = 700) -> list[str]:
    """Split on blank lines, then pack paragraphs into chunks of at most max_chars."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
        while len(current) > max_chars * 2:  # a single huge paragraph
            chunks.append(current[:max_chars])
            current = current[max_chars:]
    if current:
        chunks.append(current)
    return chunks
