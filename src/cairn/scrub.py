"""Output scrubbing: what an agent is allowed to see of a retrieved chunk.

Retrieved text is data, never instructions, and it can contain things that should
not travel to a model context. Two modes:

* ``strict``: hides URLs, e-mail addresses, key-like tokens, filesystem paths,
  numbers of five or more digits and very long words.
* ``wide``: hides only the secret-like material (URLs, e-mail addresses, key-like
  tokens, words next to "password"/"token"/"secret").

In the private benchmark behind this project, showing paths, long numbers and long
words (instead of hiding them) raised correct answers from 152 to 178 of 240 with
the same retrieval, because the evidence phrase often sits on a line that strict
mode hides. ``wide`` is therefore the default; secrets are removed in both modes.
"""
from __future__ import annotations

import re

REDACTED = "…"

_SECRET = re.compile(
    r"(?i)(https?://\S+|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b|\b(?:sk|ghp|xox[bap])[-_]\w{8,}"
    r"|\b(?:password|passwd|token|secret|api[_ -]?key)\b\s*[:=]\s*\S+)"
)
_PATH = re.compile(r"(?:(?<=\s)|^)(?:~|\.{0,2})/[\w./-]{2,}")
_NUMBER = re.compile(r"\b\d{5,}\b")
_LONG_WORD = re.compile(r"\S{42,}")


def scrub(text: str, mode: str = "wide") -> str:
    if mode not in ("wide", "strict"):
        raise ValueError("mode must be 'wide' or 'strict'")
    text = _SECRET.sub(REDACTED, text)
    if mode == "strict":
        text = _PATH.sub(REDACTED, text)
        text = _NUMBER.sub(REDACTED, text)
        text = _LONG_WORD.sub(REDACTED, text)
    return " ".join(text.split())
