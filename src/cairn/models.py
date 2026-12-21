"""Model interfaces and the dependency-free stand-ins used by the demo and the tests.

Three roles, each a tiny protocol so any backend fits:

* ``Embedder.encode(texts, query) -> (n, d) float32, L2-normalised``
* ``Reranker.score(query, texts) -> list[float]`` (higher is better; logit-like scale)
* ``Selector(query, texts) -> int`` (1-based pick among ``texts``, 0 = "no answer here")

The stand-ins are NOT meant to compete with real models. They exist so the whole
pipeline, the service and the tests run on a laptop with only numpy installed.
Real adapters (sentence-transformers cross-encoder, llama.cpp selector) are in
``cairn.adapters``.
"""
from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

import numpy as np

from .textutil import terms, tokens


class Embedder(Protocol):
    def encode(self, texts: Sequence[str], query: bool = False) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class Selector(Protocol):
    def __call__(self, query: str, texts: Sequence[str]) -> int: ...


def _bucket(token: str, salt: str, dim: int) -> tuple[int, float]:
    h = hashlib.blake2b(f"{salt}:{token}".encode(), digest_size=8).digest()
    n = int.from_bytes(h, "little")
    return n % dim, 1.0 if (n >> 40) & 1 else -1.0


class HashingEmbedder:
    """Signed feature hashing over word stems (``mode='word'``) or character n-grams
    (``mode='char'``). Deterministic, no training, no downloads."""

    def __init__(self, mode: str = "char", dim: int = 512, salt: str = "a"):
        if mode not in ("char", "word"):
            raise ValueError(mode)
        self.mode, self.dim, self.salt = mode, dim, salt

    def _features(self, text: str) -> list[str]:
        words = tokens(text)
        if self.mode == "word":
            return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        feats = []
        for w in words:
            padded = f"<{w}>"
            feats += [padded[i:i + 4] for i in range(max(1, len(padded) - 3))]
        return feats

    def encode(self, texts: Sequence[str], query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="<f4")
        for row, text in enumerate(texts):
            for feat in self._features(text):
                i, sign = _bucket(feat, self.salt, self.dim)
                out[row, i] += sign
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class LexicalReranker:
    """Query-aware stand-in for a cross-encoder: IDF-free coverage of the query terms
    by the text, with a bonus for adjacent query pairs. Output is on a logit-like
    scale, roughly -6 .. +6, so the router thresholds mean the same thing as with a
    real cross-encoder."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = tokens(query)
        qset = set(q)
        if not qset:
            return [-9.0 for _ in texts]
        pairs = {(a, b) for a, b in zip(q, q[1:])}
        out = []
        for text in texts:
            t = tokens(text)
            tset = set(t)
            coverage = len(qset & tset) / len(qset)
            adjacent = len(pairs & set(zip(t, t[1:]))) / max(1, len(pairs))
            out.append(round(10.0 * coverage + 2.0 * adjacent - 6.0 - 0.3 * math.log1p(len(t) / 40), 5))
        return out


class OverlapSelector:
    """Stand-in for the small LLM: picks the candidate that covers the most query
    terms and abstains when no candidate covers at least ``min_cover`` of them."""

    def __init__(self, min_cover: float = 0.6):
        self.min_cover = min_cover

    def __call__(self, query: str, texts: Sequence[str]) -> int:
        q = terms(query)
        if not q:
            return 0
        best, best_cover = 0, 0.0
        for i, text in enumerate(texts, 1):
            cover = len(q & terms(text)) / len(q)
            if cover > best_cover + 1e-9:
                best, best_cover = i, cover
        return best if best_cover >= self.min_cover else 0
