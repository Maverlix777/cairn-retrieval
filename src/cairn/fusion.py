"""Candidate generation: three kinds of channel and reciprocal-rank fusion."""
from __future__ import annotations

import re
from typing import Mapping, Sequence

import numpy as np

from .store import Store
from .textutil import terms, tokens

RRF_K = 60


def bm25_channel(store: Store, query: str, k: int = 60) -> list[int]:
    """Word match over title + chunk text (SQLite FTS5, Porter stemming)."""
    words = sorted({w for w in re.findall(r"[^\W_]+", query.lower())})
    if not tokens(query):
        return []
    match = " OR ".join(f'"{w}"' for w in words)
    return store.fts(match, k)


def catalog_channel(store: Store, query: str, k: int = 60) -> list[int]:
    """Title lookup: every chunk of a file whose title terms are mostly in the query.

    Catches questions that name a document ("the incident runbook for X") whose body
    never repeats the name."""
    q = terms(query)
    hits: list[tuple[float, str]] = []
    for row in store.titles():
        t = terms(row["title"])
        if not t:
            continue
        share = len(t & q) / len(t)
        if share >= 0.6 and len(t & q) >= 1:
            hits.append((share, row["doc"]))
    ids: list[int] = []
    for _, doc in sorted(hits, key=lambda h: (-h[0], h[1])):
        ids += store.chunks_of(doc)
    return ids[:k]


def dense_channel(store: Store, channel: str, embedder, query: str, k: int = 60) -> list[int]:
    ids, mat = store.matrix(channel)
    if not ids:
        return []
    qv = np.asarray(embedder.encode([query], query=True), dtype="<f4")[0]
    order = np.argsort(-(mat @ qv), kind="stable")[:k]
    return [ids[i] for i in order]


def rrf(lists: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal-rank fusion: score(id) = sum over lists of 1 / (k + rank)."""
    score: dict[int, float] = {}
    for lst in lists:
        for rank, i in enumerate(lst, 1):
            score[i] = score.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


def channel_trace(lists: Mapping[str, Sequence[int]], pool: Sequence[tuple[int, float]]) -> dict:
    names = list(lists)
    trace = {n: len(lists[n]) for n in names}
    trace["merged"] = len(pool)
    if names:
        others = set().union(*[set(lists[n]) for n in names[1:]]) if len(names) > 1 else set()
        trace[f"{names[0]}_only"] = len(set(lists[names[0]]) - others)
    return trace
