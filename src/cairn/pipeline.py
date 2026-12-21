"""The retrieval pipeline.

query -> channels (BM25, catalog, dense x N, up to 60 candidates each)
      -> RRF fusion -> dedupe / quality gate
      -> cross-encoder rerank
      -> router (confidence thresholds, optional selector)
      -> at most 4 scrubbed chunks for an agent (20 for a human)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .fusion import bm25_channel, catalog_channel, channel_trace, dense_channel, rrf
from .models import Embedder, HashingEmbedder, LexicalReranker, OverlapSelector, Reranker, Selector
from .router import RouteConfig, route
from .scrub import scrub
from .store import Store
from .textutil import terms

MAX_QUERY_CHARS = 500
POOL = 60


@dataclass
class Pipeline:
    store: Store
    embedders: Mapping[str, Embedder] = field(default_factory=dict)   # channel name -> Embedder
    reranker: Reranker | None = None
    selector: Selector | None = None
    route_cfg: RouteConfig = RouteConfig()
    display: str = "wide"

    @classmethod
    def demo(cls, store: Store) -> "Pipeline":
        """Dependency-free configuration: two hashing embedders, lexical reranker,
        overlap selector, thresholds calibrated for the stand-in reranker's scale."""
        emb = {"char": HashingEmbedder("char", salt="c"), "word": HashingEmbedder("word", salt="w")}
        for name, e in emb.items():
            store.embed_all(name, e)
        return cls(store, emb, LexicalReranker(), OverlapSelector(), RouteConfig(min_score=-1.0, confident=3.0))

    # -------------------------------------------------------------------------------------
    def candidates(self, query: str, *, channels: tuple[str, ...] | None = None) -> tuple[list[tuple[int, float]], dict]:
        """Fusion stage only. ``channels`` restricts the channels (used by the ablation)."""
        use = (lambda c: channels is None or c in channels)
        lists: dict[str, list[int]] = {}
        if use("bm25"):
            lists["bm25"] = bm25_channel(self.store, query, POOL)
        if use("catalog"):
            lists["catalog"] = catalog_channel(self.store, query, POOL)
        for name, emb in self.embedders.items():
            if use(name):
                lists[name] = dense_channel(self.store, name, emb, query, POOL)
        pool = rrf(list(lists.values()))
        return pool, channel_trace(lists, pool)

    def ranked(self, query: str, *, channels: tuple[str, ...] | None = None, rerank: bool = True
               ) -> tuple[list[dict], dict]:
        """Everything before routing: fused, gated and (optionally) reranked chunks."""
        pool, trace = self.candidates(query, channels=channels)
        items, seen = [], set()
        for chunk in self.store.get([i for i, _ in pool]):
            body = scrub(chunk.text, self.display)
            # Quality gate. Note what is NOT here: no "the chunk must contain a query word"
            # filter and no "one chunk per file" rule. Both cost correct answers in testing.
            if not body or body in seen or not terms(body):
                continue
            seen.add(body)
            items.append(dict(id=chunk.id, ref=chunk.ref, title=chunk.title, text=body[:600]))
            if len(items) >= POOL:
                break
        order = {i: n for n, (i, _) in enumerate(pool)}
        items.sort(key=lambda r: order[r["id"]])
        if rerank and self.reranker is not None and items:
            scores = self.reranker.score(query, [r["title"] + "\n" + r["text"] for r in items])
            for item, s in zip(items, scores, strict=True):
                item["score"] = round(float(s), 5)
            items.sort(key=lambda r: -r["score"])
        else:
            for item in items:     # fusion order stands in for a score; never "confident"
                item["score"] = 0.0
        trace["reranked"] = len(items)
        return items, trace

    def search(self, query: str, audience: str = "agent") -> dict:
        query = query.strip()
        if not query or not terms(query):
            return dict(status="NO_EVIDENCE", items=[], selector_used=False)
        if len(query) > MAX_QUERY_CHARS:
            return dict(status="SEARCH_ERROR", error="too_long", items=[])
        items, trace = self.ranked(query)
        chosen, used = route(query, items, audience, self.selector if audience == "agent" else None,
                             self.route_cfg)
        trace["selected"] = len(chosen)
        return dict(status="FOUND" if chosen else "NO_EVIDENCE", items=chosen, selector_used=used, counts=trace)
