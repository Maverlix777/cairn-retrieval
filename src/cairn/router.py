"""Routing: what to hand back after reranking, and when to ask the selector.

The rules mirror the deployed system:

* nothing scores above ``min_score``  -> answer is "no evidence" (empty list)
* audience ``human``                  -> up to 20 chunks, no selector
* audience ``agent``, confident top   -> top 4 chunks, no selector (cheap path)
* audience ``agent``, borderline top  -> the selector looks at the top 10 and either
  picks one (it goes first, the best of the rest follow) or abstains (empty list)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class RouteConfig:
    min_score: float = -6.0      # below this a chunk is never returned
    confident: float = 1.0       # top score at/above this skips the selector
    agent_limit: int = 4
    human_limit: int = 20
    selector_window: int = 10


def route(query: str, items: Sequence[dict], audience: str,
          selector: Callable[[str, Sequence[str]], int] | None, cfg: RouteConfig = RouteConfig()
          ) -> tuple[list[dict], bool]:
    """Returns (chosen items, selector_used). ``items`` must be sorted by score, best first."""
    if audience not in ("agent", "human"):
        raise ValueError("audience must be 'agent' or 'human'")
    if not items or items[0]["score"] < cfg.min_score:
        return [], False
    items = [r for r in items if r["score"] >= cfg.min_score]
    if audience == "human":
        return list(items[: cfg.human_limit]), False
    if items[0]["score"] >= cfg.confident:
        return list(items[: cfg.agent_limit]), False
    if selector is None:
        return [], False
    window = list(items[: cfg.selector_window])
    n = selector(query, [r["text"] for r in window])
    if not isinstance(n, int) or not 0 <= n <= len(window):
        raise ValueError("selector returned an invalid choice")
    if n == 0:
        return [], True
    rest = window[: n - 1] + window[n:] + list(items[cfg.selector_window:])
    return [window[n - 1]] + rest[: cfg.agent_limit - 1], True
