"""Offline evaluation: recall of the top-k candidate list and false answers.

``questions`` is a JSON list of objects:
    {"q": "...", "answerable": true,  "doc": "file.md", "phrase": "text that must appear"}
    {"q": "...", "answerable": false}

A question counts as a hit when one of the top-k chunks belongs to ``doc`` and contains
``phrase`` (case-insensitive). For unanswerable questions the metric is how often
``search(..., 'agent')`` still returns something.
"""
from __future__ import annotations

import json
from pathlib import Path

from .pipeline import Pipeline

TOP = 1          # default cut-off; the production benchmark used 10 on a 40k-chunk corpus


def load_questions(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hit(pipe: Pipeline, items: list[dict], q: dict, top: int) -> bool:
    for item in items[:top]:
        chunk = pipe.store.get([item["id"]])[0]
        if chunk.doc == q["doc"] and q["phrase"].lower() in chunk.text.lower():
            return True
    return False


# name -> (channels or None for all, rerank)
ABLATION = {
    "bm25": (("bm25",), False),
    "bm25 + catalog": (("bm25", "catalog"), False),
    "dense (all embedders)": (tuple(), False),   # filled in at run time
    "all channels, fused": (None, False),
    "all channels + rerank": (None, True),
}


def run(pipe: Pipeline, questions: list[dict], top: int = TOP) -> dict:
    answerable = [q for q in questions if q["answerable"]]
    empty = [q for q in questions if not q["answerable"]]
    table = {}
    for name, (channels, rerank) in ABLATION.items():
        if name.startswith("dense"):
            channels = tuple(pipe.embedders)
        hits = 0
        for q in answerable:
            items, _ = pipe.ranked(q["q"], channels=channels, rerank=rerank)
            hits += _hit(pipe, items, q, top)
        table[name] = hits
    served = [pipe.search(q["q"], "agent") for q in answerable]
    correct = 0
    for q, res in zip(answerable, served):
        correct += any(pipe.store.get([i["id"]])[0].doc == q["doc"]
                       and q["phrase"].lower() in pipe.store.get([i["id"]])[0].text.lower()
                       for i in res["items"])
    false_answers = sum(pipe.search(q["q"], "agent")["status"] == "FOUND" for q in empty)
    return dict(answerable=len(answerable), unanswerable=len(empty), top=top, top_hits=table,
                agent_correct=correct, agent_false_answers=false_answers)


def format_report(result: dict) -> str:
    n = result["answerable"]
    lines = [f"answerable questions: {n}, unanswerable: {result['unanswerable']}", "",
             f"{'configuration':<26}{'correct chunk in top ' + str(result['top']):>26}"]
    for name, hits in result["top_hits"].items():
        lines.append(f"{name:<26}{hits:>14} / {n}  ({100 * hits / n:.0f}%)")
    lines += ["", f"agent route returned a correct chunk: {result['agent_correct']} / {n}",
              f"agent route answered an unanswerable question: "
              f"{result['agent_false_answers']} / {result['unanswerable']}"]
    return "\n".join(lines)
