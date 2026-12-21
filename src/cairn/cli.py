"""Command line: index, search, serve, ask, eval."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from . import service
from .evaluate import format_report, load_questions, run
from .pipeline import Pipeline
from .store import Store


def _pipeline(db: str) -> Pipeline:
    return Pipeline.demo(Store(db))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cairn", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="index a directory of markdown files into a SQLite database")
    p.add_argument("corpus")
    p.add_argument("--db", required=True)

    p = sub.add_parser("search", help="one in-process query (loads models every time)")
    p.add_argument("--db", required=True)
    p.add_argument("--audience", choices=["agent", "human"], default="agent")
    p.add_argument("query", nargs="?", help="omit to read the query from stdin")

    p = sub.add_parser("serve", help="resident service on a Unix socket")
    p.add_argument("--db", required=True)
    p.add_argument("--socket", default=None, help="default: $XDG_RUNTIME_DIR/cairn/reader.sock")

    p = sub.add_parser("ask", help="query a running service")
    p.add_argument("--socket", default=None)
    p.add_argument("--audience", choices=["agent", "human"], default="agent")
    p.add_argument("query", nargs="?")

    p = sub.add_parser("eval", help="recall of the candidate list and false answers on a question file")
    p.add_argument("--db", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--top", type=int, default=1, help="cut-off k for the candidate-list recall")
    p.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)

    def sock_path() -> Path:
        if args.socket:
            return Path(args.socket)
        base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
        return Path(base) / "cairn" / "reader.sock"

    if args.cmd == "index":
        store = Store(args.db)
        n = store.add_directory(args.corpus)
        Pipeline.demo(store)  # computes demo embeddings
        print(json.dumps(dict(chunks=n, total=store.count(), db=args.db)))
        return 0
    if args.cmd == "search":
        q = args.query if args.query is not None else sys.stdin.read(501)
        out = _pipeline(args.db).search(q, args.audience)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return int(out["status"] == "SEARCH_ERROR")
    if args.cmd == "serve":
        path = sock_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        asyncio.run(service.serve(_pipeline(args.db), path))
        return 0
    if args.cmd == "ask":
        q = args.query if args.query is not None else sys.stdin.read(501)
        out = service.query(sock_path(), q, args.audience)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return int(out["status"] == "SEARCH_ERROR")
    if args.cmd == "eval":
        result = run(_pipeline(args.db), load_questions(args.questions), args.top)
        print(json.dumps(result, indent=2) if args.json else format_report(result))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
