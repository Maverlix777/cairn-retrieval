"""Run the demo corpus through real models instead of the stand-ins.

    pip install "cairn-retrieval[models]"
    python examples/real_models.py --embedder BAAI/bge-m3 --reranker BAAI/bge-reranker-v2-m3 \
        [--selector-url http://127.0.0.1:8091] [--device cpu]

Prints the same ablation table as ``cairn eval``. Thresholds are the ones used with
the cross-encoder in production (floor -6, confident 1.0 on raw logits).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from cairn.adapters import CrossEncoderReranker, LlamaCppSelector, TransformerEmbedder
from cairn.evaluate import format_report, load_questions, run
from cairn.pipeline import Pipeline
from cairn.router import RouteConfig
from cairn.store import Store

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="BAAI/bge-m3")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--selector-url", default=None, help="llama.cpp server for borderline cases")
    ap.add_argument("--device", default=None)
    ap.add_argument("--top", type=int, default=1)
    args = ap.parse_args()

    store = Store()
    store.add_directory(HERE / "demo_corpus")
    emb = TransformerEmbedder(args.embedder, device=args.device)
    store.embed_all("dense", emb)
    pipe = Pipeline(store, {"dense": emb}, CrossEncoderReranker(args.reranker, device=args.device),
                    LlamaCppSelector(args.selector_url) if args.selector_url else None, RouteConfig())
    print(format_report(run(pipe, load_questions(HERE / "questions.json"), args.top)))


if __name__ == "__main__":
    main()
