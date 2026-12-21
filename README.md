# Cairn

Hybrid retrieval for LLM agents: several candidate channels, rank fusion, a cross-encoder
reranker, an optional small local LLM that decides borderline cases (and is allowed to say
"no answer"), and a resident service so models are loaded once.

It is the cleaned-up core of a memory-search system that runs in my own agent setup (about 41,000
text chunks of notes and task records), designed and operated with AI coding agents.
The deployed system's corpus and benchmark are private; this repository contains the pipeline, a
dependency-free demo with a fictional corpus, adapters for real models, tests, and the measured
numbers behind the design decisions ([docs/measurements.md](docs/measurements.md)).

```mermaid
flowchart LR
    Q[query] --> B[BM25]
    Q --> C[title catalog]
    Q --> D[dense embedders]
    B --> F[RRF fusion]
    C --> F
    D --> F
    F --> R[cross-encoder rerank]
    R --> T{route}
    T -- "confident" --> A[top 4 chunks]
    T -- "borderline" --> S[small local LLM:<br/>pick 1 of 10, or none]
    S --> A
    T -- "no evidence" --> N[empty answer]
```

The agent gets at most four chunks; a human reader gets up to twenty. Details in
[docs/architecture.md](docs/architecture.md).

## What is in the box

| | |
|---|---|
| `cairn.store` | SQLite store: chunks, FTS5 index, per-channel vector matrices; stale vectors are never served |
| `cairn.fusion` | BM25, catalog and dense channels, reciprocal-rank fusion |
| `cairn.router` | pure routing function: floor, confidence threshold, audience limits, selector window |
| `cairn.pipeline` | the whole chain, with a per-stage trace in every answer |
| `cairn.scrub` | removes secret-like material from returned text (`wide` and `strict` modes) |
| `cairn.service` | resident Unix-socket service: private socket, peer-uid check, one query at a time, deadlines |
| `cairn.adapters` | BGE-M3-style embedder, BGE-reranker-style cross-encoder, llama.cpp selector with grammar-constrained output |
| `cairn.evaluate` | recall of the candidate list and false-answer rate on a question file |

Core runs on Python 3.10+ and numpy. Real models are optional (`pip install ".[models]"`).

## Try it (no GPU, no downloads)

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e .

cairn index examples/demo_corpus --db demo.db        # 12 fictional documents
cairn search --db demo.db "How many scans can the driver app keep offline?"
cairn eval --db demo.db --questions examples/questions.json

python -m unittest discover -s tests -t . -v           # 31 tests
```

Resident service:

```sh
cairn serve --db demo.db &                              # socket: $XDG_RUNTIME_DIR/cairn/reader.sock
cairn ask "When do drivers receive their routes in the app?"
```

With real models (BGE-M3, BGE-reranker-v2-m3, and optionally a llama.cpp server for the selector):

```sh
pip install ".[models]"
python examples/real_models.py --embedder BAAI/bge-m3 --reranker BAAI/bge-reranker-v2-m3 \
       --selector-url http://127.0.0.1:8080
```

## What the demo shows, and what it does not

The demo corpus has 13 chunks, so it cannot rank retrieval strategies at scale; it checks that the
plumbing and the routing behave. 24 answerable and 10 unanswerable questions, correct chunk at rank 1
(`cairn eval`, defaults):

| Configuration | Stand-ins (numpy only) | Real models (BGE-M3 + BGE-reranker-v2-m3) |
|---|---:|---:|
| BM25 only | 19 / 24 | 19 / 24 |
| BM25 + catalog | 18 / 24 | 18 / 24 |
| dense channel(s) only | 17 / 24 | 22 / 24 |
| all channels fused (RRF) | 19 / 24 | 19 / 24 |
| fused + rerank | 21 / 24 | 23 / 24 |
| agent route returns a correct chunk | 20 / 24 | 21 / 24 |
| agent route answers an unanswerable question | 2 / 10 | 2 / 10 |

The "real models" column used the real selector (an 8B model behind llama.cpp) for borderline cases;
the stand-in column uses a word-overlap selector. Both columns are one run on a tiny corpus;
do not read the ordering as a ranking of methods.

## Measured on the private benchmark (about 41k chunks, 300 questions)

Single runs, design choices made on the same questions, 3–6 questions of 240 is noise. Full tables and
caveats in [docs/measurements.md](docs/measurements.md).

* Latest run (snapshot of 19 Dec 2026, 41,111 chunks, 240 answerable questions), correct chunk among the
  top 10: BM25 + BGE-M3 **198**, + second embedder 205, + reranker **208** (top 4: 171 / 185 / 199).
* Earlier ablation on the older pipeline (one chunk per file, drop chunks without a query word), top 10:
  BM25 + one embedder 158, + reranker 168, + a second embedder 173. Indexing the title line with
  each chunk: 144 → 158. Different pipeline from the latest run, so the two series are not comparable.
* Two plausible filters cost accuracy and were removed: "chunk must contain a query word"
  (+23 questions in the list when removed) and "one chunk per file" (+12).
* A small 8B model as the selector is clearly worse than a large one (121 vs 152 correct) and no model
  at all answers 32 of 60 unanswerable questions, so it is used only for borderline scores and as a
  "no answer" detector.
* Showing paths and long numbers instead of hiding them raised correct answers from 152 to 178 with the
  same retrieval. Secrets are removed in both modes.
* Retrieval stack cost: about 0.5 s per query on one older data-centre GPU; 6.7 GB for three models.

## Honest limits

* The numbers above are from a private corpus I cannot publish; the code here is verified by its tests
  and the fictional demo only.
* The stand-in embedders, reranker and selector are deliberately simple. They are not the models behind
  the measurements.
* Not measured: behaviour on new questions for the tuned thresholds, end-to-end answer quality, sustained load.
* Adapters were smoke-tested once against BGE-M3, BGE-reranker-v2-m3 and an 8B model behind llama.cpp
  on one machine; they are not exercised in CI.
* `cairn serve` is for a single trusted user on one machine (Unix socket, uid check). It is not a
  network service.

## License

MIT, see [LICENSE](LICENSE).
