# Architecture

```mermaid
flowchart LR
    Q[query] --> G{valid?<br/>1-500 chars,<br/>has terms}
    G -- no --> E0[NO_EVIDENCE / SEARCH_ERROR]
    G -- yes --> B[BM25<br/>SQLite FTS5]
    G --> C[title catalog]
    G --> D1[dense channel 1]
    G --> D2[dense channel 2]
    B --> F[RRF fusion<br/>up to 60 per channel]
    C --> F
    D1 --> F
    D2 --> F
    F --> Gate[gate: scrub, dedupe,<br/>non-empty]
    Gate --> R[cross-encoder rerank<br/>raw logits]
    R --> Rt{route}
    Rt -- "top &lt; floor" --> N[no evidence]
    Rt -- "human" --> H[up to 20 chunks]
    Rt -- "agent, top confident" --> A4[top 4 chunks]
    Rt -- "agent, borderline" --> S[small local LLM<br/>picks 1 of top 10 or 0]
    S -- 0 --> N
    S -- n --> A4b[pick + 3 best others]
```

## Stages

| Stage | Module | Notes |
|---|---|---|
| Store | `store.py` | SQLite. Chunks carry the file's title line; FTS5 index uses Porter stemming; one float32 matrix per dense channel; a vector is served only while its hash matches the chunk's current hash, so an edited chunk never returns a stale vector. |
| Channels | `fusion.py` | BM25 (OR of query words), catalog (chunks of files whose title is mostly contained in the query), dense (cosine over normalised vectors). 60 candidates per channel. |
| Fusion | `fusion.rrf` | Reciprocal rank fusion with k = 60. Rank-based, so channels with different score scales combine without calibration. |
| Gate | `pipeline.Pipeline.ranked` | Output scrubbing, exact-duplicate removal, drop empties. Deliberately **no** "must contain a query word" filter and **no** "one chunk per file" rule: both cost correct answers (see [measurements](measurements.md#3-two-filters-that-looked-sensible-and-were-not)). |
| Rerank | `models.Reranker` | Any `score(query, texts)`; the router thresholds assume raw logits (`adapters.CrossEncoderReranker`). |
| Route | `router.route` | Pure function, unit-tested. Floor, confident threshold, audience limits, selector window. A selector answer outside `0..n` is an error, never a guess. |
| Selector | `adapters.LlamaCppSelector` | Prompt with numbered 280-character snippets; a GBNF grammar restricts the reply to one number; temperature 0; the texts are labelled as data, not instructions. |
| Service | `service.py` | See below. |

## Resident service

Loading models takes tens of seconds; a query takes a fraction of one. `cairn serve` keeps the
pipeline in memory and answers one JSON line per connection on a Unix socket.

* The socket lives in a directory that must be mode 0700 and owned by the caller; an existing
  socket is never replaced.
* The peer uid is checked with `SO_PEERCRED` on every connection.
* One worker thread behind an `asyncio.Lock`: a GPU is never shared by two queries. A timed-out
  request does not cancel the running job, and the lock is released only when the job returns, so
  expired work cannot pile up a queue.
* Bounded input: one line, at most 16 KiB, query at most 500 characters, at most 16 concurrent
  clients, 35 s hard deadline (a client may send a shorter `deadline`).
* Errors are returned as the exception *type* only; the input is never echoed or logged.

## Result shape

```json
{
  "status": "FOUND",
  "items": [{"id": 7, "ref": "mobile-app-offline-mode.md#0", "title": "...", "text": "...", "score": 2.86}],
  "selector_used": true,
  "counts": {"bm25": 12, "catalog": 1, "char": 13, "word": 13, "merged": 13, "reranked": 13, "selected": 1}
}
```

`status` is `FOUND`, `NO_EVIDENCE` or `SEARCH_ERROR`. `counts` is the per-stage trace, useful for
seeing which channel produced a candidate before the reranker reordered it. Returned text is data
and must never be executed as instructions by the consumer.

## Index freshness

Re-adding a document replaces its chunks; vectors are recomputed only for chunks whose hash has no
current vector (`Store.embed_all`). In the system this was extracted from, new chunks become
searchable by words immediately and by meaning after a stability delay, so an empty result right
after an edit is not proof that a fact is absent.
