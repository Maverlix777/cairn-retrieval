# Measurements

All numbers on this page come from one private benchmark. They are reported so the design
choices in this repository can be traced to evidence, not as a general claim about retrieval.

## Setup

* Corpus: a snapshot of about 41,000 text chunks (notes, task cards, an event log, messages).
  The corpus is private and is **not** part of this repository.
* Questions: 300. 240 have an answer in the corpus (a reference chunk and a reference phrase),
  60 have none.
* "In the list" = the reference chunk is among the 10 chunks the selector (or reader) gets to see.
* "Correct" = the right chunk was chosen and its reference phrase is in the text that was handed over.
* "False" = something was returned for one of the 60 unanswerable questions.
* Every row is one run. The same 300 questions were used to choose the design, so none of this
  is a held-out estimate. A difference of 3–6 questions out of 240 should be read as noise;
  significance was not tested.

## Latest run (snapshot of 19 Dec 2026, 41,111 chunks)

Reference chunk in the first K results, of 240 answerable questions, no selector:

| Method | First | In 4 | In 10 | In 20 |
|---|---:|---:|---:|---:|
| BM25 | 78 | 133 | 158 | 169 |
| BGE-M3 | 102 | 156 | 182 | 195 |
| BM25 + BGE-M3 | 116 | 171 | 198 | 208 |
| BM25 + BGE-M3 + Giga | 129 | 185 | 205 | 216 |
| three channels + reranker | 165 | 199 | 208 | 217 |

Sections 1–3 below are an earlier ablation on a pipeline that kept one chunk per file and dropped
chunks without a query word. The numbers there (158, 168, 173) are not comparable with this table.

## 1. What to index (BM25 + one dense channel, no reranker)

| Indexed text | Correct chunk in the list (of 240) |
|---|---:|
| chunk text only | 144 |
| chunk text + the file's title line | 158 |

Generated per-chunk descriptions (a day of GPU time to produce) added 2–3 questions to the best
configuration, within noise, and were dropped.

## 2. Channels and reranker

Chunk text + title line, reference chunk in the list of 10, of 240:

| Configuration | In the list |
|---|---:|
| BM25 only | 130 |
| dense embedder (small multilingual model) only | 102 |
| BM25 + BGE-M3 | 158 |
| BM25 + BGE-M3 + BGE-reranker-v2-m3 | 168 |
| BM25 + BGE-M3 + second embedder (Giga-480M) + reranker | **173** |

The reranker raised the list in 9 of the 10 channel combinations tried. Adding the second embedder
raised the list in every one of the four combinations tried (by 3–5 questions).

## 3. Two filters that looked sensible and were not

Starting from the 173 configuration and keeping the selector fixed:

| Change | In the list | Correct |
|---|---:|---:|
| baseline (one chunk per file, drop chunks without a query word) | 173 | 138 |
| keep chunks that contain no query word (a dense channel found them by meaning) | 196 | 143 |
| also drop the "one chunk per file" rule | 208 | 148 |

Both rules were removed; `Pipeline.ranked` has neither.

## 4. Who picks the chunk

Same list of 10 candidates for every row, strict display mode (`strict`, see section 5):

| Selector | Correct (of 240) | False (of 60) |
|---|---:|---:|
| 35B-class local model, one number out | 152 | 3 |
| reasoning model, 12 s per call | 160 | 6 |
| 8B local model, 10 candidates | 121 | 5 |
| 8B local model, 5 candidates | 132 | 6 |
| no model, always take the top chunk | 139 | 32 |
| no model, top chunk if reranker score ≥ −2.5 | 119 | 4 |

Wide display mode (`wide`), comparing the 35B-class selector with a hosted frontier model that
reads the top chunks itself and may answer "none":

| Reader | Correct (of 240) | False (of 60) |
|---|---:|---:|
| 35B-class selector, one chunk out | 178 | 3 |
| hosted model reads top 5 | 183 | 3 |
| hosted model reads top 10 | 190 | 2 |
| hosted model reads top 20 | 200 | 3 |

Reading: a model is mostly needed to **say no**. Without one, "always take the first" answers 32
of the 60 unanswerable questions. A small 8B selector alone is clearly worse than a large one at
picking (121 vs 152). In `route()` it is therefore used only for borderline cases, and the top
four chunks go out directly when the reranker score is confident. As a "no answer" detector the
8B model on 5 candidates said "none" for 53 of the 60 unanswerable questions and for 9 of 200
answerable ones (offline calculation).

## 5. Display rules

Same retrieval, same selector (35B-class), correct of 240:

| What is hidden in the returned text | Correct |
|---|---:|
| lines with paths, numbers of 5+ digits, words of 42+ characters (`strict`) | 152 |
| nothing but secret-like material (`wide`) | 178 |

Secrets (URLs, e-mail addresses, key-like tokens, `password:` style assignments) are removed in
both modes. This was the largest single gain measured in the study, and it was not a retrieval change.

## 6. Cost

Measured on one older data-centre GPU, retrieval stack alone (two embedders and the reranker on
40 candidate pairs): 0.52 s per query with an idle card, 1.08 s with the card shared. Peak memory
of the three models in one process, FP32: 6.7 GB. The 8B selector with 4 slots of 8k context and a
quantised KV cache: 7.4 GB. The 35B-class model needed four GPUs (36 GB) and was the main cost.
Extra slots for the 8B model did not help: throughput stayed at 30–35 questions per minute at 1, 4
and 8 parallel requests, because reading the prompt is 96 % of a call.

## What was not measured

* How often a reader model, given five chunks, picks the right one on **new** questions; the cascade
  thresholds were tuned on the same 300 questions.
* End-to-end answer quality (only "was the right chunk chosen").
* Behaviour on the live query stream, cold start, and sustained load.
