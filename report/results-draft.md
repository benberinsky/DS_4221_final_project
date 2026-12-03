# Results draft: embedding, indexing, retrieval, and generation

_Draft for the final report. Measured on Dec 1–3, 2026. All numbers come from a
**three-handbook build** (PHAK, AFH, RMH) and **single runs**. Re-run them on the
full six-handbook corpus before they go into the report. Retrieval quality
(recall@k, MRR) is not measured yet. See "Still to measure" at the end._

## Setup

| Item | Value |
|---|---|
| Hardware | Apple M4 Pro, 24 GB memory |
| Corpus in this build | 3 handbooks: PHAK (443 sections), AFH (251), RMH (78) |
| Documents / chunks | 772 / 2,872 |
| Chunking | 200-word windows, 40-word overlap (mean 176 words, max 200) |
| Embedding model | `google/embeddinggemma-300m`, 768 dimensions, normalized, run on CPU |
| Vector store | PostgreSQL 17 + pgvector 0.8.7 (Docker) |
| Index | HNSW, `m = 16`, `ef_construction = 64`, cosine distance, partial index on `model = 'embeddinggemma-300m'` |
| Answer model | `llama3.1:8b` in Ollama 0.20.5, temperature 0, seed 42, k = 5 |

## Embedding

We embedded every chunk with EmbeddingGemma's document prompt
(`encode_document`) and every question with its query prompt (`encode_query`).

**Finding: the Mac GPU produced NaN vectors.** Our first run used the Apple GPU
(PyTorch's `mps` device). It stored 1,024 vectors, then failed: pgvector
rejected a vector that contained NaN. We tested the failing group of 512 chunks:

| Condition | Chunks with NaN vectors |
|---|---|
| GPU (`mps`), batches of 32 | 259 of 512 |
| GPU (`mps`), the same 259 chunks one at a time | 0 |
| CPU, batches of 32 | 0 |

The fault appears only when the GPU encodes several chunks in one batch. We did
not find the root cause. We checked the 1,024 vectors that the GPU had already
stored: their cosine similarity to CPU vectors of the same chunks was 1.0000 for
all 1,024 (to four decimals). So the GPU's non-NaN output was correct, and we kept
those vectors.

**Decision: embed on the CPU.** The CPU embedded 512 chunks in 33 s and the
remaining 1,848 chunks in 78 s (about 24 chunks per second), so the GPU was not
needed at this corpus size. `embed.py` now runs on the CPU and checks every batch
for NaN or infinite values before it writes anything.

## Index

| Measure | Value |
|---|---|
| Vectors indexed | 2,872 |
| Build time | 0.57 s (one run) |
| Index size | 11 MB |
| `embeddings` table size (with TOAST) | 23 MB |
| Top-10 query, `EXPLAIN ANALYZE` | Index Scan on the HNSW index, 0.61 ms execution |

The index is partial (`WHERE model = 'embeddinggemma-300m'`) so that a second
embedding model can have its own index. Postgres uses a partial index only when
it can see that the query's `WHERE` clause matches. For that reason
`retrieve.py` and `index.py` write the model name into the SQL as a literal, not
as a bound parameter. We confirmed with `EXPLAIN` that `retrieve.py`'s query
(top-k on `embeddings`, then joins to `chunks` and `documents`) uses the HNSW
index.

## Query latency

Five questions, with both models already loaded in memory:

| Stage | Median | Range |
|---|---|---|
| Embed the question (CPU) | 47 ms | 44–49 ms (737 ms on the first question) |
| Retrieve: embed + HNSW search + joins | 48 ms | 43–64 ms |
| Generate the answer (`llama3.1:8b`) | 4.5 s | 3.4–5.2 s |

The vector search itself is a small part of the cost: `EXPLAIN ANALYZE` measured
0.61 ms for the index scan, and almost all of the 48 ms retrieval time is
embedding the question. Generation takes almost all of the end-to-end time.

The first question after a restart is much slower. From a fresh Python process
with Ollama idle, the first answer took 27 s end to end, because Ollama loads
the 4.9 GB model into memory. For the live demo, ask one warm-up question
first.

## Example answers

| Question | Top retrieved sections | Answer |
|---|---|---|
| What causes an airplane to stall? | PHAK "Stalls" (ranks 1, 2, 4), AFH "Stalls" (3), PHAK "T-Tail" (5) | Correct. 3 sentences, all cited. |
| How should a pilot manage risk before a flight? | PHAK "Managing Risks" (1), 3 RMH chapters (2–4), PHAK "Mitigating Risk" (5) | Relevant. 3 sentences, 1 uncited. |
| What are the four fundamentals of flight? | AFH ch. 3 "Chapter Summary" (1), "The Four Fundamentals" (2), "Introduction" (3) | Correct. 3 sentences, all cited. |
| What is the angle of attack? | PHAK "Angle of Intercept" (1), PHAK ch. 5 (2) | Correct definition, cited. 1 uncited paraphrase sentence. |
| What is the boiling point of hydraulic fluid in an Airbus A350? | PHAK "Hydraulic Systems" and other PHAK/AFH system sections | Refused correctly: "The provided handbook excerpts do not answer this question." |

Across the four answered questions, 9 of 11 sentences carry a `[n]` citation.
(Sentence counts come from a simple split on end punctuation.)

## Observations for the failure analysis

1. **Uncited sentences.** The prompt requires a citation after every sentence
   that uses an excerpt. The 8B model broke this rule in 2 of 11 sentences. One
   was a paraphrase of a cited sentence. The other added a fact (the SAFETY
   passenger briefing) without a citation. The answer-quality rubric or the LLM
   judge should check for this.
2. **Similar wording beats meaning.** For "What is the angle of attack?", the top
   chunk was PHAK's "Angle of Intercept", a navigation section. The correct
   chapter came second. The two phrases share most of their words.
3. **Unlabeled but correct sections.** For "What are the four fundamentals of
   flight?" (a shortened form of evaluation question 3), the top chunk was AFH
   ch. 3's "Chapter Summary". It contains the answer, but question 3's labels
   list only "Introduction" and "The Four Fundamentals". Scored against those
   labels, this ranking gets a reciprocal rank of 0.5 even though rank 1 is
   useful. Check whether the full question wording gives the same ranking. Document-level labels can under-count correct
   retrieval when a chapter repeats its content in a summary.
4. **One section can fill several of the k slots.** For the stall question, 3 of
   the top 5 chunks came from the same section. `evaluate.py` counts k in chunks,
   so recall@k can be lower than the number of useful sections suggests. Taking
   the top k unique documents is one configuration worth comparing.
5. **Retrieval always returns k chunks.** The A350 question is outside this
   corpus, but nearest-neighbor search still returned five hydraulic and system
   sections. Only the LLM's refusal stopped a wrong answer. A distance threshold
   could catch this before generation.

## Still to measure

- [ ] Rebuild on the full six-handbook corpus (9,312 chunks expected) and re-run
      every number above.
- [ ] Retrieval quality on our questions: `python evaluate.py` (recall@5,
      recall@10, MRR).
- [ ] The same metrics on the partner team's 10 questions, reported next to ours.
- [ ] Index benchmark: `python index.py` (exact baseline vs HNSW, recall vs
      latency across `ef_search`, QPS). Build time from more than one run.
- [ ] Answer quality: graded rubric or LLM judge, with human spot checks.
- [ ] At least two configurations compared (for example, k = 5 vs k = 10, or
      top-k chunks vs top-k unique documents).
