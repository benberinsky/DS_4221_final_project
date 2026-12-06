# Results draft: embedding, indexing, retrieval, and generation

_Draft for the final report. Measured on Dec 3, 2026, on the full six-handbook
corpus, unless a section says otherwise. Timings are single runs on one laptop.
Raw outputs: `results/index_benchmark.csv`, `results/eval_results_hnsw.csv`,
`results/eval_results_exact.csv`._

## Setup

| Item | Value |
|---|---|
| Hardware | Apple M4 Pro, 24 GB memory |
| Corpus | 6 handbooks, 3,696 pages: PHAK, AFH, AMT General, AMT Airframe, AMT Powerplant (FAA), A350 Aircraft Characteristics Rev. Feb 01/26 (Airbus) |
| Documents (sections) | 2,603: AMTA 924, AMTG 665, PHAK 443, AMTP 257, AFH 251, A350 63 |
| Chunks | 9,442 (200-word windows, 40-word overlap) |
| Embedding model | `google/embeddinggemma-300m`, 768 dimensions, normalized, run on CPU |
| Vector store | PostgreSQL 17 + pgvector 0.8.7 (Docker) |
| Index | HNSW, `m = 16`, `ef_construction = 64`, cosine distance, partial index on `model = 'embeddinggemma-300m'` |
| Answer model | `llama3.1:8b` in Ollama 0.20.5, temperature 0, seed 42, k = 5 |
| Evaluation set | 30 questions written by the team, labeled with 1–4 relevant sections each |

## Ingestion: the A350 manual needed its own parser

`ingest.py` finds sections with font rules tuned to the FAA handbooks: 10 pt body
text, bold 11–13 pt headings, and "Chapter N" title pages. The Airbus manual uses
12 pt body text and marks sections with codes such as `2-7-0`, so the FAA rules
found **0 sections** in it. We added a separate function for the A350 layout. It
found 82 section codes. 63 became documents (159 chunks). The other 19 are
drawings with one sentence of text (for example, "This section provides the
turning radii."), which fall under our 40-word minimum. We checked that the
change does not affect the FAA handbooks: a rebuild of PHAK produced the same
1,476 chunks, with identical text.

## Embedding

We embedded every chunk with EmbeddingGemma's document prompt
(`encode_document`) and every question with its query prompt (`encode_query`).

**Finding: the Mac GPU produced NaN vectors.** _(Measured on an earlier
three-handbook build.)_ Our first run used the Apple GPU (PyTorch's `mps`
device). It stored 1,024 vectors, then failed: pgvector rejected a vector that
contained NaN. We tested the failing group of 512 chunks:

| Condition | Chunks with NaN vectors |
|---|---|
| GPU (`mps`), batches of 32 | 259 of 512 |
| GPU (`mps`), the same 259 chunks one at a time | 0 |
| CPU, batches of 32 | 0 |

The fault appears only when the GPU encodes several chunks in one batch. We did
not find the root cause. The 1,024 vectors the GPU had already stored matched
CPU vectors of the same chunks (cosine similarity 1.0000 for all 1,024, to four
decimals), so the GPU's non-NaN output was correct.

**Decision: embed on the CPU.** On the full corpus, the CPU embedded 9,283 chunks
in 303 s (about 31 chunks per second) and the 159 A350 chunks in 10 s.
`embed.py` checks every batch for NaN or infinite values before it writes
anything.

## Index: HNSW vs exact search

`index.py` builds the index and compares it with two exact baselines, using the
30 evaluation questions as queries (k = 10). HNSW recall is measured against the
exact top 10.

| Method | `ef_search` | Recall@10 vs exact | Mean latency | p95 latency | Queries per second |
|---|---|---|---|---|---|
| Exact, NumPy (in memory) | – | 1.000 | 0.285 ms | 0.295 ms | 3,507 |
| Exact, Postgres sequential scan | – | 1.000 | 10.125 ms | 10.660 ms | 99 |
| HNSW | 10 | 0.943 | 0.339 ms | 0.426 ms | 2,949 |
| HNSW | 20 | 0.990 | 0.335 ms | 0.410 ms | 2,982 |
| HNSW | 40 (default) | 0.997 | 0.405 ms | 0.472 ms | 2,467 |
| HNSW | 80 | 1.000 | 0.576 ms | 0.710 ms | 1,736 |
| HNSW | 160 | 1.000 | 0.865 ms | 1.020 ms | 1,157 |
| HNSW | 320 | 1.000 | 1.335 ms | 1.649 ms | 749 |

Index build: **2.00 s** for 9,442 vectors; index size **37 MB**.

What the table shows:

- **Inside Postgres, HNSW is about 25 times faster than an exact scan** (0.405 ms
  vs 10.1 ms at the default `ef_search = 40`) and loses almost nothing: 0.997
  recall, or 1 of the 300 top-10 results.
- **`ef_search = 80` is the smallest setting with perfect recall** on these
  queries. It costs 0.17 ms more per query than the default.
- **At this corpus size, exact search in NumPy is as fast as HNSW.** 9,442 × 768
  floats fit in memory, and one matrix-vector product takes 0.3 ms. The index
  matters for Postgres-side search and for larger corpora, not for speed at our
  current scale. We should say this plainly in the report.

## Retrieval quality

The 30 questions, run through `evaluate.py`. k counts chunks, not unique
documents.

| Configuration | hit@5 | hit@10 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| HNSW, `ef_search = 40` | 0.900 | 0.900 | 0.842 | 0.883 | 0.781 |
| Exact (index disabled) | 0.900 | 0.900 | 0.842 | 0.875 | 0.781 |

(For the exact run we disabled index scans with
`PGOPTIONS="-c enable_indexscan=off"`. We confirmed from Postgres's statistics
that the HNSW run used the index for all 30 queries.)

The two configurations differ on one question. For question 2 ("What is the
angle of attack?"), HNSW returned a relevant chunk in 10th place that exact search
ranks 11th, so HNSW scores *higher* recall@10. This is chance, not an
improvement: approximate search returned a slightly different top 10. Its MRR
and hit rates are identical to exact search.

27 of 30 questions have a relevant section in the top 5. In 21 of these 27, the
first result is relevant. In the other 6, the first relevant section is at rank
2 (three questions), rank 3 (two), or rank 4 (one).

## Partner team's questions (held-out check)

The partner team wrote 10 questions about our corpus and labeled each with 1–5 of
our sections (`eval/partner_questions.csv`). We ran them through the same system,
with no changes, on Dec 6, 2026 (HNSW, `ef_search = 40`).

| Question set | n | hit@5 | hit@10 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|---|
| Ours | 30 | 0.900 | 0.900 | 0.842 | 0.883 | 0.781 |
| Partner team's | 10 | 1.000 | 1.000 | 0.930 | 0.950 | 0.767 |

Every partner question had a relevant section in the top 5. Six had one at rank 1,
two at rank 2 (p4, p9), and two at rank 3 (p3, p5). So the partner set has a higher
hit rate but a slightly lower MRR than ours.

We expected held-out questions to score lower, and they did not. Possible reasons,
which the report should weigh rather than assert:

- **The sample is small.** 10 of 10 vs 27 of 30 questions with a hit is a
  difference of 3 questions. It is not evidence that the system does better on
  unseen questions.
- **The partner questions are broad textbook topics** (the four forces, ground
  effect, density altitude). Each has a section whose title matches it closely.
  Our misses were narrower questions (a specific engine-start procedure, engine
  run-on).

Where the partner set loses rank, the labels may be part of the cause:

| Question | Labeled section(s) | What ranked above them |
|---|---|---|
| p3. Three types of airframe structural stresses | AMTA ch. 4 "Aircraft Metal Structural Repair" (rank 3) | AMTA ch. 1 "Major Structural Stresses" (ranks 1 and 2), not labeled |
| p5. Difference between a stall and a spin, and recovery | AFH ch. 5 "Stalls" (rank 3) | AFH ch. 13 "Spin Awareness and Stalls" (rank 1), not labeled |
| p4. Why a propeller is twisted from hub to tip | AMTP "Propeller Aerodynamic Process", PHAK "Basic Propeller Principles" (ranks 2, 3) | PHAK ch. 7 "Powerplant" (rank 1), not labeled |
| p9. How to determine density altitude | PHAK "Density Altitude" (rank 2), PHAK "Types of Altitude" (not in top 10) | PHAK ch. 4 "Pressure" (ranks 1, 3, 5) |

For p3 and p5, the unlabeled top result's title matches the question directly.
Someone should read those sections before the report counts them as wrong. This is
the same labeling issue as AFH's "Chapter Summary" for our question 3.

## Query latency and example answers

Six questions, with both models already loaded in memory:

| Stage | Median | Range |
|---|---|---|
| Embed the question (CPU) | 48 ms | 38–116 ms |
| Retrieve: embed + HNSW search + joins | 46 ms | 45–62 ms |
| Generate the answer (`llama3.1:8b`) | 5.0 s | 3.9–9.0 s |

Retrieval takes under 0.1 s, and the vector search itself is under 1 ms of that.
Generation takes almost all of the end-to-end time. The first question after a
restart is much slower: about 27 s on an earlier run, because Ollama loads the
4.9 GB model into memory. For the live demo, ask one warm-up question first.

| Question | Top retrieved sections | Answer |
|---|---|---|
| What causes an airplane to stall? | PHAK "Stalls" (ranks 1, 2, 4), AFH "Stalls" (3), PHAK "T-Tail" (5) | Correct. 3 sentences, all cited. |
| How should a pilot manage risk before a flight? | PHAK "Managing Risks" (1), PHAK "Mitigating Risk" (2, 4), AFH "Risk and Resource Management" (3, 5) | Relevant, but 4 of 9 sentences uncited. |
| What are the four fundamentals of flight? | AFH ch. 3 "Chapter Summary" (1), "The Four Fundamentals" (2), "Introduction" (3) | Correct, quoted from the excerpts with citations. |
| What is the angle of attack? | AMTA "Airfoil" (1), PHAK "Angle of Intercept" (2), PHAK ch. 5 (3), AMTG "Angle of Attack" (4) | Correct. 4 sentences, all cited. |
| What is the maximum takeoff weight of the A350-900? | A350 "General Aircraft Characteristics Data" (ranks 1–3, 5), A350 "Introduction" (4) | Gives 283,000 kg with a citation, then speculates about the ULR version without a citation. |
| What is the boiling point of hydraulic fluid in an Airbus A350? (not in the corpus) | Five A350 sections, distances 0.54–0.55 | Refused correctly: "The provided handbook excerpts do not answer this question." |

Across the five answered questions, 8 of 22 sentences have no `[n]` citation. One
of the 8 is an artifact of how we split sentences (the end of a quotation).
Sentence counts come from a simple split on end punctuation.

## Failure analysis

**The three retrieval misses** (no relevant section in the top 10) fail for
different reasons:

| Question | Labeled section | Where it ranks | Why it fails |
|---|---|---|---|
| 1. What is a ground roll meant to achieve? | AFH ch. 6 "Introduction" | 251st of 9,442 chunks | **Word overlap with other topics.** The top results are "Ground Loop" and "Ground Effect" sections. The labeled section mentions ground roll in one of its 3 chunks, inside a broader introduction to takeoffs. |
| 10. What should a pilot do if the turbine engine fails to start before attempting to start it again? | AMTG ch. 1 "Engine Fails to Start" | 13th (just outside the top 10) | **A long neighboring section wins.** Three chunks of "Ground Movement of Aircraft" from the same chapter fill the top 3. |
| 17. Why does my plane's engine keep running while the ignition is off, and what should be done to fix this? | AMTP ch. 11 "Troubleshooting Abnormal Operation" | 36th | **The answer was lost in ingestion.** The section's only chunk (168 words) is a safety disclaimer and an introduction. The troubleshooting list that follows it in the PDF is not in the stored text, so no retriever could find the answer. |

Question 17 is an ingestion problem, not a retrieval problem. Our font-based
parser keeps only body-size text, so tables and lists set in other fonts are
dropped. This likely affects other sections too.

**Answer-quality problems:**

1. **Uncited sentences.** The prompt requires a citation after every sentence
   that uses an excerpt. The 8B model broke this rule in 8 of 22 sentences in
   our examples. Most are summaries or restatements, but some add claims.
2. **Speculation.** In the A350 answer, the model wrote that the ULR version's
   maximum takeoff weight "can be inferred" to be higher. That is outside
   knowledge, which the prompt forbids. The answer-quality rubric or LLM judge
   should check for this.

**Retrieval behavior worth reporting:**

1. **One section can fill several of the k slots.** For the stall question, 3 of
   the top 5 chunks came from the same section. For question 10, the same thing
   pushed the relevant section out of the top 10. Taking the top k *unique
   documents* is a configuration worth comparing.
2. **Retrieval always returns k chunks.** The out-of-corpus A350 question still
   returned five A350 sections, and only the LLM's refusal prevented a wrong
   answer. Its nearest distances (0.54–0.55) were higher than the top distances
   for the in-corpus questions we inspected (0.27–0.46), so a distance threshold
   might catch such questions before generation. Six questions are too few to
   choose a threshold; test it on the full evaluation set first.
3. **Similar wording still ranks high.** PHAK's "Angle of Intercept" (a
   navigation section) ranks 2nd for "What is the angle of attack?".

## Still to measure

- [x] The partner team's 10 questions, reported next to ours (see above).
- [ ] Read the unlabeled top results for partner questions p3 and p5.
- [ ] Answer quality on all 30 questions: graded rubric or LLM judge, with human
      spot checks.
- [ ] A second configuration that changes retrieval results (for example,
      k = 5 vs k = 10, top-k chunks vs top-k unique documents, or a smaller
      chunk size). HNSW vs exact is already measured above.
- [ ] Index build time averaged over more than one run.
- [ ] Re-check the three misses after any change to ingestion (question 17 may
      need table text).
