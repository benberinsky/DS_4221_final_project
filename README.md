# DS 4221 Final Project - Aviation RAG

Question answering over seven aviation handbooks (FAA, U.S. Navy, Airbus),
with cited handbook sections. Built for Advanced Databases for Data Science,
Fall 2026.

**Team:** Benjamin Berinsky, Stefan Regalia, Tyler Abele

## What it does

Answers factual and procedural questions that a student pilot or A&P mechanic
would ask, citing the handbook chapter and pages each answer came from.

Pipeline: PDF -> chunk -> embed (EmbeddingGemma) -> PostgreSQL + pgvector
(HNSW) -> top-k retrieval -> LLM answer with citations -> evaluation.

## Corpus

Seven handbooks (4,087 pages). The PDFs are **not** committed to this repo.
Run `python src/download.py` to fetch them from the URLs listed in
`corpus_urls.txt`. Six are U.S. government works; the Airbus A350 manual is
publicly posted by Airbus and is linked, not redistributed.

## Setup

Requirements: Python 3.12+, Docker.

```bash
git clone <repo-url> && cd aviation-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

docker compose up -d                 # Postgres + pgvector
psql -h localhost -U postgres -d aviation_rag -f schema.sql
```

## Reproduce the results

```bash
python src/download.py               # 1. fetch the PDFs
python src/ingest.py                 # 2. documents + chunks tables
python src/embed.py                  # 3. embeddings table
python src/index.py                  # 4. build HNSW index, log build time
python src/retrieve.py "What causes an airplane to stall?"
python src/generate.py "What causes an airplane to stall?"
python src/evaluate.py               # 5. recall@5, recall@10, MRR, rubric
python src/benchmark.py              # 6. QPS and recall@10 vs ef_search
```

## Repo layout

```
schema.sql          four tables: documents, chunks, embeddings, eval_questions
src/                pipeline scripts (one per stage)
eval/questions.csv  30+ questions, authors, relevant doc IDs
notebooks/          exploration and report figures only
report/             final report
```

## Evaluation

- **Retrieval:** recall@5, recall@10, MRR against document-level labels.
- **Answer quality:** 3-point rubric (correct, partial, wrong) scored by an
  LLM judge, with human spot checks.
- **Performance:** index build time, queries per second, recall@10 vs latency
  across `hnsw.ef_search` settings, compared with an exact scan baseline.
- **Held-out check:** 10 questions from our partner team, reported next to our
  own results.

## Results

_TODO: fill in tables after the workshop._

## Contributions

_TODO: one paragraph per member._

## AI assistance

_TODO: list which code was AI-assisted. Every team member must be able to
explain every line._

