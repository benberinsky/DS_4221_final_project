# DS 4221 Final Project - Aviation RAG

Question answering over aviation handbooks (FAA and Airbus), with cited handbook
sections. Built for Advanced Databases for Data Science, Fall 2026.

**Team:** Benjamin Berinsky, Stefan Regalia, Tyler Abele

## What it does

Answers factual and procedural questions that a student pilot or A&P mechanic would
ask, and cites the handbook chapter and PDF page each answer came from.

Pipeline: PDF -> chunk -> embed (EmbeddingGemma) -> PostgreSQL + pgvector (HNSW)
-> top-k retrieval -> LLM answer with citations -> evaluation.

## Corpus

Six handbooks, 3,696 pages, ingested into 2,603 sections ("documents") and 9,442
chunks (200 words, 40-word overlap).

| Key  | Handbook                                              | Publisher | Pages |
|------|-------------------------------------------------------|-----------|-------|
| phak | Pilot's Handbook of Aeronautical Knowledge            | FAA       | 522   |
| afh  | Airplane Flying Handbook                              | FAA       | 406   |
| amta | Aviation Maintenance Technician Handbook - Airframe   | FAA       | 1,052 |
| amtg | Aviation Maintenance Technician Handbook - General    | FAA       | 677   |
| amtp | Aviation Maintenance Technician Handbook - Powerplant | FAA       | 500   |
| a350 | A350-900/-1000 Aircraft Characteristics               | Airbus    | 539   |

Our proposal listed a seventh handbook, *Aerodynamics for Naval Aviators* (U.S. Navy).
It is not included: the FAA link in the proposal is dead and the available PDF is a
scan with OCR text.

The PDFs and `aviation.db` are **not** in this repo. Five of the six are U.S.
government works. The Airbus manual is publicly posted by Airbus and is linked, not
redistributed, which is also why `aviation.db` (it contains the Airbus text) stays out
of git.

## Repo layout

```
schema.sql         four tables: documents, chunks, embeddings, eval_questions
docker-compose.yml Postgres 17 with pgvector
ingest.py          PDFs -> sections and chunks (FAA font rules plus an A350 parser; SQLite file aviation.db)
load_pg.py         aviation.db -> Postgres (documents, chunks)
embed.py           chunks -> EmbeddingGemma vectors in Postgres
index.py           builds the HNSW index; benchmarks it against exact search
retrieve.py        question -> top-k chunks with citations
generate.py        retrieve, then ask an LLM for a cited answer
load_questions.py  eval/questions.csv -> eval_questions table
evaluate.py        retrieval metrics: hit@k, recall@k, MRR
eval/questions.csv 30 evaluation questions, labels, authors, reference answers
results/           benchmark output written by index.py (generated)
report/            final report draft
```

## Tables

- `documents(doc_id PK, source, title, ingested_at, handbook, publisher, chapter, section, page_start, page_end, url)`:
  one row per handbook section (a heading and the text under it).
- `chunks(chunk_id PK, doc_id FK, ordinal, text, n_tokens, chunk_config)`: fixed word
  windows. `chunk_id` includes the chunk configuration (for example `w200o40`), so
  re-chunking never reuses an id. `n_tokens` counts words, not model tokens.
- `embeddings(chunk_id FK, model, dim, vector; PK (chunk_id, model))`: 768-dimension
  EmbeddingGemma vectors, normalized.
- `eval_questions(q_id PK, question, relevant_doc_ids, author, reference_answer)`:
  labeled at the document level so re-chunking does not invalidate labels. A trigger
  rejects any `relevant_doc_ids` entry that is not in `documents`.

## Setup

Requirements: Python 3.12, Docker, and (for answers) Ollama or the course LLM endpoint.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d
docker compose exec -T db psql -U postgres -d aviation_rag < schema.sql
```

EmbeddingGemma is gated. Accept the license at
https://huggingface.co/google/embeddinggemma-300m, then run `hf auth login`.

## Rebuild from scratch

**1. Download the PDFs into `data/`.**

```bash
mkdir -p data && cd data
curl -L -o phak.pdf https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/faa-h-8083-25c.pdf
curl -L -o afh.pdf https://www.faa.gov/sites/faa.gov/files/regulations_policies/handbooks_manuals/aviation/airplane_handbook/00_afh_full.pdf
curl -L -o amta.pdf https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/FAA-H-8083-31B_Aviation_Maintenance_Technician_Handbook.pdf
curl -L -o amtg.pdf https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/amtg_handbook.pdf
curl -L -o amtp.pdf https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/amt_powerplant_handbook.pdf
curl -L -o a350.pdf "https://mediaassets.airbus.com/pm_38_787_787482-4sir0n2x4f.pdf?fileName=a350-aircraft-characteristics-airport-and-maintenance-planning.pdf"
cd ..
```

The A350 file is *Aircraft Characteristics – Airport and Maintenance Planning*,
Rev. Feb 01/26 (539 pages). Do not use the older 2023 file (496 pages): it gives
different A350 sections and `doc_id`s. Check that you have the same file:

```bash
shasum -a 256 data/a350.pdf
# 3e09c9da43c910991b7044d7c0187f989f854e5d20bab72d1bfa39a932840edc
```

If a PDF is only a few KB, the download failed; re-download it in a browser. Expected
page counts: a350 539, afh 406, amta 1052, amtg 677, amtp 500, phak 522.

**2. Ingest, then load into Postgres.**

```bash
python ingest.py aviation.db phak=data/phak.pdf afh=data/afh.pdf amta=data/amta.pdf amtg=data/amtg.pdf amtp=data/amtp.pdf a350=data/a350.pdf
python load_pg.py aviation.db
```

Expected: 2,603 documents and 9,442 chunks. Use these exact keys; they become the start
of every `doc_id`. Sections per handbook: a350 63, afh 251, amta 924, amtg 665,
amtp 257, phak 443.

Team members can instead download `aviation.db` from the team Google Drive. If anyone
changes `ingest.py`, everyone must re-run ingestion so `doc_id`s stay in sync.

**3. Embed every chunk.** On the CPU (the Mac GPU returned NaN vectors in batches),
about 5 minutes on an Apple M4 Pro. Re-running skips chunks that are already embedded.

```bash
python embed.py
```

**4. Build the HNSW index and benchmark it.**

```bash
python index.py
```

Builds `embeddings_hnsw_gemma300m` (m=16, ef_construction=64 by default), times the
build, and compares HNSW at several `ef_search` values with exact numpy and Postgres
scans (recall@10, latency, queries per second). Output: `results/index_benchmark.csv`.
Add `--random-queries 200` for steadier timing numbers.

## Ask a question

Retrieve the top-k chunks:

```bash
python retrieve.py "What causes an airplane to stall?" -k 5
```

Generate a cited answer:

```bash
python generate.py "What causes an airplane to stall?"
```

`generate.py` talks to any OpenAI-compatible chat endpoint. By default it uses local
Ollama (`llama3.1:8b`; install with `brew install ollama`, `brew services start ollama`,
`ollama pull llama3.1:8b`). To use the course endpoint, set `LLM_BASE_URL`,
`LLM_API_KEY` and `LLM_MODEL`. Answers use temperature 0 and a fixed seed. The answer
cites excerpts as `[1]`, `[2]` and lists the sources it used; add `--show-context` to
see every retrieved excerpt. The cited page is the PDF page where the section starts,
not the printed page number.

Queries are embedded with `encode_query` and documents with `encode_document`. The two
add different prefixes; mixing them lowers retrieval quality.

## Evaluation

**Question set.** 30 questions in `eval/questions.csv`, written by team members who read
the source sections. Each has `relevant_doc_ids` (every section that answers it), an
author, and a reference answer. Labels were found by searching the chunk text for
phrases from each answer and reading the matching sections.

```bash
python load_questions.py eval/questions.csv
python load_questions.py eval/partner_questions.csv
```

`eval/partner_questions.csv` holds the partner team's 10 questions (`q_id` p1–p10,
author `Partner`). Both files load into the same `eval_questions` table.

**Retrieval.** hit@5, hit@10, recall@5, recall@10 and MRR against the document-level
labels. `k` counts chunks, not unique documents. Report our questions and the partner
team's separately:

```bash
python evaluate.py --exclude-author Partner --out results/eval_results_own.csv
python evaluate.py --author Partner --out results/eval_results_partner.csv
```

Plain `python evaluate.py` scores all 40 questions together and writes
`eval_results.csv`. `--ef` sets `hnsw.ef_search` for the run.

**Answer quality.** Answers come from `generate.py`. Each is scored on a 3-point rubric
(correct, partial, wrong) against the question's reference answer, with human
verification. _TODO: state whether scoring was done by an LLM judge, by hand, or both._

**Performance.** Index build time, queries per second, and recall@10 against latency
across `hnsw.ef_search`, compared with an exact scan: `python index.py`.

**Held-out check.** 10 questions from our partner team are run through the same
scripts and reported separately from our own.

## Results

Measured Dec 3-6, 2026 on an Apple M4 Pro (24 GB) over the full six-handbook corpus
(9,442 chunks). Retrieval uses HNSW at `ef_search = 40`; `k` counts chunks. Timings are
single runs on one laptop.

**Retrieval quality**

| Question set    | n  | hit@5 | hit@10 | recall@5 | recall@10 | MRR   |
|-----------------|----|-------|--------|----------|-----------|-------|
| Ours            | 30 | 0.900 | 0.900  | 0.842    | 0.883     | 0.781 |
| Partner team's  | 10 | 1.000 | 1.000  | 0.930    | 0.950     | 0.767 |

Exact search (index disabled) gives the same hit rates and MRR on our questions, with
recall@10 of 0.875. Three of our 30 questions have no relevant section in the top 10:
Q1 (ground roll), Q10 (turbine restart) and Q17 (engine run-on). Q17 fails because its
answer was never ingested (see Known limitations). All 10 partner questions have a
relevant section in the top 5.

The partner labels were written by our team. For p3 and p5, the top-ranked section was
not labeled but its title matches the question, so the partner scores may be slightly
understated. The 10-question sample is too small to say the system does better on unseen
questions.

**Index: HNSW vs exact search** (our 30 questions as queries, k = 10)

| Method                          | ef_search | recall@10 vs exact | mean ms | QPS   |
|---------------------------------|-----------|--------------------|---------|-------|
| Exact, NumPy (in memory)        | -         | 1.000              | 0.285   | 3,507 |
| Exact, Postgres sequential scan | -         | 1.000              | 10.125  | 99    |
| HNSW                            | 10        | 0.943              | 0.339   | 2,949 |
| HNSW                            | 20        | 0.990              | 0.335   | 2,982 |
| HNSW                            | 40        | 0.997              | 0.405   | 2,467 |
| HNSW                            | 80        | 1.000              | 0.576   | 1,736 |
| HNSW                            | 160       | 1.000              | 0.865   | 1,157 |
| HNSW                            | 320       | 1.000              | 1.335   | 749   |

Index build: 2.00 s for 9,442 vectors; index size 37 MB. Inside Postgres, HNSW at
`ef_search = 40` is about 25 times faster than an exact scan. At this corpus size,
exact search in NumPy is as fast as HNSW.

**Answer quality (correct / partial / wrong):** _TODO_

## Known limitations

- Tables and small print are dropped during PDF extraction (`ingest.py` keeps only body
  text and captions). One of our questions (the troubleshooting-table answer on engine
  run-on) fails for this reason; retrieval cannot return text that was never chunked.
- Section boundaries for the FAA handbooks come from font-size rules. Those rules found
  0 sections in the Airbus manual, so it has its own parser (section codes such as
  `2-7-0`). It yields 63 sections; 19 section codes are drawings with under 40 words of
  text and fall below the minimum.
- The Navy aerodynamics handbook from the proposal is not included.

## Contributions

All three of us wrote evaluation questions and worked together on the architecture and
design decisions.

**Ben** led the partner-team question swap and its evaluation, and led the
writing of the evaluation questions.

**Stefan** led the analysis of the evaluation results on our own questions.

**Tyler** led the writing and running of the pipeline scripts.

## AI assistance

Written with AI assistance: `ingest.py`, `index.py`, `docker-compose.yml`, `schema.sql`,
`load_pg.py`, `embed.py`, `retrieve.py`, `generate.py`, `load_questions.py`,
`evaluate.py`, and parts of this README.

The evaluation questions and their reference answers were written by team members who
read the handbooks. Document labels were chosen by the team after reading the matching
sections.
