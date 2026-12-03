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
| a350 | A350 Aircraft Characteristics, Rev. Feb 01/26         | Airbus    | 539   |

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
ingest.py          PDFs -> sections and chunks (SQLite file aviation.db)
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
cd ..
```

The Airbus manual blocks curl. Download it in a browser from Airbus's A350
"Aircraft Characteristics - Airport and Maintenance Planning" page and save it as
`data/a350.pdf`. We use **Rev. Feb 01/26 (539 pages)**. The older 2023 file
(496 pages) gives different A350 sections, so check the page count.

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

The A350 manual's layout differs from the FAA handbooks (12 pt body text, section codes
such as `2-7-0` instead of "Chapter N"), so `ingest.py` reads it with its own function,
`build_sections_a350`. The FAA rules are unchanged.

Team members can instead download `aviation.db` from the team Google Drive, but the
Drive copy was built from the 2023 A350 file; replace it with a rebuild first. If anyone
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
```

**Retrieval.** hit@5, hit@10, recall@5, recall@10 and MRR against the document-level
labels. `k` counts chunks, not unique documents. Per-question output goes to
`eval_results.csv`.

```bash
python evaluate.py
python evaluate.py --ef 40
```

`--ef` sets `hnsw.ef_search` for the run.

**Answer quality.** Answers come from `generate.py`. Each is scored on a 3-point rubric
(correct, partial, wrong) against the question's reference answer, with human
verification. _TODO: state whether scoring was done by an LLM judge, by hand, or both._

**Performance.** Index build time, queries per second, and recall@10 against latency
across `hnsw.ef_search`, compared with an exact scan: `python index.py`.

**Held-out check.** 10 questions from our partner team are run through the same
scripts and reported separately from our own.

## Results

Measured Dec 3, 2026 on an Apple M4 Pro, full corpus (9,442 chunks), single runs.
Details and failure analysis: `report/results-draft.md`.

| Metric (our 30 questions) | HNSW (ef_search = 40) | Exact (index off) |
|---------------------------|-----------------------|-------------------|
| hit@5 / hit@10            | 0.900 / 0.900         | 0.900 / 0.900     |
| recall@5 / recall@10      | 0.842 / 0.883         | 0.842 / 0.875     |
| MRR                       | 0.781                 | 0.781             |

The exact run used `PGOPTIONS="-c enable_indexscan=off" python evaluate.py`.

| ef_search | recall@10 vs exact | mean ms | QPS |
|-----------|--------------------|---------|-----|
| exact (numpy) | 1.000 | 0.285 | 3,507 |
| exact (Postgres scan) | 1.000 | 10.125 | 99 |
| 10        | 0.943              | 0.339   | 2,949 |
| 20        | 0.990              | 0.335   | 2,982 |
| 40        | 0.997              | 0.405   | 2,467 |
| 80        | 1.000              | 0.576   | 1,736 |
| 160       | 1.000              | 0.865   | 1,157 |
| 320       | 1.000              | 1.335   | 749 |

Index build time and size: 2.00 s, 37 MB (m=16, ef_construction=64).

Answer quality (correct / partial / wrong): _TODO_.

Partner team's questions: _TODO_.

## Known limitations

- Tables and small print are dropped during PDF extraction (`ingest.py` keeps only body
  text and captions). One of our questions (the troubleshooting-table answer on engine
  run-on) fails for this reason; retrieval cannot return text that was never chunked.
- Section boundaries come from font-size rules tuned on the FAA handbooks. The Airbus
  manual has its own rules (`build_sections_a350`). 19 of its 82 sections are drawings
  with one sentence of text; they fall under the 40-word minimum and are dropped.
- The Navy aerodynamics handbook from the proposal is not included.

## Contributions

_TODO: one paragraph per member._

## AI assistance

Written with AI assistance (Claude): `docker-compose.yml`, `schema.sql`, `load_pg.py`,
`embed.py`, `retrieve.py`, `generate.py`, `load_questions.py`, `evaluate.py`, and
parts of this README.

The evaluation questions and their reference answers were written by team members who
read the handbooks. Document labels were chosen by the team after reading the matching
sections.

Also AI-assisted: the A350 parser in `ingest.py` (`build_sections_a350`) and a one-line
fix in `index.py` (converting pgvector `Vector` objects to NumPy arrays).

_TODO: confirm whether the rest of `ingest.py` and `index.py` were AI-assisted and list
them here.
Every team member must be able to explain every line._
