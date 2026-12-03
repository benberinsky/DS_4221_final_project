# DS 4221 Final Project - Aviation RAG

Question answering over six aviation handbooks (FAA, Airbus),
with cited handbook sections. Built for Advanced Databases for Data Science,
Fall 2026.

**Team:** Benjamin Berinsky, Stefan Regalia, Tyler Abele

## What it does

Answers factual and procedural questions that a student pilot or A&P mechanic
would ask, citing the handbook chapter and pages each answer came from.

Pipeline: PDF -> chunk -> embed (EmbeddingGemma) -> PostgreSQL + pgvector
(HNSW) -> top-k retrieval -> LLM answer with citations -> evaluation.

## Corpus

Six handbooks (3,696 pages). The PDFs are **not** committed to this repo.
Run `python src/download.py` to fetch them from the URLs listed in
`corpus_urls.txt`. Five are U.S. government works; the Airbus A350 manual is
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

Written with AI assistance (Claude): `docker-compose.yml`, `load_pg.py`,
`embed.py`, `retrieve.py`, and `generate.py`, plus the README's Embedding and
Retrieval sections.

_TODO: add the other AI-assisted files. Every team member must be able to
explain every line._

### Ingestion:

## Current setup (run from repo root)

`data/` (PDFs) and `aviation.db` are not in git. Rebuild them from the PDFs (Option A). This is the reproducible path.

### 1. Python environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pymupdf
```

### Option A: Rebuild from the PDFs (reproducible path)

**2. Download the six handbooks into `data/`**
```bash
mkdir -p data && cd data
curl -L -o phak.pdf https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/faa-h-8083-25c.pdf
curl -L -o afh.pdf  https://www.faa.gov/sites/faa.gov/files/regulations_policies/handbooks_manuals/aviation/airplane_handbook/00_afh_full.pdf
curl -L -o amta.pdf https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/FAA-H-8083-31B_Aviation_Maintenance_Technician_Handbook.pdf
curl -L -o amtg.pdf https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/amtg_handbook.pdf
curl -L -o amtp.pdf https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/amt_powerplant_handbook.pdf
cd ..
```
The Airbus manual blocks curl. Download it in a browser from Airbus's A350 "Aircraft Characteristics - Airport and Maintenance Planning" page and save it as `data/a350.pdf`. We use **Rev. Feb 01/26 (539 pages)**. The older 2023 file (496 pages) gives different A350 sections, so check the page count in step 3.

**3. Check page counts**
```bash
python -c "
import pymupdf, glob
for f in sorted(glob.glob('data/*.pdf')):
    print(f, len(pymupdf.open(f)), 'pages')
"
```
Expected: a350 539, afh 406, amta 1052, amtg 677, amtp 500, phak 522. If a file is only a few KB, the download failed. Re-download it in a browser.

**4. Run ingest**
```bash
python ingest.py aviation.db phak=data/phak.pdf afh=data/afh.pdf amta=data/amta.pdf amtg=data/amtg.pdf amtp=data/amtp.pdf a350=data/a350.pdf
```
Expected: 2,603 documents, 9,442 chunks. Use these exact names (`phak`, `afh`, ...). They become the start of every `doc_id`.

**5. Verify**
```bash
sqlite3 aviation.db "SELECT handbook, COUNT(*) AS docs, MAX(page_start) AS last_page FROM documents GROUP BY handbook;"
```
Expected:
```
a350|63|506
afh|251|373
amta|924|992
amtg|665|654
amtp|257|456
phak|443|450
```

### Option B (team only): shared copy
Team members can download `aviation.db` from the team Google Drive instead of rebuilding, put it in the repo root, and run step 5 to confirm it matches. It's not in git on purpose: it contains the Airbus manual's text, which we link to but don't redistribute publicly.

### Notes
- Aerodynamics for Naval Aviators is not included: the FAA link in the proposal is dead and the PDF is a scan with OCR text.
- If anyone changes `ingest.py`, push it and have everyone re-run step 4, so `doc_id`s stay in sync.
- The A350 manual's layout differs from the FAA handbooks (12 pt body text, section codes such as `2-7-0` instead of "Chapter N"), so `ingest.py` reads it with its own function, `build_sections_a350`. The FAA rules are unchanged. 19 of its 82 sections are drawings with one sentence of text; they fall under the 40-word minimum and are dropped.
- The team Drive copy of `aviation.db` (Option B) was built from the 2023 A350 file. Replace it with a rebuild before anyone uses Option B.
- Later steps (embed, index, retrieve, evaluate) will be added below as they're built.

### Embedding (EmbeddingGemma -> Postgres + pgvector)

**1. Install the packages and get access to the model**
```bash
pip install -r requirements.txt
```
EmbeddingGemma is gated. Accept the license at https://huggingface.co/google/embeddinggemma-300m, then log in with an access token:
```bash
hf auth login
```
(`hf` replaced the older `huggingface-cli` command.)

**2. Start Postgres and load the schema** (open Docker Desktop first)
```bash
docker compose up -d
docker compose exec -T db psql -U postgres -d aviation_rag < schema.sql
```

**3. Copy `documents` and `chunks` from `aviation.db` into Postgres**
```bash
python load_pg.py aviation.db
```

**4. Embed every chunk**
```bash
python embed.py
```
Re-running skips chunks that already have an embedding.

**5. Build the HNSW index and benchmark it**
```bash
python index.py
```
`index.py` builds `embeddings_hnsw_gemma300m`, times the build, and writes `results/index_benchmark.csv`.

Queries must be embedded with `model.encode_query(...)`, not `encode_document(...)`. The two add different prefixes, and mixing them lowers retrieval quality.

### Retrieval and answer generation

**1. Retrieve the top-k chunks for a question**
```bash
python retrieve.py "What causes an airplane to stall?" -k 5
```
Prints each chunk with its cosine distance and citation, for example `PHAK ch. 5, "Stalls", PDF p. 122`. The page is the PDF page where the section starts, not the printed page number.

**2. Install Ollama and the answer model (once)**
```bash
brew install ollama
brew services start ollama
ollama pull llama3.1:8b
```
The model download is about 5 GB. To try another model, pass `--model` or set `LLM_MODEL`.

`generate.py` talks to any OpenAI-compatible chat endpoint, configured like Lab 10's `micro_rag.py`. By default it uses local Ollama. To use the course endpoint instead, set these three variables (values from class):
```bash
export LLM_BASE_URL=<course endpoint URL>
export LLM_API_KEY=<course key>
export LLM_MODEL=<course model name>
```
The project rules allow the course endpoint or a local model. Do not use a paid API.

**3. Answer a question with citations**
```bash
python generate.py "What causes an airplane to stall?"
```
The answer cites excerpts as `[1]`, `[2]`, and so on, followed by a "Sources" list. Add `--show-context` to see every retrieved excerpt. Answers use temperature 0 and a fixed seed, so re-running gives the same answer.

