-- Aviation RAG: schema for PostgreSQL + pgvector
-- Run once:  psql -U postgres -d aviation_rag -f schema.sql

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per source unit. We recommend one row per CHAPTER (or section),
-- not per handbook, so recall@k against relevant_doc_ids is meaningful.
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,          -- e.g. 'amt-airframe-ch07'
    source      TEXT NOT NULL,             -- file name or URL of the PDF
    title       TEXT NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    handbook    TEXT NOT NULL,             -- e.g. 'AMT Airframe'
    publisher   TEXT NOT NULL,             -- FAA, U.S. Navy, Airbus
    chapter     TEXT,
    section     TEXT,
    page_start  INT,
    page_end    INT,
    url         TEXT
);

-- chunk_id must be stable across runs. Build it from doc_id + chunk_config
-- + ordinal (e.g. 'amt-airframe-ch07|c512o64|0042') so re-chunking never
-- reuses an id for different text.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id),
    ordinal      INT  NOT NULL,            -- position within the document
    text         TEXT NOT NULL,
    n_tokens     INT  NOT NULL,
    chunk_config TEXT NOT NULL,            -- e.g. 'c512o64' = 512 tokens, 64 overlap
    UNIQUE (doc_id, chunk_config, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks(doc_id);

-- Vector dimension is fixed per column. 768 matches EmbeddingGemma's full
-- output; change it here if you truncate dimensions.
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id),
    model    TEXT NOT NULL,                -- e.g. 'embeddinggemma-300m'
    dim      INT  NOT NULL,
    vector   vector(768) NOT NULL,
    PRIMARY KEY (chunk_id, model)
);

-- Questions are labeled at the DOCUMENT level, so re-chunking never
-- invalidates a label.
CREATE TABLE IF NOT EXISTS eval_questions (
    q_id              TEXT PRIMARY KEY,
    question          TEXT NOT NULL,
    relevant_doc_ids  TEXT[] NOT NULL,
    author            TEXT NOT NULL,       -- who read the source and wrote it
    CHECK (cardinality(relevant_doc_ids) >= 1)
);

-- Postgres cannot put a foreign key on array elements, so validate with a
-- trigger: every id in relevant_doc_ids must exist in documents.
CREATE OR REPLACE FUNCTION check_relevant_docs() RETURNS trigger AS $$
DECLARE
    missing TEXT;
BEGIN
    SELECT d INTO missing
    FROM unnest(NEW.relevant_doc_ids) AS d
    WHERE NOT EXISTS (SELECT 1 FROM documents WHERE doc_id = d)
    LIMIT 1;
    IF missing IS NOT NULL THEN
        RAISE EXCEPTION 'relevant_doc_ids contains unknown doc_id: %', missing;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS eval_questions_check ON eval_questions;
CREATE TRIGGER eval_questions_check
    BEFORE INSERT OR UPDATE ON eval_questions
    FOR EACH ROW EXECUTE FUNCTION check_relevant_docs();

-- ANN index. Create it AFTER bulk-loading embeddings (faster build), and
-- time the build for the report. Partial index so each embedding model
-- can have its own index.
-- CREATE INDEX embeddings_hnsw_gemma
--     ON embeddings USING hnsw (vector vector_cosine_ops)
--     WITH (m = 16, ef_construction = 64)
--     WHERE model = 'embeddinggemma-300m';
--
-- Sweep ef_search for the recall-vs-latency table:
--     SET hnsw.ef_search = 40;   -- try 10, 20, 40, 80, 160
--
-- Exact baseline for ground truth (drop the index, or force a seq scan):
--     SET enable_indexscan = off;
--     SELECT chunk_id FROM embeddings
--     WHERE model = 'embeddinggemma-300m'
--     ORDER BY vector <=> '[...]' LIMIT 10;
