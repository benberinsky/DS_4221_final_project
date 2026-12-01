"""Copy the `documents` and `chunks` tables from aviation.db (SQLite) into Postgres.

ingest.py writes SQLite. The Postgres schema (schema.sql) has two NOT NULL
columns that SQLite does not have, so this script fills them:
  publisher     looked up from the handbook name
  chunk_config  read from the chunk_id, e.g. 'phak-ch01-...:w200o40:007' -> 'w200o40'

Re-running is safe: rows that already exist are skipped.

usage: python load_pg.py [aviation.db]
"""

import os
import sqlite3
import sys

import psycopg

DSN = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/aviation_rag"
)
PUBLISHER = {
    "phak": "FAA",
    "afh": "FAA",
    "rmh": "FAA",
    "amta": "FAA",
    "amtg": "FAA",
    "amtp": "FAA",
    "a350": "Airbus",
}


def main(sqlite_path):
    src = sqlite3.connect(sqlite_path)
    docs = src.execute(
        "SELECT doc_id, source, title, ingested_at, handbook, chapter, page_start "
        "FROM documents"
    ).fetchall()
    chunks = src.execute(
        "SELECT chunk_id, doc_id, ordinal, text, n_tokens FROM chunks"
    ).fetchall()
    src.close()

    unknown = {d[4] for d in docs} - PUBLISHER.keys()
    if unknown:
        sys.exit(f"Add a publisher for these handbooks in PUBLISHER: {sorted(unknown)}")

    with psycopg.connect(DSN) as pg, pg.cursor() as cur:
        cur.executemany(
            """INSERT INTO documents
                   (doc_id, source, title, ingested_at, handbook, publisher, chapter, page_start)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (doc_id) DO NOTHING""",
            [
                (doc_id, source, title, ingested_at, handbook, PUBLISHER[handbook],
                 None if chapter is None else str(chapter), page_start)
                for doc_id, source, title, ingested_at, handbook, chapter, page_start in docs
            ],
        )
        cur.executemany(
            """INSERT INTO chunks
                   (chunk_id, doc_id, ordinal, text, n_tokens, chunk_config)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (chunk_id) DO NOTHING""",
            [
                (chunk_id, doc_id, ordinal, text, n_tokens, chunk_id.split(":")[-2])
                for chunk_id, doc_id, ordinal, text, n_tokens in chunks
            ],
        )
        n_docs = cur.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        n_chunks = cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    print(f"read {len(docs)} documents, {len(chunks)} chunks from {sqlite_path}")
    print(f"Postgres now has {n_docs} documents, {n_chunks} chunks")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "aviation.db")
