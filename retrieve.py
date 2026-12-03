"""Top-k retrieval: question -> the k most similar chunks, with citation details.

- The question is embedded with encode_query() (EmbeddingGemma's query prefix),
  on the CPU, because mps gave NaN vectors in embed.py.
- The model name is written into the SQL as a literal, not a parameter, so
  Postgres can see that the query matches the partial HNSW index's WHERE clause.
- The top-k search runs on `embeddings` alone; chunk text and document details
  are joined afterwards, so the joins cannot stop the index from being used.

Use from other scripts:
    from retrieve import retrieve, cite
    hits = retrieve("What causes an airplane to stall?", k=5)

usage: python retrieve.py "What causes an airplane to stall?" [-k 5] [--ef 40]
"""

import argparse
import os
from functools import lru_cache

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

DSN = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/aviation_rag"
)
MODEL_ID = "google/embeddinggemma-300m"
MODEL_TAG = "embeddinggemma-300m"  # must match embed.py / evaluate.py / index.py

SEARCH_SQL = f"""
WITH top AS (
    SELECT chunk_id, vector <=> %(q)s AS distance
    FROM embeddings
    WHERE model = '{MODEL_TAG}'
    ORDER BY vector <=> %(q)s
    LIMIT %(k)s
)
SELECT top.chunk_id, top.distance, c.text,
       d.doc_id, d.handbook, d.chapter, d.title, d.page_start
FROM top
JOIN chunks c ON c.chunk_id = top.chunk_id
JOIN documents d ON d.doc_id = c.doc_id
ORDER BY top.distance
"""


@lru_cache(maxsize=1)
def get_model():
    """Load EmbeddingGemma once per process."""
    return SentenceTransformer(MODEL_ID, device="cpu")


def embed_query(question):
    return np.asarray(
        get_model().encode_query(question, normalize_embeddings=True), dtype=np.float32
    )


def retrieve(question, k=5, ef_search=None, conn=None):
    """Return the k nearest chunks as dicts, closest first.

    Pass `conn` to reuse an open connection (for example, in a loop over many
    questions); otherwise a connection is opened and closed for this call.
    """
    qvec = embed_query(question)
    own_conn = conn is None
    pg = psycopg.connect(DSN) if own_conn else conn
    try:
        register_vector(pg)
        with pg.transaction():
            if ef_search:
                # SET LOCAL lasts only until this transaction ends.
                pg.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            rows = pg.execute(SEARCH_SQL, {"q": qvec, "k": int(k)}).fetchall()
    finally:
        if own_conn:
            pg.close()

    keys = ("chunk_id", "distance", "text", "doc_id", "handbook", "chapter", "title", "page_start")
    return [dict(zip(keys, row)) for row in rows]


def cite(hit):
    """Short citation, e.g. 'PHAK ch. 5, "Stalls", PDF p. 122'.

    page_start is the PDF page where the section starts, not the printed page number.
    """
    return f'{hit["handbook"].upper()} ch. {hit["chapter"]}, "{hit["title"]}", PDF p. {hit["page_start"]}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--ef", type=int, default=None, help="hnsw.ef_search")
    args = ap.parse_args()

    for rank, hit in enumerate(retrieve(args.question, k=args.k, ef_search=args.ef), 1):
        print(f"{rank}. [{hit['distance']:.3f}] {cite(hit)}")
        print(f"   {hit['chunk_id']}")
        print(f"   {hit['text'][:200]}...\n")


if __name__ == "__main__":
    main()
