"""Embed every chunk in Postgres with EmbeddingGemma and store the vectors.

- encode_document() adds EmbeddingGemma's document prefix ("title: none | text: ").
  Queries must use encode_query() instead, which adds the query prefix.
- Vectors are normalized, so cosine distance (<=>) ranks them correctly.
- Only chunks that have no embedding for MODEL_TAG yet are embedded,
  so re-running after a crash or after adding chunks is safe.
- Keep the model in float32. EmbeddingGemma gives bad output in float16.
- Run on the CPU. On the Mac GPU (mps), batched encoding returned NaN vectors
  for about half the chunks. The CPU embeds 512 chunks in about 30 s.

Before the first run, accept the license at
https://huggingface.co/google/embeddinggemma-300m and run `hf auth login`.

usage: python embed.py
"""

import os
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

DSN = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/aviation_rag"
)
MODEL_ID = "google/embeddinggemma-300m"
MODEL_TAG = "embeddinggemma-300m"  # value stored in embeddings.model
BATCH_SIZE = 32
INSERT_EVERY = 512  # write to Postgres in groups, so a crash loses little work


def main():
    model = SentenceTransformer(MODEL_ID, device="cpu")  # mps gives NaN in batches

    with psycopg.connect(DSN) as pg:
        register_vector(pg)
        rows = pg.execute(
            """SELECT c.chunk_id, c.text FROM chunks c
               WHERE NOT EXISTS (SELECT 1 FROM embeddings e
                                 WHERE e.chunk_id = c.chunk_id AND e.model = %s)
               ORDER BY c.chunk_id""",
            (MODEL_TAG,),
        ).fetchall()
        if not rows:
            print("nothing to embed: every chunk already has an embedding")
            return

        print(f"embedding {len(rows)} chunks")
        start = time.perf_counter()
        for i in range(0, len(rows), INSERT_EVERY):
            group = rows[i : i + INSERT_EVERY]
            vecs = model.encode_document(
                [text for _, text in group],
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
            )
            bad = [cid for (cid, _), v in zip(group, vecs) if not np.isfinite(v).all()]
            if bad:
                raise SystemExit(f"{len(bad)} vectors contain NaN or inf, e.g. {bad[0]}. Nothing from this group was saved.")
            with pg.cursor() as cur:
                cur.executemany(
                    "INSERT INTO embeddings (chunk_id, model, dim, vector) "
                    "VALUES (%s, %s, %s, %s)",
                    [(cid, MODEL_TAG, len(v), v) for (cid, _), v in zip(group, vecs)],
                )
            pg.commit()
            print(f"  {min(i + INSERT_EVERY, len(rows))}/{len(rows)}")

        print(f"done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
