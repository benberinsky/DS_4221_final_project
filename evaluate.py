"""Retrieval evaluation: recall@5, recall@10, hit@k and MRR against document-level labels.

For each question: embed it (encode_query), take the top-10 chunks, map each chunk
to its doc_id, and compare with eval_questions.relevant_doc_ids.

  hit@k     1 if ANY relevant doc appears in the top-k chunks, else 0
  recall@k  fraction of the question's relevant docs that appear in the top-k chunks
  MRR       1 / rank of the first chunk whose doc is relevant (0 if none in top 10)

Note k counts chunks, not unique documents.

usage: python evaluate.py [--ef 40] [--author NAME | --exclude-author NAME] [--out FILE]
Writes eval_results.csv (or --out) with one row per question, for the failure analysis.

Our own questions and the partner team's (author 'Partner') share one table; report them
separately:
  python evaluate.py --exclude-author Partner --out results/eval_results_own.csv
  python evaluate.py --author Partner         --out results/eval_results_partner.csv
"""

import argparse
import csv
import os
import statistics

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

DSN = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/aviation_rag"
)
MODEL_ID = "google/embeddinggemma-300m"
MODEL_TAG = "embeddinggemma-300m"  # must match embed.py
K = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ef", type=int, default=None, help="hnsw.ef_search")
    ap.add_argument("--author", default=None, help="only this author's questions")
    ap.add_argument("--exclude-author", default=None, help="every question except this author's")
    ap.add_argument("--out", default="eval_results.csv", help="per-question CSV to write")
    args = ap.parse_args()

    model = SentenceTransformer(MODEL_ID, device="cpu")
    out_rows, hit5, hit10, rec5, rec10, rr = [], [], [], [], [], []

    with psycopg.connect(DSN) as pg:
        register_vector(pg)
        if args.ef:
            pg.execute(f"SET hnsw.ef_search = {int(args.ef)}")
        sql = "SELECT q_id, question, relevant_doc_ids, author FROM eval_questions"
        params = ()
        if args.author and args.exclude_author:
            raise SystemExit("use --author or --exclude-author, not both")
        if args.author:
            sql += " WHERE author = %s"
            params = (args.author,)
        elif args.exclude_author:
            sql += " WHERE author <> %s"
            params = (args.exclude_author,)
        questions = pg.execute(sql + " ORDER BY q_id", params).fetchall()

        for q_id, question, relevant, author in questions:
            qvec = np.asarray(
                model.encode_query(question, normalize_embeddings=True), dtype=np.float32
            )
            hits = pg.execute(
                """SELECT c.chunk_id, c.doc_id
                   FROM embeddings e JOIN chunks c ON c.chunk_id = e.chunk_id
                   WHERE e.model = %s
                   ORDER BY e.vector <=> %s LIMIT %s""",
                (MODEL_TAG, qvec, K),
            ).fetchall()
            ranked_docs = [d for _, d in hits]
            rel = set(relevant)

            def recall(k):
                return len(rel & set(ranked_docs[:k])) / len(rel)

            first = next((i for i, d in enumerate(ranked_docs, 1) if d in rel), None)
            h5, h10 = int(bool(rel & set(ranked_docs[:5]))), int(bool(rel & set(ranked_docs[:10])))
            hit5.append(h5); hit10.append(h10)
            rec5.append(recall(5)); rec10.append(recall(10))
            rr.append(1 / first if first else 0.0)
            out_rows.append(
                {
                    "q_id": q_id, "author": author, "question": question,
                    "relevant": ";".join(relevant), "first_hit_rank": first or "",
                    "hit@5": h5, "hit@10": h10,
                    "recall@5": round(recall(5), 3), "recall@10": round(recall(10), 3),
                    "top_docs": ";".join(ranked_docs[:5]),
                }
            )

    n = len(out_rows)
    print(f"{n} questions" + (f" (ef_search={args.ef})" if args.ef else ""))
    print(f"  hit@5     {statistics.mean(hit5):.3f}")
    print(f"  hit@10    {statistics.mean(hit10):.3f}")
    print(f"  recall@5  {statistics.mean(rec5):.3f}")
    print(f"  recall@10 {statistics.mean(rec10):.3f}")
    print(f"  MRR       {statistics.mean(rr):.3f}")
    print("misses (no relevant doc in top 10):")
    for r in out_rows:
        if not r["hit@10"]:
            print(f"  {r['q_id']}: {r['question'][:80]}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
