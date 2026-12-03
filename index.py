"""Build the HNSW index and benchmark it against exact (brute-force) search.

What it does:
  1. Builds a pgvector HNSW index on embeddings.vector for MODEL_TAG and times the build.
  2. Confirms with EXPLAIN that ANN queries actually use the index.
  3. Embeds the eval questions (encode_query) to use as the query set.
  4. Exact baselines: numpy brute force (Q @ V.T) and an exact SQL scan in Postgres.
  5. Sweeps hnsw.ef_search: recall@k against the exact top-k, mean/p95 latency, QPS.
  6. Writes results/index_benchmark.csv and prints a table for the report.

Run after load_pg.py and embed.py, from the repo root, with Postgres running:
  python index.py                       # m=16, ef_construction=64, k=10
  python index.py --m 32 --ef-construction 128
  python index.py --random-queries 200  # add 200 random chunk vectors as extra queries

Notes:
  - The index is a partial index (WHERE model = MODEL_TAG), so each embedding model
    gets its own index. Queries put the model name in the SQL as a literal: Postgres
    can only use a partial index when it can see the predicate matches.
  - The corpus is small (~9k chunks), so the planner may prefer a sequential scan.
    ANN runs set enable_seqscan = off so we measure the index, and EXPLAIN confirms it.
"""

import argparse
import csv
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
MODEL_TAG = "embeddinggemma-300m"  # must match embed.py / evaluate.py
INDEX_NAME = "embeddings_hnsw_gemma300m"
QUESTIONS = "eval/questions.csv"
OUT_CSV = "results/index_benchmark.csv"
EF_SEARCH_VALUES = [10, 20, 40, 80, 160, 320]
REPEATS = 5  # time each query this many times per setting, for stable latency numbers

# Model name is a constant (not user input), written into the SQL as a literal so the
# planner can match the partial index's WHERE clause.
ANN_SQL = (
    f"SELECT chunk_id FROM embeddings WHERE model = '{MODEL_TAG}' "
    "ORDER BY vector <=> %s LIMIT %s"
)


def build_index(pg, m, ef_construction):
    pg.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
    pg.execute("SET maintenance_work_mem = '512MB'")  # faster HNSW builds
    pg.commit()
    start = time.perf_counter()
    pg.execute(
        f"""CREATE INDEX {INDEX_NAME} ON embeddings
            USING hnsw (vector vector_cosine_ops)
            WITH (m = {int(m)}, ef_construction = {int(ef_construction)})
            WHERE model = '{MODEL_TAG}'"""
    )
    pg.commit()
    build_s = time.perf_counter() - start
    pg.execute("ANALYZE embeddings")
    pg.commit()
    size = pg.execute(
        f"SELECT pg_size_pretty(pg_relation_size('{INDEX_NAME}'))"
    ).fetchone()[0]
    return build_s, size


def load_vectors(pg):
    rows = pg.execute(
        "SELECT chunk_id, vector FROM embeddings WHERE model = %s ORDER BY chunk_id",
        (MODEL_TAG,),
    ).fetchall()
    ids = [r[0] for r in rows]
    # register_vector returns pgvector Vector objects; to_numpy() converts them.
    V = np.stack([np.asarray(r[1].to_numpy(), dtype=np.float32) for r in rows])
    return ids, V


def query_set(V, n_random, seed=0):
    rows = list(csv.DictReader(open(QUESTIONS, encoding="utf-8")))
    model = SentenceTransformer(MODEL_ID, device="cpu")  # mps gave NaN in embed.py
    Q = np.asarray(
        model.encode_query([r["question"] for r in rows], normalize_embeddings=True),
        dtype=np.float32,
    )
    labels = [f"q{r['q_id']}" for r in rows]
    if n_random:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(V), size=min(n_random, len(V)), replace=False)
        Q = np.vstack([Q, V[pick]])
        labels += [f"chunk{i}" for i in pick]
    return labels, Q


def exact_numpy(Q, V, ids, k):
    """Brute force: cosine = dot product, since every vector is normalized."""
    results, times = [], []
    for q in Q:
        t = time.perf_counter()
        scores = V @ q
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        times.append(time.perf_counter() - t)
        results.append([ids[i] for i in top])
    return results, times


def run_sql(pg, Q, k, repeats):
    """Run every query `repeats` times; return the top-k ids and per-query latencies."""
    results, times = [], []
    for q in Q:
        pg.execute(ANN_SQL, (q, k)).fetchall()  # warm-up
        best = None
        for _ in range(repeats):
            t = time.perf_counter()
            rows = pg.execute(ANN_SQL, (q, k)).fetchall()
            times.append(time.perf_counter() - t)
            best = rows
        results.append([r[0] for r in best])
    return results, times


def recall(approx, exact, k):
    return float(np.mean([len(set(a[:k]) & set(e[:k])) / k for a, e in zip(approx, exact)]))


def plan_uses_index(pg, q, k):
    plan = "\n".join(r[0] for r in pg.execute("EXPLAIN " + ANN_SQL, (q, k)).fetchall())
    return INDEX_NAME in plan, plan


def summarize(name, setting, rec, times):
    ms = np.array(times) * 1000
    return {
        "method": name,
        "ef_search": setting,
        "recall@k": round(rec, 4),
        "mean_ms": round(float(ms.mean()), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "qps": round(1000 / float(ms.mean()), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=64)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--random-queries", type=int, default=0,
                    help="add this many random chunk vectors as extra queries")
    args = ap.parse_args()
    k = args.k

    with psycopg.connect(DSN) as pg:
        register_vector(pg)
        # psycopg prepares a statement after 5 runs and reuses its plan. A plan cached
        # during the exact (seq scan) baseline would then be reused for the ANN runs,
        # so turn prepared statements off: every query is planned with current settings.
        pg.prepare_threshold = None

        ids, V = load_vectors(pg)
        if not len(ids):
            raise SystemExit(f"No embeddings for model '{MODEL_TAG}'. Run embed.py first.")
        print(f"{len(ids)} vectors, dim {V.shape[1]}")

        print(f"building HNSW index (m={args.m}, ef_construction={args.ef_construction}) ...")
        build_s, size = build_index(pg, args.m, args.ef_construction)
        print(f"  build time {build_s:.2f} s, index size {size}")

        labels, Q = query_set(V, args.random_queries)
        print(f"{len(Q)} queries ({len(labels) - args.random_queries} eval questions"
              + (f" + {args.random_queries} random chunks" if args.random_queries else "") + ")")

        rows = []

        # Exact baseline 1: numpy brute force. Its top-k is the ground truth for recall.
        exact, t_np = exact_numpy(Q, V, ids, k)
        rows.append(summarize("exact (numpy brute force)", "-", 1.0, t_np))

        # Exact baseline 2: exact scan inside Postgres (index disabled).
        pg.execute("SET enable_indexscan = off")
        pg.execute("SET enable_seqscan = on")
        sql_exact, t_sql = run_sql(pg, Q, k, REPEATS)
        rows.append(summarize("exact (Postgres seq scan)", "-", recall(sql_exact, exact, k), t_sql))

        # ANN: force the index (small table -> planner may otherwise pick a seq scan).
        pg.execute("SET enable_indexscan = on")
        pg.execute("SET enable_seqscan = off")
        uses, plan = plan_uses_index(pg, Q[0], k)
        if not uses:
            raise SystemExit("EXPLAIN shows the HNSW index is NOT used:\n" + plan)
        print("EXPLAIN confirms ANN queries use", INDEX_NAME)

        for ef in EF_SEARCH_VALUES:
            if ef < k:
                continue  # HNSW returns at most ef_search rows
            pg.execute(f"SET hnsw.ef_search = {int(ef)}")
            ann, t_ann = run_sql(pg, Q, k, REPEATS)
            rows.append(summarize("HNSW", ef, recall(ann, exact, k), t_ann))

        for r in rows:
            r.update({"k": k, "m": args.m, "ef_construction": args.ef_construction,
                      "n_vectors": len(ids), "n_queries": len(Q),
                      "build_s": round(build_s, 2), "index_size": size})

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nrecall@{k} is measured against the exact (numpy) top-{k}\n")
    print(f"{'method':28} {'ef_search':>9} {'recall@k':>9} {'mean ms':>9} {'p95 ms':>9} {'QPS':>9}")
    for r in rows:
        print(f"{r['method']:28} {str(r['ef_search']):>9} {r['recall@k']:>9.3f} "
              f"{r['mean_ms']:>9.3f} {r['p95_ms']:>9.3f} {r['qps']:>9.1f}")
    print(f"\nindex build: {build_s:.2f} s, size {size}  ->  {OUT_CSV}")


if __name__ == "__main__":
    main()