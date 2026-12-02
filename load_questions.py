"""Load eval questions from a CSV into Postgres.

CSV columns (header row required):
  q_id, question, relevant_doc_ids, author, reference_answer
relevant_doc_ids is semicolon-separated, e.g. "phak-ch05-angle-of-attack;afh-ch04-stalls"

The trigger in schema.sql rejects any doc_id that is not in `documents`,
so typos fail loudly instead of silently scoring as misses.

usage: python load_questions.py questions.csv
"""

import csv
import os
import sys

import psycopg

DSN = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/aviation_rag"
)


def main(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    with psycopg.connect(DSN) as pg, pg.cursor() as cur:
        # The judge needs a reference answer; schema.sql has no column for it yet.
        cur.execute("ALTER TABLE eval_questions ADD COLUMN IF NOT EXISTS reference_answer TEXT")
        for r in rows:
            ids = [x.strip() for x in r["relevant_doc_ids"].split(";") if x.strip()]
            cur.execute(
                """INSERT INTO eval_questions (q_id, question, relevant_doc_ids, author, reference_answer)
                   VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT (q_id) DO UPDATE SET
                     question = EXCLUDED.question,
                     relevant_doc_ids = EXCLUDED.relevant_doc_ids,
                     author = EXCLUDED.author,
                     reference_answer = EXCLUDED.reference_answer""",
                (r["q_id"], r["question"], ids, r["author"], r.get("reference_answer")),
            )
        n = cur.execute("SELECT COUNT(*) FROM eval_questions").fetchone()[0]
    print(f"loaded {len(rows)} rows; eval_questions now has {n}")


if __name__ == "__main__":
    main(sys.argv[1])
