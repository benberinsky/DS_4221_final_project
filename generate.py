"""Answer a question from the handbooks: retrieve top-k chunks, then ask an LLM.

The LLM is reached through an OpenAI-compatible chat endpoint, configured the
same way as Lab 10's micro_rag.py:
    LLM_BASE_URL  default http://localhost:11434/v1  (local Ollama)
    LLM_MODEL     default llama3.1:8b
    LLM_API_KEY   not needed for Ollama; set it for the course endpoint
The project rules allow the course endpoint or a local model, not paid APIs.

The prompt numbers the excerpts [1]..[k] and tells the model to cite them by
number. The script then prints only the sources the answer actually cites,
using the citation details from retrieve.py.

Local setup (once):
    brew install ollama
    brew services start ollama      # runs the Ollama server in the background
    ollama pull llama3.1:8b

usage: python generate.py "What causes an airplane to stall?" [-k 5] [--model NAME] [--show-context]

Use from other scripts:
    from generate import answer
    result = answer("What causes an airplane to stall?")
"""

import argparse
import json
import os
import re
import urllib.error
import urllib.request

from retrieve import cite, retrieve

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.1:8b")
NOT_FOUND = "The provided handbook excerpts do not answer this question."

SYSTEM_PROMPT = f"""You answer aviation questions for student pilots and A&P mechanics.
Use ONLY the numbered handbook excerpts in the user's message.

Rules:
1. Use only facts stated in the excerpts. Do not add outside knowledge.
2. After each sentence that uses an excerpt, cite it with its number in square brackets, for example [2]. Cite more than one like this: [1][3].
3. If the excerpts do not contain the answer, reply with exactly this sentence and nothing else: "{NOT_FOUND}"
4. Answer in at most 150 words."""


def build_prompt(question, hits):
    blocks = [f"[{i}] ({cite(h)})\n{h['text']}" for i, h in enumerate(hits, 1)]
    return "Handbook excerpts:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def call_llm(system, user, model=LLM_MODEL):
    """Send one chat request to the OpenAI-compatible endpoint; return the reply text."""
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            # temperature 0 and a fixed seed make answers repeatable for evaluation
            "temperature": 0,
            "seed": 42,
        }
    ).encode()
    req = urllib.request.Request(
        LLM_BASE_URL.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.load(resp)["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        if e.code == 404 and "localhost:11434" in LLM_BASE_URL:
            raise SystemExit(f"Ollama has no model '{model}'. Run: ollama pull {model}") from None
        raise SystemExit(f"LLM endpoint error {e.code}: {detail}") from None
    except urllib.error.URLError:
        hint = " Start Ollama with: brew services start ollama" if "localhost:11434" in LLM_BASE_URL else ""
        raise SystemExit(f"Cannot reach the LLM endpoint at {LLM_BASE_URL}.{hint}") from None


def answer(question, k=5, model=LLM_MODEL, ef_search=None):
    """Return {question, answer, cited, hits, model}.

    `cited` lists the excerpt numbers the answer cites that really exist (1..k).
    """
    hits = retrieve(question, k=k, ef_search=ef_search)
    text = call_llm(SYSTEM_PROMPT, build_prompt(question, hits), model=model)
    numbers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    cited = [n for n in numbers if 1 <= n <= len(hits)]
    return {"question": question, "answer": text, "cited": cited, "hits": hits, "model": model}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--ef", type=int, default=None, help="hnsw.ef_search")
    ap.add_argument("--show-context", action="store_true", help="also print every retrieved excerpt")
    args = ap.parse_args()

    result = answer(args.question, k=args.k, model=args.model, ef_search=args.ef)
    print(result["answer"])
    if result["cited"]:
        print("\nSources:")
        for n in result["cited"]:
            print(f"  [{n}] {cite(result['hits'][n - 1])}")
    elif result["answer"] != NOT_FOUND:
        print("\n(warning: the answer cites no excerpt)")

    if args.show_context:
        print("\nRetrieved excerpts:")
        for i, h in enumerate(result["hits"], 1):
            print(f"  [{i}] {h['distance']:.3f} {cite(h)}  {h['chunk_id']}")


if __name__ == "__main__":
    main()
