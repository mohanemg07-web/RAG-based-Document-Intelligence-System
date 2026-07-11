"""Generate the 200-question golden evaluation set (LLM-assisted).

    python -m eval.generate_golden [--n 200]

For each sampled chunk, Cohere command-r produces a self-contained question whose
answer is present in that chunk, plus a concise ground-truth answer. Output is
written to eval/golden_200.jsonl in a reviewable, one-record-per-line format so
you can manually spot-check it (as the brief requires).

Requires COHERE_API_KEY. Without it, this refuses to run rather than fabricate a
dataset. See eval/golden_example.jsonl for the exact schema.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from config import settings
from ingestion import store

OUT_PATH = Path(__file__).resolve().parent / "golden_200.jsonl"

_GEN_PREAMBLE = (
    "You write evaluation questions for a retrieval system. Given a passage, "
    "produce ONE clear, self-contained factual question that can be answered "
    "SOLELY from the passage, and a short ground-truth answer. Do not reference "
    "'the passage'. Return strict JSON: {\"question\": ..., \"ground_truth\": ...}."
)


def _gen_one(client, chunk: dict) -> dict | None:
    import cohere  # noqa

    msg = f"TITLE: {chunk['title']}\nPASSAGE:\n{chunk['text']}\n\nReturn JSON only."
    resp = client.chat(
        model=settings.generation_model, message=msg, preamble=_GEN_PREAMBLE,
        temperature=0.3, max_tokens=200,
    )
    try:
        raw = resp.text.strip()
        start, end = raw.find("{"), raw.rfind("}")
        obj = json.loads(raw[start : end + 1])
        q, gt = obj.get("question", "").strip(), obj.get("ground_truth", "").strip()
        if not q or not gt:
            return None
        return {
            "id": chunk["chunk_id"],
            "question": q,
            "ground_truth": gt,
            "source_chunk_id": chunk["chunk_id"],
            "source_doc_id": chunk["doc_id"],
            "source_title": chunk["title"],
        }
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    if not settings.has_cohere:
        raise SystemExit(
            "COHERE_API_KEY not set — cannot generate the golden set. "
            "Set the key and re-run. (No fabricated data will be written.)"
        )

    import cohere

    client = cohere.Client(settings.cohere_api_key)
    chunks = store.load_chunks()
    rng = random.Random(args.seed)
    # sample from chunks with enough substance to ground a question
    pool = [c for c in chunks if len(c["text"]) > 400]
    rng.shuffle(pool)

    rows, tried = [], 0
    for chunk in pool:
        if len(rows) >= args.n:
            break
        tried += 1
        row = _gen_one(client, chunk)
        if row:
            rows.append(row)
            if len(rows) % 10 == 0:
                print(f"  generated {len(rows)}/{args.n} (tried {tried})")

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} questions -> {OUT_PATH}")


if __name__ == "__main__":
    main()
