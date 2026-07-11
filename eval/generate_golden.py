"""Generate the 200-question golden evaluation set (LLM-assisted).

    python -m eval.generate_golden [--n 200]

For each sampled chunk, Cohere command-r produces a self-contained question whose
answer is present in that chunk, plus a concise ground-truth answer. A 20-question
sample is printed first and the script PAUSES for your approval (checklist:
eval/GOLDEN_REVIEW.md) before writing the full eval/golden_200.jsonl. Pass --yes to
skip the pause. Output is one JSON record per line for easy manual spot-checking.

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
    ap.add_argument("--sample-size", type=int, default=20,
                    help="questions to show for manual review before generating the full set")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--yes", action="store_true",
                    help="skip the review pause (non-interactive / CI)")
    args = ap.parse_args()

    if not settings.has_cohere:
        raise SystemExit(
            "COHERE_API_KEY not set - cannot generate the golden set. "
            "Set the key and re-run. (No fabricated data will be written.)"
        )

    import cohere

    client = cohere.Client(settings.cohere_api_key)
    chunks = store.load_chunks()
    rng = random.Random(args.seed)
    # sample from chunks with enough substance to ground a question
    pool = [c for c in chunks if len(c["text"]) > 400]
    rng.shuffle(pool)
    pool_iter = iter(pool)

    rows, state = [], {"tried": 0}

    def gen_until(target: int) -> None:
        for chunk in pool_iter:
            if len(rows) >= target:
                return
            state["tried"] += 1
            row = _gen_one(client, chunk)
            if row:
                rows.append(row)
                if len(rows) % 10 == 0:
                    print(f"  generated {len(rows)}/{args.n} (tried {state['tried']})")

    # Phase 1: generate the review sample and PAUSE for manual approval.
    sample_n = min(args.sample_size, args.n)
    print(f"Generating {sample_n} sample questions for review ...")
    gen_until(sample_n)
    _print_review_sample(rows[:sample_n])

    if not args.yes:
        try:
            resp = input(f"\nReview against eval/GOLDEN_REVIEW.md. Approve and generate the "
                         f"full {args.n}? [y/N]: ").strip().lower()
        except EOFError:
            resp = ""
        if resp != "y":
            print("Aborted — no golden_200.jsonl written. Adjust prompt/seed and re-run "
                  "(or pass --yes to skip this pause).")
            return

    # Phase 2: generate the remainder and write.
    print(f"Approved. Generating the remaining {args.n - len(rows)} ...")
    gen_until(args.n)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} questions -> {OUT_PATH}")


def _print_review_sample(sample) -> None:
    print("\n" + "=" * 70)
    print(f"REVIEW SAMPLE — {len(sample)} questions (checklist: eval/GOLDEN_REVIEW.md)")
    print("=" * 70)
    for i, r in enumerate(sample, 1):
        print(f"\n[{i}] id={r['id']}  (source: '{r['source_title']}', chunk {r['source_chunk_id']})")
        print(f"    Q : {r['question']}")
        print(f"    GT: {r['ground_truth']}")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
