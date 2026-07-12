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
import re
from pathlib import Path

from config import settings
from eval.cohere_utils import call_with_retry
from ingestion import store

OUT_PATH = Path(__file__).resolve().parent / "golden_200.jsonl"

# ---- self-containment filter -------------------------------------------------
# Reject questions that a reader who never saw the chunk could not answer: dangling
# definite references ("the government/company/team/..."), list-relative references
# ("listed"/"the list"), or anchoring only on a pronoun with no named entity. Such
# questions fail retrieval for reasons unrelated to pipeline quality and would corrupt
# RAGAS context metrics. Rejected questions are regenerated (see gen_until).
_GENERIC_HEAD = {
    "government", "administration", "company", "corporation", "firm", "team", "club",
    "academy", "university", "college", "school", "institute", "film", "movie", "album",
    "song", "band", "book", "novel", "series", "show", "city", "town", "village", "country",
    "nation", "state", "province", "region", "war", "battle", "campaign", "project", "mission",
    "act", "law", "bill", "treaty", "agreement", "organization", "organisation", "party",
    "movement", "league", "season", "tournament", "competition", "championship", "lab",
    "laboratory", "mill", "bridge", "building", "tower", "station", "church", "temple",
    "museum", "award", "prize", "festival", "conference", "committee", "council", "board",
    "ministry", "department", "agency", "group", "foundation", "society", "association",
    "union", "federation", "list", "table", "cell", "conjecture", "theorem",
}
_STOP = {
    "the", "of", "and", "for", "in", "on", "by", "to", "a", "an", "its", "his", "her",
    "their", "was", "were", "is", "are", "what", "which", "who", "when", "where", "how",
    "did", "does", "name", "year", "during", "from", "with", "at",
}
_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday",
}
_RELATIVE = re.compile(
    r"\b(listed|the list|the table|the following|the above|the chart|the diagram)\b", re.I)
# two+ capitalized tokens (optionally joined by of/the/de/…): a named entity
_MULTICAP = re.compile(
    r"\b[A-Z][A-Za-z'’.-]+(?:\s+(?:of|the|de|la|van|von|and|&|[A-Z][A-Za-z'’.-]+))*"
    r"\s+[A-Z][A-Za-z'’.-]+")


def _words(s: str) -> list:
    return [t for t in re.findall(r"\w+", s, re.UNICODE) if not t.isdigit()]


def _title_terms(title: str) -> set:
    return {t.lower() for t in _words(title)
            if len(t) > 2 and t.lower() not in _STOP and t.lower() not in _GENERIC_HEAD}


def _has_named_anchor(question: str, title: str) -> bool:
    tterms = _title_terms(title)
    qtoks = _words(question)
    if any(t.lower() in tterms for t in qtoks):   # names a distinctive title term
        return True
    if _MULTICAP.search(question):                # multi-word proper noun
        return True
    # single proper noun (capitalized, not sentence-initial, not a month/day/generic)
    for i, t in enumerate(qtoks):
        if i == 0:
            continue
        if t[:1].isupper() and t.lower() not in _MONTHS \
                and t.lower() not in _GENERIC_HEAD and t.lower() not in _STOP:
            return True
    return False


def is_self_contained(question: str, title: str) -> bool:
    if _RELATIVE.search(question):
        return False
    return _has_named_anchor(question, title)
# Checkpoint so the reviewed sample survives across invocations (generation uses
# temperature>0, so it is not reproducible — the approved run must reuse the exact
# questions the user reviewed). Gitignored via *.progress.jsonl.
PROGRESS = Path(__file__).resolve().parent / "results" / ".golden.progress.jsonl"


def _load_progress() -> list:
    rows = []
    if PROGRESS.exists():
        for line in PROGRESS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows

_GEN_PREAMBLE = (
    "You write evaluation questions for a retrieval system. Given a Wikipedia article "
    "TITLE and a PASSAGE from it, produce ONE clear, SELF-CONTAINED factual question "
    "answerable SOLELY from the passage, plus a short ground-truth answer.\n"
    "The question MUST be answerable by someone who has NEVER seen the passage: it must "
    "explicitly NAME its subject using the article title or a proper noun from the passage. "
    "NEVER anchor the question on a bare definite phrase like 'the government', 'the company', "
    "'the team', 'the academy', 'the film', 'the city', nor on a pronoun ('he'/'it'/'they'), "
    "and NEVER say 'listed'/'the list'/'the passage'/'this text'.\n"
    "BAD:  'When did the academy celebrate its bicentennial?'\n"
    "GOOD: 'When did the Peter the Great Military Academy celebrate its bicentennial?'\n"
    "Return strict JSON: {\"question\": ..., \"ground_truth\": ...}."
)


def _gen_one(client, chunk: dict) -> dict | None:
    import cohere  # noqa

    msg = (f"ARTICLE TITLE: {chunk['title']}\n\nPASSAGE:\n{chunk['text']}\n\n"
           f"Write a self-contained question that NAMES its subject (use the title). "
           f"Return JSON only.")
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
                    help="skip the review pause / approve: resume checkpoint, write full set")
    ap.add_argument("--emit-sample", action="store_true",
                    help="generate + print the review sample, checkpoint it, and exit (for out-of-band approval)")
    ap.add_argument("--fresh", action="store_true",
                    help="discard any existing checkpoint and regenerate from scratch")
    args = ap.parse_args()

    if not settings.has_cohere:
        raise SystemExit(
            "COHERE_API_KEY not set - cannot generate the golden set. "
            "Set the key and re-run. (No fabricated data will be written.)"
        )

    import cohere

    if args.fresh and PROGRESS.exists():
        PROGRESS.unlink()
        print("Discarded previous checkpoint (--fresh).")

    client = cohere.Client(settings.cohere_api_key)
    chunks = store.load_chunks()

    rows = _load_progress()          # resume any checkpointed questions
    used = {r["source_chunk_id"] for r in rows}
    if rows:
        print(f"  resuming from checkpoint: {len(rows)} questions already generated")

    rng = random.Random(args.seed)
    # sample from chunks with enough substance to ground a question; skip used ones
    pool = [c for c in chunks if len(c["text"]) > 400 and c["chunk_id"] not in used]
    rng.shuffle(pool)
    pool_iter = iter(pool)

    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    pf = PROGRESS.open("a", encoding="utf-8")
    state = {"tried": 0, "rejected": 0}

    def gen_until(target: int) -> None:
        for chunk in pool_iter:
            if len(rows) >= target:
                return
            state["tried"] += 1
            row = call_with_retry(_gen_one, client, chunk)  # backoff on rate limits
            if not row:
                continue
            if not is_self_contained(row["question"], row["source_title"]):
                state["rejected"] += 1   # dangling/pronoun/list-relative -> regenerate
                continue
            rows.append(row)
            pf.write(json.dumps(row, ensure_ascii=False) + "\n")
            pf.flush()
            if len(rows) % 10 == 0:
                print(f"  generated {len(rows)}/{args.n} "
                      f"(tried {state['tried']}, filtered {state['rejected']})")

    # Phase 1: generate the review sample.
    sample_n = min(args.sample_size, args.n)
    print(f"Generating {sample_n} sample questions for review ...")
    gen_until(sample_n)
    _print_review_sample(rows[:sample_n])

    if args.emit_sample:
        pf.close()
        print(f"\n[emit-sample] {len(rows)} sample questions checkpointed to "
              f"{PROGRESS.relative_to(Path.cwd()) if PROGRESS.is_relative_to(Path.cwd()) else PROGRESS}.")
        print("APPROVE -> re-run with --yes (resumes this exact sample, completes the set).")
        print("REJECT  -> re-run with --fresh --emit-sample (regenerates a new sample).")
        return

    if not args.yes:
        try:
            resp = input(f"\nReview against eval/GOLDEN_REVIEW.md. Approve and generate the "
                         f"full {args.n}? [y/N]: ").strip().lower()
        except EOFError:
            resp = ""
        if resp != "y":
            pf.close()
            print("Aborted — sample kept in checkpoint. Re-run with --yes to resume, "
                  "or --fresh to regenerate.")
            return

    # Phase 2: generate the remainder and write.
    print(f"Approved. Generating the remaining {args.n - len(rows)} ...")
    gen_until(args.n)
    pf.close()
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} questions -> {OUT_PATH}")
    if PROGRESS.exists():
        PROGRESS.unlink()
        print("Cleared golden checkpoint.")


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
