"""Citation accuracy evaluation (see eval/CITATION_RUBRIC.md for the definition).

    python -m eval.citation_accuracy [--golden eval/golden_200.jsonl] [--limit N]

For each question, runs the pipeline, then asks Cohere command-r (temp 0) to judge
whether EVERY citation on the answer is supported by its cited chunk. Writes
per-question grader output + the aggregate to eval/results/citation_<timestamp>.json.

Requires COHERE_API_KEY. Refuses to fabricate a number without it.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from config import settings
from eval.pipeline import answer_query

RESULTS_DIR = Path(__file__).resolve().parent / "results"

_GRADER_PREAMBLE = (
    "You are a strict citation auditor. Given a question, an answer, and the full "
    "text of each cited source, decide whether EVERY citation is supported: the "
    "cited source must state or unambiguously entail the claim the answer draws "
    "from it. Return strict JSON: "
    '{"all_citations_supported": true|false, "unsupported": [int...], "reason": "..."}'
)


def _grade(client, question, answer, citations) -> dict:
    cited = "\n\n".join(
        f"[{c['marker']}] (doc {c['doc_id']}, '{c['title']}'):\n{c['text_span']}"
        for c in citations
    )
    msg = (f"QUESTION: {question}\n\nANSWER: {answer}\n\nCITED SOURCES:\n{cited}\n\n"
           "Return JSON only.")
    resp = client.chat(model=settings.generation_model, message=msg,
                       preamble=_GRADER_PREAMBLE, temperature=0.0, max_tokens=250)
    raw = resp.text.strip()
    try:
        s, e = raw.find("{"), raw.rfind("}")
        return json.loads(raw[s : e + 1])
    except Exception:
        return {"all_citations_supported": False, "unsupported": [], "reason": "unparseable grader output"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=str, default="eval/golden_200.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not settings.has_cohere:
        raise SystemExit("COHERE_API_KEY not set — cannot grade citations. No fake number written.")

    golden_path = Path(args.golden)
    if not golden_path.exists():
        raise SystemExit(f"{golden_path} not found. Run `python -m eval.generate_golden` first.")

    import cohere

    client = cohere.Client(settings.cohere_api_key)
    rows = [json.loads(l) for l in golden_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    per_question, n_scored, n_correct = [], 0, 0
    for i, r in enumerate(rows, 1):
        out = answer_query(r["question"])
        answer, citations = out["answer"], out["citations"]
        if not answer or not citations:
            # abstention / no-citation answers are excluded from the denominator
            per_question.append({"id": r["id"], "scored": False,
                                 "reason": "no answer or no citations"})
            continue
        grade = _grade(client, r["question"], answer, citations)
        n_scored += 1
        correct = bool(grade.get("all_citations_supported"))
        n_correct += int(correct)
        per_question.append({"id": r["id"], "scored": True, "correct": correct,
                             "grade": grade, "n_citations": len(citations)})
        if i % 20 == 0:
            print(f"  graded {i}/{len(rows)} (running acc={n_correct/max(n_scored,1):.3f})")

    accuracy = (n_correct / n_scored) if n_scored else None
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"citation_{ts}.json"
    out_path.write_text(json.dumps({
        "timestamp_utc": ts, "n_questions": len(rows), "n_scored": n_scored,
        "n_correct": n_correct, "citation_accuracy": accuracy,
        "grader_model": settings.generation_model, "per_question": per_question,
    }, indent=2), encoding="utf-8")

    print("\n================ Citation accuracy ================")
    print(f"  scored {n_scored} answered questions; correct={n_correct}")
    print(f"  citation_accuracy = {accuracy:.4f}" if accuracy is not None else "  n/a")
    print(f"Raw -> {out_path}")


if __name__ == "__main__":
    main()
