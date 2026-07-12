"""RAGAS evaluation over the golden set.

    python -m eval.run_ragas [--golden eval/golden_200.jsonl] [--limit N]

Metrics: faithfulness, answer_relevancy, context_precision, context_recall.
The judge LLM + embeddings are Cohere command-r + bge-small (same as the app), so
no OpenAI key is needed. Per-question scores and aggregates are written to
eval/results/ragas_<timestamp>.json.

Requires COHERE_API_KEY. Refuses to run (rather than emit fake scores) without it.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from config import settings
from eval.checkpoint import ResumableRunner
from eval.cohere_utils import call_with_retry
from eval.pipeline import answer_query

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _load_golden(path: Path, limit: int | None):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=str, default="eval/golden_200.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not settings.has_cohere:
        raise SystemExit("COHERE_API_KEY not set - cannot run RAGAS. No fake scores written.")

    golden_path = Path(args.golden)
    if not golden_path.exists():
        raise SystemExit(f"{golden_path} not found. Run `python -m eval.generate_golden` first.")

    from datasets import Dataset
    from langchain_cohere import ChatCohere
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.metrics import (answer_relevancy, context_precision,
                               context_recall, faithfulness)

    rows = _load_golden(golden_path, args.limit)
    print(f"Collecting answers over {len(rows)} golden questions (resumable, with retry) ...")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runner = ResumableRunner(RESULTS_DIR / ".ragas_answers.progress.jsonl")
    if runner.completed_ids:
        print(f"  resuming: {len(runner.completed_ids)} answers already checkpointed on disk")

    def _answer(row):
        out = call_with_retry(answer_query, row["question"])
        return {"question": row["question"], "answer": out["answer"] or "",
                "contexts": out["contexts"], "ground_truth": row["ground_truth"]}

    collected = runner.run(
        rows, id_of=lambda r: r["id"], work=_answer,
        on_progress=lambda i, n: print(f"  answered {i}/{n}") if i % 20 == 0 else None,
    )
    keys = ("question", "answer", "contexts", "ground_truth")
    records = {k: [c[k] for c in collected] for k in keys}
    ds = Dataset.from_dict(records)
    judge = ChatCohere(model=settings.generation_model, cohere_api_key=settings.cohere_api_key)
    emb = HuggingFaceEmbeddings(model_name=settings.embedding_model,
                               cache_folder=str(settings.hf_cache_dir))

    # Trial key = 20 calls/min: throttle RAGAS hard (default is 16 concurrent workers,
    # which would blow the limit instantly) and give it generous retry/backoff.
    from ragas.run_config import RunConfig
    run_config = RunConfig(max_workers=2, max_retries=15, max_wait=90, timeout=300)

    print("Scoring with RAGAS (Cohere judge; throttled for trial rate limit) ...")
    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge, embeddings=emb, run_config=run_config,
    )

    df = result.to_pandas()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"ragas_{ts}.json"

    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    aggregates = {m: (float(df[m].mean()) if m in df else None) for m in metric_cols}
    payload = {
        "timestamp_utc": ts,
        "n_questions": len(rows),
        "judge_model": settings.generation_model,
        "embedding_model": settings.embedding_model,
        "aggregates": aggregates,
        "per_question": json.loads(df.to_json(orient="records")),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    runner.clear()  # scoring succeeded; drop the resumable answer checkpoint

    print("\n================ RAGAS aggregates ================")
    for m, v in aggregates.items():
        print(f"  {m:20s}: {v:.4f}" if v is not None else f"  {m:20s}: n/a")
    print(f"Raw -> {out_path}")


if __name__ == "__main__":
    main()
