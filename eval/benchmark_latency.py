"""Latency benchmark: dense-only baseline vs hybrid+rerank (+ cache effect).

    python -m eval.benchmark_latency [--queries eval/golden_200.jsonl] [--runs 3]

Measures RETRIEVAL latency (mean + P95) for the same query set under two configs
on the same hardware, and the cache-hit latency. Reports the measured % delta —
whatever it actually is. Saves eval/results/latency_<timestamp>.json.

The dense-only config runs WITHOUT any API key. The hybrid+rerank config only
applies the Cohere rerank stage if COHERE_API_KEY is set; otherwise the run is
still recorded but flagged `rerank_applied=false` (honest — not a fake rerank).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from config import settings
from retrieval.retriever import get_retriever

RESULTS_DIR = Path(__file__).resolve().parent / "results"

_DEFAULT_QUERIES = [
    "When did World War II end?", "Who wrote the theory of evolution?",
    "What is the capital of Australia?", "How does photosynthesis work?",
    "What causes the seasons on Earth?", "Who was the first person on the Moon?",
    "What is the speed of light?", "What is the largest planet in the solar system?",
    "Who painted the Mona Lisa?", "What is the boiling point of water?",
    "What language is spoken in Brazil?", "What is the tallest mountain on Earth?",
    "Who discovered penicillin?", "What is the chemical symbol for iron?",
    "When was the printing press invented?",
]


def _percentile(vals, pct):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _time_config(retriever, queries, runs, cache=None):
    lats = []
    for _ in range(runs):
        for q in queries:
            if cache is not None and q in cache:
                t = time.perf_counter()
                _ = cache[q]
                lats.append((time.perf_counter() - t) * 1000)
                continue
            t = time.perf_counter()
            res = retriever.retrieve(q, explain=False)
            dt = (time.perf_counter() - t) * 1000
            lats.append(dt)
            if cache is not None:
                cache[q] = res
    return lats


def _stats(lats):
    return {
        "n": len(lats),
        "mean_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
        "p50_ms": round(_percentile(lats, 0.50), 2),
        "p95_ms": round(_percentile(lats, 0.95), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=str, default=None)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args()

    if args.queries and Path(args.queries).exists():
        rows = [json.loads(l) for l in Path(args.queries).read_text(encoding="utf-8").splitlines() if l.strip()]
        queries = [r["question"] for r in rows][: args.limit]
    else:
        queries = _DEFAULT_QUERIES
    print(f"Benchmarking {len(queries)} queries x {args.runs} runs ...")

    retriever = get_retriever()

    # --- Config A: dense-only baseline (keyless) ---
    settings.enable_dense, settings.enable_sparse, settings.enable_rerank = True, False, False
    dense_lats = _time_config(retriever, queries, args.runs)

    # --- Config B: hybrid + rerank (rerank applied only if key present) ---
    settings.enable_dense, settings.enable_sparse, settings.enable_rerank = True, True, True
    probe = retriever.retrieve(queries[0], explain=False)
    rerank_applied = probe["config"]["rerank_applied"]
    hybrid_lats = _time_config(retriever, queries, args.runs)

    # --- Cache effect: warm second pass on hybrid ---
    cache = {}
    _time_config(retriever, queries, 1, cache=cache)          # populate
    warm_lats = _time_config(retriever, queries, args.runs, cache=cache)  # all hits

    dense_s, hybrid_s, warm_s = _stats(dense_lats), _stats(hybrid_lats), _stats(warm_lats)

    def pct_delta(a, b):  # % change from a (baseline) to b
        return round((b - a) / a * 100, 1) if a else None

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "n_queries": len(queries), "runs": args.runs,
        "measures": "retrieval latency (excludes LLM generation)",
        "rerank_applied": rerank_applied,
        "cohere_key_present": settings.has_cohere,
        "configs": {
            "dense_only_baseline": dense_s,
            "hybrid_rerank": hybrid_s,
            "hybrid_rerank_cache_hit": warm_s,
        },
        "deltas": {
            "hybrid_vs_dense_mean_pct": pct_delta(dense_s["mean_ms"], hybrid_s["mean_ms"]),
            "hybrid_vs_dense_p95_pct": pct_delta(dense_s["p95_ms"], hybrid_s["p95_ms"]),
            "cache_vs_hybrid_mean_pct": pct_delta(hybrid_s["mean_ms"], warm_s["mean_ms"]),
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = payload["timestamp_utc"]
    out_path = RESULTS_DIR / f"latency_{ts}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n================ Latency (retrieval) ================")
    print(f"  dense-only baseline : mean {dense_s['mean_ms']:.1f} ms | P95 {dense_s['p95_ms']:.1f} ms")
    print(f"  hybrid+rerank       : mean {hybrid_s['mean_ms']:.1f} ms | P95 {hybrid_s['p95_ms']:.1f} ms "
          f"(rerank_applied={rerank_applied})")
    print(f"  hybrid + cache hit  : mean {warm_s['mean_ms']:.1f} ms | P95 {warm_s['p95_ms']:.1f} ms")
    print(f"  delta hybrid vs dense (mean): {payload['deltas']['hybrid_vs_dense_mean_pct']}%")
    print(f"  delta cache vs hybrid (mean): {payload['deltas']['cache_vs_hybrid_mean_pct']}%")
    print(f"Raw -> {out_path}")


if __name__ == "__main__":
    main()
