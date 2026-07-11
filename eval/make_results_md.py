"""Build eval/RESULTS.md from the raw JSON in eval/results/.

    python -m eval.make_results_md

Pulls the most recent ragas_*, citation_*, latency_* result files and renders a
summary table. Any metric with no result file is written as **pending** — never a
placeholder. Each CV target is shown next to the MEASURED value with a flag when
they differ.
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
OUT = Path(__file__).resolve().parent / "RESULTS.md"

# Aspirational targets that were on the CV — MEASURED values replace these.
CV_TARGETS = {
    "faithfulness": 0.89,
    "answer_relevancy": 0.85,
    "citation_accuracy": 0.91,
    "latency_reduction_pct": 40.0,
    "p95_ms": 800.0,
}


def _latest(prefix: str):
    files = sorted(RESULTS_DIR.glob(f"{prefix}_*.json"))
    if not files:
        return None, None
    f = files[-1]
    return json.loads(f.read_text(encoding="utf-8")), f.name


def _flag(measured, target, higher_better=True, tol=0.0):
    if measured is None:
        return "⏳ pending"
    if higher_better:
        return "✅ meets/exceeds" if measured >= target - tol else "⚠️ below target"
    return "✅ meets" if measured <= target + tol else "⚠️ above target"


def main() -> None:
    ragas, ragas_f = _latest("ragas")
    citation, citation_f = _latest("citation")
    latency, latency_f = _latest("latency")

    lines = ["# Measured evaluation results", "",
             "> All numbers below come from actual runs saved in `eval/results/`. "
             "Metrics with no run yet are marked **pending** (never placeholders). "
             "Regenerate with `python -m eval.make_results_md`.", ""]

    # RAGAS
    lines += ["## RAGAS (full pipeline)", ""]
    if ragas:
        agg = ragas["aggregates"]
        lines += [f"Source: `eval/results/{ragas_f}` — {ragas['n_questions']} questions, "
                  f"judge=`{ragas['judge_model']}`", "",
                  "| Metric | Measured | CV target | Status |",
                  "|---|---|---|---|"]
        for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            v = agg.get(m)
            tgt = CV_TARGETS.get(m)
            tgt_s = f"{tgt}" if tgt is not None else "—"
            status = _flag(v, tgt) if tgt is not None else ("measured" if v is not None else "⏳ pending")
            vs = f"{v:.4f}" if v is not None else "pending"
            lines.append(f"| {m} | {vs} | {tgt_s} | {status} |")
    else:
        lines += ["**pending** — run `python -m eval.run_ragas` (needs COHERE_API_KEY)."]
    lines.append("")

    # Citation accuracy
    lines += ["## Citation accuracy", ""]
    if citation:
        v = citation["citation_accuracy"]
        vs = f"{v:.4f}" if v is not None else "pending"
        lines += [f"Source: `eval/results/{citation_f}` — {citation['n_scored']} scored answers "
                  f"(rubric: `eval/CITATION_RUBRIC.md`)", "",
                  "| Metric | Measured | CV target | Status |",
                  "|---|---|---|---|",
                  f"| citation_accuracy | {vs} | {CV_TARGETS['citation_accuracy']} | "
                  f"{_flag(v, CV_TARGETS['citation_accuracy'])} |"]
    else:
        lines += ["**pending** — run `python -m eval.citation_accuracy` (needs COHERE_API_KEY)."]
    lines.append("")

    # Latency
    lines += ["## Latency benchmark", ""]
    if latency:
        c = latency["configs"]
        d = latency["deltas"]
        lines += [f"Source: `eval/results/{latency_f}` — {latency['measures']}, "
                  f"rerank_applied={latency['rerank_applied']}", "",
                  "| Config | mean (ms) | P95 (ms) |",
                  "|---|---|---|",
                  f"| dense-only baseline | {c['dense_only_baseline']['mean_ms']} | {c['dense_only_baseline']['p95_ms']} |",
                  f"| hybrid+rerank | {c['hybrid_rerank']['mean_ms']} | {c['hybrid_rerank']['p95_ms']} |",
                  f"| hybrid + cache hit | {c['hybrid_rerank_cache_hit']['mean_ms']} | {c['hybrid_rerank_cache_hit']['p95_ms']} |",
                  "",
                  f"- hybrid vs dense (mean): **{d['hybrid_vs_dense_mean_pct']}%**",
                  f"- cache vs hybrid (mean): **{d['cache_vs_hybrid_mean_pct']}%**",
                  f"- CV target was *40% latency reduction* / *P95 < 800 ms* — compare against the measured rows above."]
    else:
        lines += ["**pending** — run `python -m eval.benchmark_latency` "
                  "(dense-only baseline runs without a key)."]
    lines.append("")

    lines += ["## CV reconciliation", "",
              "| CV claim | Measured value | File of record |",
              "|---|---|---|",
              f"| faithfulness 0.89 | {_val(ragas, 'aggregates', 'faithfulness')} | {ragas_f or '—'} |",
              f"| relevancy 0.85 | {_val(ragas, 'aggregates', 'answer_relevancy')} | {ragas_f or '—'} |",
              f"| 91% citation accuracy | {_top(citation, 'citation_accuracy')} | {citation_f or '—'} |",
              f"| 40% latency reduction | {_val(latency, 'deltas', 'cache_vs_hybrid_mean_pct')} (cache vs hybrid) | {latency_f or '—'} |",
              f"| P95 < 800 ms | {_p95(latency)} | {latency_f or '—'} |",
              ""]

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT}")


def _val(obj, section, key):
    if not obj:
        return "pending"
    v = obj.get(section, {}).get(key)
    return f"{v:.4f}" if isinstance(v, float) else (str(v) if v is not None else "pending")


def _top(obj, key):
    if not obj:
        return "pending"
    v = obj.get(key)
    return f"{v:.4f}" if isinstance(v, float) else (str(v) if v is not None else "pending")


def _p95(latency):
    if not latency:
        return "pending"
    return f"{latency['configs']['hybrid_rerank']['p95_ms']} ms (hybrid P95)"


if __name__ == "__main__":
    main()
