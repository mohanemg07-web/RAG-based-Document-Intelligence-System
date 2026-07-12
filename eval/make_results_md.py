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


def _latest(prefix: str, exclude: str | None = None):
    files = sorted(f for f in RESULTS_DIR.glob(f"{prefix}_*.json")
                   if not (exclude and exclude in f.name))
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
    latency, latency_f = _latest("latency", exclude="_colab_")
    latency_colab, latency_colab_f = _latest("latency_colab")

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
        # interpretive line so the numbers are read together, not cherry-picked
        cp = agg.get("context_precision")
        cacc = citation.get("citation_accuracy") if citation else None
        note = ("> **Read together:** a near-1.0 **faithfulness** reflects tight grounding of "
                "answers in the *retrieved* context; whether the *right* context was retrieved is "
                "captured by **context precision**")
        note += f" ({cp:.3f})" if isinstance(cp, (int, float)) else ""
        note += " and **citation accuracy**"
        note += f" ({cacc:.2f})" if isinstance(cacc, (int, float)) else ""
        note += ". The metrics are read as a set, not cherry-picked."
        lines += ["", note]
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
        lines += ["**Not run on this host (intentional).** The local machine is RAM/swap-bound "
                  "for the 50k index (per-query embed ~9 s here vs ~22 ms on the Colab T4), so a "
                  "local latency benchmark would measure swap, not the pipeline. The **Colab T4 "
                  "retrieval benchmark below is the latency of record.**"]
    lines.append("")

    # Colab latency (hardware-attributed, from the build notebook)
    lines += ["## Latency benchmark — Colab (hardware-attributed)", ""]
    if latency_colab:
        c = latency_colab["configs"]
        d = latency_colab["deltas"]
        hw = latency_colab.get("hardware", {})
        lines += [f"Source: `eval/results/{latency_colab_f}` — {latency_colab['measures']}; "
                  f"N={latency_colab['n_queries']} queries.",
                  f"Hardware: GPU=`{hw.get('gpu')}`, CPU={hw.get('cpu_count')}, "
                  f"RAM={hw.get('ram_gb')} GB, device=`{hw.get('device')}`.", "",
                  "| Config | mean (ms) | p50 (ms) | P95 (ms) |",
                  "|---|---|---|---|",
                  f"| dense-only | {c['dense_only']['mean_ms']} | {c['dense_only']['p50_ms']} | {c['dense_only']['p95_ms']} |",
                  f"| hybrid (no rerank) | {c['hybrid']['mean_ms']} | {c['hybrid']['p50_ms']} | {c['hybrid']['p95_ms']} |",
                  f"| hybrid + cache hit *(degenerate — see caveat)* | {c['hybrid_cache_hit']['mean_ms']} | {c['hybrid_cache_hit']['p50_ms']} | {c['hybrid_cache_hit']['p95_ms']} |",
                  "",
                  f"- hybrid vs dense (mean): **+{d['hybrid_vs_dense_mean_pct']}%** — hybrid adds BM25 scoring over the full corpus; this is a real quality-vs-latency tradeoff, not overhead to hide.",
                  "",
                  "> ⚠️ **Cache caveat — do NOT cite the cache_hit row / the −100%.** In the "
                  "Colab notebook the \"cache hit\" is a bare Python dict lookup, so it times "
                  "~0.0 ms by construction (a degenerate measurement, not a real cache). The "
                  "**honest warm-cache latency is the app-level ≈ 0.06 ms** measured against the "
                  "running API (Checkpoint 3, in-process LRU). The `-100%` delta is a math "
                  "artifact of the 0.0 ms and is intentionally not surfaced as a metric.",
                  "",
                  "- NB: GPU-embedded on Colab; the Render CPU free tier is slower (see README 'Render fit')."]
    else:
        lines += ["**pending** — produced by the Colab build notebook "
                  "(`ingestion/build_index_colab.ipynb`, section 6) and installed via "
                  "`load_artifacts`."]
    lines.append("")

    # Each row: aspirational CV target vs the MEASURED value, explicitly labelled
    # MEASURED or PENDING, with the exact source JSON path (or the command to produce it).
    def row(claim, target, value_str, source, higher_better=True):
        if value_str is None:
            return f"| {claim} | {target} | — | **PENDING** | `{source}` |"
        return f"| {claim} | {target} | {value_str} | **MEASURED** | `eval/results/{source}` |"

    # The "40% latency reduction" claim is REFUTED by measurement: hybrid is SLOWER
    # than dense (BM25 adds recall at a latency cost). Render it honestly, not as a number.
    lat_src = latency_colab_f or latency_f
    if latency_colab:
        hyb_delta = latency_colab["deltas"]["hybrid_vs_dense_mean_pct"]
        lat_reduction_row = (f"| ~~Latency reduction~~ | 40% (claimed) | hybrid is **+{hyb_delta}% vs dense** "
                             f"(recall tradeoff); warm cache ≈0.06 ms app-level | **REFUTED** | "
                             f"`eval/results/{lat_src}` + Checkpoint 3 |")
        p95_row = (f"| P95 latency (hybrid) | < 800 ms | {latency_colab['configs']['hybrid']['p95_ms']} ms "
                   f"*(Colab T4 GPU; CPU serve tier is slower)* | **MEASURED** | `eval/results/{lat_src}` |")
    else:
        lat_reduction_row = "| Latency reduction | 40% | — | **PENDING** | `python -m eval.benchmark_latency` |"
        p95_row = "| P95 latency (hybrid) | < 800 ms | — | **PENDING** | `python -m eval.benchmark_latency` |"

    lines += ["## CV reconciliation (measured vs aspirational)", "",
              "Status is **MEASURED** (value from the linked JSON), **PENDING** (run command "
              "shown, never a placeholder), or **REFUTED** (measurement contradicts the claim).", "",
              "| CV claim | Aspirational target | Measured | Status | Source |",
              "|---|---|---|---|---|",
              row("Faithfulness", "0.89", _fval(ragas, "faithfulness"),
                  ragas_f or "python -m eval.run_ragas"),
              row("Answer relevancy", "0.85", _fval(ragas, "answer_relevancy"),
                  ragas_f or "python -m eval.run_ragas"),
              row("Citation accuracy", "0.91", _cval(citation),
                  citation_f or "python -m eval.citation_accuracy"),
              lat_reduction_row,
              p95_row,
              "",
              "*The \"40% latency reduction\" claim does not survive measurement — hybrid "
              "retrieval trades latency for recall/quality (quality to be quantified by RAGAS). "
              "The real speedup axis is app-level caching (≈0.06 ms warm, Checkpoint 3).*"]

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT}")


def _fval(ragas, key):
    if not ragas:
        return None
    v = ragas.get("aggregates", {}).get(key)
    return f"{v:.4f}" if isinstance(v, (int, float)) else None


def _cval(citation):
    if not citation:
        return None
    v = citation.get("citation_accuracy")
    return f"{v:.4f}" if isinstance(v, (int, float)) else None


def _dval(latency, key, suffix=""):
    if not latency:
        return None
    v = latency.get("deltas", {}).get(key)
    return f"{v}{suffix}" if v is not None else None


def _p95(latency, latency_colab=None):
    if latency:
        return f"{latency['configs']['hybrid_rerank']['p95_ms']} ms"
    if latency_colab:
        return f"{latency_colab['configs']['hybrid']['p95_ms']} ms (Colab GPU)"
    return None


if __name__ == "__main__":
    main()
