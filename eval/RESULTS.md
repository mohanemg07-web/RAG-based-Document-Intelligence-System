# Measured evaluation results

> All numbers below come from actual runs saved in `eval/results/`. Metrics with no run yet are marked **pending** (never placeholders). Regenerate with `python -m eval.make_results_md`.

## RAGAS (full pipeline)

**pending** — run `python -m eval.run_ragas` (needs COHERE_API_KEY).

## Citation accuracy

**pending** — run `python -m eval.citation_accuracy` (needs COHERE_API_KEY).

## Latency benchmark

**pending** — run `python -m eval.benchmark_latency` (dense-only baseline runs without a key).

## Latency benchmark — Colab (hardware-attributed)

Source: `eval/results/latency_colab_20260712T084909Z.json` — retrieval latency (dense-only vs hybrid, rerank excluded/keyless), cold + warm cache; N=100 queries.
Hardware: GPU=`Tesla T4`, CPU=2, RAM=13.6 GB, device=`cuda`.

| Config | mean (ms) | p50 (ms) | P95 (ms) |
|---|---|---|---|
| dense-only | 21.976 | 21.087 | 29.008 |
| hybrid (no rerank) | 283.294 | 271.687 | 381.471 |
| hybrid + cache hit *(degenerate — see caveat)* | 0.0 | 0.0 | 0.0 |

- hybrid vs dense (mean): **+1189.1%** — hybrid adds BM25 scoring over the full corpus; this is a real quality-vs-latency tradeoff, not overhead to hide.

> ⚠️ **Cache caveat — do NOT cite the cache_hit row / the −100%.** In the Colab notebook the "cache hit" is a bare Python dict lookup, so it times ~0.0 ms by construction (a degenerate measurement, not a real cache). The **honest warm-cache latency is the app-level ≈ 0.06 ms** measured against the running API (Checkpoint 3, in-process LRU). The `-100%` delta is a math artifact of the 0.0 ms and is intentionally not surfaced as a metric.

- NB: GPU-embedded on Colab; the Render CPU free tier is slower (see README 'Render fit').

## CV reconciliation (measured vs aspirational)

Status is **MEASURED** (value from the linked JSON), **PENDING** (run command shown, never a placeholder), or **REFUTED** (measurement contradicts the claim).

| CV claim | Aspirational target | Measured | Status | Source |
|---|---|---|---|---|
| Faithfulness | 0.89 | — | **PENDING** | `python -m eval.run_ragas` |
| Answer relevancy | 0.85 | — | **PENDING** | `python -m eval.run_ragas` |
| Citation accuracy | 0.91 | — | **PENDING** | `python -m eval.citation_accuracy` |
| ~~Latency reduction~~ | 40% (claimed) | hybrid is **+1189.1% vs dense** (recall tradeoff); warm cache ≈0.06 ms app-level | **REFUTED** | `eval/results/latency_colab_20260712T084909Z.json` + Checkpoint 3 |
| P95 latency (hybrid) | < 800 ms | 381.471 ms *(Colab T4 GPU; CPU serve tier is slower)* | **MEASURED** | `eval/results/latency_colab_20260712T084909Z.json` |

*The "40% latency reduction" claim does not survive measurement — hybrid retrieval trades latency for recall/quality (quality to be quantified by RAGAS). The real speedup axis is app-level caching (≈0.06 ms warm, Checkpoint 3).*