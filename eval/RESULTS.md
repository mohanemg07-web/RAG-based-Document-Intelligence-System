# Measured evaluation results

> All numbers below come from actual runs saved in `eval/results/`. Metrics with no run yet are marked **pending** (never placeholders). Regenerate with `python -m eval.make_results_md`.

## RAGAS (full pipeline)

**pending** — run `python -m eval.run_ragas` (needs COHERE_API_KEY).

## Citation accuracy

**pending** — run `python -m eval.citation_accuracy` (needs COHERE_API_KEY).

## Latency benchmark

**pending** — run `python -m eval.benchmark_latency` (dense-only baseline runs without a key).

## Latency benchmark — Colab (hardware-attributed)

Source: `eval/results/latency_colab_20260711T190649Z.json` — retrieval latency (dense-only vs hybrid, rerank excluded/keyless), cold + warm cache; N=100 queries.
Hardware: GPU=`Tesla T4`, CPU=2, RAM=13.6 GB, device=`cuda`.

| Config | mean (ms) | p50 (ms) | P95 (ms) |
|---|---|---|---|
| dense-only | 17.51 | 17.191 | 19.58 |
| hybrid (no rerank) | 276.127 | 256.007 | 376.893 |
| hybrid + cache hit | 0.0 | 0.0 | 0.001 |

- hybrid vs dense (mean): **1477.0%**
- cache vs hybrid (mean): **-100.0%**
- NB: GPU-embedded on Colab; the Render CPU free tier is slower (see README 'Render fit').

## CV reconciliation (measured vs aspirational)

Status is **MEASURED** (value came from the linked JSON) or **PENDING** (the run command is shown instead of a number — never a placeholder).

| CV claim | Aspirational target | Measured | Status | Source |
|---|---|---|---|---|
| Faithfulness | 0.89 | — | **PENDING** | `python -m eval.run_ragas` |
| Answer relevancy | 0.85 | — | **PENDING** | `python -m eval.run_ragas` |
| Citation accuracy | 0.91 | — | **PENDING** | `python -m eval.citation_accuracy` |
| Latency reduction | 40% | -100.0% | **MEASURED** | `eval/results/latency_colab_20260711T190649Z.json` |
| P95 latency (hybrid) | < 800 ms | 376.893 ms (Colab GPU) | **MEASURED** | `eval/results/latency_colab_20260711T190649Z.json` |
