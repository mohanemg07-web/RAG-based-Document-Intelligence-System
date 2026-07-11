# Measured evaluation results

> All numbers below come from actual runs saved in `eval/results/`. Metrics with no run yet are marked **pending** (never placeholders). Regenerate with `python -m eval.make_results_md`.

## RAGAS (full pipeline)

**pending** — run `python -m eval.run_ragas` (needs COHERE_API_KEY).

## Citation accuracy

**pending** — run `python -m eval.citation_accuracy` (needs COHERE_API_KEY).

## Latency benchmark

**pending** — run `python -m eval.benchmark_latency` (dense-only baseline runs without a key).

## Latency benchmark — Colab (hardware-attributed)

**pending** — produced by the Colab build notebook (`ingestion/build_index_colab.ipynb`, section 6) and installed via `load_artifacts`.

## CV reconciliation (measured vs aspirational)

Status is **MEASURED** (value came from the linked JSON) or **PENDING** (the run command is shown instead of a number — never a placeholder).

| CV claim | Aspirational target | Measured | Status | Source |
|---|---|---|---|---|
| Faithfulness | 0.89 | — | **PENDING** | `python -m eval.run_ragas` |
| Answer relevancy | 0.85 | — | **PENDING** | `python -m eval.run_ragas` |
| Citation accuracy | 0.91 | — | **PENDING** | `python -m eval.citation_accuracy` |
| Latency reduction | 40% | — | **PENDING** | `python -m eval.benchmark_latency` |
| P95 latency (hybrid) | < 800 ms | — | **PENDING** | `python -m eval.benchmark_latency` |
