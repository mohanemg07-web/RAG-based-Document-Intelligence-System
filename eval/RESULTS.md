# Measured evaluation results

> All numbers below come from actual runs saved in `eval/results/`. Metrics with no run yet are marked **pending** (never placeholders). Regenerate with `python -m eval.make_results_md`.

## RAGAS (full pipeline)

**pending** — run `python -m eval.run_ragas` (needs COHERE_API_KEY).

## Citation accuracy

**pending** — run `python -m eval.citation_accuracy` (needs COHERE_API_KEY).

## Latency benchmark

**pending** — run `python -m eval.benchmark_latency` (dense-only baseline runs without a key).

## CV reconciliation

| CV claim | Measured value | File of record |
|---|---|---|
| faithfulness 0.89 | pending | — |
| relevancy 0.85 | pending | — |
| 91% citation accuracy | pending | — |
| 40% latency reduction | pending (cache vs hybrid) | — |
| P95 < 800 ms | pending | — |
