# Retrieval pipeline

Hybrid retrieval combining **dense** semantic search and **sparse** lexical
search, fused with **Reciprocal Rank Fusion (RRF)**, then refined by a
**Cohere cross-encoder reranker**. Every stage is independently toggleable via
`config.py` (`enable_dense`, `enable_sparse`, `enable_rerank`) so dense-only vs
hybrid vs hybrid+rerank can be benchmarked through one code path.

```
                    query
                      │
        ┌─────────────┴──────────────┐
        ▼                            ▼
  ┌───────────┐               ┌─────────────┐
  │  DENSE    │               │   SPARSE    │
  │  FAISS    │               │   BM25      │
  │ bge-small │               │ rank_bm25   │
  │ cosine⋅IP │               │ lexical     │
  └─────┬─────┘               └──────┬──────┘
    top-k (20)                   top-k (20)
        │  ranked list A             │  ranked list B
        └──────────────┬─────────────┘
                       ▼
             ┌───────────────────┐
             │  RRF fusion       │   score(d)=Σ 1/(k+rank_r(d)),  k=60
             │  rank-based, so   │   robust to dense/BM25 living on
             │  incomparable     │   different score scales
             │  scores are fine  │
             └─────────┬─────────┘
                 top-20 candidates
                       ▼
             ┌───────────────────┐
             │  Cohere Rerank    │   cross-encoder re-scores the 20
             │ rerank-english-v3 │   candidates against the query
             └─────────┬─────────┘
                 top-5 passages
                       ▼
              answer + citations
```

## Why this design

- **Dense (FAISS + bge-small-en-v1.5):** captures semantic similarity /
  paraphrase; embeddings L2-normalized so inner-product = cosine.
- **Sparse (BM25):** captures exact term / rare-token matches (names, IDs,
  jargon) that dense embeddings often miss.
- **RRF (k=60):** fuses the two *ranked* lists without needing their scores to
  be comparable — the key reason RRF beats naive score addition here.
- **Cohere Rerank:** a cross-encoder reads (query, passage) jointly and is far
  more precise than bi-encoder retrieval, but is expensive — so it only runs on
  the 20 fused candidates, not the whole corpus.

## Toggling stages

```bash
# hybrid + rerank (default)
python -m retrieval.demo "who painted the Mona Lisa"

# dense only
ENABLE_SPARSE=false ENABLE_RERANK=false python -m retrieval.demo "..."

# hybrid, no rerank
ENABLE_RERANK=false python -m retrieval.demo "..."
```

If `COHERE_API_KEY` is unset, the rerank stage is skipped and the final result
is the RRF top-N — the demo says so explicitly rather than inventing an order.
