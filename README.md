# RAG-based Document Intelligence System

Production-shaped Retrieval-Augmented Generation over a **50,000-chunk** hybrid index
spanning **thousands of Wikipedia articles** (a per-article chunk cap + streaming
shuffle keep the corpus broad; the exact `n_chunks` and `n_articles` live in
`data/index/manifest.json`). Built to run end-to-end on **free tiers**: FastAPI backend
on Render (512 MB), Streamlit dashboard on Streamlit Community Cloud, embeddings via a
small HuggingFace model on CPU.

> **Wording, precisely:** this is a *50,000-chunk index over N Wikipedia articles*
> (N = `n_articles` in the manifest) — **not** "50,000 documents". Chunks ≠ documents.

**Pipeline:** FAISS (dense) + BM25 (sparse) → Reciprocal Rank Fusion → Cohere
Rerank → Cohere `command-r` generation with grounded citations. Async FastAPI,
in-process LRU cache, LangSmith tracing, and a RAGAS + citation-accuracy +
latency evaluation harness.

> **On the numbers:** every metric in this README is either **measured** (with a
> link to the raw JSON in [`eval/results/`](eval/results/)) or marked **pending**.
> No placeholder numbers. See [`eval/RESULTS.md`](eval/RESULTS.md) for the current
> measured table.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (offline)"]
        W[wikimedia/wikipedia stream] --> C[RecursiveCharacterTextSplitter<br/>800 / 120]
        C --> E[bge-small-en-v1.5<br/>CPU embeddings]
        E --> F[(FAISS IndexFlatIP)]
        C --> B[(BM25 rank_bm25)]
    end

    subgraph API["FastAPI backend (Render free tier)"]
        Q[POST /query] --> CACHE{LRU cache hit?}
        CACHE -- yes --> RESP[answer + citations]
        CACHE -- no --> DENSE[Dense: FAISS top-k]
        CACHE -- no --> SPARSE[Sparse: BM25 top-k]
        DENSE --> RRF[Reciprocal Rank Fusion k=60]
        SPARSE --> RRF
        RRF --> RERANK[Cohere Rerank top-20 -> top-5]
        RERANK --> GEN[Cohere command-r<br/>grounded citations]
        GEN --> RESP
    end

    subgraph Dashboard["Streamlit Cloud"]
        UI[Query UI + per-stage scores] --> Q
    end

    F -.-> DENSE
    B -.-> SPARSE
    API -.traces.-> LS[LangSmith]
```

## Quickstart

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Get the index. Two options:
#    (a) small/dev index locally (minutes on CPU):
python -m ingestion.build_index --target-chunks 8000
#    (b) the full 50k+ index on a Colab T4 (recommended), then bring it back:
#        - run ingestion/build_index_colab.ipynb  -> downloads rag_index_artifacts.zip
python -m ingestion.load_artifacts ~/Downloads/rag_index_artifacts.zip

# 2. See the retrieval stages side by side
python -m retrieval.demo "who painted the Mona Lisa"

# 3. Run the API
uvicorn app.main:app --reload
curl -s localhost:8000/health

# 4. Query it
curl -s -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"query":"When did World War II end?"}' | python -m json.tool

# 5. Dashboard
streamlit run dashboard/app.py
```

Generation and reranking need a **Cohere** key (free trial):

```bash
cp .env.example .env    # then set COHERE_API_KEY
```

Without a key the system still runs: retrieval works fully; generation/rerank
degrade gracefully and say so (no fabricated answers).

## Measured results

Every number below comes from an actual run saved in [`eval/results/`](eval/results/);
full detail + per-question scores in [`eval/RESULTS.md`](eval/RESULTS.md) (regenerate with
`python -m eval.make_results_md`). Corpus: **50,000 chunks over 14,500 Wikipedia articles**.

**RAGAS** — full pipeline, n=50, judge `command-r-08-2024`
([`ragas_*.json`](eval/results/)):

| Metric | Measured |
|---|---|
| faithfulness | **0.995** |
| answer relevancy | **0.886** |
| context precision | **0.888** |
| context recall | **0.959** |

**Citation accuracy** — n=50, rubric [`eval/CITATION_RUBRIC.md`](eval/CITATION_RUBRIC.md)
([`citation_*.json`](eval/results/)): **0.82** (41/50 answers fully supported).

**Retrieval latency** — Colab **Tesla T4**, N=100
([`latency_colab_*.json`](eval/results/)): dense-only **22 ms** mean · hybrid (FAISS+BM25+RRF)
**283 ms** mean / **381 ms** P95. Hybrid trades latency for recall — it is *slower* than
dense, not faster. Warm app-level cache hit ≈ **0.06 ms** (in-process LRU). *(Measured on
GPU; the Render CPU free tier is slower — see "Render fit". A local benchmark here is
swap-bound and not run.)*

Reproduce:

```bash
pip install -r requirements-eval.txt
cp .env.example .env                       # set COHERE_API_KEY
python -m eval.generate_golden             # -> eval/golden_200.jsonl (20-question review pause)
python -m eval.run_ragas --limit 50        # -> eval/results/ragas_*.json  (resumable)
python -m eval.citation_accuracy --limit 50 # -> eval/results/citation_*.json  (resumable)
python -m eval.make_results_md             # -> eval/RESULTS.md
```

## Free-tier design decisions

These constraints shaped the architecture (not afterthoughts):

- **Embeddings = `BAAI/bge-small-en-v1.5` on CPU.** 384-dim, ~130 MB — fits free
  RAM and needs no GPU. Larger models were rejected on the 512 MB budget.
- **FAISS `IndexFlatIP` with normalized vectors.** Exact cosine search; 50k × 384
  float32 ≈ 77 MB — cheap and no training step. (See "more compute" for IVF/HNSW.)
- **In-process LRU cache, not Redis.** Render free tier has no managed Redis and a
  single instance, so an external cache adds latency and cost for no gain. The
  `CacheBackend` interface is Redis-shaped so it's a drop-in swap on a paid tier.
- **Reranker client is lazy-loaded**; embedding model + indexes load once at
  startup. Peak RSS is printed at boot so the 512 MB budget stays observable.
- **Cohere for both generation and rerank** — one free-trial key, one dependency.
- **LangSmith tracing is env-gated** — the app runs fully offline when unset.
- **Dashboard is a thin HTTP client** (`dashboard/requirements.txt` is just
  streamlit + requests) so Streamlit Cloud builds fast and stays within its limits.
- **Index built on Colab GPU, served on CPU free tier.** Embedding 50k chunks is
  RAM/compute-heavy, so the build runs on a Colab T4 ([`ingestion/build_index_colab.ipynb`](ingestion/build_index_colab.ipynb))
  and the resulting artifacts are downloaded and served read-only — the exact
  "heavy compute offline, cheap inference online" split this project is about. The
  real chunk count lives in `data/index/manifest.json` and is validated on load.

## Render free-tier fit — measured budget (honest)

I **measured** peak RSS of each component on CPU (bge-small, 500-chunk index) and
extrapolated the corpus-scaling terms to 50k. These are real numbers, not estimates:

| Component | Cost | Scales with |
|---|---|---|
| Python + FastAPI + faiss/numpy import | ~42 MB | fixed |
| **torch + bge-small embedding model** | **~442 MB** | **fixed** (loads on first query) |
| FAISS flat (fp32) | 1.5 KB/chunk → **77 MB** @ 50k | corpus |
| FAISS fp16 variant | 0.77 KB/chunk → **38 MB** @ 50k | corpus |
| chunk texts held in RAM | 24.7 KB/chunk → **~1235 MB** @ 50k | corpus |
| BM25 (rank_bm25, in-RAM corpus) | 8.0 KB/chunk → **~402 MB** @ 50k | corpus |

**Measured peak at 500 chunks is already ~500 MB. Projected peak at 50k ≈ 2.2 GB —
about 4.3× over Render's 512 MB free tier. It does not fit.**

fp16 (shipped, `FAISS_VARIANT=fp16`) saves ~38 MB at 50k — **near-lossless but not the
fix**: the embedding model, in-RAM chunk texts, and BM25 dominate, not the vector index.
The honest levers that would actually make 50k fit 512 MB:

1. **Drop torch at serve time** — ONNX Runtime for bge-small (~150 MB vs 442 MB), or
   embed both corpus *and* query with the Cohere embeddings API (no local model). Biggest win.
2. **Lazy, disk-backed chunk store** — keep only offsets in RAM, read text for the top-k
   only (~24.7 KB/chunk → ~1 KB/chunk).
3. **Disk-backed / compact BM25** instead of holding the tokenized corpus in RAM.

Until then the pragmatic deploy is a **small index** on the free tier
(`--target-chunks` a few hundred, or `FAISS_VARIANT=fp16`) with the full 50k index kept
for local/Colab demos — or serve the API on a paid tier / different host. This budget is
reproducible; the per-component method is in the repo's `measure_rss` approach.

## Known limitations

- **Render 512 MB does not hold the full 50k index in-process** — see the measured budget
  above; the embedding model alone is ~442 MB. Deploy a small index or move off free tier.
- **Render cold starts:** free web services spin down after ~15 min idle and take
  ~30–60 s to wake. First request after idle is slow; there's no free always-on.
- **Index on ephemeral disk:** the full 50k index isn't committed; free tier needs
  either a smaller index built at deploy (`--target-chunks 8000`) or a fetch step
  (see [`docker/DEPLOY.md`](docker/DEPLOY.md) and `render.yaml`).
- **Cohere free-trial rate limits** cap eval throughput; the 200-question RAGAS +
  citation runs may need to be chunked.
- **CPU embedding** makes index build the slowest step (minutes for 50k chunks).

## What I'd do with more compute

- Swap FAISS `IndexFlatIP` for `IVF-PQ` or `HNSW` for sub-linear search at 1M+ chunks.
- Larger embedding model (`bge-base`/`bge-large`) + GPU, and a fine-tuned reranker.
- Persistent Redis cache + horizontal API replicas behind a load balancer.
- Always-on host (no cold starts), and a nightly eval job writing to `eval/results/`.
- Expand the golden set to 1k+ with human review, and add answer-correctness /
  hallucination-rate metrics alongside RAGAS.

## Repo layout

```
app/          FastAPI backend (async /query, /health, /metrics, cache, generation)
ingestion/    loaders, chunking, embedder, build_index
retrieval/    hybrid search, RRF, Cohere rerank, demo  (+ retrieval/README.md)
eval/         golden set, RAGAS, citation accuracy, latency benchmark, results/
dashboard/    Streamlit app
docker/        Dockerfiles, docker-compose, DEPLOY.md
config.py     single source of truth for all tunables
```

## License

MIT (see `LICENSE`).
