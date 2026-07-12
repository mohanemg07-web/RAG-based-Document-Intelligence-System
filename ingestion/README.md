# Ingestion

Streams Wikipedia → chunks → embeds (bge-small) → FAISS + BM25 → persists a bundle
the retrieval layer reads.

## The "50,000+" count — measured precisely

The headline number is **chunks**, not documents. One Wikipedia *article* is split
into many *chunks* by the splitter; the corpus is deliberately sized to **≥ 50,000
chunks**. The exact figures for any build are recorded in `data/index/manifest.json`
(`n_chunks` and `n_articles`) and verified by `store.validate_index()` — the CV
number is whatever that file says, never a guess. Cite it as "50,000-chunk index over
N articles", never "50,000 documents".

**Corpus breadth.** Two controls keep the 50k chunks spread across *many* articles
rather than concentrated in a few long ones (which would make retrieval unrealistically
easy and the demo narrow): `max_chunks_per_doc` caps chunks per article, and a streaming
`shuffle_buffer` samples across the whole encyclopedia instead of the alphabetical
prefix. Both live in `config.py` and are mirrored in `build_index_colab.ipynb`; the
manifest records the values used.

## Pipeline

| Stage | Component | Notes |
|---|---|---|
| Load | `loaders.stream_wikipedia` | `wikimedia/wikipedia` `20231101.en`, **streamed** (never downloads the full ~20 GB). Skips stubs < 200 chars. |
| Chunk | `chunking` — `RecursiveCharacterTextSplitter` | `chunk_size=800`, `chunk_overlap=120`. 800 chars ≈ 150–200 tokens for bge-small (512-token limit) with headroom; 120 (~15%) overlap keeps context across boundaries without exploding the count. Records `char_start/char_end` for citation spans. |
| Embed | `embedder.Embedder` (bge-small-en-v1.5) | 384-dim, L2-normalized so FAISS inner-product = cosine. Query-vs-passage instruction handled per bge convention. |
| Index | FAISS `IndexFlatIP` + `rank_bm25.BM25Okapi` | Exact cosine + lexical. BM25 tokenizer is shared via `store.tokenize` so query tokenization matches the index. |
| Persist | `store` | `chunks.jsonl`, `faiss.index`, `bm25.pkl`, `manifest.json`. |

## Two ways to build

**A. Local (dev / small index)** — good for a working demo:

```bash
python -m ingestion.build_index --target-chunks 8000    # minutes on CPU
```

**B. Colab T4 (the real 50k) — recommended.** CPU embedding of 50k chunks is slow
on a laptop (RAM-bound); a T4 does it in minutes. This mirrors the project's design
story: **heavy compute on Colab, inference on free tiers.**

1. Open [`build_index_colab.ipynb`](build_index_colab.ipynb) in Colab, set runtime
   to **T4 GPU**, Run all.
2. It builds the full index and downloads `rag_index_artifacts.zip`.
3. Back here, install + validate the bundle:
   ```bash
   python -m ingestion.load_artifacts ~/Downloads/rag_index_artifacts.zip
   ```
   This copies the four files into `data/index/` and prints `validate_index()` —
   your **Checkpoint 1** against the real `manifest.json`.

The notebook reproduces this module's exact formats (chunk schema, 800/120 splitter,
bge-small normalized IndexFlatIP, BM25 tokenizer), so the bundle is drop-in
compatible — no conversion step.

## Verify a build

```bash
python -c "from ingestion import store, json; print(json.dumps(store.validate_index(), indent=2))"
```
`ok: true` means `manifest n_chunks == chunks.jsonl lines == FAISS ntotal == BM25 docs`.
