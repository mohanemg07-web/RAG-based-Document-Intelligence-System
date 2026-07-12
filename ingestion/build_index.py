"""End-to-end index builder.

    python -m ingestion.build_index [--target-chunks N] [--max-articles N]

Pipeline: stream Wikipedia -> chunk -> embed (FAISS inner-product) -> BM25 ->
persist all artifacts to data/index/ and write a manifest with counts, on-disk
sizes and a timestamp. Prints a summary at the end (Checkpoint 1).
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

from config import settings
from ingestion import store
from ingestion.chunking import chunk_documents
from ingestion.embedder import Embedder
from ingestion.loaders import stream_wikipedia


def _fmt_size(path) -> str:
    b = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if b < 1024:
            return f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} TB"


def build(target_chunks: int, max_articles: int | None) -> None:
    t0 = time.perf_counter()
    print(f"[1/5] Streaming '{settings.dataset_id}' ({settings.dataset_config}) ...")
    docs = stream_wikipedia(max_articles=max_articles)

    print(f"[2/5] Chunking -> target {target_chunks:,} chunks "
          f"(size={settings.chunk_size}, overlap={settings.chunk_overlap}) ...")
    chunks, n_docs = chunk_documents(docs, target_chunks=target_chunks)
    print(f"       {len(chunks):,} chunks from {n_docs:,} articles")

    print(f"[3/5] Embedding with {settings.embedding_model} on {settings.embedding_device} ...")
    embedder = Embedder()
    texts = [c["text"] for c in chunks]
    t_emb = time.perf_counter()
    vecs = embedder.encode_passages(texts, show_progress=True)
    emb_secs = time.perf_counter() - t_emb
    print(f"       embedded {len(texts):,} chunks -> shape {vecs.shape} "
          f"in {emb_secs:.1f}s ({len(texts)/emb_secs:.1f} chunks/sec)")

    print("[4/5] Building FAISS (IndexFlatIP, cosine via normalized vectors) + BM25 ...")
    import faiss
    from rank_bm25 import BM25Okapi

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    tokenized = [store.tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)

    print("[5/5] Persisting artifacts ...")
    store.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_chunks(chunks)
    faiss.write_index(index, str(store.FAISS_PATH))
    store.save_bm25(bm25)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": settings.dataset_id,
        "dataset_config": settings.dataset_config,
        "n_articles": n_docs,
        "n_chunks": len(chunks),
        "max_chunks_per_doc": settings.max_chunks_per_doc,
        "shuffle_buffer": settings.shuffle_buffer,
        "seed": settings.dataset_seed,
        "embedding_model": settings.embedding_model,
        "embedding_dim": int(vecs.shape[1]),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "faiss_index_type": "IndexFlatIP",
        "build_seconds": round(time.perf_counter() - t0, 1),
    }
    store.save_manifest(manifest)

    print("\n================ Checkpoint 1: build summary ================")
    print(f"  articles consumed : {n_docs:,}")
    print(f"  CHUNKS indexed     : {len(chunks):,}   <-- headline count")
    print(f"  embedding dim      : {vecs.shape[1]}")
    print("  on-disk index sizes:")
    print(f"    chunks.jsonl : {_fmt_size(store.CHUNKS_PATH)}")
    print(f"    faiss.index  : {_fmt_size(store.FAISS_PATH)}")
    print(f"    bm25.pkl     : {_fmt_size(store.BM25_PATH)}")
    print(f"    manifest.json: {_fmt_size(store.MANIFEST_PATH)}")
    print(f"  total build time   : {manifest['build_seconds']}s")
    print("=============================================================")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build FAISS + BM25 indexes from Wikipedia.")
    ap.add_argument("--target-chunks", type=int, default=settings.target_chunks)
    ap.add_argument("--max-articles", type=int, default=None,
                    help="Optional cap on articles streamed (for quick smoke tests).")
    args = ap.parse_args()
    build(target_chunks=args.target_chunks, max_articles=args.max_articles)


if __name__ == "__main__":
    main()
