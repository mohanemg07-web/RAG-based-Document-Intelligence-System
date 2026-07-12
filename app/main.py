"""FastAPI backend for the RAG Document Intelligence System.

Endpoints:
  POST /query   -> async retrieval + generation, answer + cited sources + timings
  GET  /health  -> liveness + index/generation status
  GET  /metrics -> rolling mean/P50/P95/P99 latency + cache hit rate (real timings)

Free-tier notes (Render 512 MB):
  * single in-process LRU cache (no external Redis)
  * retriever + embedding model loaded once at startup; reranker client is lazy
  * peak RSS printed at startup so the 512 MB budget is observable
"""
from __future__ import annotations

import hashlib
import time
from contextlib import asynccontextmanager

import psutil
from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app import generation
from app.cache import LRUCache
from app.metrics import Metrics
from app.schemas import Citation, QueryRequest, QueryResponse, SourceChunk
from config import settings
from retrieval.retriever import get_retriever

cache = LRUCache(max_size=settings.cache_max_size)
metrics = Metrics()


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.export_langsmith_env()  # no-op unless tracing configured
    print(f"[startup] RSS before load: {_rss_mb():.1f} MB")
    t = time.perf_counter()
    r = get_retriever()  # loads FAISS + BM25 + embedding model
    print(f"[startup] loaded {r.n_chunks:,} chunks in {time.perf_counter()-t:.1f}s")
    print(f"[startup] peak RSS after load: {_rss_mb():.1f} MB "
          f"(budget: 512 MB on Render free tier)")
    print(f"[startup] generation available: {generation.generation_available()} | "
          f"tracing: {settings.langchain_tracing_v2}")
    yield


app = FastAPI(title="RAG Document Intelligence", version="1.0.0", lifespan=lifespan)


def _cache_key(req: QueryRequest) -> str:
    sig = f"{req.query}|{req.top_k}|d{settings.enable_dense}|s{settings.enable_sparse}|r{settings.enable_rerank}"
    return hashlib.sha256(sig.encode()).hexdigest()


@app.get("/health")
async def health():
    r = get_retriever()
    try:
        from ingestion import store
        n_articles = store.load_manifest().get("n_articles")
    except Exception:
        n_articles = None
    return {
        "status": "ok",
        "n_chunks": r.n_chunks,
        "n_articles": n_articles,   # corpus breadth (chunks span this many articles)
        "generation_available": generation.generation_available(),
        "rerank_enabled": settings.enable_rerank and settings.has_cohere,
        "rss_mb": round(_rss_mb(), 1),
    }


@app.get("/metrics")
async def get_metrics():
    return {"latency": metrics.snapshot(), "cache": cache.stats()}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    t0 = time.perf_counter()
    key = _cache_key(req)

    if req.use_cache:
        hit = cache.get(key)
        if hit is not None:
            total = (time.perf_counter() - t0) * 1000
            metrics.record(total)
            hit = {**hit, "cached": True, "total_latency_ms": round(total, 2)}
            return hit
    else:
        cache.misses += 1  # keep hit-rate honest when caching is bypassed

    retriever = get_retriever()
    result = await run_in_threadpool(retriever.retrieve, req.query, True)
    passages = result["final"]
    if req.top_k:
        passages = passages[: req.top_k]

    answer, citations = await run_in_threadpool(generation.generate, req.query, passages)

    total = (time.perf_counter() - t0) * 1000
    metrics.record(total)

    payload = QueryResponse(
        query=req.query,
        answer=answer,
        generation_available=generation.generation_available(),
        citations=[Citation(**c) for c in citations],
        sources=[
            SourceChunk(
                chunk_id=p["chunk_id"], doc_id=p["doc_id"], title=p["title"],
                preview=p["preview"], final_rank=p["final_rank"],
                final_score=p["final_score"], dense_rank=p.get("dense_rank"),
                sparse_rank=p.get("sparse_rank"), rrf_score=p.get("rrf_score"),
                rerank_score=p.get("rerank_score"),
            )
            for p in passages
        ],
        timings_ms={k: round(v, 2) for k, v in result["timings"].items()},
        total_latency_ms=round(total, 2),
        cached=False,
        config=result["config"],
    ).model_dump()

    if req.use_cache:
        cache.set(key, payload)
    return payload
