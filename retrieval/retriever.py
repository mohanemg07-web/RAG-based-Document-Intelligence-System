"""Hybrid retrieval pipeline: dense (FAISS) + sparse (BM25) -> RRF -> Cohere Rerank.

Each stage is independently toggleable via config (enable_dense / enable_sparse /
enable_rerank), so you can benchmark dense-only vs hybrid vs hybrid+rerank with
the same code path. The retriever loads all artifacts once and is safe to reuse
across requests (the FastAPI app keeps a single instance).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from config import settings
from ingestion import store
from ingestion.embedder import Embedder
from retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    def __init__(self):
        self._loaded = False
        self.chunks: List[Dict] = []
        self.faiss_index = None
        self.bm25 = None
        self.embedder: Optional[Embedder] = None
        self._reranker = None  # lazy: only built when rerank is enabled + key present

    # ---- loading ----
    def load(self) -> "HybridRetriever":
        if self._loaded:
            return self
        import faiss

        if not store.indexes_exist():
            raise FileNotFoundError(
                "Indexes not found. Run `python -m ingestion.build_index` first."
            )
        self.chunks = store.load_chunks()
        fpath = store.faiss_path(settings.faiss_variant)
        if settings.faiss_variant == "fp16" and fpath == store.FAISS_PATH:
            print(f"[retriever] faiss_variant=fp16 requested but {store.FAISS_FP16_PATH.name} "
                  f"not found; using flat index.")
        self.faiss_index = faiss.read_index(str(fpath))
        self.bm25 = store.load_bm25()
        self.embedder = Embedder()
        self._loaded = True
        return self

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    def _chunk_view(self, cid: int, span: int = 240) -> Dict:
        c = self.chunks[cid]
        return {
            "chunk_id": cid,
            "doc_id": c["doc_id"],
            "title": c["title"],
            "text": c["text"],
            "preview": c["text"][:span] + ("…" if len(c["text"]) > span else ""),
            "char_start": c.get("char_start"),
            "char_end": c.get("char_end"),
        }

    # ---- individual stages ----
    def dense_search(self, query: str, k: int) -> List[Dict]:
        qv = self.embedder.encode_query(query).reshape(1, -1)
        scores, ids = self.faiss_index.search(qv, k)
        out = []
        for rank, (cid, score) in enumerate(zip(ids[0], scores[0]), start=1):
            if cid == -1:
                continue
            out.append({"chunk_id": int(cid), "score": float(score), "rank": rank})
        return out

    def sparse_search(self, query: str, k: int) -> List[Dict]:
        toks = store.tokenize(query)
        scores = self.bm25.get_scores(toks)
        top = np.argsort(scores)[::-1][:k]
        return [
            {"chunk_id": int(cid), "score": float(scores[cid]), "rank": rank}
            for rank, cid in enumerate(top, start=1)
        ]

    def _get_reranker(self):
        if self._reranker is None:
            import cohere

            self._reranker = cohere.Client(settings.cohere_api_key)
        return self._reranker

    def rerank(self, query: str, candidates: List[Dict]) -> List[Dict]:
        client = self._get_reranker()
        docs = [self.chunks[c["chunk_id"]]["text"] for c in candidates]
        resp = client.rerank(
            model=settings.rerank_model,
            query=query,
            documents=docs,
            top_n=min(settings.rerank_top_n_out, len(docs)),
        )
        out = []
        for rank, r in enumerate(resp.results, start=1):
            cid = candidates[r.index]["chunk_id"]
            out.append(
                {"chunk_id": int(cid), "score": float(r.relevance_score), "rank": rank}
            )
        return out

    # ---- orchestration ----
    def retrieve(self, query: str, explain: bool = True) -> Dict:
        """Run the configured pipeline. Returns per-stage results + timings.

        `final` holds the passages actually returned to the caller (reranked when
        enabled and a Cohere key is present, otherwise the fused/dense top-N).
        """
        self.load()
        timings: Dict[str, float] = {}
        stages: Dict[str, Optional[List[Dict]]] = {
            "dense": None, "sparse": None, "fused": None, "reranked": None
        }

        # 1. dense
        dense = []
        if settings.enable_dense:
            t = time.perf_counter()
            dense = self.dense_search(query, settings.top_k_dense)
            timings["dense_ms"] = (time.perf_counter() - t) * 1000
            stages["dense"] = dense

        # 2. sparse
        sparse = []
        if settings.enable_sparse:
            t = time.perf_counter()
            sparse = self.sparse_search(query, settings.top_k_sparse)
            timings["sparse_ms"] = (time.perf_counter() - t) * 1000
            stages["sparse"] = sparse

        # 3. fuse (RRF). With only one ranker enabled, RRF preserves its order.
        t = time.perf_counter()
        ranked_lists = []
        if settings.enable_dense:
            ranked_lists.append([d["chunk_id"] for d in dense])
        if settings.enable_sparse:
            ranked_lists.append([s["chunk_id"] for s in sparse])
        if not ranked_lists:
            raise ValueError("At least one of enable_dense/enable_sparse must be true.")

        dense_rank = {d["chunk_id"]: d["rank"] for d in dense}
        sparse_rank = {s["chunk_id"]: s["rank"] for s in sparse}
        fused_raw = reciprocal_rank_fusion(ranked_lists, k=settings.rrf_k)
        fused = []
        for cid, rrf_score, _ in fused_raw[: settings.rerank_top_n_in]:
            fused.append({
                "chunk_id": cid,
                "rrf_score": rrf_score,
                "dense_rank": dense_rank.get(cid),
                "sparse_rank": sparse_rank.get(cid),
            })
        timings["fuse_ms"] = (time.perf_counter() - t) * 1000
        stages["fused"] = fused

        # 4. rerank (Cohere) — gated on toggle + key availability
        rerank_available = settings.enable_rerank and settings.has_cohere
        if rerank_available:
            t = time.perf_counter()
            reranked = self.rerank(query, fused)
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000
            stages["reranked"] = reranked
            final_ids = [(r["chunk_id"], r["score"]) for r in reranked]
        else:
            final_ids = [(f["chunk_id"], f["rrf_score"]) for f in fused[: settings.rerank_top_n_out]]

        # assemble final passages with full metadata + provenance scores
        drank = {d["chunk_id"]: d for d in dense}
        srank = {s["chunk_id"]: s for s in sparse}
        frank = {f["chunk_id"]: f for f in fused}
        rrank = {r["chunk_id"]: r for r in (stages["reranked"] or [])}
        final = []
        for pos, (cid, score) in enumerate(final_ids, start=1):
            view = self._chunk_view(cid)
            view.update({
                "final_rank": pos,
                "final_score": score,
                "dense_rank": drank.get(cid, {}).get("rank"),
                "dense_score": drank.get(cid, {}).get("score"),
                "sparse_rank": srank.get(cid, {}).get("rank"),
                "sparse_score": srank.get(cid, {}).get("score"),
                "rrf_score": frank.get(cid, {}).get("rrf_score"),
                "rerank_score": rrank.get(cid, {}).get("score"),
            })
            final.append(view)

        return {
            "query": query,
            "stages": stages if explain else None,
            "final": final,
            "timings": timings,
            "config": {
                "enable_dense": settings.enable_dense,
                "enable_sparse": settings.enable_sparse,
                "enable_rerank": settings.enable_rerank,
                "rerank_applied": rerank_available,
                "rrf_k": settings.rrf_k,
            },
        }


_singleton: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    global _singleton
    if _singleton is None:
        _singleton = HybridRetriever().load()
    return _singleton
