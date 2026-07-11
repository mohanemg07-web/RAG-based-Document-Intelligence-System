"""Thin wrapper that runs the full RAG pipeline for one query.

Shared by every eval script so they measure exactly what the API serves.
"""
from __future__ import annotations

import time
from typing import Dict, List

from app import generation
from retrieval.retriever import get_retriever


def answer_query(query: str) -> Dict:
    r = get_retriever()
    t0 = time.perf_counter()
    result = r.retrieve(query, explain=False)
    passages: List[Dict] = result["final"]
    answer, citations = generation.generate(query, passages)
    latency_ms = (time.perf_counter() - t0) * 1000
    return {
        "query": query,
        "answer": answer,
        "citations": citations,
        "contexts": [p["text"] for p in passages],
        "passages": passages,
        "latency_ms": latency_ms,
        "timings_ms": result["timings"],
    }
