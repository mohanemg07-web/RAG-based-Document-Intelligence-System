"""Pydantic request/response models for the API."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question.")
    top_k: Optional[int] = Field(None, description="Override final passage count.")
    use_cache: bool = True


class Citation(BaseModel):
    marker: int                       # [n] index shown in the answer
    chunk_id: int
    doc_id: str
    title: str
    text_span: str                    # the exact supporting text span
    char_start: Optional[int] = None
    char_end: Optional[int] = None


class SourceChunk(BaseModel):
    chunk_id: int
    doc_id: str
    title: str
    preview: str
    final_rank: int
    final_score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class QueryResponse(BaseModel):
    query: str
    answer: Optional[str]
    generation_available: bool
    citations: List[Citation]
    sources: List[SourceChunk]
    timings_ms: Dict[str, float]
    total_latency_ms: float
    cached: bool
    config: Dict
