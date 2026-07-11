"""Answer generation with grounded citations via Cohere command-r.

Cohere's chat RAG mode takes the retrieved passages as `documents` and returns
inline citations mapping answer spans back to specific documents — so citations
are model-grounded, not string-matched after the fact.

Gated on COHERE_API_KEY: with no key, generation is unavailable and the API still
returns the retrieved sources (honest degradation — no fabricated answers).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from config import settings

_PREAMBLE = (
    "You are a precise document-intelligence assistant. Answer the user's question "
    "using ONLY the provided documents. Cite the documents you use. If the documents "
    "do not contain the answer, say so plainly."
)

_client = None


def _get_client():
    global _client
    if _client is None:
        import cohere

        _client = cohere.Client(settings.cohere_api_key)
    return _client


def generation_available() -> bool:
    return settings.has_cohere


def generate(query: str, passages: List[Dict]) -> Tuple[Optional[str], List[Dict]]:
    """Return (answer, citations). Each passage is a `final` dict from the retriever.

    citations: [{marker, chunk_id, doc_id, title, text_span, char_start, char_end}]
    marker is the 1-based passage position referenced by the answer.
    """
    if not generation_available():
        return None, []

    client = _get_client()
    documents = []
    for i, p in enumerate(passages):
        documents.append({
            "id": str(i),
            "title": p.get("title", ""),
            "snippet": p["text"],
        })

    resp = client.chat(
        model=settings.generation_model,
        message=query,
        documents=documents,
        preamble=_PREAMBLE,
        temperature=settings.generation_temperature,
        max_tokens=settings.generation_max_tokens,
    )

    answer = resp.text
    citations: List[Dict] = []
    seen = set()
    raw_citations = getattr(resp, "citations", None) or []
    for c in raw_citations:
        doc_ids = getattr(c, "document_ids", None) or []
        for did in doc_ids:
            # document_ids look like "0" or "doc_0"; extract the trailing integer
            idx = _doc_index(did)
            if idx is None or idx >= len(passages) or idx in seen:
                continue
            seen.add(idx)
            p = passages[idx]
            citations.append({
                "marker": idx + 1,
                "chunk_id": p["chunk_id"],
                "doc_id": p["doc_id"],
                "title": p["title"],
                "text_span": p["text"][:400],
                "char_start": p.get("char_start"),
                "char_end": p.get("char_end"),
            })
    citations.sort(key=lambda x: x["marker"])
    return answer, citations


def _doc_index(document_id: str) -> Optional[int]:
    digits = "".join(ch for ch in str(document_id) if ch.isdigit())
    return int(digits) if digits else None
