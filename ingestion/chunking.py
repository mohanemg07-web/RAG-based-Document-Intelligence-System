"""Chunking with LangChain's RecursiveCharacterTextSplitter.

See config.chunk_size / chunk_overlap for the (justified) 800 / 120 defaults.
The recursive splitter prefers paragraph -> sentence -> word boundaries, so
chunks stay semantically coherent rather than cutting mid-sentence.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings


def make_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )


def chunk_documents(docs: Iterator[Dict], target_chunks: int) -> Tuple[List[Dict], int]:
    """Chunk streamed docs until `target_chunks` is reached.

    Returns a list of chunk dicts:
        {chunk_id, doc_id, title, text, char_start, char_end}
    char_start/char_end give the span within the source document, which the API
    surfaces as citation "text spans".
    """
    splitter = make_splitter()
    chunks: List[Dict] = []
    n_docs = 0

    cap = settings.max_chunks_per_doc
    for doc in docs:
        n_docs += 1
        pieces = splitter.split_text(doc["text"])
        if cap:
            pieces = pieces[:cap]  # cap chunks/article for corpus breadth
        cursor = 0
        for piece in pieces:
            # locate the span in the source text (approximate but stable)
            start = doc["text"].find(piece, cursor)
            if start == -1:
                start = cursor
            end = start + len(piece)
            cursor = max(start + 1, end - settings.chunk_overlap)
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "text": piece,
                    "char_start": start,
                    "char_end": end,
                }
            )
            if len(chunks) >= target_chunks:
                return chunks, n_docs
    return chunks, n_docs
