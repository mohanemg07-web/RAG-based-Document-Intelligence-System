"""Embedding wrapper around a HuggingFace sentence-transformers model.

Uses BAAI/bge-small-en-v1.5 by default: 384-dim, ~130 MB, runs comfortably on a
free CPU tier. Embeddings are L2-normalized so a FAISS inner-product index is
equivalent to cosine similarity.

bge-v1.5 convention: prepend a retrieval instruction to *queries* only; passages
are embedded as-is. Doing this consistently at index-time and query-time matters
for retrieval quality.
"""
from __future__ import annotations

from typing import List

import numpy as np

from config import settings

_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder:
    _model = None  # class-level lazy singleton so the API loads the model once

    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device

    def _load(self):
        if Embedder._model is None:
            from sentence_transformers import SentenceTransformer

            Embedder._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                cache_folder=str(settings.hf_cache_dir),
            )
        return Embedder._model

    @property
    def dim(self) -> int:
        return self._load().get_sentence_embedding_dimension()

    def encode_passages(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        model = self._load()
        vecs = model.encode(
            texts,
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vecs.astype("float32")

    def encode_queries(self, texts: List[str]) -> np.ndarray:
        model = self._load()
        prefixed = [_QUERY_INSTRUCTION + t for t in texts]
        vecs = model.encode(
            prefixed,
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vecs.astype("float32")

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_queries([text])[0]
