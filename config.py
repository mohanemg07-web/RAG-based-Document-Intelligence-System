"""Central configuration for the RAG Document Intelligence System.

Every phase (ingestion, retrieval, API, eval, dashboard) reads from the single
`settings` object below, so behaviour is reproducible and toggleable from one
place or via environment variables / .env.
"""
from __future__ import annotations

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---- Paths ----
    index_dir: Path = ROOT / "data" / "index"
    hf_cache_dir: Path = ROOT / ".hf_cache"

    # ---- Corpus / ingestion ----
    # wikimedia/wikipedia (20231101.en) streamed from HuggingFace — fully reproducible.
    dataset_id: str = "wikimedia/wikipedia"
    dataset_config: str = "20231101.en"
    target_chunks: int = 50_000  # CV headline number = CHUNK count (see ingestion/README-ish note)

    # RecursiveCharacterTextSplitter params. 800/120 chosen deliberately:
    # ~800 chars ≈ 150-200 tokens for bge-small (512-token limit) leaves headroom
    # after the model's query/passage prefixes; 120 (~15%) overlap preserves
    # sentence context across boundaries without exploding the chunk count.
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Corpus breadth (kept in lockstep with ingestion/build_index_colab.ipynb):
    # cap chunks per article so 50k chunks span thousands of articles, and shuffle
    # the stream so we sample across the whole encyclopedia, not the A-prefix.
    max_chunks_per_doc: int = 10       # 0 = no cap
    shuffle_buffer: int = 10_000       # 0 = no streaming shuffle
    dataset_seed: int = 42

    # ---- Embeddings (free, CPU-friendly) ----
    embedding_model: str = "BAAI/bge-small-en-v1.5"  # 384-dim, ~130MB, strong MTEB for its size
    embedding_batch_size: int = 128
    embedding_device: str = "cpu"

    # ---- Retrieval stages (each independently toggleable for benchmarking) ----
    enable_dense: bool = True
    enable_sparse: bool = True
    enable_rerank: bool = True

    top_k_dense: int = 20
    top_k_sparse: int = 20
    rrf_k: int = 60              # Reciprocal Rank Fusion constant

    # Which FAISS index the app loads. "flat" = exact fp32 (faiss.index);
    # "fp16" = scalar-quantized half-precision (faiss_fp16.index, ~50% smaller,
    # near-lossless for normalized vectors). Both are written by the Colab build;
    # falls back to flat if the chosen variant file is missing.
    faiss_variant: str = "flat"  # flat | fp16
    rerank_top_n_in: int = 20    # candidates fed into Cohere Rerank
    rerank_top_n_out: int = 5    # final passages returned
    rerank_model: str = "rerank-english-v3.0"

    # ---- Generation ----
    generation_model: str = "command-r-08-2024"  # command-r (no suffix) was retired 2025-09-15
    generation_max_tokens: int = 512
    generation_temperature: float = 0.0

    # ---- Secrets / tracing ----
    cohere_api_key: str = ""
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "rag-based-document-intelligence-system"
    langchain_endpoint: str = "https://api.smith.langchain.com"

    # ---- API / cache ----
    cache_max_size: int = 256  # in-process LRU entries (Render free tier = no external Redis)
    api_url: str = "http://localhost:8000"

    @property
    def has_cohere(self) -> bool:
        return bool(self.cohere_api_key.strip())

    def export_langsmith_env(self) -> None:
        """Push LangSmith settings into os.environ so LangChain auto-traces.

        No-op-safe: when tracing is off or no key is present, tracing stays disabled
        and the app runs fully offline.
        """
        if self.langchain_tracing_v2 and self.langchain_api_key:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key
            os.environ["LANGCHAIN_PROJECT"] = self.langchain_project
            os.environ["LANGCHAIN_ENDPOINT"] = self.langchain_endpoint
        else:
            os.environ["LANGCHAIN_TRACING_V2"] = "false"


settings = Settings()
