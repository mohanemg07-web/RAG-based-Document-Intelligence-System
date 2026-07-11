"""On-disk layout + IO helpers for the built indexes.

Shared by ingestion (writes) and retrieval (reads) so both agree on file paths,
the chunk schema, and — critically — the BM25 tokenizer (query tokenization must
match index tokenization exactly).
"""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Dict, List

from config import settings

INDEX_DIR: Path = settings.index_dir
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
FAISS_PATH = INDEX_DIR / "faiss.index"          # flat fp32 (canonical)
FAISS_FP16_PATH = INDEX_DIR / "faiss_fp16.index"  # optional half-precision variant
BM25_PATH = INDEX_DIR / "bm25.pkl"
MANIFEST_PATH = INDEX_DIR / "manifest.json"


def faiss_path(variant: str = "flat") -> Path:
    """Resolve the FAISS index file for a variant, falling back to flat."""
    if variant == "fp16" and FAISS_FP16_PATH.exists():
        return FAISS_FP16_PATH
    return FAISS_PATH

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lowercase word tokenizer used identically for BM25 corpus and queries."""
    return _TOKEN_RE.findall(text.lower())


# ---- chunks (metadata) ----
def save_chunks(chunks: List[Dict]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_chunks() -> List[Dict]:
    chunks: List[Dict] = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


# ---- BM25 ----
def save_bm25(bm25) -> None:
    with BM25_PATH.open("wb") as f:
        pickle.dump(bm25, f)


def load_bm25():
    with BM25_PATH.open("rb") as f:
        return pickle.load(f)


# ---- manifest ----
def save_manifest(manifest: Dict) -> None:
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_manifest() -> Dict:
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def indexes_exist() -> bool:
    return all(p.exists() for p in (CHUNKS_PATH, FAISS_PATH, BM25_PATH, MANIFEST_PATH))


def validate_index() -> Dict:
    """Cross-check the artifacts against the manifest.

    Verifies chunks.jsonl count == manifest n_chunks == FAISS ntotal, and that the
    BM25 corpus length matches. Used to confirm a downloaded Colab bundle is intact
    (Checkpoint 1 against the real manifest.json).
    """
    import faiss

    if not indexes_exist():
        return {"ok": False, "error": "one or more index files missing", "dir": str(INDEX_DIR)}
    manifest = load_manifest()
    n_chunks = sum(1 for _ in CHUNKS_PATH.open("r", encoding="utf-8"))
    index = faiss.read_index(str(FAISS_PATH))
    bm25 = load_bm25()
    bm25_n = len(getattr(bm25, "doc_len", []))
    report = {
        "dir": str(INDEX_DIR),
        "manifest_n_chunks": manifest.get("n_chunks"),
        "chunks_jsonl_count": n_chunks,
        "faiss_ntotal": int(index.ntotal),
        "bm25_docs": bm25_n,
        "embedding_model": manifest.get("embedding_model"),
        "embedding_dim": manifest.get("embedding_dim"),
        "created_utc": manifest.get("created_utc"),
        "faiss_variants": ["flat"] + (["fp16"] if FAISS_FP16_PATH.exists() else []),
    }
    report["ok"] = (
        manifest.get("n_chunks") == n_chunks == int(index.ntotal) == bm25_n
        and index.d == manifest.get("embedding_dim")
    )
    return report
