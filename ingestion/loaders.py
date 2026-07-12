"""Corpus loader: streams Wikipedia articles from HuggingFace.

Dataset: wikimedia/wikipedia, config 20231101.en (streamed, so we never download
the full ~20 GB corpus — we pull only as many articles as needed to reach the
target chunk count). Fully reproducible: same dataset id + config + seed order.
"""
from __future__ import annotations

from typing import Dict, Iterator

from config import settings


def stream_wikipedia(max_articles: int | None = None) -> Iterator[Dict]:
    """Yield {doc_id, title, text} dicts from the streamed Wikipedia dataset.

    Streaming keeps the ingestion memory footprint tiny — one article at a time.
    """
    from datasets import load_dataset

    ds = load_dataset(
        settings.dataset_id,
        settings.dataset_config,
        split="train",
        streaming=True,
        cache_dir=str(settings.hf_cache_dir),
    )
    # Shuffle the stream (shard order + buffer) so we sample diverse topics across
    # the whole encyclopedia rather than the alphabetical prefix. Mirrors the notebook.
    if settings.shuffle_buffer:
        ds = ds.shuffle(seed=settings.dataset_seed, buffer_size=settings.shuffle_buffer)

    count = 0
    for row in ds:
        text = (row.get("text") or "").strip()
        title = (row.get("title") or "").strip()
        if len(text) < 200:  # skip stubs/disambiguation pages
            continue
        yield {
            "doc_id": str(row.get("id", count)),
            "title": title,
            "text": text,
        }
        count += 1
        if max_articles is not None and count >= max_articles:
            break
