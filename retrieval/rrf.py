"""Reciprocal Rank Fusion (RRF).

Cormack et al. 2009: fuse multiple ranked lists by summing 1 / (k + rank) across
lists, where rank is 1-indexed and k dampens the influence of low ranks. k=60 is
the widely-used default. RRF needs only ranks (not comparable scores), which is
exactly why it pairs well with fusing dense cosine scores and BM25 scores that
live on completely different scales.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def reciprocal_rank_fusion(
    ranked_lists: Sequence[List[int]],
    k: int = 60,
) -> List[Tuple[int, float, Dict[int, int]]]:
    """Fuse ranked lists of chunk ids.

    Args:
        ranked_lists: each inner list is chunk ids ordered best-first.
        k: RRF constant.

    Returns:
        List of (chunk_id, rrf_score, per_list_rank) sorted by rrf_score desc,
        where per_list_rank maps list-index -> 1-based rank the id had in that
        list (absent if the id was not in that list).
    """
    scores: Dict[int, float] = {}
    ranks: Dict[int, Dict[int, int]] = {}

    for list_idx, ranked in enumerate(ranked_lists):
        for rank, cid in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(cid, {})[list_idx] = rank

    fused = [(cid, scores[cid], ranks[cid]) for cid in scores]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused
