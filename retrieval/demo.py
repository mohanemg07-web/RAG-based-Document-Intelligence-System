"""Side-by-side stage demo (Checkpoint 2).

    python -m retrieval.demo "your query here"

Prints the top results from each stage (dense, sparse, RRF-fused, reranked) so
you can see RRF and reranking actually change the ordering. If no Cohere key is
set, the rerank column is reported as skipped (honest — no fabricated ordering).
"""
from __future__ import annotations

import argparse
import sys

from config import settings
from retrieval.retriever import get_retriever

# Windows consoles default to cp1252; force UTF-8 so box-drawing chars print.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _row(rank, cid, score, title):
    title = (title[:38] + "…") if len(title) > 39 else title
    return f"  {rank:>2}. [{cid:>6}] {score:>8.4f}  {title}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", type=str)
    ap.add_argument("-n", "--top", type=int, default=8)
    args = ap.parse_args()

    r = get_retriever()
    print(f"\nQuery: {args.query!r}   (corpus: {r.n_chunks:,} chunks)\n")
    res = r.retrieve(args.query, explain=True)
    stages = res["stages"]
    titles = {i: c["title"] for i, c in enumerate(r.chunks)}

    def show(name, items, score_key):
        print(f"── {name} ".ljust(60, "─"))
        if not items:
            print("  (stage disabled)")
        for it in items[: args.top]:
            print(_row(it["rank"], it["chunk_id"], it[score_key], titles[it["chunk_id"]]))
        print()

    show("DENSE (FAISS cosine)", stages["dense"] or [], "score")
    show("SPARSE (BM25)", stages["sparse"] or [], "score")

    print("── RRF FUSED (dense_rank, sparse_rank) ".ljust(60, "─"))
    for rank, f in enumerate(stages["fused"][: args.top], start=1):
        dr = f["dense_rank"] if f["dense_rank"] is not None else "-"
        sr = f["sparse_rank"] if f["sparse_rank"] is not None else "-"
        t = titles[f["chunk_id"]]
        t = (t[:30] + "…") if len(t) > 31 else t
        print(f"  {rank:>2}. [{f['chunk_id']:>6}] rrf={f['rrf_score']:.5f} "
              f"(d={dr}, s={sr})  {t}")
    print()

    print("── RERANK (Cohere) ".ljust(60, "─"))
    if res["config"]["rerank_applied"]:
        for r_ in stages["reranked"]:
            print(_row(r_["rank"], r_["chunk_id"], r_["score"], titles[r_["chunk_id"]]))
    else:
        reason = "COHERE_API_KEY not set" if not settings.has_cohere else "disabled in config"
        print(f"  (skipped — {reason}; final = RRF top-{settings.rerank_top_n_out})")
    print()

    print("── FINAL passages returned ".ljust(60, "─"))
    for f in res["final"]:
        print(_row(f["final_rank"], f["chunk_id"], f["final_score"], f["title"]))
    print(f"\nTimings (ms): {{" + ", ".join(f'{k}={v:.1f}' for k, v in res['timings'].items()) + "}}")


if __name__ == "__main__":
    main()
