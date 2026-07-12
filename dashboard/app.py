"""Streamlit dashboard for the RAG Document Intelligence System.

Calls the deployed FastAPI backend (URL from st.secrets["API_URL"] or the API_URL
env var). Shows the answer with inline citations, each retrieved chunk with its
per-stage scores (BM25 rank, dense rank, RRF score, rerank score), and a latency
breakdown.

Run locally:  streamlit run dashboard/app.py
On Streamlit Community Cloud: set API_URL in the app's Secrets to your Render URL.
"""
from __future__ import annotations

import os

import requests
import streamlit as st

st.set_page_config(page_title="RAG Document Intelligence", page_icon="🔎", layout="wide")


def _api_url() -> str:
    try:
        return st.secrets["API_URL"]
    except Exception:
        return os.environ.get("API_URL", "http://localhost:8000")


API_URL = _api_url()

st.title("🔎 RAG Document Intelligence")
st.caption(f"Backend: `{API_URL}` — hybrid retrieval (FAISS + BM25 → RRF → Cohere Rerank)")

with st.sidebar:
    st.header("Backend status")
    try:
        h = requests.get(f"{API_URL}/health", timeout=10).json()
        st.success("API healthy")
        c1, c2 = st.columns(2)
        c1.metric("Indexed chunks", f"{h.get('n_chunks', 0):,}")
        c2.metric("Articles", f"{h.get('n_articles') or '—':,}" if isinstance(h.get('n_articles'), int) else "—")
        st.write(f"Generation: {'✅' if h.get('generation_available') else '⏳ no key'}")
        st.write(f"Rerank: {'✅' if h.get('rerank_enabled') else '⏳ off/no key'}")
        st.write(f"RSS: {h.get('rss_mb', '?')} MB / 512 MB")
    except Exception as e:
        st.error(f"API unreachable: {e}")
    st.divider()
    st.header("Rolling metrics")
    try:
        m = requests.get(f"{API_URL}/metrics", timeout=10).json()
        lat, ch = m["latency"], m["cache"]
        st.metric("Mean latency", f"{lat['mean_latency_ms']} ms")
        st.metric("P95 latency", f"{lat['p95_latency_ms']} ms")
        st.metric("Cache hit rate", f"{ch['hit_rate']*100:.1f}%")
    except Exception:
        st.info("Metrics available after first query.")

query = st.text_input("Ask a question", placeholder="e.g. Who painted the Mona Lisa?")
col_a, col_b = st.columns([1, 3])
use_cache = col_a.checkbox("Use cache", value=True)
go = col_a.button("Search", type="primary", use_container_width=True)

if go and query.strip():
    with st.spinner("Retrieving + generating…"):
        try:
            resp = requests.post(
                f"{API_URL}/query",
                json={"query": query, "use_cache": use_cache},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"Query failed: {e}")
            st.stop()

    # --- Answer + citations ---
    st.subheader("Answer")
    if data.get("answer"):
        st.write(data["answer"])
        if data.get("citations"):
            st.markdown("**Citations**")
            for c in data["citations"]:
                st.markdown(
                    f"- **[{c['marker']}]** *{c['title']}* (doc `{c['doc_id']}`, "
                    f"chunk `{c['chunk_id']}`): {c['text_span'][:200]}…"
                )
    else:
        st.info("Generation unavailable (no COHERE_API_KEY on the backend) — "
                "showing retrieved sources below.")

    # --- Latency breakdown ---
    st.subheader("Latency breakdown")
    tcols = st.columns(len(data["timings_ms"]) + 2)
    for i, (k, v) in enumerate(data["timings_ms"].items()):
        tcols[i].metric(k, f"{v} ms")
    tcols[-2].metric("total", f"{data['total_latency_ms']} ms")
    tcols[-1].metric("cached", "yes" if data["cached"] else "no")

    # --- Retrieved chunks with per-stage scores ---
    st.subheader("Retrieved chunks (per-stage scores)")
    for s in data["sources"]:
        header = f"#{s['final_rank']} · {s['title']} · final={s['final_score']:.4f}"
        with st.expander(header):
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Dense rank", s["dense_rank"] if s["dense_rank"] is not None else "—")
            sc2.metric("BM25 rank", s["sparse_rank"] if s["sparse_rank"] is not None else "—")
            sc3.metric("RRF score", f"{s['rrf_score']:.5f}" if s["rrf_score"] is not None else "—")
            sc4.metric("Rerank score", f"{s['rerank_score']:.4f}" if s["rerank_score"] is not None else "—")
            st.write(s["preview"])
            st.caption(f"doc `{s['doc_id']}` · chunk `{s['chunk_id']}`")

    if os.environ.get("LANGCHAIN_PROJECT"):
        st.caption(f"LangSmith project: {os.environ['LANGCHAIN_PROJECT']} "
                   "(traces at smith.langchain.com)")
