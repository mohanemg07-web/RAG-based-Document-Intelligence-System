# Deployment checklist

Two targets: **Render** (FastAPI backend, free tier) and **Streamlit Community
Cloud** (dashboard). The config files are in the repo; the account-level clicks
below are yours to run.

---

## Local (Docker Compose) — verify before deploying

```bash
# 1. Build the index on the host (populates ./data/index)
python -m ingestion.build_index            # or --target-chunks 8000 for a small index

# 2. Optionally set your Cohere key so generation + rerank work
export COHERE_API_KEY=...                   # PowerShell: $env:COHERE_API_KEY="..."

# 3. Bring up API + dashboard
docker compose -f docker/docker-compose.yml up --build

# API   -> http://localhost:8000/health
# Dash  -> http://localhost:8501
```

---

## Render (backend) — free tier

Cold-start note: free web services **spin down after ~15 min idle** and take
~30–60 s to wake. There is no always-on keep-alive on free tier; an external
uptime pinger only partially mitigates this and may violate fair-use. Document
this as a known limitation rather than pretending it's production-grade uptime.

1. Push this repo to `github.com/mohanemg07-web/RAG-based-Document-Intelligence-System`.
2. Render dashboard → **New → Blueprint** → connect the repo. It reads
   `render.yaml`.
3. Decide how the index reaches the instance (free tier filesystem is ephemeral):
   - **Small-index option:** set `preDeployCommand` in `render.yaml` to
     `python -m ingestion.build_index --target-chunks 8000` (fits free RAM/time), **or**
   - host the prebuilt `data/index/` on an object store and fetch it in
     `preDeployCommand`.
4. In **Environment**, set `COHERE_API_KEY` (and `LANGCHAIN_API_KEY` if tracing).
5. **Create Web Service** → wait for build → hit `/health`.
6. Copy the service URL (e.g. `https://rag-based-document-intelligence-api.onrender.com`).

## Streamlit Community Cloud (dashboard)

1. share.streamlit.io → **New app** → pick this repo, branch `main`,
   main file `dashboard/app.py`.
2. **Advanced settings → Secrets**, add:
   ```toml
   API_URL = "https://rag-based-document-intelligence-api.onrender.com"
   ```
3. **Deploy**. Streamlit installs `dashboard/requirements.txt` automatically.
4. Open the app; the sidebar should show the backend as healthy. (First request
   may be slow if Render is cold-starting — see note above.)
