<div align="center">

# Spatial Medicine — NASA NTRS Knowledge Base & Explorer

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package_Manager-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-Vertex_AI-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Google Cloud Storage](https://img.shields.io/badge/Google_Cloud-Storage-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Embeddings_Index-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Similarity_Search-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Chat_History-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![HTML/CSS/JS](https://img.shields.io/badge/HTML_/_CSS_/_JS-Explorer_UI-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-GraphRAG_Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-Test_Suite-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Playwright](https://img.shields.io/badge/Playwright-UI_Testing-2EAD33?style=for-the-badge&logo=playwright&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-Linter-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)
![mypy](https://img.shields.io/badge/mypy-Type_Checker-2A6DB2?style=for-the-badge&logo=python&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)
![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge)
</div>

A knowledge base pipeline, semantic search engine, and local web explorer for **NASA Technical Reports Server (NTRS)** space medicine documents. It enriches raw NTRS abstracts with keywords, atomic facts, Q&A pairs, and dense embeddings using Gemini on Vertex AI, and provides an interactive browser UI with document filtering, citation-graph visualization, and a multi-turn RAG chatbot.

---

## Key Components

### 1. Explorer UI (`Explorer UI/explorer.py`, `Explorer UI/data_loader.py`, `Explorer UI/static/`)
A local `ExplorerServer` (`ThreadingHTTPServer`, defaulting to `http://127.0.0.1:8765`) serving a modular HTML/CSS/JS interface:
- **Browse & Filter:** Filter NTRS documents by metadata, document type, keywords, and search queries, with CSV export support.
- **Document Details:** Inspect NTRS metadata, extracted keywords, atomic facts, Q&A pairs, related documents, and links to the NTRS record or remote PDF URLs.
- **Citation Graph:** Interactive **Graph** tab that displays an independent sub-graph of documents cited in the active conversation by default (`Cited in conversation only`), with a toggle to explore the full filtered collection graph (including external parent volumes and conference/symposium events).
- **Performance & Caching:** Serves `/data.json` with `gzip` compression and `ETag` / `If-None-Match` (`304 Not Modified`) caching, and streams PDFs in 64 KiB chunks.
- **Integrated RAG Chat & Settings:** Streamed NDJSON chat interface backed by `Tools/chatbot.py` and a live `.env` settings modal backed by `Tools/settings.py` (including live local model discovery via `POST /local-models`). Both are optional—the core explorer runs using only the Python standard library.

### 2. Semantic Search & RAG Chatbot (`Tools/semantic_index.py`, `Tools/chatbot.py`)
- **Exact Vector Index:** `SemanticIndex` stores 768-dimensional unit-normalized `float32` abstract embeddings (`gemini-embedding-2`) in `Knowledge Base/NASA/index/abstracts.npz`, automatically rebuilding whenever `documents.jsonl` changes.
- **Vertex AI or Local OpenAI-Compatible Models:** `Chatbot` uses `gemini-4-hydrogen` on Vertex AI by default, or routes completions to any local OpenAI-compatible endpoint (e.g. Ollama, LM Studio, vLLM) when `LOCAL_MODEL_URL` is configured—automatically discovering served models (`/v1/models`) and falling back to direct semantic search if the local endpoint does not support `tools`.
- **Intent Routing, Citations & Persistence:** Decides whether a message requires `search_abstracts` (respecting active UI document filters), streams responses with `[Document ID]` citations, automatically titles each session by its main conversation topic, and stores multi-turn conversation history in `Explorer UI/chat_sessions.db` (SQLite).

### 3. Data Pipeline & Ingestion (`Notebooks/`, `Tools/parsing.py`, `Tools/external_documents.py`, `Tools/ntrs.py`)
- **GraphRAG Enrichment Notebook:** Reads `space-medicine-ntrs-clean.csv` with Pandas, runs Gemini batch prediction jobs via Google Cloud Storage (`google-cloud-storage` + `google-genai`) to generate keywords, atomic facts, Q&As, and embeddings, and writes `documents.jsonl` and `qas.jsonl`.
- **External Documents:** `Tools/external_documents.py` extracts NTRS IDs referenced in `Related Documents` that are missing from the main CSV and classifies them as `event`, `volume`, or `part of volume` using shared helpers in `Tools/ntrs.py`.
- **PDF Downloader:** `Tools/parsing.py` scrapes `<meta name="citation_pdf_url">` from NTRS citation pages with exponential-backoff retries on transient HTTP `429`/`5xx` and network errors, safely downloading PDFs into `Knowledge Base/NASA/pdf/` (supports `--external` for external documents).

---

## Cloud Run Deployment vs. Local Application

This `cloud` branch adapts the local Explorer for deployment on **Google Cloud Run** (`us-central1`). Compared to running `Explorer UI/explorer.py` locally, the Cloud Run version introduces the following differences:

- **FastAPI + Uvicorn Server (`Explorer UI/api.py`):** Replaces the local `ThreadingHTTPServer` (`127.0.0.1:8765`) with a FastAPI application served by Uvicorn on `0.0.0.0:${PORT:-8080}`, exposing `/healthz` alongside the existing API routes and static frontend (`/`).
- **GCS-Backed Data & NumPy Index:** Instead of reading `Knowledge Base/NASA/json/documents.jsonl` and `abstracts.npz` from local disk (or rebuilding the index on startup), `data_loader.py` and `Tools/semantic_index.py` stream `documents.jsonl` and load `abstracts.npz` directly from `gs://nasa_projects/ntrs_documents/data/` via `DOCUMENTS_GCS_URI` and `INDEX_GCS_URI`.
- **Read-Only Configuration (`READ_ONLY_SETTINGS=1`):** Environment variables replace the `.env` file. `GET /settings.json`, `POST /settings`, and `POST /local-models` return `403` (preventing config mutation and SSRF), and the UI hides the `⚙` Settings icon.
- **Ephemeral & Isolated Chat Sessions:** Conversations are stored in `/tmp/chat_sessions.db` (`CHAT_DB_PATH`, per-instance and non-persistent across restarts). In read-only/public mode, `GET /chat/sessions.json` only returns sessions matching the caller's `?ids=...` list from browser `localStorage`, preventing cross-user session leakage.
- **Public Endpoint Guardrails:** `POST /chat` enforces `MAX_BODY_BYTES` (`2_000_000`), `MAX_CHAT_IDS` (`50_000`), and per-IP sliding-window rate limiting (`CHAT_RATE_LIMIT_PER_MIN`, default `20/min`).
- **Theme Switcher:** Includes a `System` / `Light` / `Dark` icon switcher in the top toolbar (persisted in `localStorage`).
- **Container & IaC Artifacts:** Adds [`Dockerfile`](Dockerfile) (non-root `appuser`), [`infra/terraform/`](infra/terraform/) (GCS remote state at `gs://nasa_projects/terraform`, `nasa` Artifact Registry repo, service account IAM, and Cloud Run v2 service), and [`deploy/`](deploy/) Cloud Build & deployment scripts.

---

## Load Balancing, Landing Page & IAP

Traffic is routed through a **Global External Application Load Balancer** using **Pattern A** (a public landing page in front of an IAP-protected Cloud Run backend):

1. **Public Landing Page (`/` → GCS Backend Bucket):**
   - [`landing/index.html`](landing/index.html) is hosted in `gs://nasa_projects_landing` (multi-region `US`, Cloud CDN enabled) and served at `/` without authentication.
   - Terraform tracks `source_md5hash` on `index.html`, so updating `landing/index.html` and running `terraform apply` overwrites the bucket object automatically.
2. **IAP-Protected Explorer (`/app/` → Serverless NEG → Cloud Run):**
   - Requests to `/app` redirect (`301`) to `/app/`, and `/app/*` is rewritten (`path_prefix_rewrite = "/"`) to the Cloud Run Serverless NEG backend (`spatial-medicine-explorer-app-backend`). Relative asset paths in `Explorer UI/static/index.html` resolve cleanly under `/app/`.
   - **Identity-Aware Proxy (IAP)** is enabled on the Load Balancer Backend Service using an OAuth 2.0 Web Client (`iap_client_id` / `iap_client_secret` in `terraform.tfvars`). Unauthenticated requests to `/app/` are redirected to Google Sign-In; only users granted `roles/iap.httpsResourceAccessor` (`iap_user_email`) can access the Explorer.
3. **Locked-Down Cloud Run Ingress & HTTPS:**
   - Cloud Run ingress is restricted to `INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER`, with `roles/run.invoker` granted exclusively to the GCP IAP service agent (`gcp-sa-iap`) so the Load Balancer + IAP cannot be bypassed.
   - HTTPS is terminated at the Load Balancer using a Google-managed SSL certificate for `<lb-ip>.sslip.io` (or a custom `domain_name` in `terraform.tfvars`). See [`deploy/load_balancer_iap.md`](deploy/load_balancer_iap.md) for details.

---

## Getting Started

### Prerequisites
- **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)**
- **Google Cloud Application Default Credentials (ADC)** configured for Vertex AI (required for semantic search queries and the RAG chatbot)
- Copy [`.env.example`](.env.example) to `.env` in the repository root and configure:
  - `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `SEMANTIC_TOP_K` (1–50)
  - Optional local model settings: `LOCAL_MODEL_URL`, `LOCAL_MODEL_API_KEY`, `LOCAL_MODEL_NAME` (selectable in the Settings modal)
  - Optional pipeline variables: `GCS_BUCKET`, `GCS_PREFIX`, `SPANNER_INSTANCE_ID`, `SPANNER_DATABASE_ID`

### Installation
```powershell
uv sync
```

### Running the Explorer UI
```powershell
uv run "Explorer UI/explorer.py"
```
Optional flags: `--port 8765`, `--no-browser`.

### CLI Tools
```powershell
# Build or refresh the semantic abstract index
uv run Tools/semantic_index.py

# Query the semantic index from the command line
uv run Tools/semantic_index.py "bone loss in orbit"

# Extract external related documents into CSV
uv run Tools/external_documents.py

# Download NTRS PDFs (main collection or external documents)
uv run Tools/parsing.py
uv run Tools/parsing.py --external
```

---

## Testing & Code Quality

The test suite in `Tests/` isolates all file paths to temporary directories and blocks outbound network connections so real data and Vertex AI are never touched. GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs linting, type checking, unit/server tests, and Playwright UI tests on every push and pull request.

```powershell
# Lint with ruff and type-check with mypy
uv run ruff check Tools "Explorer UI" Tests
uv run mypy Tools "Explorer UI"

# Run unit and server tests without browser UI tests
uv run pytest -m "not ui" --cov --cov-report=term-missing

# Run all tests (including Playwright browser UI tests)
uv run pytest
```

---

## Contributing, Security & License

- See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup and PR guidelines.
- See [`SECURITY.md`](SECURITY.md) for vulnerability reporting and local-server security notes.
- Licensed under the [Apache License 2.0](LICENSE).

---

## Architecture & Repository Structure

```text
Spatial Medicine/
├── .github/workflows/
│   └── ci.yml               # GitHub Actions CI (ruff, mypy, pytest, Playwright)
├── Explorer UI/
│   ├── api.py               # FastAPI + Uvicorn entrypoint for Cloud Run
│   ├── explorer.py          # ExplorerServer HTTP server & CLI entrypoint
│   ├── data_loader.py       # NTRS document loading (local or GCS), features & external classification
│   ├── static/              # Frontend assets (index.html, styles.css, app.js)
│   └── chat_sessions.db     # SQLite database for persisted chat sessions (gitignored)
├── landing/
│   └── index.html           # Animated Pattern A landing page for GCS Backend Bucket
├── infra/terraform/         # Terraform IaC (Artifact Registry, Cloud Run, GCS LB & IAP)
├── deploy/                  # Cloud Build config, deploy scripts & IAP routing notes
├── Tools/
│   ├── __init__.py          # Tools package marker
│   ├── ntrs.py              # Shared NTRS paths, URL cleaners & relation helpers
│   ├── chatbot.py           # Multi-turn RAG chatbot (Gemini + local OpenAI-compatible)
│   ├── semantic_index.py    # Exact cosine-similarity search over abstract embeddings
│   ├── parsing.py           # NTRS citation page scraper & PDF downloader with retries
│   ├── external_documents.py# Extracts & classifies referenced external NTRS docs
│   └── settings.py          # Thread-safe .env configuration reader/writer
├── Notebooks/
│   └── Knowledge Base creation for GraphRAG.ipynb
│                            # Batch enrichment & embedding pipeline (Vertex AI + GCS)
├── Knowledge Base/          # Local data, CSVs, JSONL, vector index & PDFs (gitignored)
├── Tests/                   # pytest unit, integration, and Playwright UI tests
├── .dockerignore            # Excludes local caches, tests, and data from Docker context
├── .env.example             # Sanitized environment variable template
├── .gcloudignore            # Controls files uploaded to Cloud Build
├── .gitignore               # Ignores .venv, .env, Knowledge Base/, Terraform state/vars & DBs
├── Dockerfile               # Non-root Python 3.12 container for Cloud Run
├── CONTRIBUTING.md          # Contribution & local verification guide
├── LICENSE                  # Apache License 2.0
├── SECURITY.md              # Security policy & design notes
├── pyproject.toml           # Dependencies, pytest, coverage, ruff & mypy config
└── uv.lock                  # Locked dependency graph
```
