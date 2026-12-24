<div align="center">

# Spatial Medicine — NASA NTRS Knowledge Base & Explorer

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package_Manager-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)
![Google ADK](https://img.shields.io/badge/Google_ADK-Multi--Agent-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-Vertex_AI-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Cloud Run](https://img.shields.io/badge/Google_Cloud_Run-FastAPI-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![Cloud Spanner](https://img.shields.io/badge/Cloud_Spanner-GraphRAG-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![Cloud Firestore](https://img.shields.io/badge/Cloud_Firestore-FAQs_Vector-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![Google Cloud Storage](https://img.shields.io/badge/Google_Cloud-Storage-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Chat_History-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![HTML/CSS/JS](https://img.shields.io/badge/HTML_/_CSS_/_JS-Explorer_UI-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-Test_Suite-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Playwright](https://img.shields.io/badge/Playwright-UI_Testing-2EAD33?style=for-the-badge&logo=playwright&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-Linter-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)
![mypy](https://img.shields.io/badge/mypy-Type_Checker-2A6DB2?style=for-the-badge&logo=python&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)
![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge)
</div>

A knowledge base pipeline, semantic search engine, multi-agent GraphRAG system, and Cloud Run web explorer for **NASA Technical Reports Server (NTRS)** space medicine documents. It enriches raw NTRS abstracts with keywords, atomic facts, Q&A pairs, and dense embeddings using Gemini on Vertex AI, loads them into **Cloud Spanner Graph** and **Cloud Firestore**, and serves an interactive browser UI behind **Cloud Load Balancing + Identity-Aware Proxy (IAP)**.

---

<div align="center">

![NTRS Space Medicine Architecture](docs/architecture.jpg)

</div>

---

## Key Components

### 1. Explorer UI (`Explorer UI/api.py`, `Explorer UI/explorer.py`, `Explorer UI/data_loader.py`, `Explorer UI/static/`)
A three-tab HTML/CSS/JS interface served either via FastAPI/Uvicorn (`Explorer UI/api.py` on Cloud Run) or `ExplorerServer` (`Explorer UI/explorer.py` locally):
- **Table:** Filter NTRS documents by metadata, document type, keywords, and search queries, with CSV export and a document detail drawer (keywords, atomic facts, Q&As, related documents, and PDF links).
- **Abstracts chat:** Interactive citation **Graph** (`Cited in conversation only` or full filtered collection) paired with a multi-turn semantic RAG chatbot (`Tools/chatbot.py`), saved session history, and session deletion (`DELETE /chat/{session_id}`).
- **GraphRAG chat:** Multi-turn **Google ADK** GraphRAG pipeline (`Explorer UI/graphrag_chat.py`) visualizing retrieved Documents and Atomic Facts in real time, displaying a **Related FAQs** sidebar from Firestore, and supporting session deletion (`DELETE /graphrag-chat/{session_id}`).
- **Performance & Caching:** Serves `/data.json` with `gzip` compression and `ETag` / `If-None-Match` (`304 Not Modified`) caching, and streams PDFs in 64 KiB chunks.
- **Settings Modal (local mode):** Edits `.env` via `Tools/settings.py` and discovers local OpenAI-compatible models via `POST /local-models` (hidden when `READ_ONLY_SETTINGS=1` on Cloud Run).

### 2. Multi-Agent GraphRAG (`Agents/`)
- **ADK Pipeline (`Agents/pipeline.py`, `Agents/sub_agents.py`, `Agents/routing.py`):** Routes queries (`intent_router_agent`), skips retrieval for chitchat/off-topic messages, runs initial Spanner vector search, iteratively expands context via graph hops and similarity boost (`context_refinement_loop`), looks up Firestore FAQs in parallel, and synthesizes cited answers using Gemini on Vertex AI.
- **Tools & Queries (`Agents/tools.py`, `Agents/faqs_tools.py`, `Agents/queries.py`):** Queries `MedicalKnowledgeGraph` in Cloud Spanner and the `faqs` collection in Cloud Firestore (`nasa-db`), streaming retrieved elements and FAQs to the UI.
- **Telemetry (`Agents/telemetry/`):** Dual-mode OpenTelemetry instrumentation covering both **Abstracts chat** (`Tools/chatbot.py`) and **GraphRAG chat** (`TelemetryPlugin`, supporting ADK 1.x and ADK 2.x spans). Exports traces/metrics/logs to local SQLite (`SqliteSpanExporter`) in local dev, or to **Cloud Trace**, **Cloud Monitoring**, and **Cloud Logging** on Cloud Run, with **Model Armor + Cloud DLP** redacting PHI/PII and blocking prompt injection / malicious URIs.

### 3. Semantic Search & CLI Tools (`Tools/`)
- **Exact Vector Index (`Tools/semantic_index.py`):** Stores 768-dimensional unit-normalized `float32` abstract embeddings (`gemini-embedding-2`) in `Knowledge Base/NASA/index/abstracts.npz` (or loads from `INDEX_GCS_URI` on Cloud Run).
- **Abstracts Chatbot (`Tools/chatbot.py`):** Uses `gemini-4-hydrogen` on Vertex AI (or a local OpenAI-compatible endpoint when `LOCAL_MODEL_URL` is set locally), persisting multi-turn history via `VertexSessionStore` (`Tools/vertex_sessions.py`) when `AGENT_ENGINE_ID` is configured, or SQLite (`SessionStore`) locally.
- **Data Ingestion & Scraping (`Tools/parsing.py`, `Tools/external_documents.py`, `Tools/ntrs.py`, `Tools/firestore_faqs.py`):** Extracts external related NTRS documents, downloads NTRS PDFs with exponential-backoff retries, and provides Firestore FAQ helpers.

---

## Cloud Run Deployment vs. Local Application

This `cloud` branch adapts the Explorer for deployment on **Google Cloud Run** (`us-central1`). Compared to running `Explorer UI/explorer.py` locally, the Cloud Run version introduces the following differences:

- **FastAPI + Uvicorn Server (`Explorer UI/api.py`):** Replaces the local `ThreadingHTTPServer` (`127.0.0.1:8765`) with a FastAPI application served by Uvicorn on `0.0.0.0:${PORT:-8080}`, exposing `/healthz` alongside the chat, GraphRAG chat, session-deletion (`DELETE`), and static frontend routes (`/`).
- **GCS-Backed Data & NumPy Index:** Instead of reading `Knowledge Base/NASA/json/documents.jsonl` and `abstracts.npz` from local disk, `data_loader.py` and `Tools/semantic_index.py` stream `documents.jsonl` and load `abstracts.npz` directly from `gs://nasa_projects/ntrs_documents/data/` via `DOCUMENTS_GCS_URI` and `INDEX_GCS_URI`.
- **Read-Only Configuration (`READ_ONLY_SETTINGS=1`):** Environment variables replace the `.env` file. `GET /settings.json`, `POST /settings`, and `POST /local-models` return `403` (preventing config mutation and SSRF), and the UI hides the `⚙` Settings icon.
- **Persistent, IAP User-Bound Chat Sessions (`Tools/vertex_sessions.py`):** On Cloud Run, `AGENT_ENGINE_ID` enables `VertexSessionStore` (backed by Google ADK's `VertexAiSessionService`) instead of ephemeral `/tmp/*.db` SQLite files. Both Abstracts and GraphRAG chat histories persist across container restarts with a 30-day default TTL (`SESSION_TTL="2592000s"`), tagged by `chat_type` and scoped to the authenticated IAP user (`X-Goog-Authenticated-User-Email` / `X-Goog-Authenticated-User-ID`). When `AGENT_ENGINE_ID` is unset (local mode), `default_session_store()` falls back to local SQLite (`SessionStore`).
- **Public Endpoint Guardrails:** `POST /chat` and `POST /graphrag-chat` enforce `MAX_BODY_BYTES` (`2_000_000`), `MAX_CHAT_IDS` (`50_000`), and per-IP sliding-window rate limiting (`CHAT_RATE_LIMIT_PER_MIN`, default `20/min`).
- **Theme Switcher:** Includes a `System` / `Light` / `Dark` icon switcher in the top toolbar (persisted in `localStorage`).
- **Container & IaC Artifacts:** Adds [`Dockerfile`](Dockerfile) (non-root `appuser`), [`infra/terraform/`](infra/terraform/) (GCS remote state at `gs://nasa_projects/terraform`, `nasa` Artifact Registry repo, service account IAM for Vertex AI, GCS, Spanner, Firestore, Cloud Trace, Cloud Monitoring, Cloud Logging, and Model Armor, plus Cloud Run v2 service), and [`deploy/`](deploy/) Cloud Build & deployment scripts.

---

## Cloud Observability & Defense-in-Depth (Model Armor + DLP)

This `observability` branch adds full-stack GCP observability and AI security guardrails across both **Abstracts chat** and **GraphRAG chat**:

1. **Cloud Trace (`Agents/telemetry/setup.py`, `Tools/chatbot.py`, `Agents/telemetry/plugin.py`):**
   - When running on Cloud Run (`K_SERVICE` set and `TELEMETRY_ENABLED=true`), OpenTelemetry exports distributed trace spans to **Cloud Trace** (`CloudTraceSpanExporter`) with parent-child span context propagated cleanly across streaming generators.
   - Captures end-to-end latency, `answer_ttft_ms`, `llm.ttft_ms`, token counts (input, output, reasoning, cached), tool calls, and sanitized conversation content (`TELEMETRY_CAPTURE_CONTENT=true`).
2. **Cloud Logging (`Agents/telemetry/logging_handler.py`):**
   - Emits structured JSON logs (`CloudRunJsonFormatter`) with `logging.googleapis.com/trace`, `logging.googleapis.com/spanId`, and `logging.googleapis.com/trace_sampled` so Cloud Run logs correlate directly with Cloud Trace spans.
3. **Cloud Monitoring (`Agents/telemetry/cloud_metrics.py`, `infra/terraform/main.tf`):**
   - Exports OpenTelemetry metrics (`spatial_medicine.chat.requests`, `duration_ms`, `answer_ttft_ms`, `llm.ttft_ms`, and `tokens`) to **Cloud Monitoring** (`workload.googleapis.com/spatial_medicine.chat.*`).
   - Terraform provisions the **Spatial Medicine — Chatbot Observability (Abstracts & GraphRAG)** dashboard (`google_monitoring_dashboard.chatbot_observability`) comparing request rates, p50/p95 latency, TTFT, and token usage across both chat modes.
4. **Defense-in-Depth with Model Armor & Cloud DLP (`Agents/telemetry/model_armor.py`, `infra/terraform/main.tf`):**
   - **PHI/PII Detection & Redaction:** Terraform provisions Cloud DLP inspect (`spatial-medicine-explorer-phi-inspect`) and de-identify (`spatial-medicine-explorer-phi-redact`) templates covering `PERSON_NAME`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `US_SOCIAL_SECURITY_NUMBER`, `DATE_OF_BIRTH`, `MEDICAL_RECORD_NUMBER`, `STREET_ADDRESS`, and `IP_ADDRESS`. User prompts, retrieved abstracts/facts, and model responses are sanitized before reaching the LLM or being written to Cloud Trace / Cloud Logging.
   - **Prompt Injection, Jailbreak & Malicious URI Blocking:** `google_model_armor_template.phi_redaction` enables `pi_and_jailbreak_filter_settings` (`MEDIUM_AND_ABOVE`) and `malicious_uri_filter_settings`. Matching inputs raise `PromptBlockedError` in `sanitize_user_text()` and return HTTP `400` from `/chat` and `/graphrag-chat` before any LLM call or trace/log write occurs.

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
- **Google Cloud Application Default Credentials (ADC)** configured for Vertex AI, Cloud Spanner, and Cloud Firestore
- Copy [`.env.example`](.env.example) to `.env` in the repository root and configure:
  - `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `SEMANTIC_TOP_K` (1–50)
  - Optional local model settings: `LOCAL_MODEL_URL`, `LOCAL_MODEL_API_KEY`, `LOCAL_MODEL_NAME`
  - Optional GraphRAG / pipeline variables: `GCS_BUCKET`, `GCS_PREFIX`, `SPANNER_INSTANCE_ID`, `SPANNER_DATABASE_ID`

### Installation & Local Run
```powershell
uv sync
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

The test suite in `Tests/` isolates file paths to temporary directories and mocks outbound network and cloud calls. GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs linting, type checking, unit/server tests, and Playwright UI tests on every push and pull request.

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
│   └── ci.yml                   # GitHub Actions CI (ruff, mypy, pytest, Playwright)
├── Agents/
│   ├── pipeline.py              # Root ADK SequentialAgent & pipeline factory
│   ├── sub_agents.py            # Router, refinement loop, synthesis & FAQ agents
│   ├── tools.py / faqs_tools.py # Spanner Graph & Firestore vector search tools
│   └── telemetry/               # OTel Cloud Trace/Monitoring/Logging, SQLite exporter & Model Armor
├── Explorer UI/
│   ├── api.py                   # FastAPI + Uvicorn entrypoint for Cloud Run
│   ├── explorer.py              # ExplorerServer HTTP server & local CLI entrypoint
│   ├── graphrag_chat.py         # Multi-turn ADK GraphRAG adapter
│   ├── data_loader.py           # NTRS document loading (local or GCS) & features
│   ├── static/                  # Frontend assets (index.html, styles.css, app.js)
│   ├── chat_sessions.db         # SQLite DB for Abstracts chat sessions (gitignored)
│   └── graphrag_sessions.db     # SQLite DB for GraphRAG chat sessions (gitignored)
├── landing/
│   └── index.html               # Pattern A public landing page for GCS Backend Bucket
├── infra/terraform/             # Terraform IaC (Artifact Registry, Cloud Run, GCS LB & IAP)
├── deploy/                      # Cloud Build config, deploy scripts & IAP routing notes
├── Tools/
│   ├── __init__.py              # Tools package marker
│   ├── ntrs.py                  # Shared NTRS paths, URL cleaners & relation helpers
│   ├── chatbot.py               # Multi-turn Abstracts RAG chatbot & SessionStore
│   ├── vertex_sessions.py       # Persistent IAP user-bound Vertex AI Agent Engine session store
│   ├── semantic_index.py        # Exact cosine-similarity search over abstract embeddings
│   ├── parsing.py               # NTRS citation page scraper & PDF downloader
│   ├── external_documents.py    # Extracts & classifies referenced external NTRS docs
│   ├── firestore_faqs.py        # Firestore FAQ retrieval helpers
│   └── settings.py              # Thread-safe .env configuration reader/writer
├── Notebooks/
│   ├── Knowledge Base creation for GraphRAG.ipynb
│   ├── Spanner-Graph creation.ipynb
│   └── Firestore-FAQs creation.ipynb
├── Knowledge Base/              # Local data, CSVs, JSONL, vector index & PDFs (gitignored)
├── Tests/                       # pytest unit, integration, and Playwright UI tests
├── .dockerignore                # Excludes local caches, tests, and data from Docker context
├── .env.example                 # Sanitized environment variable template
├── .gcloudignore                # Controls files uploaded to Cloud Build
├── .gitignore                   # Ignores .venv, .env, Knowledge Base/, Terraform state/vars & DBs
├── Dockerfile                   # Non-root Python 3.12 container for Cloud Run
├── CONTRIBUTING.md              # Contribution & local verification guide
├── LICENSE                      # Apache License 2.0
├── SECURITY.md                  # Security policy & design notes
├── pyproject.toml               # Dependencies, pytest, coverage, ruff & mypy config
└── uv.lock                      # Locked dependency graph
```
