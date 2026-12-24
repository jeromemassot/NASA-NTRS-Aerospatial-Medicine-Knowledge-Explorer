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
![Model Armor](https://img.shields.io/badge/Model_Armor-DLP_%26_Guardrails-34A853?style=for-the-badge&logo=googlecloud&logoColor=white)
![Cloud Trace](https://img.shields.io/badge/Cloud_Observability-Trace_Monitoring_Logs-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-IaC-7B42BC?style=for-the-badge&logo=terraform&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-Test_Suite-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Playwright](https://img.shields.io/badge/Playwright-UI_Testing-2EAD33?style=for-the-badge&logo=playwright&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-Linter-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)
![mypy](https://img.shields.io/badge/mypy-Type_Checker-2A6DB2?style=for-the-badge&logo=python&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)
![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge)
</div>

A cloud-native knowledge base, semantic search engine, multi-agent GraphRAG system, and **Google Cloud Run** web explorer for **NASA Technical Reports Server (NTRS)** space medicine documents. It enriches NTRS abstracts with keywords, atomic facts, Q&A pairs, and dense embeddings using Gemini on Vertex AI, stores them in **Cloud Spanner Graph**, **Cloud Firestore**, and **Google Cloud Storage**, and serves an interactive browser UI behind **Cloud Load Balancing + Identity-Aware Proxy (IAP)** with **Vertex AI Agent Engine Sessions**, **Model Armor + Cloud DLP** defense-in-depth, and **Cloud Trace / Monitoring / Logging** observability.

---

<div align="center">

![NTRS Space Medicine Architecture](docs/architecture.jpg)

</div>

---

## Cloud Architecture

```mermaid
flowchart LR
    User["Authenticated User"] --> LB["Global External HTTPS Load Balancer"]
    LB -->|"/ (Public)"| GCSLanding["Cloud Storage Bucket (Landing Page)"]
    LB -->|"/app/* (IAP)"| IAP["Identity-Aware Proxy (IAP)"]
    IAP -->|"Serverless NEG"| Run["Cloud Run (FastAPI + Uvicorn)"]

    subgraph Core["Explorer Backend & AI Pipelines"]
        Run --> Armor["Model Armor + Cloud DLP"]
        Armor --> Abs["Abstracts RAG (Tools/chatbot.py)"]
        Armor --> GR["GraphRAG ADK Pipeline (Agents/)"]
        Abs --> GCSData["GCS (documents.jsonl & abstracts.npz)"]
        GR --> Spanner["Cloud Spanner Graph"]
        GR --> Firestore["Cloud Firestore (FAQs)"]
        Abs --> Gemini["Gemini on Vertex AI"]
        GR --> Gemini
        Abs --> Sessions["Vertex AI Agent Engine Sessions"]
        GR --> Sessions
    end

    subgraph Obs["Cloud Observability"]
        Run --> Trace["Cloud Trace"]
        Run --> Mon["Cloud Monitoring Dashboard"]
        Run --> Logs["Cloud Logging (Trace-Correlated JSON)"]
    end
```

---

## Key Components

### 1. Explorer UI & FastAPI Backend (`Explorer UI/api.py`, `Explorer UI/data_loader.py`, `Explorer UI/static/`)
A three-tab HTML/CSS/JS application served on Cloud Run by **FastAPI + Uvicorn** (`0.0.0.0:${PORT:-8080}`):
- **Table:** Filter NTRS documents by metadata, document type, keywords, and search queries, with CSV export and a document detail drawer (keywords, atomic facts, Q&As, related documents, and PDF links).
- **Abstracts Chat:** Interactive citation **Graph** (`Cited in conversation only` or full filtered collection) paired with a multi-turn semantic RAG chatbot (`Tools/chatbot.py`), persistent session history, and session deletion (`DELETE /chat/{session_id}`).
- **GraphRAG Chat:** Multi-turn **Google ADK** GraphRAG pipeline (`Explorer UI/graphrag_chat.py`) visualizing retrieved Documents and Atomic Facts in real time, displaying a **Related FAQs** sidebar from Firestore, and supporting session deletion (`DELETE /graphrag-chat/{session_id}`).
- **GCS-Backed Data & Caching:** Streams `documents.jsonl` (`DOCUMENTS_GCS_URI`) and `abstracts.npz` (`INDEX_GCS_URI`) from `gs://<your-data-bucket>/ntrs_documents/data/` at startup, serves `/data.json` with `gzip` compression and `ETag` / `If-None-Match` (`304 Not Modified`), and streams PDFs in 64 KiB chunks.
- **Read-Only Cloud Mode (`READ_ONLY_SETTINGS=1`):** `/data.json` advertises `readOnlySettings: true` so the UI removes the settings icon without probing `/settings.json`, while `/settings.json`, `/settings`, and `/local-models` return `403`.
- **Public Endpoint Guardrails:** `POST /chat` and `POST /graphrag-chat` enforce `MAX_BODY_BYTES` (`2_000_000`), `MAX_CHAT_IDS` (`50_000`), and per-IP sliding-window rate limiting (`CHAT_RATE_LIMIT_PER_MIN`, default `20/min`).
- **Theme Switcher:** `System` / `Light` / `Dark` switcher in the top toolbar (persisted in `localStorage`).

### 2. Multi-Agent GraphRAG (`Agents/`)
- **ADK Pipeline (`Agents/pipeline.py`, `Agents/sub_agents.py`, `Agents/routing.py`):** Routes queries (`intent_router_agent`), skips retrieval for chitchat/off-topic messages, runs initial Spanner vector search, iteratively expands context via graph hops and similarity boost (`context_refinement_loop`), looks up Firestore FAQs in parallel, and synthesizes cited answers using Gemini on Vertex AI.
- **Tools & Queries (`Agents/tools.py`, `Agents/faqs_tools.py`, `Agents/queries.py`):** Queries `MedicalKnowledgeGraph` in Cloud Spanner and the `faqs` collection in Cloud Firestore (`nasa-db`), streaming retrieved elements and FAQs to the UI.

### 3. Semantic Search & Persistent IAP-Scoped Sessions (`Tools/`)
- **Exact Vector Index (`Tools/semantic_index.py`):** Loads 768-dimensional unit-normalized `float32` abstract embeddings (`gemini-embedding-2`) from `INDEX_GCS_URI` for cosine-similarity retrieval.
- **Abstracts Chatbot (`Tools/chatbot.py`):** Uses `gemini-4-hydrogen` on Vertex AI for intent routing, retrieval-augmented streaming answers, and automatic session title summarization.
- **Persistent, IAP User-Bound Sessions (`Tools/vertex_sessions.py`):** `VertexSessionStore` wraps Google ADK's `VertexAiSessionService` backed by a managed **Vertex AI Agent Engine** resource (`AGENT_ENGINE_ID`, `AGENT_ENGINE_LOCATION`). Both Abstracts and GraphRAG chat histories persist across Cloud Run revisions with a 30-day default TTL (`SESSION_TTL="2592000s"`), isolated by `chat_type` and scoped to the authenticated IAP user (`X-Goog-Authenticated-User-Email` / `X-Goog-Authenticated-User-ID`).

---

## Cloud Observability & Defense-in-Depth (Model Armor + DLP)

Both **Abstracts chat** and **GraphRAG chat** share unified OpenTelemetry instrumentation and Model Armor security screening:

```mermaid
sequenceDiagram
    participant U as User (IAP)
    participant API as Cloud Run (FastAPI)
    participant MA as Model Armor + Cloud DLP
    participant LLM as Vertex AI Gemini / ADK
    participant OBS as Cloud Trace, Logging & Monitoring

    U->>API: POST /chat or /graphrag-chat
    API->>MA: sanitize_user_text(prompt)
    alt Prompt Injection, Jailbreak, or Malicious URI
        MA-->>API: MATCH_FOUND -> PromptBlockedError
        API-->>U: HTTP 400 (Blocked before LLM or logging)
    else Safe (with optional PHI/PII redacted)
        MA-->>API: Redacted prompt
        API->>LLM: Run RAG / GraphRAG pipeline
        LLM-->>API: Retrieved context & model answer
        API->>MA: sanitize_model_text(context / answer)
        MA-->>API: PHI/PII-redacted text
        API-->>U: Stream NDJSON answer + sources
        API->>OBS: Export Spans, Metrics & Trace-Correlated JSON Logs
    end
```

1. **Cloud Trace (`Agents/telemetry/setup.py`, `Tools/chatbot.py`, `Agents/telemetry/plugin.py`):**
   - When `K_SERVICE` is set and `TELEMETRY_ENABLED=true`, OpenTelemetry exports distributed trace spans to **Cloud Trace** (`CloudTraceSpanExporter`). Child spans receive explicit parent context (`trace.set_span_in_context(run_span)`) so streaming generators never hold `ContextVar` tokens across `yield` boundaries.
   - Captures end-to-end latency, `answer_ttft_ms`, `llm.ttft_ms`, token counts (input, output, reasoning, cached), tool calls, and sanitized conversation content (`TELEMETRY_CAPTURE_CONTENT=true`).
2. **Cloud Logging (`Agents/telemetry/logging_handler.py`):**
   - Emits structured JSON logs (`CloudRunJsonFormatter`) with `logging.googleapis.com/trace`, `logging.googleapis.com/spanId`, and `logging.googleapis.com/trace_sampled` so Cloud Run logs correlate directly with Cloud Trace spans.
3. **Cloud Monitoring (`Agents/telemetry/cloud_metrics.py`, `infra/terraform/main.tf`):**
   - Exports OpenTelemetry metrics (`spatial_medicine.chat.requests`, `duration_ms`, `answer_ttft_ms`, `llm.ttft_ms`, and `tokens`) to **Cloud Monitoring** (`workload.googleapis.com/spatial_medicine.chat.*`).
   - Terraform provisions the **Spatial Medicine — Chatbot Observability (Abstracts & GraphRAG)** dashboard (`google_monitoring_dashboard.chatbot_observability`) comparing request rates, p50/p95 latency, TTFT, and token usage across both chat modes.
4. **Model Armor & Cloud DLP (`Agents/telemetry/model_armor.py`, `infra/terraform/main.tf`):**
   - **PHI/PII Redaction:** Terraform provisions Cloud DLP inspect (`spatial-medicine-explorer-phi-inspect`) and de-identify (`spatial-medicine-explorer-phi-redact`) templates covering `PERSON_NAME`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `US_SOCIAL_SECURITY_NUMBER`, `DATE_OF_BIRTH`, `MEDICAL_RECORD_NUMBER`, `STREET_ADDRESS`, and `IP_ADDRESS`. User prompts, retrieved abstracts/facts, and model answers are redacted before reaching the LLM or being exported to Cloud Trace / Cloud Logging.
   - **Prompt Injection, Jailbreak & Malicious URI Blocking:** `google_model_armor_template.phi_redaction` enables `pi_and_jailbreak_filter_settings` (`MEDIUM_AND_ABOVE`) and `malicious_uri_filter_settings`. Matching inputs raise `PromptBlockedError` in `sanitize_user_text()` and return HTTP `400` from `/chat` and `/graphrag-chat` before any LLM call or trace/log write occurs.

---

## Load Balancing, Landing Page & IAP

Traffic is routed through a **Global External Application Load Balancer** using **Pattern A** (a public landing page in front of an IAP-protected Cloud Run backend):

1. **Public Landing Page (`/` → GCS Backend Bucket):**
   - [`landing/index.html`](landing/index.html) is hosted in `gs://<your-landing-bucket>` (multi-region `US`, Cloud CDN enabled) and served at `/` without authentication.
   - Terraform tracks `source_md5hash` on `index.html`, so updating `landing/index.html` and running `terraform apply` updates the bucket object automatically.
2. **IAP-Protected Explorer (`/app/` → Serverless NEG → Cloud Run):**
   - Requests to `/app` redirect (`301`) to `/app/`, and `/app/*` is rewritten (`path_prefix_rewrite = "/"`) to the Cloud Run Serverless NEG backend (`spatial-medicine-explorer-app-backend`).
   - **Identity-Aware Proxy (IAP)** is enabled on the Backend Service using an OAuth 2.0 Web Client (`iap_client_id` / `iap_client_secret` in `terraform.tfvars`). Unauthenticated requests to `/app/` redirect to Google Sign-In; only users granted `roles/iap.httpsResourceAccessor` (`iap_user_email`) can access the Explorer.
3. **Locked-Down Cloud Run Ingress & HTTPS:**
   - Cloud Run ingress is restricted to `INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER`, with `roles/run.invoker` granted exclusively to the GCP IAP service agent (`gcp-sa-iap`) so the Load Balancer + IAP cannot be bypassed.
   - HTTPS is terminated at the Load Balancer using Google-managed SSL certificates for `domain_name` (or `<lb-ip>.sslip.io`) and any `additional_domains` configured in `terraform.tfvars`. See [`deploy/load_balancer_iap.md`](deploy/load_balancer_iap.md) for details.

---

## Deployment on Google Cloud

### Prerequisites
- **Google Cloud CLI (`gcloud`)** authenticated with permissions for Cloud Run, Cloud Build, Artifact Registry, Vertex AI, Spanner, Firestore, Cloud DLP, Model Armor, Cloud Trace, Cloud Monitoring, and Load Balancing/IAP
- **Terraform >= 1.5**
- **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)** (for running tests and linters)

### 1. Provision Infrastructure with Terraform
```powershell
cd infra/terraform
cp backend.hcl.example backend.hcl
cp terraform.tfvars.example terraform.tfvars
# Fill in your state bucket in backend.hcl, and project_id, gcs_bucket,
# landing_bucket, domain_name, iap_user_email, iap_client_id,
# iap_client_secret, and agent_engine_id in terraform.tfvars
terraform init -backend-config=backend.hcl
terraform apply
```

### 2. Build & Deploy Container to Cloud Run
From the repository root:
```powershell
.\deploy\build_and_deploy.ps1 -ProjectId <your-gcp-project-id>
```
This submits [`Dockerfile`](Dockerfile) to Cloud Build, pushes the image to Artifact Registry, and deploys a new Cloud Run revision.

---

## Testing & Code Quality

The test suite in `Tests/` mocks outbound network and cloud calls so tests run fast and deterministically. GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs linting, type checking, unit/server tests, and Playwright UI tests on every push and pull request.

```powershell
# Install dependencies (including dev tools)
uv sync

# Lint with ruff and type-check with mypy
uv run ruff check Agents/telemetry/model_armor.py Tools "Explorer UI" Tests
uv run mypy Agents/telemetry/model_armor.py Tools "Explorer UI"

# Run unit and API tests without browser UI tests
uv run pytest -m "not ui" --cov --cov-report=term-missing

# Run all tests (including Playwright browser UI tests)
uv run pytest
```

---

## Contributing, Security & License

- See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development guidelines.
- See [`SECURITY.md`](SECURITY.md) for vulnerability reporting and security notes.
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
│   └── telemetry/               # OTel Cloud Trace/Monitoring/Logging & Model Armor + DLP
├── Explorer UI/
│   ├── api.py                   # FastAPI + Uvicorn entrypoint for Cloud Run
│   ├── explorer.py              # Shared data, error formatting & loader helpers
│   ├── graphrag_chat.py         # Multi-turn ADK GraphRAG adapter
│   ├── data_loader.py           # NTRS document loading (GCS) & feature indexing
│   └── static/                  # Frontend assets (index.html, styles.css, app.js)
├── landing/
│   └── index.html               # Pattern A public landing page for GCS Backend Bucket
├── infra/terraform/             # Terraform IaC (Cloud Run, LB/IAP, DLP, Model Armor, Dashboard)
├── deploy/                      # Cloud Build config, deploy scripts & IAP routing notes
├── Tools/
│   ├── __init__.py              # Tools package marker
│   ├── ntrs.py                  # Shared NTRS paths, URL cleaners & relation helpers
│   ├── chatbot.py               # Multi-turn Abstracts RAG chatbot
│   ├── vertex_sessions.py       # Persistent IAP user-bound Vertex AI Agent Engine session store
│   ├── semantic_index.py        # Exact cosine-similarity search over GCS abstract embeddings
│   ├── parsing.py               # NTRS citation page scraper & PDF downloader
│   ├── external_documents.py    # Extracts & classifies referenced external NTRS docs
│   ├── firestore_faqs.py        # Firestore FAQ retrieval helpers
│   └── settings.py              # Environment configuration reader
├── Notebooks/
│   ├── Knowledge Base creation for GraphRAG.ipynb
│   ├── Spanner-Graph creation.ipynb
│   └── Firestore-FAQs creation.ipynb
├── Tests/                       # pytest unit, integration, and Playwright UI tests
├── .dockerignore                # Excludes local caches, tests, and data from Docker context
├── .env.example                 # Sanitized environment variable template
├── .gcloudignore                # Controls files uploaded to Cloud Build
├── .gitignore                   # Ignores .venv, .env, Knowledge Base/, Terraform state/vars & DBs
├── Dockerfile                   # Non-root Python 3.12 container for Cloud Run
├── CONTRIBUTING.md              # Contribution & verification guide
├── LICENSE                      # Apache License 2.0
├── SECURITY.md                  # Security policy & design notes
├── pyproject.toml               # Dependencies, pytest, coverage, ruff & mypy config
└── uv.lock                      # Locked dependency graph
```
