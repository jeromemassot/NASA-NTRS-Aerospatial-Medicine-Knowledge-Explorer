<div align="center">

# Spatial Medicine — NASA NTRS Knowledge Base & Explorer

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package_Manager-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)
![Google ADK](https://img.shields.io/badge/Google_ADK-Multi--Agent-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-Vertex_AI-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Cloud Spanner](https://img.shields.io/badge/Cloud_Spanner-GraphRAG-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![Cloud Firestore](https://img.shields.io/badge/Cloud_Firestore-FAQs_Vector-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-Telemetry_UI-000000?style=for-the-badge&logo=opentelemetry&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Sessions_%26_Traces-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![HTML/CSS/JS](https://img.shields.io/badge/HTML_/_CSS_/_JS-Explorer_UI-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-Test_Suite-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Playwright](https://img.shields.io/badge/Playwright-UI_Testing-2EAD33?style=for-the-badge&logo=playwright&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-Linter-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)
![mypy](https://img.shields.io/badge/mypy-Type_Checker-2A6DB2?style=for-the-badge&logo=python&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)
![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge)
</div>

A local knowledge base pipeline, semantic search engine, multi-agent GraphRAG system, and standalone web explorer for **NASA Technical Reports Server (NTRS)** space medicine documents. It enriches NTRS abstracts with keywords, atomic facts, Q&A pairs, and dense embeddings, loads them into **Cloud Spanner Graph** and **Cloud Firestore**, and serves an interactive local browser UI with document filtering, citation graphs, multi-turn chatbots, and OpenTelemetry observability.

---

<div align="center">

![NTRS Space Medicine Architecture](docs/architecture.jpg)

</div>

---

## Local Architecture

```mermaid
flowchart LR
    Browser["Local Browser (127.0.0.1:8765)"] --> Server["ExplorerServer (Explorer UI/explorer.py)"]

    subgraph UI["Explorer Web UI & Local Storage"]
        Server --> Table["Table & Detail Drawer"]
        Server --> Abs["Abstracts RAG (Tools/chatbot.py)"]
        Server --> GR["GraphRAG ADK (Explorer UI/graphrag_chat.py)"]
        Server --> TelUI["Telemetry Cascade Dashboard"]
        Server --> Settings["Settings Modal (.env & FORCE_GEMINI)"]
    end

    Abs --> Index["Local NumPy Index (abstracts.npz)"]
    Abs --> ChatDB["SQLite (chat_sessions.db)"]
    GR --> GraphDB["SQLite (graphrag_sessions.db)"]
    GR --> Spanner["Cloud Spanner Graph"]
    GR --> Firestore["Cloud Firestore (FAQs)"]

    Abs --> ModelChoice{"FORCE_GEMINI or Local URL?"}
    GR --> ModelChoice
    ModelChoice -->|"Gemini"| Gemini["Vertex AI Gemini"]
    ModelChoice -->|"Local LLM"| LocalLLM["LM Studio / OpenAI-Compatible Server"]

    GR --> OTel["OpenTelemetry (SqliteSpanExporter + TelemetryPlugin)"]
    OTel --> TelDB["SQLite WAL (Agents/telemetry.db)"]
    TelDB --> TelUI
```

---

## Key Components

### 1. Standalone Explorer UI (`Explorer UI/explorer.py`, `Explorer UI/data_loader.py`, `Explorer UI/static/`)
A local `ExplorerServer` (`ThreadingHTTPServer`, defaulting to `http://127.0.0.1:8765`) serving a four-tab HTML/CSS/JS interface:
- **Table:** Browse and filter NTRS documents by metadata, document type, keywords, and search queries, with CSV export and a document detail drawer (keywords, atomic facts, Q&As, related documents, and local/remote PDF links).
- **Abstracts chat:** Interactive citation **Graph** (`Cited in conversation only` or full filtered collection) paired with a multi-turn semantic RAG chatbot (`Tools/chatbot.py`), session history (`Explorer UI/chat_sessions.db`), and session deletion (`DELETE /chat/{session_id}`).
- **GraphRAG chat:** Multi-turn **Google ADK** GraphRAG pipeline (`Explorer UI/graphrag_chat.py`) visualizing retrieved Documents and Atomic Facts in real time, displaying a **Related FAQs** sidebar from Firestore, persisting turns in `Explorer UI/graphrag_sessions.db`, and supporting session deletion (`DELETE /graphrag-chat/{session_id}`).
- **Telemetry:** Local observability dashboard powered by `/api/telemetry/{runs, runs/{trace_id}, logs, metrics}`, showing KPI cards, recent runs, a full-width hierarchical **cascade span waterfall**, per-agent/per-tool rollups, filterable correlated logs, and direct `Trace` links from GraphRAG replies.
- **Settings Modal:** Edits `.env` live via `Tools/settings.py`, discovers local OpenAI-compatible models (`POST /local-models`), and includes a **Force Gemini model** (`FORCE_GEMINI`) checkbox to switch between a configured local model server and Gemini on Vertex AI without clearing local model settings.
- **Performance & Caching:** Serves `/data.json` with `gzip` compression and `ETag` / `If-None-Match` (`304 Not Modified`) caching, and streams PDFs in 64 KiB chunks.

### 2. Multi-Agent GraphRAG & Local Telemetry (`Agents/`)
- **ADK Pipeline (`Agents/pipeline.py`, `Agents/sub_agents.py`, `Agents/routing.py`):** Routes queries (`intent_router_agent`), skips retrieval for chitchat/off-topic messages, runs initial Spanner vector search, iteratively expands context via graph hops and similarity boost (`context_refinement_loop`), looks up Firestore FAQs in parallel, and synthesizes cited answers.
- **Model Flexibility (`Agents/local_models.py`, `Explorer UI/graphrag_chat.py`):** Supports Vertex AI Gemini (`AGENT_MODEL`) or local LM Studio / OpenAI-compatible endpoints via `LiteLlm`, respecting `FORCE_GEMINI`.
- **Observability (`Agents/telemetry/`):** Registers an OpenTelemetry `TracerProvider` exporting spans (`api.ask`, ADK 1.x `call_llm` and ADK 2.x `invoke_agent`/`generate_content`/`execute_tool`, and `CloudSpanner.*`) to `Agents/telemetry.db` (SQLite WAL mode), captures per-call TTFT and token usage via `TelemetryPlugin`, and routes `Agents`, `google_genai._api_client`, and `google_adk` logs through `TelemetryLogHandler` stamped with `trace_id`, `span_id`, and `session_id`.

### 3. Semantic Search & CLI Tools (`Tools/`)
- **Exact Vector Index (`Tools/semantic_index.py`):** Stores 768-dimensional unit-normalized `float32` abstract embeddings (`gemini-embedding-2`) in `Knowledge Base/NASA/index/abstracts.npz`.
- **Abstracts Chatbot (`Tools/chatbot.py`):** Uses Gemini on Vertex AI by default or any local OpenAI-compatible endpoint (`LOCAL_MODEL_URL`), unless `FORCE_GEMINI=true` is set; persists sessions in `SessionStore` (SQLite).
- **Data Ingestion & Scraping (`Tools/parsing.py`, `Tools/external_documents.py`, `Tools/ntrs.py`, `Tools/firestore_faqs.py`):** Extracts external related NTRS documents, downloads NTRS PDFs with exponential-backoff retries, and provides Firestore FAQ helpers.

### 4. Notebooks (`Notebooks/`)
- `Knowledge Base creation for GraphRAG.ipynb`: Batch enrichment & embedding pipeline (Vertex AI + GCS) producing `documents.jsonl` and `qas.jsonl`.
- `Spanner-Graph creation.ipynb`: Builds the Cloud Spanner property graph (`MedicalKnowledgeGraph`) and vector index.
- `Firestore-FAQs creation.ipynb`: Loads FAQ embeddings into Cloud Firestore.

---

## Getting Started

### Prerequisites
- **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)**
- **Google Cloud Application Default Credentials (ADC)** configured for Vertex AI (and Spanner/Firestore for GraphRAG chat)
- Copy [`.env.example`](.env.example) to `.env` in the repository root and configure:
  - `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `SEMANTIC_TOP_K` (1–50)
  - Optional local model settings: `LOCAL_MODEL_URL`, `LOCAL_MODEL_API_KEY`, `LOCAL_MODEL_NAME`, `FORCE_GEMINI` (`true`/`false`, editable in Settings)
  - Optional GraphRAG / pipeline variables: `GCS_BUCKET`, `GCS_PREFIX`, `SPANNER_INSTANCE_ID`, `SPANNER_DATABASE_ID`
- Copy [`Agents/.env.example`](Agents/.env.example) to `Agents/.env` if customizing ADK agent or telemetry settings (`TELEMETRY_ENABLED`, `TELEMETRY_API_ENABLED`, `TELEMETRY_CAPTURE_CONTENT`, `TELEMETRY_RETENTION_DAYS`).

### Installation
```powershell
uv sync
```

### Running the Standalone Explorer UI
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

The test suite in `Tests/` isolates file paths to temporary directories and mocks outbound network/cloud calls. GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs linting, type checking, unit/server tests, and Playwright UI tests.

```powershell
# Lint with ruff and type-check with mypy
uv run ruff check Agents Tools "Explorer UI" Tests
uv run mypy Agents Tools "Explorer UI"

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
│   ├── local_models.py          # LM Studio / LiteLLM integration
│   ├── telemetry/               # OTel TracerProvider, SQLite store, metrics & API
│   └── server.py                # Standalone FastAPI server for the agentic API
├── Explorer UI/
│   ├── explorer.py              # ExplorerServer HTTP server & CLI entrypoint
│   ├── graphrag_chat.py         # Multi-turn ADK GraphRAG adapter & span wrapper
│   ├── data_loader.py           # NTRS document loading, features & external classification
│   ├── static/                  # Frontend assets (index.html, styles.css, app.js)
│   ├── chat_sessions.db         # SQLite DB for Abstracts chat sessions (gitignored)
│   └── graphrag_sessions.db     # SQLite DB for GraphRAG chat sessions (gitignored)
├── Tools/
│   ├── ntrs.py                  # Shared NTRS paths, URL cleaners & relation helpers
│   ├── chatbot.py               # Multi-turn Abstracts RAG chatbot & SessionStore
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
├── .env.example                 # Sanitized environment variable template
├── CONTRIBUTING.md              # Contribution & local verification guide
├── LICENSE                      # Apache License 2.0
├── SECURITY.md                  # Security policy & design notes
├── pyproject.toml               # Dependencies, pytest, coverage, ruff & mypy config
└── uv.lock                      # Locked dependency graph
```
