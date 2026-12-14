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

A knowledge base pipeline, semantic search engine, and local web explorer for **NASA Technical Reports Server (NTRS)** space medicine documents. It enriches raw NTRS abstracts with keywords, atomic facts, Q&A pairs, and dense embeddings using Gemini on Vertex AI, and provides an interactive browser UI with document filtering, citation-graph visualization, and a multi-turn RAG chatbot.

---

## Key Components

### 1. Explorer UI (`Explorer UI/explorer.py`)
A local `ThreadingHTTPServer` web application (defaulting to `http://127.0.0.1:8765`) serving a self-contained HTML/CSS/JS interface:
- **Browse & Filter:** Filter NTRS documents by metadata, document type, keywords, and search queries, with CSV export support.
- **Document Details:** Inspect NTRS metadata, extracted keywords, atomic facts, Q&A pairs, and open local or remote PDFs.
- **Citation Graph:** Interactive **Graph** tab visualizing `Related Documents` links (including external parent volumes and conference/symposium events) synchronized with active filters.
- **Integrated RAG Chat & Settings:** Streamed NDJSON chat interface backed by `Tools/chatbot.py` and a live `.env` settings modal backed by `Tools/settings.py`. Both are optional—the core explorer runs using only the Python standard library.

### 2. Semantic Search & RAG Chatbot (`Tools/semantic_index.py`, `Tools/chatbot.py`)
- **Exact Vector Index:** `SemanticIndex` stores 768-dimensional unit-normalized `float32` abstract embeddings (`gemini-embedding-2`) in `Knowledge Base/NASA/index/abstracts.npz`, automatically rebuilding whenever `documents.jsonl` changes.
- **Intent Routing & Grounded Answers:** `Chatbot` uses `gemini-4-hydrogen` on Vertex AI to decide whether a user message requires `search_abstracts` (respecting active UI document filters) or can be answered directly (chit-chat / conversation follow-ups).
- **Citations & Persistence:** Streams responses with `[Document ID]` citations and stores multi-turn conversation history in `Explorer UI/chat_sessions.db` (SQLite).

### 3. Data Pipeline & Ingestion (`Notebooks/`, `Tools/parsing.py`, `Tools/external_documents.py`)
- **GraphRAG Enrichment Notebook:** Reads `space-medicine-ntrs-clean.csv` with Pandas, runs Gemini batch prediction jobs via Google Cloud Storage (`google-cloud-storage` + `google-genai`) to generate keywords, atomic facts, Q&As, and embeddings, and writes `documents.jsonl` and `qas.jsonl`.
- **External Documents:** `Tools/external_documents.py` extracts NTRS IDs referenced in `Related Documents` that are missing from the main CSV and classifies them as `event`, `volume`, or `part of volume`.
- **PDF Downloader:** `Tools/parsing.py` scrapes `<meta name="citation_pdf_url">` from NTRS citation pages and safely downloads PDFs into `Knowledge Base/NASA/pdf/` (supports `--external` for external documents).

---

## Getting Started

### Prerequisites
- **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)**
- **Google Cloud Application Default Credentials (ADC)** configured for Vertex AI (required for semantic search queries and the RAG chatbot)
- A `.env` file in the repository root with:
  - `GOOGLE_CLOUD_PROJECT`
  - `GOOGLE_CLOUD_LOCATION`
  - `SEMANTIC_TOP_K` (1–50)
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

## Testing

The test suite in `Tests/` isolates all file paths to temporary directories and blocks outbound network connections so real data and Vertex AI are never touched.

```powershell
# Run all tests (including Playwright browser UI tests)
uv run pytest

# Run unit and server tests without browser UI tests
uv run pytest -m "not ui"
```

---

## Architecture & Repository Structure

```text
Spatial Medicine/
├── Explorer UI/
│   ├── explorer.py          # Local HTTP server & single-page web UI
│   └── chat_sessions.db     # SQLite database for persisted chat sessions
├── Tools/
│   ├── chatbot.py           # Multi-turn RAG chatbot using Gemini + SemanticIndex
│   ├── semantic_index.py    # Exact cosine-similarity search over abstract embeddings
│   ├── parsing.py           # NTRS citation page scraper & PDF downloader
│   ├── external_documents.py# Extracts & classifies referenced external NTRS docs
│   └── settings.py          # Thread-safe .env configuration reader/writer
├── Notebooks/
│   └── Knowledge Base creation for GraphRAG.ipynb
│                            # Batch enrichment & embedding pipeline (Vertex AI + GCS)
├── Knowledge Base/NASA/
│   ├── csv/                 # NTRS metadata CSVs & resolved PDF URLs
│   ├── json/                # Enriched corpus (documents.jsonl, keywords.json, qas.jsonl)
│   ├── index/               # Precomputed NumPy vector index (abstracts.npz)
│   ├── pdf/                 # Downloaded NTRS PDFs (<Document ID>.pdf)
│   └── parsing-errors.log   # Error log from PDF scraping/downloading
├── Tests/                   # pytest unit, integration, and Playwright UI tests
├── pyproject.toml           # Project metadata, dependencies, and pytest config
└── uv.lock                  # Locked dependency graph
```
