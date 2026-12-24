"""
Copyright 2026 Jerome Massot (jerome.massot.78@gmail.com)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
agents/config.py

Runtime configuration and session-state key aliases.
All values are read from .env / environment variables at import time.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from google.genai import types

load_dotenv(Path(__file__).parent / ".env")

# ── Cloud / model settings ────────────────────────────────────────────────────

PROJECT_ID      = os.environ["GOOGLE_CLOUD_PROJECT"]
INSTANCE_ID     = os.environ.get("SPANNER_INSTANCE_ID", "ntrs-documents")
DATABASE_ID     = os.environ.get("SPANNER_DATABASE_ID", "nasa")
EMBEDDING_MODEL = "gemini-embedding-2"
APP_NAME        = "nasa_graph_rag"  # identifier-style: required by ADK's App

# LLM used by every LlmAgent in the pipeline (agents/sub_agents.py).
# Env-overridable so the model can be changed per deployment without a code
# edit — see agents/.env.
AGENT_MODEL = os.environ.get("AGENT_MODEL", "gemini-4-hydrogen")

# Vertex AI location for the agents' Gemini client: the "us" multi-region
# endpoint, which serves both Gemini 4 models and keeps requests in the US
# (they are not served in us-central1). Independent of GOOGLE_CLOUD_LOCATION,
# which governs the embedding client in clients.py.
AGENT_LOCATION = "us"

# Thinking level applied to every LlmAgent (sub_agents.py).
AGENT_THINKING_LEVEL = types.ThinkingLevel.MEDIUM

# Presets offered by the frontend's model selector, as (model id, display name)
# pairs — a convenience shortlist, not an allowlist: /api/ask accepts any model name.
SUGGESTED_AGENT_MODELS = (
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("gemini-4-neon", "Gemini 4 Neon"),
)

# Local LM Studio server (its public API port — not the per-model llama-server
# worker ports, which LM Studio protects with an internal key). Its loaded
# models are discovered at GET /api/config time (local_models.py) and offered
# in the selector as "lmstudio/<model id>"; build_agents() routes that prefix
# through ADK's LiteLlm to the OpenAI-compatible API at <base>/v1.
# LMSTUDIO_API_KEY is only needed when the server has authentication enabled.
LMSTUDIO_BASE_URL = os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234").rstrip("/")
LMSTUDIO_API_KEY  = os.environ.get("LMSTUDIO_API_KEY", "")
LOCAL_MODEL_PREFIX = "lmstudio/"

# Vertex AI location for the Gemini Live WebSocket relayed by live_proxy.py
# (used by the voice assistant, frontend/avatar/). Must serve the Live model the client requests —
# gemini-3.8-live is served in us-central1 but not on the "global" endpoint.
LIVE_LOCATION = os.environ.get("LIVE_LOCATION", "us-central1")

# Bounds on the Gemini Live relay, so allowed origins can't exhaust Vertex AI
# quota: concurrent sessions per backend instance (more are refused with close
# code 1013, try again later) and the maximum length of one session (closed
# with 4001 when reached; the avatar explains both).
LIVE_MAX_SESSIONS        = int(os.environ.get("LIVE_MAX_SESSIONS", "10"))
LIVE_MAX_SESSION_SECONDS = float(os.environ.get("LIVE_MAX_SESSION_SECONDS", "900"))

# ── API / CORS settings ───────────────────────────────────────────────────────
# Comma-separated list of origins server.py's CORS middleware accepts requests
# from — the frontend's (and the standalone avatars/ prototype's) local dev URLs by default (the same
# list gates live_proxy.py's WebSocket Origin check). Set to the frontend's Cloud
# Run URL (or a comma-separated list) once both services are deployed.
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "http://localhost:5500,http://localhost:5173").split(",")
    if origin.strip()
]

# Longest query /api/ask accepts (FastAPI answers 422 beyond it) — far above a
# real question, but bounds the prompt size and cost of a single request.
MAX_QUERY_CHARS = 2000


def _rate_limit_proxy_hops() -> int:
    """Trusted X-Forwarded-For hops: 1 on Cloud Run (it appends the caller), 0 locally."""
    return int(os.environ.get("RATE_LIMIT_PROXY_HOPS", "1" if running_on_cloud_run() else "0"))


# Per-client-IP limit on /api/ask (agents/rate_limit.py): ASK_RATE_LIMIT
# questions per ASK_RATE_LIMIT_WINDOW_SECONDS, refilled continuously; 0
# disables it. In-memory and per instance. Set RATE_LIMIT_PROXY_HOPS=2 behind
# an external HTTPS load balancer, which adds its own X-Forwarded-For entry.
ASK_RATE_LIMIT                = int(os.environ.get("ASK_RATE_LIMIT", "10"))
ASK_RATE_LIMIT_WINDOW_SECONDS = float(os.environ.get("ASK_RATE_LIMIT_WINDOW_SECONDS", "60"))

# ── Telemetry settings ────────────────────────────────────────────────────────
# Local OpenTelemetry traces + logs persisted to SQLite and served to the
# frontend's telemetry dashboard (see agents/telemetry/). Captured content
# (user query, LLM prompts/responses, tool args/results) may contain patient
# information, so capture defaults to off on Cloud Run (where K_SERVICE is set)
# and on for local development; TELEMETRY_CAPTURE_CONTENT overrides either way.
# The /api/telemetry/* dashboard API is unauthenticated, so it follows the same
# rule: mounted locally, not on Cloud Run unless TELEMETRY_API_ENABLED opts in
# (then protect the service with Cloud Run IAM — see agents/README.md).


def _env_flag(name: str, default: bool) -> bool:
    """Parse a boolean env var ("true"/"1"/"yes" → True), falling back to `default`."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def running_on_cloud_run() -> bool:
    """True when running as a Cloud Run service (Cloud Run sets K_SERVICE)."""
    return bool(os.environ.get("K_SERVICE"))


def telemetry_capture_content() -> bool:
    """
    Whether telemetry stores content (queries, prompts, responses, tool data).

    An explicit TELEMETRY_CAPTURE_CONTENT always wins. Otherwise content is
    captured locally but not on Cloud Run (detected via its K_SERVICE env var),
    so a deployment never stores possible patient information by default.
    """
    return _env_flag("TELEMETRY_CAPTURE_CONTENT", not running_on_cloud_run())


def telemetry_api_enabled() -> bool:
    """
    Whether server.py mounts the unauthenticated /api/telemetry/* routes.

    An explicit TELEMETRY_API_ENABLED always wins. Otherwise the API is on
    locally and off on Cloud Run, so a deployment never publishes timings,
    logs or (if capture is on) queries to anyone who can reach its URL.
    """
    return _env_flag("TELEMETRY_API_ENABLED", not running_on_cloud_run())


RATE_LIMIT_PROXY_HOPS = _rate_limit_proxy_hops()

TELEMETRY_ENABLED         = _env_flag("TELEMETRY_ENABLED", True)
TELEMETRY_API_ENABLED     = telemetry_api_enabled()
TELEMETRY_DB_PATH         = os.environ.get("TELEMETRY_DB_PATH", str(Path(__file__).parent / "telemetry.db"))
TELEMETRY_CAPTURE_CONTENT = telemetry_capture_content()
TELEMETRY_RETENTION_DAYS  = int(os.environ.get("TELEMETRY_RETENTION_DAYS", "7"))

# ── FAQs Firestore settings ───────────────────────────────────────────────────
# Separate database from the Spanner knowledge graph — holds pre-generated
# question/answer pairs per medical condition, searched via a composite
# (condition ASC, vector VECTOR) index.
FAQS_DATABASE_ID = os.environ.get("FAQS_DATABASE_ID", "nasa-db")
FAQS_COLLECTION  = "faqs"
FAQS_TOP_K       = 5   # QA pairs returned per identified condition

# Hard cap on context_refinement_loop passes (check → expand → merge → re-check).
# Bounds LLM calls/latency when context_checker_agent never reaches SUFFICIENT.
MAX_REFINEMENT_LOOPS = 3

# ── Retry / backoff settings ──────────────────────────────────────────────────
# Exponential backoff for transient Gemini API errors (429 RESOURCE_EXHAUSTED,
# 500/502/503/504), applied to both the ADK agent models and the embedding
# client. See agents/retry.py.
RETRY_ATTEMPTS               = 5     # including the initial call
RETRY_INITIAL_DELAY_SECONDS  = 1.0
RETRY_MAX_DELAY_SECONDS      = 30.0
RETRY_EXP_BASE               = 2.0

# ── Session state keys ────────────────────────────────────────────────────────
# Short aliases used throughout the pipeline to avoid raw string literals.

Q   = "user_query"              # str
AF  = "atomic_facts"            # dict[fact_unique_id -> fact_dict]
EFI = "expanded_fact_ids"       # list[str]
CS  = "context_sufficient"      # "SUFFICIENT …" | "INSUFFICIENT …"
GHF = "graph_hop_facts"         # dict — staging, cleared after merge
SBF = "similarity_boost_facts"  # dict — staging, cleared after merge
TKD = "top_k_documents"         # int
TKF = "top_k_facts"             # int
IC  = "identified_conditions"   # list[str] — condition name(s) extracted from the user query
QI  = "query_intent"            # "medical" | "chitchat" | "off_topic" — set by intent_router_agent
DR  = "direct_reply"            # str — reply sent instead of a search when QI is not "medical"
