# SCH Retrieval Engine — Agentic Codebase

Multi-agent retrieval pipeline for the Seattle Children's Hospital knowledge base, built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/).

Given a natural-language question, the pipeline runs a two-tier vector search over a Cloud Spanner knowledge graph, evaluates context sufficiency, expands the context via parallel graph traversal and similarity boosting, then synthesizes a grounded, cited answer. In parallel with that branch, a second branch identifies any medical condition(s) named in the question and, if found, looks up matching question/answer pairs from a Firestore FAQs collection — surfaced to the UI as tiles, typically well before the main answer finishes synthesizing.

---

## Table of Contents

- [Agent Hierarchy](#agent-hierarchy)
- [Pipeline Execution Order](#pipeline-execution-order)
- [State Model](#state-model)
- [Module Map](#module-map)
- [Data Flow](#data-flow)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Programmatic (notebook / script)](#programmatic-notebook--script)
  - [CLI](#cli)
- [Telemetry](#telemetry)
- [Design Decisions](#design-decisions)
- [Extending the Pipeline](#extending-the-pipeline)

---

## Agent Hierarchy

```
root_agent  (SequentialAgent)
│
├── intent_router_agent   (LlmAgent, 1 model call)
│     Tools : route_query
│     Role  : Classify the message as medical / chitchat / off_topic and, for
│             the last two, write a short direct reply. Defaults to medical.
│
└── retrieval_pipeline   (SequentialAgent, gated)
      before_agent_callback : skip_retrieval_unless_medical — for chitchat or
      off_topic, returns the router's reply and ends the run before any search.

retrieval_pipeline
│
├── initial_retrieval_agent   (ToolAgent, no model call)
│     Steps : initialize_query, search_atomic_facts
│     Role  : Store the query and reset state, embed it with text-embedding-005,
│             run a two-tier cosine similarity search over Spanner
│             (Conditions → AtomicFacts), and merge results into state.
│
└── kb_and_faqs   (ParallelAgent)
      │  Role: Run the main answer pipeline and the FAQs lookup concurrently.
      │        The FAQs branch is far shorter, so its results typically reach
      │        the UI well before the synthesized answer is ready.
      │
      ├── kb_answer_pipeline   (SequentialAgent)
      │     │
      │     ├── context_refinement_loop   (LoopAgent, max_iterations=MAX_REFINEMENT_LOOPS)
      │     │     │  Role: Repeat check → expand → merge until sufficient or the
      │     │     │        iteration cap is hit. Each pass below is one iteration.
      │     │     │
      │     │     ├── context_checker_agent     (LlmAgent, 1 model call per pass)
      │     │     │     Tools : confirm_context_sufficient, request_more_context
      │     │     │     Role  : Judge the accumulated atomic facts (injected into its
      │     │     │             instruction) and record SUFFICIENT or INSUFFICIENT in
      │     │     │             state["context_sufficient"]. confirm_context_sufficient also
      │     │     │             stops the loop immediately — no further expansion runs.
      │     │     │
      │     │     ├── context_expansion_agent   (ParallelAgent)
      │     │     │     │  Role: Run both expansion strategies concurrently; stage results
      │     │     │     │        separately for later deduplication. Skipped entirely if
      │     │     │     │        context_checker_agent already exited the loop this pass.
      │     │     │     │
      │     │     │     ├── graph_hop_agent       (ToolAgent)
      │     │     │     │     Steps : expand_via_graph
      │     │     │     │     Role  : 1-hop traversal — fetch atomic facts from sibling chunks
      │     │     │     │             (same parent) and child chunks of every chunk in context.
      │     │     │     │             Tracks visited IDs to prevent cycles.
      │     │     │     │             Stages new facts in state["graph_hop_facts"].
      │     │     │     │
      │     │     │     └── similarity_boost_agent (ToolAgent)
      │     │     │           Steps : search_with_higher_k
      │     │     │           Role  : Re-run vector search with top_k × 1.5 to surface facts
      │     │     │                   just beyond the initial search radius.
      │     │     │                   Stages new facts in state["similarity_boost_facts"].
      │     │     │
      │     │     └── merge_agent               (ToolAgent)
      │     │           Steps : merge_expansion_results
      │     │           Role  : Deduplicate and merge both staging areas into the main
      │     │                   atomic_facts accumulator; clear the staging areas.
      │     │                   Looping back to context_checker_agent re-checks the
      │     │                   now-larger context.
      │     │
      │     └── synthesis_agent           (LlmAgent, 1 streamed model call, no tools)
      │           Role  : From the 120 accumulated facts closest to the query
      │                   (injected into its instruction with the checker's verdict),
      │                   write a grounded answer citing condition titles.
      │
      └── faqs_pipeline   (SequentialAgent)
            │
            ├── condition_extraction_agent   (LlmAgent, 1 model call; query in its instruction)
            │     Tools : set_identified_conditions
            │     Role  : Identify medical condition(s) named or implied in the
            │             user query, if any. Writes state["identified_conditions"]
            │             (possibly empty).
            │
            └── faqs_agent                   (ToolAgent)
                  Steps : search_faqs_for_conditions
                  Role  : For each identified condition, resolve its exact
                          case in the Firestore FAQs collection and run a
                          dual-index search (condition pre-filter + cosine
                          similarity to the query) via find_nearest. Streams
                          matched QA pairs to the UI. No-ops if no condition
                          was identified or none resolves.
```

---

## Pipeline Execution Order

`SequentialAgent` guarantees strict execution order regardless of LLM decisions; `ParallelAgent` runs its sub-agents concurrently:

```
1. initial_retrieval_agent   — initialize + first vector search
2. kb_and_faqs                — parallel:
     a. kb_answer_pipeline:
          i.  context_refinement_loop   — repeats, per pass, until sufficient or capped:
                - context_checker_agent   — sufficiency verdict → state[context_sufficient]
                                            confirm_context_sufficient stops the loop here
                - context_expansion_agent — parallel: graph hop ∥ similarity boost
                - merge_agent             — consolidate staged facts into atomic_facts
          ii. synthesis_agent            — generate the final grounded answer
     b. faqs_pipeline:
          i.  condition_extraction_agent — identify condition(s) in the query → state[identified_conditions]
          ii. faqs_agent                 — Firestore FAQs lookup filtered to those condition(s); no-op if none
```

`context_refinement_loop` is a `LoopAgent` capped at `MAX_REFINEMENT_LOOPS` passes (default `3`, see `config.py`). Each pass re-evaluates sufficiency against the context accumulated so far:

- If `context_checker_agent` finds the context **SUFFICIENT**, it calls `confirm_context_sufficient`, which sets `escalate=True` on its event (as ADK's built-in `exit_loop` does) — `LoopAgent` sees this and stops immediately, skipping `context_expansion_agent`/`merge_agent` for that pass entirely. A query answerable from the first vector search alone never triggers an expansion round.
- If **INSUFFICIENT**, the loop proceeds through `context_expansion_agent` and `merge_agent`, then loops back to `context_checker_agent` to re-check the now-larger context.
- If the cap is reached while still INSUFFICIENT, the loop exits anyway (`LoopAgent`'s `max_iterations`) and `synthesis_agent` runs on whatever context exists — `synthesis_agent` reads the final `context_sufficient` verdict to calibrate confidence language (e.g. hedging when context is still insufficient after the cap).

This replaced an earlier fixed-pass design where expansion ran exactly once regardless of the checker's verdict — see [Design Decisions](#design-decisions).

---

## State Model

All inter-agent communication flows through the ADK session state dictionary. No agent calls another directly.

| Key | Type | Owner | Description |
|---|---|---|---|
| `user_query` | `str` | `initial_retrieval_agent` (`initialize_query`) | Original user question |
| `atomic_facts` | `dict[str, fact_dict]` | Pipeline-wide accumulator | Main fact store, keyed by `fact_unique_id` |
| `expanded_chunk_ids` | `list[str]` | `graph_hop_agent` | Chunk UUIDs already graph-traversed (prevents cycles) |
| `context_sufficient` | `str` | `context_checker_agent` | `"SUFFICIENT …"` or `"INSUFFICIENT …"` |
| `graph_hop_facts` | `dict[str, fact_dict]` | `graph_hop_agent` → `merge_agent` | Staging area, cleared after merge |
| `similarity_boost_facts` | `dict[str, fact_dict]` | `similarity_boost_agent` → `merge_agent` | Staging area, cleared after merge |
| `top_k_conditions` | `int` | `initial_retrieval_agent` / `similarity_boost_agent` | Current top-k for condition search |
| `top_k_facts` | `int` | `initial_retrieval_agent` / `similarity_boost_agent` | Current top-k for fact search |
| `query_intent` | `str` | `intent_router_agent` | `"medical"` \| `"chitchat"` \| `"off_topic"`; reset to `"medical"` every turn |
| `direct_reply` | `str` | `intent_router_agent` | Reply shown instead of a search when `query_intent` is not `"medical"` |
| `identified_conditions` | `list[str]` | `condition_extraction_agent` → `faqs_agent` | Condition name(s) named/implied in the query, any casing, possibly empty |

### Canonical `fact_dict` schema

```python
{
    "fact_unique_id":      str,   # UUID from Spanner AtomicFacts table
    "atomic_fact":         str,   # the fact sentence
    "topics":              str,   # pipe-separated topic tags
    "fact_distance":       float, # cosine distance to the query (vector search and graph hop alike)
    "condition_unique_id": str,
    "condition_title":     str,
    "condition_summary":   str,   # Conditions.summary — shown in the live retrieval UI's detail panel
    "chunk_unique_id":     str,
    "chunk_content":       str,
    "retrieval_method":    str,   # "vector_search" | "graph_hop"
}
```

### Canonical FAQ result schema

Streamed by `faqs_agent` on the `faqs` channel (see `streaming.py`'s `FaqResult`), one per matched Firestore document:

```python
{
    "id":        str,    # Firestore document ID
    "condition":  str,   # resolved, exact-case condition name
    "question":  str,
    "answer":    str,
    "distance":  float,  # cosine distance to the embedded user query
}
```

---

## Module Map

```
agents/
├── config.py           — Runtime constants and state key aliases
├── clients.py          — Lazy-initialized Vertex AI + Spanner clients; embed()
├── faqs_clients.py     — Lazy-initialized Firestore client; embed_for_faqs(); resolve_condition_case()
├── retry.py            — Exponential-backoff retry config + retry-notice bridge for 429s
├── queries.py          — Spanner SQL: VECTOR_SQL, GRAPH_HOP_SQL
├── helpers.py          — Row-to-dict mappers; add_to_staging deduplication
├── tools.py            — Tool functions for the Spanner KB branch + facts-to-JSON for instructions
├── tool_agent.py       — ToolAgent: deterministic agent that runs its tools with no model call
├── faqs_tools.py        — ADK tool functions for the Firestore FAQs branch
├── routing.py          — Intent routing: route_query tool, reset/gate callbacks
├── prompts.py          — Instructions for the 4 LlmAgents (context injected by providers)
├── sub_agents.py       — Agent definitions (LlmAgent, ToolAgent, ParallelAgent, LoopAgent)
├── pipeline.py         — root_agent (SequentialAgent) + build_pipeline()
├── retrieval_engine.py — CLI entry point (python -m agents.retrieval_engine)
├── server.py           — FastAPI app: /api/ask (SSE), /api/ask/limit, /api/config, /ws/live, /healthz, telemetry routes
├── rate_limit.py       — Per-client-IP token bucket for /api/ask
├── live_proxy.py       — /ws/live: ADC-authenticated Gemini Live WebSocket relay for the voice assistant (frontend/avatar/)
├── telemetry/          — Local OTel tracing + logs → SQLite, dashboard API (see Telemetry)
└── __init__.py         — Public API re-exports
```

### `config.py`

Single source of truth for all runtime constants and session-state key aliases. Loads `.env` at import time via `python-dotenv`.

```python
PROJECT_ID      = os.environ["GOOGLE_CLOUD_PROJECT"]
INSTANCE_ID     = "sch-conditions"
DATABASE_ID     = "conditions"
EMBEDDING_MODEL = "text-embedding-005"
APP_NAME        = "sch-rag"

AGENT_MODEL    = os.environ.get("AGENT_MODEL", "gemini-4-hydrogen")
AGENT_LOCATION = "us"      # US multi-region endpoint; serves both Gemini 4 models
AGENT_THINKING_LEVEL = types.ThinkingLevel.MEDIUM  # every LlmAgent

SUGGESTED_AGENT_MODELS = (
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("gemini-4-neon", "Gemini 4 Neon"),
)

FAQS_DATABASE_ID = "sch-db"   # separate Firestore database from the Spanner KB
FAQS_COLLECTION  = "faqs"
FAQS_TOP_K       = 5
```

State key aliases (`Q`, `AF`, `ECI`, …) are short constants that replace raw string literals everywhere in the codebase, making typos a `NameError` rather than a silent state miss.

### `clients.py`

Houses two module-level singletons (`_genai_client`, `_spanner_db`) initialized lazily on first access via `_clients()`. Exposes a single public function:

```python
def embed(text: str) -> list[float]: ...
```

Isolation here means swapping the embedding model or Spanner project requires changes in one place. The client is constructed with `http_options=HttpOptions(retry_options=RETRY_OPTIONS)` (see `retry.py`) so `embed()` transparently retries 429/transient errors.

### `faqs_clients.py`

A second, separate lazy singleton (`_faqs_db`) for the Firestore FAQs database — kept out of `clients.py` because it's a different Cloud service (Firestore, not Spanner) queried only by the FAQs branch. Exposes:

```python
def get_faqs_db() -> firestore.Client: ...
def embed_for_faqs(query_text: str) -> list[float]: ...
def resolve_condition_case(condition_name: str) -> str | None: ...
```

`embed_for_faqs` reuses the shared `genai` client from `clients.py` but embeds with `task_type="SEMANTIC_SIMILARITY"` and `output_dimensionality=768` — the exact config the FAQ documents' stored embeddings were generated with (see `utils/firestore-tools.py`, the notebook-side ingestion module this was translated from). A mismatched config would make the cosine distances meaningless even though the call would still succeed.

`resolve_condition_case` builds and process-caches a `{lowercase condition: canonical-case condition}` map by streaming just the `condition` field of every FAQ document once (Firestore has no case-insensitive equality operator). Every call after the first is a dict lookup — this is what lets `condition_extraction_agent` extract a condition name in whatever case the user wrote it and still hit the Firestore composite index cleanly.

### `retry.py`

The Gemini API returns `429 RESOURCE_EXHAUSTED` under load; by default the `google-genai` SDK does **not** retry (it uses a "never retry" stop strategy unless `retry_options` is set), so a single rate-limit response would otherwise fail the whole pipeline run.

`RETRY_OPTIONS` (a `google.genai.types.HttpRetryOptions`, built from the `RETRY_*` constants in `config.py`) is passed to:

- the shared `RegionalGemini` model instance in `sub_agents.py` (covers every `LlmAgent`'s calls to the model — its client is built from ADK's HTTP options, so the retry settings apply), and
- the `genai.Client()` in `clients.py` (covers `embed()`).

This enables the SDK's built-in tenacity-based retry — exponential backoff with jitter — for 429 and other transient status codes (408/500/502/503/504), by default 5 attempts total, starting at 1s and capping at 30s.

The SDK only *logs* each retry attempt (to the `google_genai._api_client` logger) — it has no public retry-callback hook. `install_retry_logging()` attaches a handler to that logger which parses the log line and pushes a short, human-readable notice (e.g. "Gemini API rate limit reached (429 RESOURCE_EXHAUSTED) — retrying automatically in 2.1s…") onto a queue. `server.py` drains this queue alongside the existing `elements`/`agent` channels and relays it to the browser as a `retry` SSE event, so the UI can explain the delay instead of appearing stuck. If retries are exhausted, the resulting `ClientError` is caught in `server.py` and sent as a `failure` SSE event with a user-friendly message. Any other pipeline error (Spanner, Firestore, a local model, a tool bug) also ends the stream with `failure` then `done`, with a generic message; the details are recorded only on the request's trace and in the log.

### `queries.py`

Contains two parameterized Spanner SQL strings:

- **`VECTOR_SQL`** — Two-tier search: a `TopConditions` CTE filters the most relevant disease/condition records by summary embedding, then a `CandidateFacts` CTE joins down to individual atomic facts ranked by their own embedding distance.
- **`GRAPH_HOP_SQL`** — 1-hop traversal using a `UNION ALL` of two subqueries: sibling chunks (same `parent_id`) and child chunks (`parent_unique_id` pointing back). Both are filtered by `@skip_chunk_ids` to prevent re-traversal. Each neighbor fact is scored by `COSINE_DISTANCE` to `@query_embedding`, and only the `@max_hop_facts` closest (`tools.GRAPH_HOP_MAX_FACTS`, 50) are returned.

### `helpers.py`

Three pure functions with no side effects:

| Function | Purpose |
|---|---|
| `fact_from_vector_row(row)` | Maps a `VECTOR_SQL` result row (by positional index) to a `fact_dict` |
| `fact_from_graph_row(row)` | Maps a `GRAPH_HOP_SQL` result row, including its cosine distance to the query |
| `add_to_staging(staging, new_facts, known_ids)` | Inserts facts absent from both `known_ids` and the staging dict; returns count added |

### `tools.py`

Tool functions for the Spanner KB branch. ADK passes `tool_context: ToolContext` at call time — the model never sees it. All are safe to run across multiple `context_refinement_loop` passes (e.g. `expand_via_graph` skips chunks already in `expanded_chunk_ids`; `search_with_higher_k` keeps growing `top_k_*` from wherever the previous pass left it).

| Function | Run by | Side effects on state |
|---|---|---|
| `initialize_query` | `initial_retrieval_agent` (ToolAgent step) | Stores the user's message as `user_query`; resets all keys to defaults |
| `search_atomic_facts` | `initial_retrieval_agent` (ToolAgent step) | Writes to `atomic_facts`, `top_k_*` |
| `confirm_context_sufficient(reason)` | `context_checker_agent` (tool) | Writes `"SUFFICIENT — …"` to `context_sufficient`; sets `escalate=True` to stop `context_refinement_loop`; ends the turn |
| `request_more_context(reason)` | `context_checker_agent` (tool) | Writes `"INSUFFICIENT — …"` to `context_sufficient`; ends the turn |
| `expand_via_graph` | `graph_hop_agent` (ToolAgent step) | Writes to `graph_hop_facts`, `expanded_chunk_ids` |
| `search_with_higher_k` | `similarity_boost_agent` (ToolAgent step) | Writes to `similarity_boost_facts`, `top_k_*` |
| `merge_expansion_results` | `merge_agent` (ToolAgent step) | Writes to `atomic_facts`; clears staging areas |
| `context_summary_json(state)` | `prompts.context_checker_instruction` | Read-only: query + up to 30 facts, most relevant first |
| `all_facts_json(state)` | `prompts.synthesis_instruction` | Read-only: query, verdict and the `SYNTHESIS_MAX_FACTS` (120) closest facts with their chunk content |

### `tool_agent.py`

`ToolAgent` is a custom ADK `BaseAgent` that runs a fixed list of tool functions in order, with no model call. For each step it emits a `function_call` event, opens an `execute_tool <name>` span (the name ADK uses, so the telemetry dashboard shows it like any tool), runs the tool, and emits the `function_response` event carrying the tool's state changes. The Runner persists each event before the next step runs, so later steps see earlier state. The UI, the SSE `agent` events and the session state therefore behave exactly as they did when these steps were `LlmAgent`s.

### `faqs_tools.py`

Two tool functions for the FAQs branch, kept in a separate module from `tools.py` since they operate on Firestore rather than Spanner and have no dependency on the KB branch's state keys other than reading `user_query`.

| Function | Run by | Side effects on state |
|---|---|---|
| `set_identified_conditions(conditions)` | `condition_extraction_agent` (tool) | Writes to `identified_conditions`; ends the turn |
| `search_faqs_for_conditions` | `faqs_agent` (ToolAgent step) | Read-only (publishes to the `faqs` streaming channel, doesn't write session state) |

### `prompts.py`

Instructions for the four `LlmAgent`s. Each is designed to finish in a single model call: the router, condition extractor and checker end with a decision tool that sets `skip_summarization`, and the data they judge is injected into the instruction by a provider function (ADK `InstructionProvider`) rather than fetched with an extra tool round-trip. Keeping prompts here decouples prompt iteration from agent wiring.

| Constant / provider | Agent |
|---|---|
| `INTENT_ROUTER` | `intent_router_agent` |
| `CONTEXT_CHECKER` + `context_checker_instruction()` | `context_checker_agent` (facts summary appended) |
| `CONDITION_EXTRACTION` + `condition_extraction_instruction()` | `condition_extraction_agent` (query appended) |
| `SYNTHESIS` + `synthesis_instruction()` | `synthesis_agent` (all facts + verdict appended) |

### `sub_agents.py`

Instantiates every agent — 4 `LlmAgent`s, 5 `ToolAgent`s — plus the `ParallelAgent` and `LoopAgent` that wrap them:

1. **Tier 1** — `initial_retrieval_agent`
2. **Tier 2 (looped)** — `context_checker_agent`, `graph_hop_agent` + `similarity_boost_agent` wrapped in `context_expansion_agent` (ParallelAgent), `merge_agent` — all three wrapped in `context_refinement_loop` (LoopAgent, `max_iterations=MAX_REFINEMENT_LOOPS`)
3. **Tier 3** — `synthesis_agent`
4. **FAQs branch** — `condition_extraction_agent`, `faqs_agent` — assembled and run in parallel with tiers 2–3 in `pipeline.py`

Each agent receives exactly the tools it needs — no agent has access to another agent's tools. Every `LlmAgent` uses the same `RegionalGemini` model (Vertex AI `us` endpoint, retry options) and `THINKING_CONFIG` (`thinking_level=MEDIUM`).

### `pipeline.py`

Assembles `root_agent` as a `SequentialAgent` over `initial_retrieval_agent` → `kb_and_faqs`, where `kb_and_faqs` is a `ParallelAgent` running `kb_answer_pipeline` (`context_refinement_loop` → `synthesis_agent`) concurrently with `faqs_pipeline` (`condition_extraction_agent` → `faqs_agent`). Also exposes `build_pipeline()`, the single async factory the rest of the application calls.

```python
kb_answer_pipeline = SequentialAgent(
    name="kb_answer_pipeline",
    sub_agents=[context_refinement_loop, synthesis_agent],
)

faqs_pipeline = SequentialAgent(
    name="faqs_pipeline",
    sub_agents=[condition_extraction_agent, faqs_agent],
)

kb_and_faqs = ParallelAgent(
    name="kb_and_faqs",
    sub_agents=[kb_answer_pipeline, faqs_pipeline],
)

root_agent = SequentialAgent(
    name="root_agent",
    sub_agents=[initial_retrieval_agent, kb_and_faqs],
)

async def build_pipeline(app_name, user_id) -> tuple[Runner, InMemorySessionService, str]:
    ...
```

### `retrieval_engine.py`

Thin CLI wrapper. Contains only `main()` and the `if __name__ == "__main__"` guard. No business logic lives here. Preserved as the module entry point so `python -m agents.retrieval_engine` continues to work.

---

## Data Flow

```
User query
    │
    ▼
route_query (intent_router_agent) — chitchat/off_topic: direct reply, stop here
    │ medical
    ▼
initialize_query        — reset state, store query
    │
    ▼
search_atomic_facts     — embed query → VECTOR_SQL (top_k_c=5, top_k_f=10)
    │                     merges rows into atomic_facts
    ▼
    ├────────────────────────────────────────────┬────────────────────────────────────────┐
    │  kb_answer_pipeline                        │  faqs_pipeline                         │
    ▼                                            ▼                                        │
┌── context_checker_agent — facts in its prompt, │ condition_extraction_agent — query in │
│       │  one model call                        │     │  its prompt, one model call      │
│       ▼                                        │     ▼                                  │
│   SUFFICIENT? ── yes ──► confirm_context_      │ set_identified_conditions              │
│       │              sufficient (stop)         │     │                                  │
│       │                                        │     │  → identified_conditions         │
│      no → request_more_context                │     ▼                                  │
│       ▼                                        │ search_faqs_for_conditions             │
│   expand_via_graph ∥ search_with_higher_k      │     │  no-ops if list is empty         │
│       │ stage → graph_hop_facts /              │     │  else: resolve_condition_case    │
│       │ similarity_boost_facts                 │     │  per condition (case-insensitive)│
│       ▼                                        │     ▼                                  │
│   merge_expansion_results — dedupe & merge     │ embed_for_faqs(query) once, then       │
│       │                                        │ find_nearest per resolved condition    │
└───────┘ loop back, up to MAX_REFINEMENT_LOOPS  │     │                                  │
    │                                            │     ▼                                  │
    ▼                                            │ publish_faqs → "faqs" SSE tiles        │
synthesis_agent — all facts in its prompt      └────────────────────────────────────────┘
    │
    ▼
Grounded answer with (Source: <condition_title>) citations
```

---

## Configuration

Copy `.env.example` to `agents/.env` and fill in the values:

```ini
GOOGLE_CLOUD_PROJECT=your-gcp-project-id
GOOGLE_CLOUD_LOCATION=us-central1
GOOGLE_GENAI_USE_VERTEXAI=true
ALLOWED_ORIGINS=http://localhost:5500,http://localhost:5173

# Gemini Live relay for the voice assistant (live_proxy.py) — optional, default us-central1
LIVE_LOCATION=us-central1
LIVE_MAX_SESSIONS=10              # concurrent conversations per instance
LIVE_MAX_SESSION_SECONDS=900      # longest conversation

# Agent LLM (agents/sub_agents.py)
AGENT_MODEL=gemini-4-hydrogen

# /api/ask rate limit per client IP (0 disables); trusted X-Forwarded-For hops
ASK_RATE_LIMIT=10
ASK_RATE_LIMIT_WINDOW_SECONDS=60
# RATE_LIMIT_PROXY_HOPS=1         # unset = 1 on Cloud Run, 0 locally; 2 behind an external load balancer

# Telemetry (see the Telemetry section) — all optional
TELEMETRY_ENABLED=true
TELEMETRY_CAPTURE_CONTENT=true
```

`config.py` loads this file at import time. The Spanner instance/database and the Firestore FAQs database default to `sch-conditions` / `conditions` / `sch-db` and can be overridden with `SPANNER_INSTANCE_ID`, `SPANNER_DATABASE_ID` and `FAQS_DATABASE_ID`; other constants are set directly in `config.py`. `ALLOWED_ORIGINS` (comma-separated) is read by `server.py`'s CORS middleware and by `live_proxy.py`'s WebSocket Origin check — it must include the frontend's origin, local or Cloud Run, or the browser will reject `/api/ask` responses and `/ws/live` will refuse the connection (403).

### Per-request model override (frontend selector)

`AGENT_MODEL` above only sets the *default*. `frontend/index.html` also renders a model `<select>` (from `SUGGESTED_AGENT_MODELS`) next to the query box, pre-filled from `GET /api/config` (model ids plus display names in `model_labels`). Submitting a query sends the chosen value as the `model` query param on `/api/ask`, which `pipeline.build_pipeline()` uses to build a one-off agent graph for that request only (`sub_agents.build_agents()`) instead of mutating the shared default — so concurrent requests using different models never race on each other. This is the fastest way to try a different model without restarting the backend process, which is otherwise required for `.env` changes to take effect.

The agents' Gemini client always talks to the Vertex AI `us` multi-region endpoint (`config.AGENT_LOCATION`, not configurable; the Gemini 4 models are not served in `us-central1`), independently of `GOOGLE_CLOUD_LOCATION` (which only governs the embedding client in `clients.py`). `sub_agents.RegionalGemini` pins that location while keeping ADK's retry options, and every LlmAgent runs with `thinking_level=MEDIUM` (`config.AGENT_THINKING_LEVEL`).

### Tunable parameters

| Parameter | Default | Where to change |
|---|---|---|
| Initial top-k conditions | `5` | `tools.py → INITIAL_TOP_K_CONDITIONS` |
| Initial top-k facts | `10` | `tools.py → INITIAL_TOP_K_FACTS` |
| Max top-k conditions (search cap) | `25` | `tools.py → search_atomic_facts` |
| Max top-k facts (search cap) | `60` | `tools.py → search_atomic_facts` |
| Similarity boost multiplier | `×1.5 + offset` | `tools.py → search_with_higher_k` |
| Refinement loop cap | `3` | `config.py → MAX_REFINEMENT_LOOPS` |
| LLM for all agents | `gemini-4-hydrogen` | `AGENT_MODEL` env var (`config.py`) |
| Thinking level for all agents | `MEDIUM` | `config.py → AGENT_THINKING_LEVEL` |
| Agent LLM Vertex AI location | `us` | Fixed — `config.py → AGENT_LOCATION` |
| Local LLM endpoint (LM Studio server) | `http://127.0.0.1:1234` | `LMSTUDIO_BASE_URL` / `LMSTUDIO_API_KEY` env vars (`config.py`). Its loaded chat models are listed in the UI selector as `lmstudio/<id>` and run via ADK `LiteLlm` (requires `litellm`); see `local_models.py` |
| Embedding model | `text-embedding-005` | `config.py → EMBEDDING_MODEL` |
| FAQ results per identified condition | `5` | `config.py → FAQS_TOP_K` |
| Retry attempts (incl. initial call) | `5` | `config.py → RETRY_ATTEMPTS` |
| Retry initial delay | `1.0s` | `config.py → RETRY_INITIAL_DELAY_SECONDS` |
| Retry max delay | `30.0s` | `config.py → RETRY_MAX_DELAY_SECONDS` |
| Retry backoff exponent base | `2.0` | `config.py → RETRY_EXP_BASE` |

---

## Usage

### Programmatic (notebook / script)

```python
import asyncio
from google.genai import types

from agents import build_pipeline

async def run(question: str) -> str:
    runner, _, session_id = await build_pipeline(user_id="demo")

    message = types.Content(role="user", parts=[types.Part(text=question)])

    async for event in runner.run_async(
        user_id="demo", session_id=session_id, new_message=message
    ):
        if event.is_final_response() and event.author == "synthesis_agent":
            return event.content.parts[0].text

answer = asyncio.run(run("What are the symptoms of RSV in infants?"))
print(answer)
```

In a Jupyter notebook where an event loop is already running:

```python
from agents import build_pipeline

runner, _, sid = await build_pipeline(user_id="nb_user")

from google.genai import types
msg = types.Content(role="user", parts=[types.Part(text="What causes croup?")])

async for event in runner.run_async(user_id="nb_user", session_id=sid, new_message=msg):
    if event.is_final_response() and event.author == "synthesis_agent":
        print(event.content.parts[0].text)
```

### CLI

```bash
cd /path/to/FDE-Knowledge-Bases-Builder
python -m agents.retrieval_engine
```

```
SCH Knowledge Base — Multi-Agent Retrieval (Google ADK)
Type 'quit' to exit.

Query: What are the signs of dehydration in children?

Running multi-agent pipeline...

════════════════════════════════════════════════════════════════════════════
Dehydration in children presents with ...
(Source: Dehydration — Seattle Children's)
...
════════════════════════════════════════════════════════════════════════════
```

### Live retrieval API + demo UI

`server.py` is a backend-only FastAPI app (`GET /api/ask` SSE endpoint + `GET
/healthz`) — it no longer serves any UI. The demo single-page UI lives in the
top-level `frontend/` directory as its own, separately deployable static site.
Run both locally as two plain processes, from the repo root:

```bash
# Terminal 1 — backend API
uvicorn agents.server:app --reload --port 8001

# Terminal 2 — frontend static site
python -m http.server 5500 --directory frontend
```

Open `http://localhost:5500`. Set `ALLOWED_ORIGINS=http://localhost:5500` in
`agents/.env` so the backend's CORS middleware accepts requests from that
origin; `frontend/config.js` already points at `http://localhost:8001` by
default.

Each request to `/api/ask` gets its own ADK session id, and the SSE
event streaming (`streaming.py`, `retry.py`) is scoped per session — so
opening two tabs and firing two queries at once no longer cross-talks (see
`streaming.py`'s module docstring).

#### Using the API from another project

FastAPI auto-generates OpenAPI docs from `server.py`'s routes — nothing to
maintain by hand:

- Interactive Swagger UI: `http://localhost:8001/docs`
- Raw schema: `http://localhost:8001/openapi.json`
- `/api/ask`'s OpenAPI `description` documents the full SSE event catalog
  (`elements`/`agent`/`faqs`/`retry`/`answer`/`failure`/`done`) with an
  example raw stream, since an SSE response body isn't otherwise inferable
  from the route's return type.

Requests are checked before anything runs, and a rejected request costs nothing:

| Status | When |
|---|---|
| 422 | `query` is missing, blank, or longer than 2000 characters (`MAX_QUERY_CHARS`) |
| 400 | A local `lmstudio/...` model is requested on Cloud Run |
| 429 | The client asked more than `ASK_RATE_LIMIT` (10) questions per `ASK_RATE_LIMIT_WINDOW_SECONDS` (60); `Retry-After` gives the wait |

The rate limit is a per-client-IP token bucket (`rate_limit.py`): a burst of
10 is allowed, then one question every 6 s. It is in-memory and per instance,
so the service-wide allowance grows with the instance count; a global limit
needs Cloud Armor rate-based rules or a shared store such as Redis. Behind a
proxy the client IP comes from `X-Forwarded-For`, counting
`RATE_LIMIT_PROXY_HOPS` entries from the right, because only the entries
proxies append can't be forged. The default is 1 on Cloud Run (it appends the
caller) and 0 locally (header ignored). Set it to 2 behind an external HTTPS
load balancer, and check the header on a test request before relying on it.
A hop count larger than the real proxy chain falls back to the socket address
(one shared bucket) and logs a warning. IPv6 callers are keyed by their /64,
so rotating addresses within one host's block does not reset the budget.
A browser `EventSource` can't read a 429 status, so `GET /api/ask/limit`
reports the caller's wait (`{"retry_after_seconds": n}`) without spending a
question; the demo UI calls it when a stream fails before opening.

To hand a static copy to another project (Postman import, an OpenAPI client
generator, etc.), regenerate it any time with:

```bash
python -m agents.export_openapi   # writes agents/openapi.json (gitignored — regenerate, don't hand-edit)
```

If that other project calls the API from a browser, add its origin to
`ALLOWED_ORIGINS` in `agents/.env` (see Configuration below) — otherwise the
browser's CORS check will block the response.

#### Gemini Live relay for the voice assistant (`/ws/live`)

The frontend's voice-assistant panel (`frontend/avatar/`, "Voice assistant"
button) talks to the Gemini Live API through this backend instead of holding
an API key: its `@google/genai` client runs in custom-base-URL mode against
`${API_BASE_URL}/ws/live`, and `live_proxy.py` opens the Vertex AI socket with
the server's Application Default Credentials (`gcloud auth
application-default login` locally, the service account on Cloud Run). The
relay project-qualifies the setup message's model with `GOOGLE_CLOUD_PROJECT`
/ `LIVE_LOCATION`, and only accepts WebSockets from `ALLOWED_ORIGINS`.

To protect Vertex AI quota, each backend instance relays at most
`LIVE_MAX_SESSIONS` conversations at once (default 10; one more is closed with
code 1013, "try again later") and ends any conversation after
`LIVE_MAX_SESSION_SECONDS` (default 900, i.e. 15 minutes; closed with the
application code 4001). The avatar turns both codes into a plain message
(`frontend/avatar/live-close.js`). The cap is per instance, so the service-wide
limit is `LIVE_MAX_SESSIONS` × the maximum instance count. Each conversation
also holds one WebSocket open, so on Cloud Run it is capped by the service's
request timeout as well, and Vertex AI caps concurrent avatar sessions
("Maximum concurrent sessions exceeded for Live Avatar use case").

How the avatar uses `/api/ask` is described in `frontend/avatar/README.md`.

#### Cloud Run (when you're ready to deploy)

Both `agents/` and `frontend/` have their own `Dockerfile`, sized for
`gcloud run deploy --source <dir>`:

```bash
gcloud run deploy sch-backend  --source agents/   --set-env-vars GOOGLE_CLOUD_PROJECT=...,GOOGLE_CLOUD_LOCATION=...,GOOGLE_GENAI_USE_VERTEXAI=true,ALLOWED_ORIGINS=<frontend-url>
gcloud run deploy sch-frontend --source frontend/ --set-env-vars API_BASE_URL=<backend-url>
```

Notes:
- The backend's service account needs Vertex AI User, Spanner read, and
  Firestore read IAM roles.
- Secrets move from `agents/.env` (local-only, gitignored) to Cloud Run env
  vars / Secret Manager at deploy time — nothing from `.env` is baked into
  the image (`agents/.dockerignore` excludes it).
- Deploy the backend first, then redeploy the frontend with `API_BASE_URL`
  set to its URL, then redeploy the backend with `ALLOWED_ORIGINS` set to
  the frontend's URL (chicken-and-egg on the first deploy — a placeholder
  `ALLOWED_ORIGINS` value is fine until the frontend URL is known).

## Telemetry

Local tracing, logging and metrics for the whole pipeline, reviewed in
`frontend/telemetry.html` (linked from the demo UI's header, plus a "View this
request's trace" link under each query).

### What is recorded

| Signal | Source | Where it shows up |
|---|---|---|
| Latency of every agent, LLM call and tool call | ADK's native OpenTelemetry spans (`invoke_agent {agent}`, `call_llm`, `generate_content {model}`, `execute_tool {tool}`) | Traces waterfall, Metrics (p50/p95 per agent/tool) |
| Spanner query latency | `google-cloud-spanner`'s own OTel spans (`CloudSpanner.*`) | Nested under the tool that ran the query |
| Input / reasoning / output / cached tokens | `telemetry/plugin.py`, from Gemini's `usage_metadata` (`app.tokens.*` on `call_llm`) | Trace summary, span detail, Metrics |
| Time to First Token per LLM call | `telemetry/plugin.py` (Gemini runs in SSE streaming mode) | White tick on each LLM bar, Metrics |
| Answer TTFT + end-to-end latency per request | `server.py`'s root `api.ask` span | Requests table, trace summary, KPIs |
| Logs (request start/end/failure, Gemini 429 retry notices, ADK warnings) | `telemetry/logging_handler.py`, stamped with trace/span/session ids | Logs tab, and per trace |
| Prompts, responses, tool args/results, user query | ADK content capture + `app.query` | Span detail (only when `TELEMETRY_CAPTURE_CONTENT=true`) |

`output_tokens` in the dashboard and SQLite store is the *visible* output only;
reasoning (thinking) tokens are counted separately. The plugin records tokens
itself rather than reading ADK's `gen_ai.usage.*` span attributes, whose names
and meaning differ between ADK 1.x (output excludes reasoning) and 2.x
(output includes it). Verified against ADK 1.34 (the project `.venv`) and 2.5.

### How it fits together

```
ADK spans (agents, call_llm, tools) ─┐
server.py root span "api.ask"       ─┼─► TracerProvider ─► SqliteSpanExporter ─┐
plugin.py TTFT attributes           ─┘                                        ├─► telemetry.db
agents / google_genai / google_adk logs ─► TelemetryLogHandler ───────────────┘       │
                                                                                     ▼
                             telemetry/api.py: /api/telemetry/{runs, runs/{trace_id}, logs, metrics}
                                                                                     │
                                                                                     ▼
                                                                     frontend/telemetry.html
```

`telemetry/setup.py`'s `init_telemetry()` wires this up at server startup
(FastAPI lifespan) and in the CLI. One request is one trace: every span and
log emitted by the pipeline task nests under the request's `api.ask` span, and
its `trace_id` is sent to the browser as the first SSE event (`trace`).

### Settings (`agents/.env`)

```ini
TELEMETRY_ENABLED=true            # false = no tracing, no /api/telemetry routes
TELEMETRY_API_ENABLED=true        # mount /api/telemetry/*; unset = on locally, off on Cloud Run
TELEMETRY_DB_PATH=agents/telemetry.db   # gitignored
TELEMETRY_CAPTURE_CONTENT=true    # false = timings/tokens only, no text stored; unset = on locally, off on Cloud Run
TELEMETRY_RETENTION_DAYS=7        # older spans/logs pruned at startup; 0 = keep all
```

> **Patient data:** user questions can contain PHI, and with
> `TELEMETRY_CAPTURE_CONTENT=true` they are stored (with every prompt and
> response) in the SQLite file. Keep it `true` only for local development.
> When unset it defaults to `false` on Cloud Run (detected via `K_SERVICE`),
> the Docker image sets it to `false`, and `telemetry.db*` is excluded from
> the image by `.dockerignore`; set it to `false` for any other shared
> environment too.

**Dashboard API access.** The `/api/telemetry/*` endpoints have no
authentication of their own, so they are mounted only when
`TELEMETRY_API_ENABLED` is on. It defaults to on locally and off on Cloud Run,
where the routes return 404 and `frontend/telemetry.html` says the API is
disabled. To use the dashboard against a deployed backend:

1. Deploy with `--no-allow-unauthenticated` and
   `--set-env-vars TELEMETRY_API_ENABLED=true`, so Cloud Run IAM rejects any
   caller without `roles/run.invoker`.
2. Reach it through an authenticated local tunnel:
   `gcloud run services proxy sch-backend --region <region> --port 8001`,
   then serve `frontend/` locally (`python -m http.server 5500 --directory frontend`)
   and open `http://localhost:5500/telemetry.html`; its default `API_BASE_URL`
   is already `http://localhost:8001`. The backend's `ALLOWED_ORIGINS` must
   include `http://localhost:5500` for the browser to accept the responses.

IAM applies to the whole service, so this suits a private or staging
deployment; a public `/api/ask` service should leave the API off.

On Cloud Run the SQLite file lives on the instance's ephemeral disk, so it is
per-instance and lost on restart — this is a local-development tool. For
production, export the same spans to Cloud Trace instead (see the
`google-agents-cli-observability` notes / ADK's `telemetry/google_cloud.py`).

### Tests

```bash
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest tests/agents -q
.venv/Scripts/python -m pytest tests/agents -q --cov=agents   # coverage; fails under 80% (.coveragerc)
```

Coverage omits the two manual entry points (`retrieval_engine.py`, the CLI,
and `export_openapi.py`). Retrieval tools, the FAQ lookup and the `/api/ask`
stream are tested with Spanner, Firestore and the pipeline stubbed out; the
real cloud clients (`clients.py`, `faqs_clients.py`) are not.

CI (`.github/workflows/ci.yml`) runs these tests with coverage and
`pyright agents` on every pull request and push to `main`, along with the
frontend Node tests, the knowledge browser build and both Docker builds. To
run the type check locally:

```bash
.venv/Scripts/python -m pyright --pythonpath "$(pwd)/.venv/Scripts/python.exe" agents
```

`tests/agents/test_adk_integration.py` runs a real ADK `LlmAgent` + tool +
`Runner` in SSE mode against a fake streaming model, checking span nesting,
token capture and TTFT without calling Gemini.

---

## Design Decisions

### Intent gate before the search

Without it, any input — including "hello" — went straight to embedding and a Spanner search, and the synthesis agent then tried to answer a greeting from medical facts. `intent_router_agent` classifies each message, but the LLM never controls the flow directly: `retrieval_pipeline`'s `before_agent_callback` (`routing.skip_retrieval_unless_medical`) reads `query_intent` and, for chitchat or off-topic input, returns the router's reply, which makes ADK end the invocation. Everything fails open to a search: unknown intents, a router that never calls `route_query`, and stale state from an earlier CLI turn (cleared by `reset_route`) all count as medical. The cost is one extra short LLM call before each medical search. The `answer` SSE event carries the `intent`, so the UI can say no search was made.

### SequentialAgent over LlmAgent orchestrator

An LlmAgent orchestrator relies on the model reliably following multi-step instructions across tool calls. In practice, models can stop early — for example, skipping `merge_agent` after the parallel expansion. `SequentialAgent` executes each sub-agent in declared order unconditionally, making the pipeline completion deterministic regardless of LLM behavior.

### One model call per decision: ToolAgents and injected context

With `thinking_level=MEDIUM`, every Gemini 4 call spends several seconds thinking before its first token (about 3–10 s per call on Gemini 4 Hydrogen and 10–40 s on Gemini 4 Neon in our measurements). The original design made every step an `LlmAgent`, so a medical question cost 22–30 sequential-ish model calls — most of them only deciding to call a tool whose arguments were fixed, then describing its result. Only four steps need judgment: routing, condition extraction, the sufficiency check and synthesis.

- **Deterministic steps are `ToolAgent`s** (`tool_agent.py`): `initial_retrieval_agent`, `graph_hop_agent`, `similarity_boost_agent`, `merge_agent` and `faqs_agent` run their tools directly. They keep their names, events, tool spans and position in the graph, so the UI animation and telemetry are unchanged.
- **Judgment steps make exactly one call.** The facts or query they judge are injected into the instruction (`prompts.*_instruction()`), and their decision tools set `skip_summarization`, so ADK ends the turn instead of asking the model to summarize the tool result. The synthesis answer streams from the first call.

A medical question answered from the first search now costs 4 model calls (router → checker → synthesis on the critical path, condition extraction in parallel), plus one checker call per extra refinement pass. Server startup also warms the Spanner session, the embedding client and the FAQ condition cache (`server._warm_up`), so the first request does not pay those costs.

### LoopAgent + exit_loop over a single fixed expansion pass

The pipeline originally ran `context_checker_agent` once and `context_expansion_agent` exactly once regardless of the verdict, on the reasoning that a fixed-shape `SequentialAgent` is easiest to reason about and visualize. In practice that meant a query already answerable from the first vector search still paid for a graph-hop + similarity-boost round, and a query that was *still* insufficient after one round of expansion got no second chance.

Wrapping `context_checker_agent` → `context_expansion_agent` → `merge_agent` in a `LoopAgent` fixes both: `context_checker_agent` stops the loop (`escalate=True`, originally via ADK's built-in `exit_loop`, now via `confirm_context_sufficient`) the moment it finds the context SUFFICIENT, so easy queries skip expansion entirely; insufficient queries get re-expanded and re-checked, up to `MAX_REFINEMENT_LOOPS` passes, so the cap bounds worst-case latency/LLM cost (`LoopAgent` stops on `max_iterations` even if the checker never confirms) without re-introducing the early-stopping risk a full LlmAgent orchestrator would have — `LoopAgent`, like `SequentialAgent`, runs its sub-agents unconditionally each pass; only the loop-continuation decision is left to the LLM.

### Staging → merge pattern

`graph_hop_agent` and `similarity_boost_agent` write to separate staging keys (`graph_hop_facts`, `similarity_boost_facts`) rather than directly to `atomic_facts`. This lets both agents run in parallel inside `ParallelAgent` without write conflicts. `merge_agent` performs a single atomic deduplication pass after both finish.

### Graph-hop facts are scored, and both hops and synthesis are capped

Graph traversal reaches neighbors regardless of semantic similarity, and a single hop could return 200+ facts. `GRAPH_HOP_SQL` therefore scores each neighbor fact against the query and keeps the 50 closest, and `all_facts_json` passes the 120 closest accumulated facts to synthesis. Both caps come from a worst-case replay of 15 representative questions (initial search plus three refinement rounds):

| | Before | After |
|---|---|---|
| Facts in context (median / max) | 248 / 480 | 172 / 205 |
| Synthesis prompt, chars (median / max) | 94k / 172k | 56k / 85k |

The 50-fact hop cap left the synthesis input unchanged for every question, so it only removes facts that would never have reached the prompt. Graph-hop facts used to carry a `999.0` sentinel distance, which sorted them last in arbitrary order; with a real distance, about 3 of the checker's 30 closest facts are now graph-hop facts on merit. Each fact still carries `"method": "graph_hop"`, so `synthesis_agent` can treat it as contextually adjacent rather than directly retrieved.

### FAQs branch runs in parallel, not after, the KB answer pipeline

`faqs_pipeline` (condition extraction + Firestore lookup) is nested in `kb_and_faqs` alongside `kb_answer_pipeline`, not appended after `synthesis_agent`. The FAQ lookup is a single embed + a handful of `find_nearest` calls — trivial next to a multi-pass refinement loop — so running it sequentially after the KB branch would only add latency the UI doesn't need to wait on. Running both under one `ParallelAgent` lets FAQ tiles reach the browser while `context_refinement_loop`/`synthesis_agent` are still working, matching the intended UX (FAQ tiles appear immediately if a condition is recognized, the full answer follows once synthesis finishes).

### Case-insensitive condition resolution over teaching the LLM the condition list

`condition_extraction_agent` extracts condition names exactly as they appear in the user's query, in whatever casing the user typed — it is not given the list of valid conditions to choose from, which would mean re-sending a potentially large list on every call and still not guarantee exact-string agreement with Firestore's stored casing. Instead, `faqs_clients.resolve_condition_case` builds a one-time, process-cached `{lowercase: canonical-case}` map from the FAQs collection itself and resolves against that. This also acts as validation: an extracted name that doesn't resolve to any FAQ document (e.g. a hallucinated or misspelled condition) is silently dropped rather than sent to Firestore as a filter that will just return zero documents.

### Lazy client initialization

`_clients()` in `clients.py` defers both the `genai.Client()` and `spanner.Client()` construction until the first tool call. This keeps the module-import side-effects minimal and makes unit testing straightforward — tests that don't call tools never touch the network.

### State key aliases

Short module-level constants (`Q`, `AF`, `ECI`, …) defined in `config.py` replace raw string literals throughout the codebase. A typo in a raw string produces a silent state miss; a typo in a constant name raises a `NameError` at import time.

---

## Extending the Pipeline

### Adding a new tool

1. Implement the function in `tools.py` with `tool_context: ToolContext` as the last parameter.
2. Add it to the relevant agent's `tools=[...]` list in `sub_agents.py`.
3. Update the agent's instruction in `prompts.py` to describe when and how to call it.

### Adding a new agent

1. Write the instruction string in `prompts.py`.
2. Instantiate the `LlmAgent` (or other agent type) in `sub_agents.py`.
3. Insert it at the correct position in `root_agent.sub_agents` in `pipeline.py`.
4. Export it from `__init__.py` if external callers need it.

### Swapping the LLM

Set `AGENT_MODEL` (model name) in `agents/.env`. Every `LlmAgent` definition references the single shared `agent_model` in `sub_agents.build_agents()`, so changing the env var switches the entire pipeline without a code edit.

### Persisting sessions

Replace `InMemorySessionService` in `pipeline.py` with any ADK-compatible persistent session backend. No other code changes are required.
