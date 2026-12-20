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
agents/server.py

FastAPI backend that exposes the multi-agent retrieval pipeline as an API
over Server-Sent Events (SSE). This is the backend-only half of a two-service
split: the frontend (agents/static/ has moved to the top-level frontend/
directory) is a separate deployable unit that talks to this API cross-origin.

  GET /api/ask?query=...&model=...
      `model` is an optional per-request override of config.AGENT_MODEL
      (see build_pipeline()) — the frontend's model selector sets it from
      GET /api/config's defaults. The agents always call Gemini through the
      Vertex AI "us" endpoint (config.AGENT_LOCATION). Streams four kinds of events while the pipeline runs:
        - "elements" — a {retrieval_method, document, atomic_fact}
                       group the moment a retrieval tool discovers it, each
                       of document/atomic_fact being a
                       {id, kind, title, text} GraphElement carrying the display
                       text (document abstract / fact text) needed to
                       render and inspect the node without further queries
                       (relayed from the streaming.py channel)
        - "agent"    — a {agent, status, tool, iteration, max_iterations}
                       lifecycle event ("active", "tool", "done") emitted as
                       the runner moves through initial_retrieval_agent, the
                       context_refinement_loop (context_checker_agent,
                       graph_hop_agent, similarity_boost_agent, merge_agent —
                       repeated until sufficient or max_iterations is hit)
                       and synthesis_agent — lets the UI animate the
                       agentic pipeline, including refinement loop passes,
                       as it runs
        - "faqs"     — a {id, condition, question, answer, distance} FAQ
                       match the moment faqs_agent's Firestore lookup finds
                       it, for the UI to render as a tile; typically arrives
                       well before "answer" since the FAQs branch runs in
                       parallel with, and is much shorter than, the main
                       refinement+synthesis branch
        - "trace"    — {trace_id} of this request's telemetry trace, sent
                       first when telemetry is enabled, so the UI can link
                       to it in frontend/telemetry.html
        - "answer"   — the final synthesized answer text, once available
        - "done"     — sent last, signals the browser to close the stream
      Refused with 429 (and Retry-After) once the client's per-IP question
      budget is spent — see rate_limit.py.

  GET /api/ask/limit
      {retry_after_seconds} for the calling client, without spending a
      question: how the demo UI tells a rate limit from a lost connection,
      since EventSource can't read the 429 status.

  GET /api/config
      Returns {default_model, suggested_models} — what the frontend's model
      selector pre-fills itself with.

  GET /api/telemetry/...
      Traces, logs and metrics for the frontend's telemetry dashboard — see
      telemetry/api.py. Only mounted when TELEMETRY_ENABLED and
      TELEMETRY_API_ENABLED (off by default on Cloud Run).

  WS /ws/live
      ADC-authenticated relay to the Vertex AI Gemini Live API for the
      voice assistant (frontend/avatar/), bounded in concurrent sessions and
      duration — see live_proxy.py.

  GET /healthz
      Liveness/readiness probe target for Cloud Run — returns {"status": "ok"}.

Run locally with:
    uvicorn agents.server:app --reload --port 8001

In the container (see agents/Dockerfile), Cloud Run injects $PORT:
    uvicorn agents.server:app --host 0.0.0.0 --port ${PORT:-8080}

Each request gets its own ADK session id, and streaming.py/retry.py's
channels are keyed by that session id — so concurrent requests (two browser
tabs locally, or concurrent requests to one Cloud Run instance) no longer
cross-talk. See streaming.py's module docstring for the full rationale.
"""

import asyncio
import json
import logging
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types as genai_types
from google.genai.errors import ClientError
from opentelemetry import trace
from opentelemetry.trace import Span, StatusCode

from .config import (
    AGENT_MODEL,
    ALLOWED_ORIGINS,
    APP_NAME,
    ASK_RATE_LIMIT,
    ASK_RATE_LIMIT_WINDOW_SECONDS,
    LOCAL_MODEL_PREFIX,
    MAX_QUERY_CHARS,
    MAX_REFINEMENT_LOOPS,
    QI,
    RATE_LIMIT_PROXY_HOPS,
    SUGGESTED_AGENT_MODELS,
    TELEMETRY_API_ENABLED,
    TELEMETRY_CAPTURE_CONTENT,
    TELEMETRY_ENABLED,
    running_on_cloud_run,
)
from .clients import _clients, embed
from .faqs_clients import resolve_condition_case
from .helpers import answer_text
from .live_proxy import router as live_proxy_router
from .local_models import fetch_local_models, is_local_model
from .pipeline import build_pipeline
from .rate_limit import TokenBucketLimiter, client_ip, retry_after_header
from .retry import close_retry_session, drain_retry_notices, run_with_session
from .routing import INTENT_MEDICAL, RETRIEVAL_PIPELINE_NAME
from .streaming import (
    close_session,
    drain_agent_events,
    drain_elements,
    drain_faqs,
    publish_agent_event,
)
from .sub_agents import synthesis_agent
from .telemetry import init_telemetry, shutdown_telemetry
from .telemetry.api import router as telemetry_router
from .telemetry.attributes import (
    ANSWER_TTFT_MS,
    RUN_ANSWER_CHARS,
    RUN_MODEL,
    RUN_QUERY,
    RUN_SESSION_ID,
    RUN_SPAN_NAME,
)

# How often streamed graph elements / agent / FAQ / retry events are flushed to the browser.
ELEMENT_POLL_INTERVAL_SECONDS = 0.1

# Shown to the user for any error other than an exhausted Gemini retry; the
# real cause is recorded on the request's telemetry span and in the log.
UNEXPECTED_FAILURE_MESSAGE = "The assistant hit an unexpected error. Please try again."

logger = logging.getLogger(__name__)

# Sub-agents that run inside context_refinement_loop — re-invoked on every
# loop pass, as opposed to initial_retrieval_agent/synthesis_agent which run once.
LOOP_AGENTS = {"context_checker_agent", "graph_hop_agent", "similarity_boost_agent", "merge_agent"}

# Authors whose final text is the answer: synthesis_agent after a search, or
# retrieval_pipeline's gate when the router found no medical question and the
# search was skipped (see routing.py).
ANSWER_AGENTS = {synthesis_agent.name, RETRIEVAL_PIPELINE_NAME}

# Stream Gemini responses (SSE) so the telemetry plugin can measure each LLM
# call's real Time to First Token. Partial events are filtered out of the
# agent lifecycle in _run_pipeline().
STREAMING_RUN_CONFIG = RunConfig(streaming_mode=StreamingMode.SSE)

tracer = trace.get_tracer(__name__)

# Per-client-IP question budget for /api/ask (see rate_limit.py).
ask_limiter = TokenBucketLimiter(ASK_RATE_LIMIT, ASK_RATE_LIMIT_WINDOW_SECONDS)


def _warm_up() -> None:
    """
    Pay the one-time costs of the first request at startup instead: Spanner
    session + gRPC channel, embedding-client TLS/auth, and the FAQ
    condition-name cache (streams every FAQ document's condition once, which
    took ~13 s on a cold process).
    """
    _, db = _clients()
    with db.snapshot() as snapshot:
        list(snapshot.execute_sql("SELECT 1"))
    embed("warm up")
    resolve_condition_case("")


async def _warm_up_in_background() -> None:
    started = time.perf_counter()
    try:
        await asyncio.to_thread(_warm_up)
        logger.info("Warm-up completed in %.1f s", time.perf_counter() - started)
    except Exception as error:  # a failed warm-up only means the first request pays these costs
        logger.warning("Warm-up failed (the first request will initialize lazily): %s", error)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Enable local telemetry and warm up cloud clients for the process lifetime."""
    init_telemetry()
    warm_up_task = asyncio.create_task(_warm_up_in_background())  # doesn't delay startup
    yield
    warm_up_task.cancel()
    shutdown_telemetry()


app = FastAPI(title="NASA Spatial Medicine Knowledge Base — Live Retrieval API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
def mount_telemetry_api(target: FastAPI) -> None:
    """
    Mount the dashboard's /api/telemetry/* routes when telemetry is collected
    and the API is enabled. The routes are unauthenticated, so they are off by
    default on Cloud Run (config.telemetry_api_enabled()).

    :param target: The FastAPI app to mount the router on.
    """
    if TELEMETRY_ENABLED and TELEMETRY_API_ENABLED:
        target.include_router(telemetry_router)


app.include_router(live_proxy_router)
mount_telemetry_api(app)


@app.get("/healthz")
async def healthz() -> dict:
    """
    Liveness/readiness probe target.

    :return: {"status": "ok"} — presence of a 200 response is all Cloud Run checks.
    """
    return {"status": "ok"}


@app.get("/api/config")
async def get_config() -> dict:
    """
    Defaults and options for the frontend's model selector.

    :return: {"default_model", "suggested_models", "model_labels"} — the
        frontend pre-fills the selector with the default, offers
        `suggested_models` (model ids) as choices and shows each by its
        `model_labels` display name. `/api/ask` accepts any model name, so
        this is a convenience shortlist, not an allowlist. Models served by
        the local LM Studio endpoint (if it is running) are appended as
        "lmstudio/<id>", labelled with the name the endpoint reports.
    """
    models = [*SUGGESTED_AGENT_MODELS, *await fetch_local_models()]
    return {
        "default_model": AGENT_MODEL,
        "suggested_models": [model_id for model_id, _ in models],
        "model_labels": dict(models),
    }


def _sse_event(event: str, payload: Mapping[str, Any]) -> str:
    """
    Format a payload as a Server-Sent Events frame.

    :param event: SSE event name (e.g. "node", "answer", "done").
    :param payload: JSON-serializable mapping (dict or TypedDict) to send as the event data.
    :return: A complete "event: ...\\ndata: ...\\n\\n" SSE frame.
    """
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _drain_frames(session_id: str) -> list[str]:
    """
    Collect one session's pending stream events as SSE frames.

    :param session_id: The ADK session id whose channels to drain.
    :return: "elements", "agent", "faqs" then "retry" frames, each group in
        publish order; empty if nothing is pending.
    """
    return [
        *(_sse_event("elements", group) for group in drain_elements(session_id)),
        *(_sse_event("agent", event) for event in drain_agent_events(session_id)),
        *(_sse_event("faqs", faq) for faq in drain_faqs(session_id)),
        *(_sse_event("retry", {"message": notice}) for notice in drain_retry_notices(session_id)),
    ]


def _log_in_span(span: Span, level: int, message: str, *args: object, exc_info: bool = False) -> None:
    """Log with `span` current, so the telemetry log handler correlates the record to its trace."""
    with trace.use_span(span, end_on_exit=False):
        logger.log(level, message, *args, exc_info=exc_info)


async def _run_pipeline(runner, session_id: str, query: str, run_span: Span, start_ns: int) -> tuple[str, str]:
    """
    Run the pipeline for one query and return the answer and the routed intent.

    Publishes an "agent" lifecycle event for every sub-agent turn: "active"
    the first event of a new turn (re-fires on each context_refinement_loop
    pass, since a loop agent re-runs the same sub-agents), "tool" each time
    it calls a tool, and "done" on its final (non-tool) response — so the UI
    can animate the pipeline, including refinement loop passes, as it runs.

    Runs with Gemini streaming (STREAMING_RUN_CONFIG): partial chunk events
    may mark an agent active, but tool/done events only come from complete
    (non-partial) events — a streamed function call also reappears in the
    aggregated final event, and would otherwise be reported twice.

    :param runner: The ADK Runner for this request, from build_pipeline().
    :param session_id: This request's ADK session id — scopes every published
        agent event to the streaming channel this request's SSE loop drains.
    :param query: The user's natural language question.
    :param run_span: This request's "api.ask" telemetry span — receives the
        answer's Time to First Token.
    :param start_ns: time.perf_counter_ns() at request start.
    :return: (answer, intent). answer is synthesis_agent's text, the router's
        direct reply when the search was skipped, or "" if neither was
        produced; intent is "medical", "chitchat" or "off_topic".
    """
    message = genai_types.Content(role="user", parts=[genai_types.Part(text=query)])

    active_agents: set[str] = set()
    loop_pass = 0  # current context_refinement_loop pass; bumped on each context_checker_agent turn
    answer = ""
    intent = INTENT_MEDICAL

    answer_started = False

    async for event in runner.run_async(
        user_id="ui_user", session_id=session_id, new_message=message, run_config=STREAMING_RUN_CONFIG
    ):
        agent = event.author
        if not agent or agent == "user":
            continue

        if event.actions and QI in event.actions.state_delta:
            intent = event.actions.state_delta[QI]

        if agent in ANSWER_AGENTS and not answer_started and answer_text(event.content):
            answer_started = True
            run_span.set_attribute(ANSWER_TTFT_MS, (time.perf_counter_ns() - start_ns) / 1e6)

        in_loop = agent in LOOP_AGENTS
        if agent not in active_agents:
            if agent == "context_checker_agent":
                loop_pass += 1
            active_agents.add(agent)
            publish_agent_event(session_id, {
                "agent": agent, "status": "active", "tool": "",
                "iteration": loop_pass if in_loop else 0,
                "max_iterations": MAX_REFINEMENT_LOOPS if in_loop else 0,
            })

        if event.partial:
            continue

        for call in event.get_function_calls():
            publish_agent_event(session_id, {
                "agent": agent, "status": "tool", "tool": call.name or "",
                "iteration": loop_pass if in_loop else 0,
                "max_iterations": MAX_REFINEMENT_LOOPS if in_loop else 0,
            })

        if event.is_final_response():
            active_agents.discard(agent)
            publish_agent_event(session_id, {
                "agent": agent, "status": "done", "tool": "",
                "iteration": loop_pass if in_loop else 0,
                "max_iterations": MAX_REFINEMENT_LOOPS if in_loop else 0,
            })
            if agent in ANSWER_AGENTS:
                answer = answer_text(event.content)

    return answer, intent


async def _stream_retrieval(query: str, model: str | None):
    """
    Async generator that drives one retrieval query and yields SSE frames:
    "elements" frames as graph element groups stream in, "retry" frames
    whenever the Gemini API returns a transient/429 error and the client is
    backing off before another attempt, then a final "answer" frame (or
    "error" if the pipeline could not recover) and a "done" frame.

    Each call gets its own ADK session id (from build_pipeline()) and uses it
    to scope every streaming.py/retry.py channel it drains — so two overlapping
    calls (concurrent requests) never see each other's events.

    Also opens this request's root telemetry span ("api.ask"): every ADK
    span (agents, LLM calls, tools) and log record emitted by the pipeline
    task nests under it, so one request = one trace_id.

    :param query: The user's natural language question.
    :param model: Gemini model override for this request, or None for config.AGENT_MODEL.
    """
    start_ns = time.perf_counter_ns()
    runner, _, session_id = await build_pipeline(
        app_name=APP_NAME, user_id="ui_user", model=model
    )

    # Started but deliberately not made current here: this is an async
    # generator, and a context attached across `yield`s would leak into the
    # caller. Instead it's made current only while creating the pipeline task
    # (below), which copies the context.
    run_span = tracer.start_span(RUN_SPAN_NAME, attributes={
        RUN_MODEL: model or AGENT_MODEL,
        RUN_SESSION_ID: session_id,
    })
    if TELEMETRY_CAPTURE_CONTENT:
        run_span.set_attribute(RUN_QUERY, query)
    _log_in_span(run_span, logging.INFO, "Request started: model=%s session=%s", model or AGENT_MODEL, session_id)

    # Binds session_id to retry.py's contextvar before the task is created —
    # asyncio.create_task() copies the current context, so every retry notice
    # logged anywhere inside the task (including deep in the SDK) routes here.
    with trace.use_span(run_span, end_on_exit=False):
        pipeline_task = run_with_session(
            session_id,
            lambda: asyncio.create_task(_run_pipeline(runner, session_id, query, run_span, start_ns)),
        )

    try:
        if run_span.is_recording():
            yield _sse_event("trace", {"trace_id": format(run_span.get_span_context().trace_id, "032x")})

        while not pipeline_task.done():
            for frame in _drain_frames(session_id):
                yield frame
            # Returns early the moment the pipeline finishes, so the answer is
            # never held back by the remainder of a polling interval.
            await asyncio.wait({pipeline_task}, timeout=ELEMENT_POLL_INTERVAL_SECONDS)

        for frame in _drain_frames(session_id):
            yield frame

        try:
            answer, intent = await pipeline_task
        except ClientError as error:
            # All retry attempts (see agents/retry.py) were exhausted.
            message = (
                "The Gemini API is still rate-limited (429 RESOURCE_EXHAUSTED) after "
                "several automatic retries. Please wait a moment and try again."
                if error.code == 429
                else f"The retrieval pipeline failed after retrying: {error}"
            )
            run_span.set_status(StatusCode.ERROR, str(error))
            run_span.record_exception(error)
            _log_in_span(run_span, logging.ERROR, "Request failed after retries: %s", error)
            # Named "failure" (not "error") — EventSource reserves the "error" event
            # name for connection-level failures, so a same-named SSE event would
            # collide with that on the browser side.
            yield _sse_event("failure", {"message": message})
            yield _sse_event("done", {})
            return

        run_span.set_attribute(RUN_ANSWER_CHARS, len(answer))
        run_span.set_status(StatusCode.OK)
        _log_in_span(
            run_span, logging.INFO, "Request completed in %.0f ms (%d-char answer, intent=%s)",
            (time.perf_counter_ns() - start_ns) / 1e6, len(answer), intent,
        )
        yield _sse_event("answer", {"text": answer, "intent": intent})
        yield _sse_event("done", {})
    except Exception as error:
        # Anything else — a Spanner/Firestore error, a local (LM Studio) model
        # failure, a bug in a tool. The details go to the span and the log
        # only: the browser gets a generic message, since exception text can
        # carry SQL, hostnames or instance ids. asyncio.CancelledError (client
        # disconnect) is a BaseException, so it never lands here.
        run_span.set_status(StatusCode.ERROR, str(error))
        run_span.record_exception(error)
        _log_in_span(run_span, logging.ERROR, "Request failed: %s", error, exc_info=True)
        yield _sse_event("failure", {"message": UNEXPECTED_FAILURE_MESSAGE})
        yield _sse_event("done", {})
    finally:
        # Reached early when the client disconnects (Starlette closes this
        # generator): stop the pipeline so it doesn't keep spending model and
        # database calls for nobody — and cancel before closing the channels,
        # so a still-running task can't re-create a closed session's queues.
        if not pipeline_task.done():
            pipeline_task.cancel()
        run_span.end()
        close_session(session_id)
        close_retry_session(session_id)


_ASK_SSE_EXAMPLE = """\
event: trace
data: {"trace_id": "4bf92f3577b34da6a3ce929d0e0e4736"}

event: agent
data: {"agent": "initial_retrieval_agent", "status": "active", "tool": "", "iteration": 0, "max_iterations": 0}

event: elements
data: {"retrieval_method": "vector_search", "document": {"id": "...", "kind": "document", "title": "Spaceflight Osteopenia", "text": "..."}, "atomic_fact": {"id": "...", "kind": "atomic_fact", "title": "", "text": "..."}}

event: faqs
data: {"id": "...", "condition": "Bone Loss", "question": "...", "answer": "...", "distance": 0.12}

event: retry
data: {"message": "Gemini API rate limit reached (429 RESOURCE_EXHAUSTED) — retrying automatically in 2.1s…"}

event: answer
data: {"text": "Microgravity-induced bone loss occurs due to ... (Source: Spaceflight Osteopenia)", "intent": "medical"}

event: failure
data: {"message": "The Gemini API is still rate-limited (429 RESOURCE_EXHAUSTED) after several automatic retries. Please wait a moment and try again."}

event: done
data: {}
"""


@app.get(
    "/api/ask",
    summary="Ask a question and stream the retrieval pipeline",
    description=(
        "Runs the multi-agent retrieval pipeline for one natural-language question "
        "and streams its progress as Server-Sent Events (one query per connection; "
        "close the connection/EventSource to cancel). Consume with the browser "
        "`EventSource` API, or any SSE client library for a non-browser project "
        "(e.g. Python `httpx-sse` / `sseclient-py`, Node `eventsource`). Optional "
        "`model` query param overrides the Gemini model for this request only — "
        "see GET /api/config for the default and suggested values. Gemini is "
        "always called through the Vertex AI `us` endpoint.\n\n"
        "Event types, in the order they can appear (`trace` comes first when telemetry "
        "is enabled; `elements`/`agent`/`faqs`/`retry` "
        "interleave freely while the pipeline runs; exactly one of `answer` or "
        "`failure` is sent, always followed by `done`):\n\n"
        "- `trace` — `{trace_id}` of this request's telemetry trace "
        "(see `GET /api/telemetry/runs/{trace_id}`).\n"
        "- `elements` — `{retrieval_method, document, atomic_fact}`, each of "
        "document/atomic_fact a `{id, kind, title, text}` graph node, the "
        "moment a retrieval tool discovers it.\n"
        "- `agent` — `{agent, status, tool, iteration, max_iterations}` sub-agent "
        "lifecycle event (`status` is `active` | `tool` | `done`).\n"
        "- `faqs` — `{id, condition, question, answer, distance}`, one matched FAQ pair.\n"
        "- `retry` — `{message}`, sent while backing off from a transient Gemini API error.\n"
        "- `answer` — `{text, intent}`, the final answer (Markdown). `intent` is "
        "`medical` when the knowledge base was searched, or `chitchat` / `off_topic` "
        "when the message was not a health question: `text` is then a short direct "
        "reply and no `elements`/`faqs` events are sent.\n"
        "- `failure` — `{message}`, sent instead of `answer` if all Gemini retries were exhausted or the pipeline raised any other error (generic message; details stay in the server log/trace).\n"
        "- `done` — `{}`, always the last event; signals the client to close the stream.\n\n"
        "Example raw stream:\n\n```\n" + _ASK_SSE_EXAMPLE + "```"
    ),
    responses={
        200: {
            "description": "SSE stream — see the event catalog above.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
        400: {"description": "A local (`lmstudio/...`) model was requested on Cloud Run."},
        422: {"description": f"`query` is missing, blank, or longer than {MAX_QUERY_CHARS} characters."},
        429: {
            "description": (
                f"This client asked more than {ASK_RATE_LIMIT} questions in "
                f"{ASK_RATE_LIMIT_WINDOW_SECONDS:g} s. `Retry-After` gives the wait in seconds; "
                "`GET /api/ask/limit` reports it too, for `EventSource` clients that cannot read the status."
            ),
        },
    },
)
async def ask(
    request: Request,
    query: Annotated[str, Query(min_length=1, max_length=MAX_QUERY_CHARS)],
    model: str | None = None,
) -> StreamingResponse:
    """
    Stream the retrieval + synthesis pipeline for one query as Server-Sent Events.

    :param query: The user's natural language question, passed as a query
        string parameter: 1 to MAX_QUERY_CHARS characters, not only whitespace.
    :param model: Optional Gemini model override for this request (defaults to
        config.AGENT_MODEL). See GET /api/config for a suggested shortlist —
        any Vertex AI Gemini model name is accepted; an invalid one surfaces
        as a "failure" SSE event once the pipeline's first LLM call runs.
        Local "lmstudio/..." models are refused on Cloud Run, where the
        LM Studio endpoint (a localhost URL) cannot exist.
    :return: A text/event-stream StreamingResponse — see the route's OpenAPI
        description (or GET /openapi.json) for the full event catalog.
    :raises HTTPException: 422 for a blank query, 400 for a local model on
        Cloud Run, 429 (with Retry-After) when the client's question budget
        is spent. Rejected requests do not spend the budget.
    """
    if not query.strip():
        raise HTTPException(status_code=422, detail="query must contain a question, not only whitespace.")
    if model and is_local_model(model) and running_on_cloud_run():
        raise HTTPException(
            status_code=400,
            detail=f"Local models ({LOCAL_MODEL_PREFIX}...) are only available when the backend runs locally.",
        )
    wait = ask_limiter.acquire(client_ip(request, RATE_LIMIT_PROXY_HOPS))
    if wait:
        raise HTTPException(
            status_code=429,
            detail="Too many questions in a short time. Please wait before asking again.",
            headers={"Retry-After": retry_after_header(wait)},
        )
    return StreamingResponse(_stream_retrieval(query, model), media_type="text/event-stream")


@app.get("/api/ask/limit", summary="Seconds until this client may ask again")
async def ask_limit(request: Request) -> dict:
    """
    Report this client's /api/ask rate-limit wait without spending a question.

    A browser EventSource cannot read a 429 status, so the demo UI calls this
    when a stream fails before opening, to tell a rate limit from a lost
    connection.

    :return: {"retry_after_seconds": int} — 0 when a question would be accepted now.
    """
    wait = ask_limiter.retry_after(client_ip(request, RATE_LIMIT_PROXY_HOPS))
    return {"retry_after_seconds": int(retry_after_header(wait)) if wait else 0}
