"""Multi-turn GraphRAG chat adapter using the Google ADK agentic pipeline.

Drives `Agents.pipeline` (`root_agent`: intent_router_agent -> retrieval_pipeline)
with `InMemorySessionService` and persists conversation turns in SQLite via
`Tools/chatbot.py`'s `SessionStore` (`Explorer UI/graphrag_sessions.db`), matching
the simple chatbot's session storage format.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT_DIR / "Tools"
for _p in (ROOT_DIR, TOOLS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from Agents import local_models as agents_local_models  # noqa: E402
from Agents.config import AGENT_MODEL, APP_NAME, LOCAL_MODEL_PREFIX, TELEMETRY_CAPTURE_CONTENT  # noqa: E402
from Agents.helpers import answer_text  # noqa: E402
from Agents.pipeline import _TELEMETRY_PLUGIN, _build_root_agent, root_agent  # noqa: E402
from Agents.retry import run_with_session  # noqa: E402
from Agents.routing import RETRIEVAL_PIPELINE_NAME  # noqa: E402
from Agents.streaming import drain_agent_events, drain_elements, drain_faqs  # noqa: E402
from Agents.sub_agents import build_agents  # noqa: E402
from Agents.telemetry.attributes import (  # noqa: E402
    ANSWER_TTFT_MS,
    RUN_ANSWER_CHARS,
    RUN_MODEL,
    RUN_QUERY,
    RUN_SESSION_ID,
    RUN_SPAN_NAME,
)
from google.adk.agents.run_config import RunConfig, StreamingMode  # noqa: E402
from google.adk.apps import App  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types as genai_types  # noqa: E402
from opentelemetry import trace  # noqa: E402
from opentelemetry.trace import StatusCode  # noqa: E402

import settings  # noqa: E402
from chatbot import HISTORY_MESSAGES, SessionStore  # noqa: E402

logger = logging.getLogger("Agents.graphrag_chat")
tracer = trace.get_tracer(__name__)
STREAMING_RUN_CONFIG = RunConfig(streaming_mode=StreamingMode.SSE)

GRAPHRAG_DB_PATH = Path(__file__).resolve().parent / "graphrag_sessions.db"
ANSWER_AGENTS = frozenset({"synthesis_agent", RETRIEVAL_PIPELINE_NAME})


def _format_turn_message(history: list[dict[str, Any]], question: str) -> str:
    """Include recent conversation turns so stateless pipeline agents handle follow-ups."""
    if not history:
        return question
    recent = history[-HISTORY_MESSAGES:]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    if not lines:
        return question
    return (
        "Conversation so far:\n"
        + "\n".join(lines)
        + f"\n\nLatest user message:\n{question}"
    )


def _merge_elements_into_sources(
    elements: Sequence[Mapping[str, Any]],
    sources_by_id: dict[str, dict[str, Any]],
) -> None:
    """Record unique documents and their retrieved atomic facts for persistence."""
    for group in elements:
        doc = group.get("document") or {}
        fact = group.get("atomic_fact") or {}
        method = group.get("retrieval_method") or "vector_search"
        doc_id = doc.get("id")
        if not doc_id:
            continue
        entry = sources_by_id.setdefault(
            doc_id,
            {"id": doc_id, "title": doc.get("title") or doc_id, "facts": []},
        )
        fact_id = fact.get("id")
        if fact_id and not any(f["id"] == fact_id for f in entry["facts"]):
            entry["facts"].append({
                "id": fact_id,
                "text": fact.get("text") or "",
                "method": method,
            })


def _resolve_model(force_gemini: bool | None = None) -> str:
    """Return the effective ADK model: local endpoint if configured and not forced to Gemini."""
    use_gemini = settings.force_gemini() if force_gemini is None else force_gemini
    local_url = settings.get_optional(settings.LOCAL_MODEL_URL)
    local_name = settings.get_optional(settings.LOCAL_MODEL_NAME)
    if local_url and local_name and not use_gemini:
        base = local_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        agents_local_models.LMSTUDIO_BASE_URL = base
        agents_local_models.LMSTUDIO_API_KEY = settings.get_optional(settings.LOCAL_MODEL_API_KEY)
        return f"{LOCAL_MODEL_PREFIX}{local_name}"
    return AGENT_MODEL


class GraphRAGChat:
    """Multi-turn ADK GraphRAG chatbot backed by SQLite SessionStore."""

    def __init__(self, db_path: Path = GRAPHRAG_DB_PATH) -> None:
        self.store = SessionStore(db_path)
        self._session_service = InMemorySessionService()
        self._active_model = AGENT_MODEL
        self._app = App(name=APP_NAME, root_agent=root_agent, plugins=[_TELEMETRY_PLUGIN])
        self._runner = Runner(app=self._app, session_service=self._session_service)
        self._adk_sessions: set[str] = set()
        self._lock = threading.Lock()

    def _ensure_runner(self, model: str) -> None:
        if model == self._active_model:
            return
        agent = root_agent if model == AGENT_MODEL else _build_root_agent(build_agents(model))[0]
        self._app = App(name=APP_NAME, root_agent=agent, plugins=[_TELEMETRY_PLUGIN])
        self._runner = Runner(app=self._app, session_service=self._session_service)
        self._active_model = model

    async def _ensure_adk_session(self, session_id: str) -> None:
        if session_id in self._adk_sessions:
            return
        await self._session_service.create_session(
            app_name=APP_NAME,
            user_id="explorer_user",
            session_id=session_id,
        )
        self._adk_sessions.add(session_id)

    async def _run_turn(
        self,
        session_id: str,
        prompt_text: str,
        emit: Any,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        with self._lock:
            await self._ensure_adk_session(session_id)

        start_ns = time.perf_counter_ns()
        active_model = getattr(self, "_active_model", AGENT_MODEL)
        run_span = tracer.start_span(
            RUN_SPAN_NAME,
            attributes={
                RUN_MODEL: active_model,
                RUN_SESSION_ID: session_id,
            },
        )
        question = getattr(self, "_current_question", "")
        if TELEMETRY_CAPTURE_CONTENT and question:
            run_span.set_attribute(RUN_QUERY, question)
        if run_span.is_recording():
            emit({"trace": format(run_span.get_span_context().trace_id, "032x")})

        message = genai_types.Content(
            role="user",
            parts=[genai_types.Part(text=prompt_text)],
        )
        answer = ""
        answer_started = False
        sources_by_id: dict[str, dict[str, Any]] = {}
        faqs: list[dict[str, Any]] = []
        seen_faq_ids: set[str] = set()

        def _collect_faqs(items: Sequence[Mapping[str, Any]]) -> None:
            for item in items:
                fid = item.get("id")
                if fid and fid not in seen_faq_ids:
                    seen_faq_ids.add(fid)
                    faqs.append(dict(item))

        try:
            with trace.use_span(run_span, end_on_exit=False):
                logger.info("GraphRAG request started: model=%s session=%s", active_model, session_id)
                async for event in self._runner.run_async(
                    user_id="explorer_user",
                    session_id=session_id,
                    new_message=message,
                    run_config=STREAMING_RUN_CONFIG,
                ):
                    # Drain any streamed graph elements from tools.py
                    new_elements = drain_elements(session_id)
                    if new_elements:
                        _merge_elements_into_sources(new_elements, sources_by_id)
                        emit({"elements": new_elements, "sources": list(sources_by_id.values())})

                    new_faqs = drain_faqs(session_id)
                    if new_faqs:
                        _collect_faqs(new_faqs)
                        if sources_by_id:
                            emit({"faqs": list(faqs)})

                    drain_agent_events(session_id)

                    author = event.author or ""
                    if author in ANSWER_AGENTS and not answer_started and answer_text(event.content):
                        answer_started = True
                        run_span.set_attribute(ANSWER_TTFT_MS, (time.perf_counter_ns() - start_ns) / 1e6)

                    if author == "initial_retrieval_agent":
                        emit({"status": "Searching Spanner Graph…"})
                    elif author in ("graph_hop_agent", "similarity_boost_agent"):
                        emit({"status": "Expanding via MedicalKnowledgeGraph…"})
                    elif author == "synthesis_agent" and not event.is_final_response():
                        emit({"status": "Synthesizing answer…"})

                    if event.partial:
                        continue

                    if event.is_final_response() and author in ANSWER_AGENTS:
                        text = answer_text(event.content)
                        if text:
                            answer = text

                # Final drain in case elements or FAQs were queued on the last event
                tail_elements = drain_elements(session_id)
                if tail_elements:
                    _merge_elements_into_sources(tail_elements, sources_by_id)
                    emit({"elements": tail_elements, "sources": list(sources_by_id.values())})

                tail_faqs = drain_faqs(session_id)
                if tail_faqs:
                    _collect_faqs(tail_faqs)

                if sources_by_id and faqs:
                    emit({"faqs": list(faqs)})
                else:
                    faqs = []

                run_span.set_attribute(RUN_ANSWER_CHARS, len(answer))
                run_span.set_status(StatusCode.OK)
                logger.info(
                    "GraphRAG request completed in %.0f ms (%d-char answer)",
                    (time.perf_counter_ns() - start_ns) / 1e6,
                    len(answer),
                )
        except Exception as exc:
            run_span.set_status(StatusCode.ERROR, str(exc))
            run_span.record_exception(exc)
            with trace.use_span(run_span, end_on_exit=False):
                logger.error("GraphRAG request failed: %s", exc, exc_info=True)
            raise
        finally:
            run_span.end()

        return answer, list(sources_by_id.values()), faqs

    def ask(
        self,
        session_id: str | None,
        question: str,
        *,
        force_gemini: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Run one multi-turn GraphRAG query and yield NDJSON-ready event dicts."""
        sid = session_id or uuid.uuid4().hex
        self._ensure_runner(_resolve_model(force_gemini))
        history = self.store.messages(sid) if session_id else []
        prompt_text = _format_turn_message(history, question)

        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        result_holder: dict[str, Any] = {}
        self._current_question = question

        def _worker() -> None:
            try:
                answer, sources, faqs = run_with_session(
                    sid,
                    lambda: asyncio.run(self._run_turn(sid, prompt_text, q.put)),
                )
                result_holder["answer"] = answer
                result_holder["sources"] = sources
                result_holder["faqs"] = faqs
            except Exception as exc:
                result_holder["error"] = exc
            finally:
                q.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        yield {"session": sid, "status": "Routing query…"}

        trace_id: str | None = None
        while True:
            item = q.get()
            if item is None:
                break
            if "trace" in item:
                trace_id = item["trace"]
            yield item

        thread.join()
        if "error" in result_holder:
            raise result_holder["error"]

        answer = (result_holder.get("answer") or "").strip()
        sources = result_holder.get("sources") or []
        faqs = result_holder.get("faqs") or []
        if not answer:
            answer = "I could not generate an answer from the knowledge base."

        title = question.strip()[:80] if not history else None
        self.store.add_turn(sid, question, answer, sources, title=title)
        payload: dict[str, Any] = {"text": answer, "sources": sources, "session": sid}
        if trace_id:
            payload["trace"] = trace_id
        if sources and faqs:
            payload["faqs"] = faqs
        yield payload
