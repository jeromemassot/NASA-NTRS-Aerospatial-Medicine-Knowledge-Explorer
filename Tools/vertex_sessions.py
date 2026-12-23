"""Persistent, user-bound session store backed by Vertex AI Agent Engine Sessions.

Uses Google ADK's VertexAiSessionService as a managed session backend for both
Abstracts chat (Tools/chatbot.py) and GraphRAG chat (Explorer UI/graphrag_chat.py),
without requiring the agent runtime to be deployed to Agent Engine.

Sessions are scoped by (app_name, user_id, session_id) and tagged with
state["chat_type"] ("abstracts" | "graphrag") so both chat modes share one
Agent Engine resource cleanly without mixing session lists.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import uuid
from datetime import UTC, datetime
from typing import Any

from google.adk.events import Event, EventActions
from google.adk.sessions import VertexAiSessionService
from google.genai import types as genai_types

logger = logging.getLogger(__name__)

DEFAULT_SESSION_TTL = "2592000s"  # 30 days


class _AsyncLoopRunner:
    """Dedicated background event loop for calling async ADK session APIs from sync code."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def run(self, coro: Any) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()


_loop_runner: _AsyncLoopRunner | None = None
_loop_lock = threading.Lock()


def _get_loop_runner() -> _AsyncLoopRunner:
    global _loop_runner
    if _loop_runner is None:
        with _loop_lock:
            if _loop_runner is None:
                _loop_runner = _AsyncLoopRunner()
    return _loop_runner


class VertexSessionStore:
    """SessionStore-compatible adapter over VertexAiSessionService."""

    def __init__(
        self,
        *,
        project: str,
        location: str,
        agent_engine_id: str,
        chat_type: str,
        app_name: str,
        ttl: str | None = None,
    ) -> None:
        self.project = project
        self.location = location
        self.agent_engine_id = agent_engine_id
        self.chat_type = chat_type
        self.app_name = app_name
        self.ttl = ttl if ttl is not None else (os.environ.get("SESSION_TTL", DEFAULT_SESSION_TTL).strip() or None)
        self._service = VertexAiSessionService(
            project=project,
            location=location,
            agent_engine_id=agent_engine_id,
        )

    @property
    def service(self) -> VertexAiSessionService:
        return self._service

    def _run(self, coro: Any) -> Any:
        return _get_loop_runner().run(coro)

    def sessions(self, user_id: str = "local_user") -> list[dict[str, Any]]:
        """Return saved sessions for `user_id` and `self.chat_type`, newest first."""
        resp = self._run(self._service.list_sessions(app_name=self.app_name, user_id=user_id))
        items: list[tuple[float, dict[str, Any]]] = []
        for s in getattr(resp, "sessions", None) or []:
            state = getattr(s, "state", None) or {}
            if state.get("chat_type") != self.chat_type:
                continue
            ts = float(getattr(s, "last_update_time", 0.0) or 0.0)
            updated = datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
            title = str(state.get("title") or "Session")[:200]
            items.append((ts, {"id": s.id, "updated": updated, "title": title}))
        items.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in items]

    def messages(self, session_id: str, user_id: str = "local_user") -> list[dict[str, Any]]:
        """Return conversation messages for `session_id` owned by `user_id`."""
        try:
            session = self._run(
                self._service.get_session(app_name=self.app_name, user_id=user_id, session_id=session_id)
            )
        except Exception as exc:
            logger.debug("Failed to load Vertex session %s: %s", session_id, exc)
            return []
        if session is None:
            return []
        state = getattr(session, "state", None) or {}
        if state.get("chat_type") and state.get("chat_type") != self.chat_type:
            return []
        out: list[dict[str, Any]] = []
        for ev in getattr(session, "events", None) or []:
            author = getattr(ev, "author", "")
            if author not in ("user", "model"):
                continue
            content = getattr(ev, "content", None)
            parts = getattr(content, "parts", None) or []
            text = "".join(getattr(p, "text", "") or "" for p in parts).strip()
            if not text:
                continue
            meta = getattr(ev, "custom_metadata", None) or {}
            sources = meta.get("sources") if isinstance(meta, dict) else []
            if isinstance(sources, str):
                try:
                    sources = json.loads(sources)
                except ValueError:
                    sources = []
            out.append({"role": author, "content": text, "sources": sources or []})
        return out

    def add_turn(
        self,
        session_id: str | None,
        question: str,
        answer: str,
        sources: list[dict[str, Any]],
        title: str | None = None,
        user_id: str = "local_user",
    ) -> str:
        """Persist a user+model turn to Vertex AI Sessions and return the session ID."""
        session = None
        if session_id:
            try:
                session = self._run(
                    self._service.get_session(app_name=self.app_name, user_id=user_id, session_id=session_id)
                )
            except Exception:
                session = None

        invocation_id = uuid.uuid4().hex

        if session is None:
            init_state: dict[str, Any] = {
                "chat_type": self.chat_type,
                "title": (title or question.strip() or "Session")[:200],
            }
            kwargs: dict[str, Any] = {"display_name": init_state["title"]}
            if self.ttl:
                kwargs["ttl"] = self.ttl
            session = self._run(
                self._service.create_session(
                    app_name=self.app_name,
                    user_id=user_id,
                    state=init_state,
                    **kwargs,
                )
            )
        elif title:
            state_event = Event(
                invocation_id=invocation_id,
                author="user",
                actions=EventActions(state_delta={"title": title[:200], "chat_type": self.chat_type}),
            )
            self._run(self._service.append_event(session, state_event))

        user_event = Event(
            invocation_id=invocation_id,
            author="user",
            content=genai_types.Content(role="user", parts=[genai_types.Part(text=question)]),
        )
        model_event = Event(
            invocation_id=invocation_id,
            author="model",
            content=genai_types.Content(role="model", parts=[genai_types.Part(text=answer)]),
            custom_metadata={"sources": sources} if sources else None,
        )
        self._run(self._service.append_event(session, user_event))
        self._run(self._service.append_event(session, model_event))
        return str(session.id)

    def delete(self, session_id: str, user_id: str = "local_user") -> bool:
        """Delete `session_id` owned by `user_id`. Returns True if deleted."""
        try:
            session = self._run(
                self._service.get_session(app_name=self.app_name, user_id=user_id, session_id=session_id)
            )
            if session is None:
                return False
            self._run(
                self._service.delete_session(app_name=self.app_name, user_id=user_id, session_id=session_id)
            )
            return True
        except Exception as exc:
            logger.debug("Failed to delete Vertex session %s: %s", session_id, exc)
            return False
