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
agents/retry.py

Shared exponential-backoff retry configuration for every Gemini API call in
the pipeline — both the ADK agent models in sub_agents.py and the direct
embedding client in clients.py — plus a small logging bridge that surfaces
each retry attempt to the frontend.

Why this is needed: under load, the Gemini API returns 429 RESOURCE_EXHAUSTED.
By default the google-genai SDK does not retry (it uses a "never retry" stop
strategy unless `retry_options` is set), so a single rate-limit response
would otherwise fail the whole pipeline run. Setting RETRY_OPTIONS enables
the SDK's built-in tenacity-based retry with exponential backoff + jitter for
429 and other transient status codes (408/500/502/503/504).

The SDK only logs each retry attempt (via tenacity's before_sleep_log) to the
"google_genai._api_client" logger — it has no public retry-callback hook —
so RetryNoticeHandler taps that logger to relay a short, human-readable
notice onto a per-session queue the SSE stream (server.py) can drain and
forward to the browser, so users understand why a query is taking longer
than usual instead of it looking stuck.

The handler's emit() runs deep inside the google-genai SDK's retry logging,
with no tool_context/session object in scope — so, unlike streaming.py's
channels, the session id can't be passed in as a normal argument. Instead
`run_with_session()` binds it to a contextvar right before the pipeline task
is created; asyncio.create_task() copies the current contextvars.Context, so
the var stays visible through that request's whole async call chain,
including inside the SDK's retry path. CLI usage (retrieval_engine.py) never
sets it, so emit() just drops the notice in that case — no session, nowhere
useful to route it.
"""

import contextvars
import logging
import queue
import re
from typing import Callable, TypeVar

from google.genai import types

from .config import (
    RETRY_ATTEMPTS,
    RETRY_EXP_BASE,
    RETRY_INITIAL_DELAY_SECONDS,
    RETRY_MAX_DELAY_SECONDS,
)

_T = TypeVar("_T")

_current_session_id: "contextvars.ContextVar[str | None]" = contextvars.ContextVar(
    "current_session_id", default=None
)


def run_with_session(session_id: str, fn: Callable[[], _T]) -> _T:
    """
    Run `fn()` with `session_id` bound to the current-session contextvar.

    Call this once, synchronously, right before creating the asyncio task
    that runs the retrieval pipeline for a request — asyncio.create_task()
    copies the current contextvars.Context, so every retry notice logged
    anywhere in that task's call chain (including deep inside the SDK) gets
    routed to this session's queue.

    :param session_id: The ADK session id to bind for the duration of `fn()`.
    :param fn: A zero-argument callable to invoke with the contextvar bound.
    :return: Whatever `fn()` returns.
    """
    token = _current_session_id.set(session_id)
    try:
        return fn()
    finally:
        _current_session_id.reset(token)


def current_session_id() -> str | None:
    """The ADK session id bound by run_with_session() in this context, if any."""
    return _current_session_id.get()

RETRY_OPTIONS = types.HttpRetryOptions(
    attempts=RETRY_ATTEMPTS,
    initial_delay=RETRY_INITIAL_DELAY_SECONDS,
    max_delay=RETRY_MAX_DELAY_SECONDS,
    exp_base=RETRY_EXP_BASE,
)

# Matches tenacity's before_sleep_log message, e.g.:
#   "Retrying <bound method ...> in 2.13 seconds as it raised ClientError: 429 RESOURCE_EXHAUSTED. {...}."
_RETRY_LOG_PATTERN = re.compile(
    r"Retrying .* in ([\d.]+) seconds as it raised (\w+): (.*)"
)

_notice_channels: "dict[str, queue.Queue[str]]" = {}


class _RetryNoticeHandler(logging.Handler):
    """Turns the SDK's retry log records into short, user-facing notices."""

    def emit(self, record: logging.LogRecord) -> None:
        session_id = _current_session_id.get()
        if session_id is None:
            return  # no request in scope (e.g. CLI usage) — nothing to route this to
        match = _RETRY_LOG_PATTERN.match(record.getMessage())
        if not match:
            return
        delay_seconds, error_type, error_detail = match.groups()
        is_rate_limit = "429" in error_detail or "RESOURCE_EXHAUSTED" in error_detail
        reason = (
            "Gemini API rate limit reached (429 RESOURCE_EXHAUSTED)"
            if is_rate_limit
            else f"Transient Gemini API error ({error_type})"
        )
        if session_id not in _notice_channels:
            _notice_channels[session_id] = queue.Queue()
        _notice_channels[session_id].put(
            f"{reason} — retrying automatically in {float(delay_seconds):.1f}s…"
        )


def install_retry_logging() -> None:
    """
    Attach the retry-notice bridge to the google-genai HTTP client logger.

    Idempotent — safe to call on every request, only installs once per process.
    """
    logger = logging.getLogger("google_genai._api_client")
    if any(isinstance(handler, _RetryNoticeHandler) for handler in logger.handlers):
        return
    logger.setLevel(logging.INFO)
    logger.addHandler(_RetryNoticeHandler())


def drain_retry_notices(session_id: str) -> list[str]:
    """
    Non-blockingly retrieve every retry notice queued for one session.

    :param session_id: The ADK session id to drain.
    :return: List of human-readable retry notice strings, in emit order.
    """
    q = _notice_channels.get(session_id)
    if q is None:
        return []
    notices: list[str] = []
    while True:
        try:
            notices.append(q.get_nowait())
        except queue.Empty:
            break
    return notices


def close_retry_session(session_id: str) -> None:
    """
    Drop one session's retry-notice queue once its request is done.

    :param session_id: The ADK session id whose queue should be discarded.
    """
    _notice_channels.pop(session_id, None)
