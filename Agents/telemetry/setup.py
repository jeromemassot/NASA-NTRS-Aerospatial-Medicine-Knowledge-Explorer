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
agents/telemetry/setup.py

One-call wiring of local telemetry: registers a global OpenTelemetry
TracerProvider (which ADK's already-instrumented agents, LLM calls and tools
start emitting spans to), exports finished spans to SQLite, and routes the
app's logs to the same store. Called from server.py's lifespan and from the
retrieval_engine.py CLI.

ADK obtains its tracers at import time through OTel's proxy, so registering
the provider after the agents module is imported still takes effect.
"""

import logging
import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from ..config import (
    TELEMETRY_CAPTURE_CONTENT,
    TELEMETRY_DB_PATH,
    TELEMETRY_ENABLED,
    TELEMETRY_RETENTION_DAYS,
)
from .exporter import SqliteSpanExporter
from .logging_handler import TelemetryLogHandler
from .store import TelemetryStore

SERVICE_NAME = "sch-retrieval-api"
SPAN_EXPORT_DELAY_MS = 500  # how quickly finished spans reach the dashboard

# Loggers routed to the dashboard's Logs tab, with the minimum level kept.
# google_genai._api_client carries the SDK's 429/transient retry notices.
_LOGGER_LEVELS = {
    "Agents": logging.INFO,
    "agents": logging.INFO,
    "google_genai._api_client": logging.INFO,
    "google_adk": logging.WARNING,
}

# ADK's own switch for prompt/response + tool args/results on its spans.
_ADK_CONTENT_ENV = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"

_store: TelemetryStore | None = None
_provider: TracerProvider | None = None
_handlers: list[tuple[logging.Logger, TelemetryLogHandler]] = []


def init_telemetry() -> TelemetryStore | None:
    """
    Enable local telemetry (idempotent).

    :return: The TelemetryStore the dashboard API reads from, or None when
        TELEMETRY_ENABLED is false.
    """
    global _store, _provider
    if not TELEMETRY_ENABLED:
        return None
    if _store is not None:
        return _store

    os.environ[_ADK_CONTENT_ENV] = "true" if TELEMETRY_CAPTURE_CONTENT else "false"

    store = TelemetryStore(TELEMETRY_DB_PATH)
    store.prune(TELEMETRY_RETENTION_DAYS)

    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(
        BatchSpanProcessor(SqliteSpanExporter(store), schedule_delay_millis=SPAN_EXPORT_DELAY_MS)
    )
    trace.set_tracer_provider(provider)

    for name, level in _LOGGER_LEVELS.items():
        target = logging.getLogger(name)
        if target.getEffectiveLevel() > level:
            target.setLevel(level)
        handler = TelemetryLogHandler(store, level=level)
        target.addHandler(handler)
        _handlers.append((target, handler))

    _store, _provider = store, provider
    logging.getLogger(__name__).info(
        "Telemetry enabled: db=%s capture_content=%s retention_days=%s",
        TELEMETRY_DB_PATH, TELEMETRY_CAPTURE_CONTENT, TELEMETRY_RETENTION_DAYS,
    )
    return store


def shutdown_telemetry() -> None:
    """Flush pending spans and close the store (call on process shutdown)."""
    global _store, _provider
    for target, handler in _handlers:
        target.removeHandler(handler)
    _handlers.clear()
    if _provider is not None:
        _provider.shutdown()  # flushes the batch processor, then closes the store
    _store, _provider = None, None


def get_store() -> TelemetryStore | None:
    """The active TelemetryStore, or None if telemetry isn't initialized."""
    return _store
