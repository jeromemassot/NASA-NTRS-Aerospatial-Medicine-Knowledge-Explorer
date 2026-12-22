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

import json
import logging
import os
import sys

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from ..config import (
    PROJECT_ID,
    TELEMETRY_CAPTURE_CONTENT,
    TELEMETRY_DB_PATH,
    TELEMETRY_ENABLED,
    TELEMETRY_RETENTION_DAYS,
    running_on_cloud_run,
)
from .exporter import SqliteSpanExporter
from .logging_handler import TelemetryLogHandler
from .store import TelemetryStore

SERVICE_NAME = "spatial-medicine-explorer"
SPAN_EXPORT_DELAY_MS = 500  # how quickly finished spans reach the dashboard
METRIC_EXPORT_INTERVAL_MS = 60_000

# Loggers routed to telemetry, with the minimum level kept.
# google_genai._api_client carries the SDK's 429/transient retry notices.
_LOGGER_LEVELS = {
    "Agents": logging.INFO,
    "agents": logging.INFO,
    "Tools": logging.INFO,
    "Explorer UI": logging.INFO,
    "google_genai._api_client": logging.INFO,
    "google_adk": logging.WARNING,
}

# ADK's own switch for prompt/response + tool args/results on its spans.
_ADK_CONTENT_ENV = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"

_store: TelemetryStore | None = None
_provider: TracerProvider | None = None
_meter_provider: MeterProvider | None = None
_handlers: list[tuple[logging.Logger, logging.Handler]] = []
_initialized = False


class CloudRunJsonFormatter(logging.Formatter):
    """Formats logs as Cloud Logging JSON with Cloud Trace correlation fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            payload["logging.googleapis.com/trace"] = f"projects/{PROJECT_ID}/traces/{format(ctx.trace_id, '032x')}"
            payload["logging.googleapis.com/spanId"] = format(ctx.span_id, "016x")
            payload["logging.googleapis.com/trace_sampled"] = bool(ctx.trace_flags.sampled)
        return json.dumps(payload, ensure_ascii=False)


def _exporter_mode() -> str:
    explicit = os.environ.get("TELEMETRY_EXPORTER", "").strip().lower()
    if explicit in ("gcp", "sqlite"):
        return explicit
    return "gcp" if running_on_cloud_run() else "sqlite"


def init_telemetry() -> TelemetryStore | None:
    """
    Enable telemetry (idempotent). Uses Cloud Trace / Cloud Monitoring / Cloud
    Logging on Cloud Run (or when TELEMETRY_EXPORTER=gcp), and SQLite locally.

    :return: The TelemetryStore when using SQLite, or None for GCP/disabled.
    """
    global _store, _provider, _meter_provider, _initialized
    if not TELEMETRY_ENABLED:
        return None
    if _initialized:
        return _store

    os.environ[_ADK_CONTENT_ENV] = "true" if TELEMETRY_CAPTURE_CONTENT else "false"
    resource = Resource.create({"service.name": SERVICE_NAME})
    provider = TracerProvider(resource=resource)
    mode = _exporter_mode()

    if mode == "gcp":
        from opentelemetry.exporter.cloud_monitoring import CloudMonitoringMetricsExporter
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

        provider.add_span_processor(
            BatchSpanProcessor(CloudTraceSpanExporter(project_id=PROJECT_ID))
        )
        trace.set_tracer_provider(provider)

        meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[
                PeriodicExportingMetricReader(
                    CloudMonitoringMetricsExporter(project_id=PROJECT_ID),
                    export_interval_millis=METRIC_EXPORT_INTERVAL_MS,
                )
            ],
        )
        metrics.set_meter_provider(meter_provider)
        _meter_provider = meter_provider

        formatter = CloudRunJsonFormatter()
        for name, level in _LOGGER_LEVELS.items():
            target = logging.getLogger(name)
            if target.getEffectiveLevel() > level:
                target.setLevel(level)
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(level)
            handler.setFormatter(formatter)
            target.addHandler(handler)
            target.propagate = False
            _handlers.append((target, handler))

        _provider = provider
        _initialized = True
        logging.getLogger(__name__).info(
            "GCP Telemetry enabled: project=%s capture_content=%s",
            PROJECT_ID, TELEMETRY_CAPTURE_CONTENT,
        )
        return None

    store = TelemetryStore(TELEMETRY_DB_PATH)
    store.prune(TELEMETRY_RETENTION_DAYS)
    provider.add_span_processor(
        BatchSpanProcessor(SqliteSpanExporter(store), schedule_delay_millis=SPAN_EXPORT_DELAY_MS)
    )
    trace.set_tracer_provider(provider)

    for name, level in _LOGGER_LEVELS.items():
        target = logging.getLogger(name)
        if target.getEffectiveLevel() > level:
            target.setLevel(level)
        sqlite_handler = TelemetryLogHandler(store, level=level)
        target.addHandler(sqlite_handler)
        _handlers.append((target, sqlite_handler))

    _store, _provider, _initialized = store, provider, True
    logging.getLogger(__name__).info(
        "Telemetry enabled: db=%s capture_content=%s retention_days=%s",
        TELEMETRY_DB_PATH, TELEMETRY_CAPTURE_CONTENT, TELEMETRY_RETENTION_DAYS,
    )
    return store


def shutdown_telemetry() -> None:
    """Flush pending spans/metrics and close the store (call on process shutdown)."""
    global _store, _provider, _meter_provider, _initialized
    for target, handler in _handlers:
        target.removeHandler(handler)
    _handlers.clear()
    if _provider is not None:
        _provider.shutdown()
    if _meter_provider is not None:
        _meter_provider.shutdown()
    _store, _provider, _meter_provider, _initialized = None, None, None, False


def get_store() -> TelemetryStore | None:
    """The active TelemetryStore, or None if telemetry isn't initialized."""
    return _store
