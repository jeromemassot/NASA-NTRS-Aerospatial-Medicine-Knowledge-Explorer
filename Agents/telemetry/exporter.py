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
agents/telemetry/exporter.py

OpenTelemetry SpanExporter that flattens every finished span into a
store.SpanRow. The spans themselves come from:
  - ADK's native instrumentation: "invocation", "invoke_agent {agent}",
    "call_llm" (carries token usage + LLM request/response), its child
    "generate_content {model}", and "execute_tool {tool}"
  - server.py's request-level root span "api.ask"
  - plugin.py's TTFT attributes on "call_llm"
  - google-cloud-spanner's client instrumentation ("CloudSpanner.*" query spans)
"""

import json
import logging
from collections.abc import Sequence

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode

from .attributes import (
    ANSWER_TTFT_MS,
    LLM_CACHED_TOKENS,
    LLM_INPUT_TOKENS,
    LLM_OUTPUT_TOKENS,
    LLM_REASONING_TOKENS,
    LLM_TTFT_MS,
    RUN_MODEL,
    RUN_SPAN_NAME,
)
from .store import SpanRow, TelemetryStore

# ADK / OTel GenAI semconv attribute names read by the exporter.
_AGENT_NAME = "gen_ai.agent.name"
_TOOL_NAME = "gen_ai.tool.name"
_REQUEST_MODEL = "gen_ai.request.model"

# Span-name prefix -> dashboard kind. Order matters (first match wins).
_KIND_PREFIXES = (
    ("invoke_agent", "agent"),
    ("call_llm", "llm"),
    ("generate_content", "inference"),
    ("execute_tool", "tool"),
    ("invocation", "invocation"),
    ("CloudSpanner.", "db"),  # emitted by google-cloud-spanner's own OTel instrumentation
)


def classify(name: str) -> str:
    """Map a span name to its dashboard kind (run/agent/llm/inference/tool/db/invocation/other)."""
    if name == RUN_SPAN_NAME:
        return "run"
    for prefix, kind in _KIND_PREFIXES:
        if name.startswith(prefix):
            return kind
    return "other"


def _name_suffix(name: str) -> str | None:
    """"invoke_agent synthesis_agent" -> "synthesis_agent"; None if no suffix."""
    _, _, suffix = name.partition(" ")
    return suffix or None


def _label(kind: str, name: str, attrs: dict) -> str | None:
    if kind == "agent":
        return attrs.get(_AGENT_NAME) or _name_suffix(name)
    if kind == "tool":
        return attrs.get(_TOOL_NAME) or _name_suffix(name)
    if kind in ("llm", "inference"):
        return attrs.get(_REQUEST_MODEL) or _name_suffix(name)
    if kind == "run":
        return attrs.get(RUN_MODEL)
    if kind == "db":
        return name.removeprefix("CloudSpanner.")
    return None


def _int_or_none(value: object) -> int | None:
    return int(value) if isinstance(value, (int, float)) else None


def _error_message(span: ReadableSpan) -> str | None:
    if span.status.status_code != StatusCode.ERROR:
        return None
    if span.status.description:
        return span.status.description
    for event in span.events:
        if event.name == "exception" and event.attributes:
            return str(event.attributes.get("exception.message", "")) or None
    return "error"


def to_row(span: ReadableSpan) -> SpanRow:
    """
    Flatten one finished span into a SpanRow.

    Token counts come from the app.tokens.* attributes plugin.py sets on
    "llm" (call_llm) spans — not ADK's gen_ai.usage.* ones, whose meaning
    varies across ADK versions — so `output_tokens` is always the visible
    output, with reasoning counted separately (see store.py).

    :param span: A finished OpenTelemetry span.
    :return: The corresponding SpanRow.
    """
    attrs = dict(span.attributes or {})
    kind = classify(span.name)
    start_ns = span.start_time or 0
    end_ns = span.end_time or start_ns

    input_tokens = output_tokens = reasoning_tokens = cached_tokens = None
    # ADK 1.x attaches app.tokens.* / app.ttft_ms to "call_llm" ("llm") spans;
    # ADK 2.x runs model callbacks on the enclosing "invoke_agent" ("agent") span.
    if kind in ("llm", "agent"):
        input_tokens = _int_or_none(attrs.get(LLM_INPUT_TOKENS))
        output_tokens = _int_or_none(attrs.get(LLM_OUTPUT_TOKENS))
        reasoning_tokens = _int_or_none(attrs.get(LLM_REASONING_TOKENS))
        cached_tokens = _int_or_none(attrs.get(LLM_CACHED_TOKENS))

    ttft = attrs.get(LLM_TTFT_MS) if kind in ("llm", "agent") else attrs.get(ANSWER_TTFT_MS)

    context = span.context
    if context is None:  # the SDK sets it on every span it exports
        raise ValueError(f"Span {span.name!r} has no span context.")

    return SpanRow(
        span_id=format(context.span_id, "016x"),
        trace_id=format(context.trace_id, "032x"),
        parent_span_id=format(span.parent.span_id, "016x") if span.parent else None,
        name=span.name,
        kind=kind,
        label=_label(kind, span.name, attrs),
        start_ns=start_ns,
        end_ns=end_ns,
        duration_ms=(end_ns - start_ns) / 1e6,
        status=span.status.status_code.name,
        error=_error_message(span),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_tokens=cached_tokens,
        ttft_ms=float(ttft) if isinstance(ttft, (int, float)) else None,
        attributes_json=json.dumps(attrs, default=_json_default, ensure_ascii=False),
    )


def _json_default(value: object) -> object:
    # OTel attribute sequences arrive as tuples; everything else falls back to str.
    return list(value) if isinstance(value, tuple) else str(value)


class SqliteSpanExporter(SpanExporter):
    """Writes finished spans to a TelemetryStore (wrap in a BatchSpanProcessor)."""

    def __init__(self, store: TelemetryStore) -> None:
        self._store = store

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            self._store.insert_spans([to_row(span) for span in spans])
            return SpanExportResult.SUCCESS
        except Exception:  # never let telemetry break the pipeline
            # Not logged via `logger` — the telemetry log handler writes to the
            # same store and would likely fail the same way.
            logging.getLogger("opentelemetry").exception("Failed to export spans to SQLite")
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self._store.close()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True
