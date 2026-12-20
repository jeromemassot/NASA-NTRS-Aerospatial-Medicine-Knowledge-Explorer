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
agents/telemetry/logging_handler.py

logging.Handler that persists records to the telemetry store, stamped with
the active OpenTelemetry trace/span ids — so the dashboard can show each
request's logs alongside its trace — and with the request's ADK session id
from retry.py's contextvar (bound per request by retry.run_with_session()).
"""

import logging
import traceback

from opentelemetry import trace

from ..retry import current_session_id
from .store import LogRow, TelemetryStore


class TelemetryLogHandler(logging.Handler):
    """Writes each log record to a TelemetryStore, correlated to the active span."""

    def __init__(self, store: TelemetryStore, level: int = logging.INFO) -> None:
        super().__init__(level=level)
        self._store = store

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
            if record.exc_info:
                message += "\n" + "".join(traceback.format_exception(*record.exc_info))

            span_context = trace.get_current_span().get_span_context()
            trace_id = span_id = None
            if span_context.is_valid:
                trace_id = format(span_context.trace_id, "032x")
                span_id = format(span_context.span_id, "016x")

            self._store.insert_log(LogRow(
                ts_ns=int(record.created * 1e9),
                level=record.levelname,
                levelno=record.levelno,
                logger=record.name,
                message=message,
                trace_id=trace_id,
                span_id=span_id,
                session_id=current_session_id(),
            ))
        except Exception:
            self.handleError(record)
