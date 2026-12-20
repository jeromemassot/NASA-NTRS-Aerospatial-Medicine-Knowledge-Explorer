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
agents/telemetry/api.py

Read-only endpoints behind frontend/telemetry.html, mounted by server.py
under /api/telemetry when TELEMETRY_ENABLED and TELEMETRY_API_ENABLED (the
latter defaults to off on Cloud Run):

  GET /api/telemetry/runs              — recent requests (one trace each)
  GET /api/telemetry/runs/{trace_id}   — one trace's span tree + its logs
  GET /api/telemetry/logs              — filterable log records
  GET /api/telemetry/metrics?window=   — KPIs, per-agent/per-tool rollups, time series

Unauthenticated, like the rest of the API: captured content can include user
queries, so these are mounted only locally by default. A deployment that opts
in must sit behind Cloud Run IAM (--no-allow-unauthenticated); see the
Telemetry section of agents/README.md.
"""

import json
import re
import time
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query

from .attributes import RUN_MODEL, RUN_QUERY
from .metrics import compute_metrics, resolve_agents
from .setup import get_store
from .store import MAX_PAGE_SIZE, TelemetryStore

router = APIRouter(prefix="/api/telemetry", tags=["telemetry"])

WINDOWS_NS = {
    "15m": 15 * 60 * 10**9,
    "1h": 3600 * 10**9,
    "24h": 24 * 3600 * 10**9,
    "7d": 7 * 24 * 3600 * 10**9,
}
QUERY_PREVIEW_CHARS = 160
_TRACE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")

PageSize = Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)]
Offset = Annotated[int, Query(ge=0)]


def _store() -> TelemetryStore:
    store = get_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Telemetry is not initialized")
    return store


def _run_summary(row: dict) -> dict:
    attrs = json.loads(row.pop("attributes_json") or "{}")
    query = attrs.get(RUN_QUERY)
    return {
        **row,
        "model": attrs.get(RUN_MODEL),
        "query": query[:QUERY_PREVIEW_CHARS] if isinstance(query, str) else None,
    }


@router.get("/runs", summary="Recent requests, newest first")
async def list_runs(
    limit: PageSize = 50,
    offset: Offset = 0,
    status: Literal["OK", "ERROR", "UNSET"] | None = None,
) -> dict:
    return {"runs": [_run_summary(row) for row in _store().list_runs(limit, offset, status)]}


@router.get("/runs/{trace_id}", summary="One request's full span tree and logs")
async def get_run(trace_id: str) -> dict:
    if not _TRACE_ID_PATTERN.match(trace_id):
        raise HTTPException(status_code=422, detail="trace_id must be 32 lowercase hex characters")
    store = _store()
    spans = store.get_trace_spans(trace_id)
    if not spans:
        raise HTTPException(status_code=404, detail="Trace not found")

    agent_of = resolve_agents(spans)
    for span in spans:
        span["attributes"] = json.loads(span.pop("attributes_json") or "{}")
        span["agent"] = agent_of.get(span["span_id"])
    logs = store.list_logs(trace_id=trace_id, limit=MAX_PAGE_SIZE)
    return {"trace_id": trace_id, "spans": spans, "logs": list(reversed(logs))}


@router.get("/logs", summary="Log records, newest first")
async def list_logs(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] | None = None,
    trace_id: str | None = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
    window: Literal["15m", "1h", "24h", "7d"] | None = None,
    limit: PageSize = 200,
    offset: Offset = 0,
) -> dict:
    since_ns = time.time_ns() - WINDOWS_NS[window] if window else None
    logs = _store().list_logs(level, trace_id, q, since_ns, limit, offset)
    return {"logs": logs}


@router.get("/metrics", summary="Aggregated latency, TTFT and token metrics")
async def get_metrics(window: Literal["15m", "1h", "24h", "7d"] = "24h") -> dict:
    store = _store()
    until_ns = time.time_ns()
    since_ns = until_ns - WINDOWS_NS[window]
    metrics = compute_metrics(store.spans_since(since_ns), store.runs_since(since_ns), since_ns, until_ns)
    return {"window": window, "since_ns": since_ns, "until_ns": until_ns, **metrics}
