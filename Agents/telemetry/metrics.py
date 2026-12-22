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
agents/telemetry/metrics.py

Pure aggregation functions behind GET /api/telemetry/metrics and the trace
view: percentiles, per-agent / per-tool rollups and a time series, computed
in Python over rows from store.py (local volumes are small, and SQLite has
no percentile function).

LLM and tool spans don't carry their agent's name — ADK nests them under an
"invoke_agent {agent}" span — so resolve_agents() walks each span's parent
chain to its nearest agent span.
"""

from collections import defaultdict
from typing import Any

TOKEN_FIELDS = ("input_tokens", "reasoning_tokens", "output_tokens", "cached_tokens")


def percentile(values: list[float], q: float) -> float | None:
    """
    Linear-interpolated percentile.

    :param values: Sample values (any order).
    :param q: Percentile in [0, 100].
    :return: The q-th percentile, or None for an empty sample.
    """
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(values: list[float]) -> dict:
    """{count, avg, p50, p95, max} of a sample (None fields when empty)."""
    return {
        "count": len(values),
        "avg": sum(values) / len(values) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
    }


def _sum_tokens(rows: list[dict]) -> dict:
    return {field: sum(row.get(field) or 0 for row in rows) for field in TOKEN_FIELDS}


def resolve_agents(spans: list[dict]) -> dict[str, str | None]:
    """
    Map each span_id to the name of its nearest enclosing agent.

    An agent span maps to itself; any other span maps to its closest
    "agent"-kind ancestor, or None if it has none (e.g. the run span).

    :param spans: Span rows with span_id, parent_span_id, kind and label.
    :return: {span_id: agent name or None}.
    """
    by_id = {span["span_id"]: span for span in spans}
    resolved: dict[str, str | None] = {}

    for span in spans:
        chain: list[str] = []
        current: dict | None = span
        agent: str | None = None
        while current is not None:
            span_id = current["span_id"]
            if span_id in resolved:
                agent = resolved[span_id]
                break
            chain.append(span_id)
            if current["kind"] == "agent":
                agent = current["label"]
                break
            current = by_id.get(current["parent_span_id"] or "")
        for span_id in chain:
            resolved[span_id] = agent
    return resolved


def _agent_rollups(spans: list[dict], agent_of: dict[str, str | None]) -> list[dict]:
    agent_spans: dict[str, list[dict]] = defaultdict(list)
    llm_spans: dict[str, list[dict]] = defaultdict(list)
    inference_spans: dict[str, list[dict]] = defaultdict(list)
    tool_counts: dict[str, int] = defaultdict(int)
    first_seen: dict[str, int] = {}

    for span in spans:
        agent = agent_of.get(span["span_id"])
        if agent is None:
            continue
        start_ns: int = span["start_ns"]
        first_seen[agent] = min(first_seen[agent], start_ns) if agent in first_seen else start_ns
        if span["kind"] == "agent":
            agent_spans[agent].append(span)
        elif span["kind"] == "llm":
            llm_spans[agent].append(span)
        elif span["kind"] == "inference":
            inference_spans[agent].append(span)
        elif span["kind"] == "tool":
            tool_counts[agent] += 1

    # Pipeline order: agents sorted by when they first ran.
    # ADK 1.x emits "llm" (call_llm) spans with TTFT/tokens; ADK 2.x emits
    # "inference" (generate_content) spans and records TTFT/tokens on "agent".
    return [
        {
            "agent": agent,
            "invocations": len(agent_spans[agent]),
            "latency_ms": summarize([s["duration_ms"] for s in agent_spans[agent]]),
            "llm_calls": len(llm_spans[agent] or inference_spans[agent]),
            "llm_latency_ms": summarize([s["duration_ms"] for s in (llm_spans[agent] or inference_spans[agent])]),
            "ttft_ms": summarize([
                s["ttft_ms"] for s in (llm_spans[agent] or agent_spans[agent]) if s["ttft_ms"] is not None
            ]),
            "tool_calls": tool_counts[agent],
            "tokens": _sum_tokens(llm_spans[agent] or agent_spans[agent]),
        }
        for agent in sorted(first_seen, key=first_seen.__getitem__)
    ]


def _tool_rollups(spans: list[dict], agent_of: dict[str, str | None]) -> list[dict]:
    by_tool: dict[str, list[dict]] = defaultdict(list)
    for span in spans:
        if span["kind"] == "tool":
            by_tool[span["label"] or span["name"]].append(span)
    rollups = [
        {
            "tool": tool,
            "calls": len(rows),
            "errors": sum(1 for s in rows if s["status"] == "ERROR"),
            "agents": sorted({agent_of.get(s["span_id"]) or "" for s in rows} - {""}),
            "latency_ms": summarize([s["duration_ms"] for s in rows]),
        }
        for tool, rows in by_tool.items()
    ]
    return sorted(rollups, key=lambda r: r["latency_ms"]["avg"] or 0, reverse=True)


def _series(runs: list[dict], since_ns: int, until_ns: int, buckets: int) -> list[dict]:
    width = max(1, (until_ns - since_ns) // buckets)
    series: list[dict[str, Any]] = [
        {"start_ns": since_ns + i * width, "runs": 0, "errors": 0, "tokens": 0, "e2e_ms": []}
        for i in range(buckets)
    ]
    for run in runs:
        index = min(buckets - 1, max(0, (run["start_ns"] - since_ns) // width))
        bucket = series[index]
        bucket["runs"] += 1
        bucket["errors"] += run["status"] == "ERROR"
        bucket["tokens"] += sum(run.get(field) or 0 for field in TOKEN_FIELDS if field != "cached_tokens")
        bucket["e2e_ms"].append(run["duration_ms"])
    for bucket in series:
        samples = bucket.pop("e2e_ms")
        bucket["e2e_ms_avg"] = sum(samples) / len(samples) if samples else None
    return series


def compute_metrics(
    spans: list[dict], runs: list[dict], since_ns: int, until_ns: int, buckets: int = 24
) -> dict:
    """
    Dashboard metrics for one time window.

    :param spans: store.spans_since() rows for the window.
    :param runs: store.runs_since() rows for the window (one per request).
    :param since_ns: Window start (ns since epoch).
    :param until_ns: Window end (ns since epoch).
    :param buckets: Number of time-series buckets.
    :return: {"kpis", "agents", "tools", "series"}.
    """
    agent_of = resolve_agents(spans)
    llm = [s for s in spans if s["kind"] == "llm"]
    inference = [s for s in spans if s["kind"] == "inference"]
    token_spans = [s for s in spans if s["kind"] in ("llm", "agent")]
    errors = sum(1 for run in runs if run["status"] == "ERROR")
    ttft = [s["ttft_ms"] for s in spans if s["kind"] == "run" and s["ttft_ms"] is not None]

    return {
        "kpis": {
            "runs": len(runs),
            "errors": errors,
            "error_rate": errors / len(runs) if runs else 0.0,
            "e2e_ms": summarize([run["duration_ms"] for run in runs]),
            "answer_ttft_ms": summarize(ttft),
            "llm_ttft_ms": summarize([s["ttft_ms"] for s in token_spans if s["ttft_ms"] is not None]),
            "llm_calls": len(llm or inference),
            "tool_calls": sum(1 for s in spans if s["kind"] == "tool"),
            "tokens": _sum_tokens(token_spans),
        },
        "agents": _agent_rollups(spans, agent_of),
        "tools": _tool_rollups(spans, agent_of),
        "series": _series(runs, since_ns, until_ns, buckets),
    }
