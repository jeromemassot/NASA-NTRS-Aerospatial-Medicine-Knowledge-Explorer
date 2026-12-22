"""
agents/telemetry/cloud_metrics.py

OpenTelemetry metric instruments exported to Google Cloud Monitoring for both
Abstracts chat and GraphRAG chat. No-ops when no MeterProvider is registered.

Copyright 2026 Jerome Massot (jerome.massot.78@gmail.com)
Licensed under the Apache License, Version 2.0.
"""

import threading
from typing import Any

from opentelemetry import metrics

_lock = threading.Lock()
_instruments: dict[str, Any] | None = None


def _get_instruments() -> dict[str, Any]:
    global _instruments
    if _instruments is not None:
        return _instruments
    with _lock:
        if _instruments is None:
            meter = metrics.get_meter("spatial_medicine")
            _instruments = {
                "requests": meter.create_counter(
                    "spatial_medicine.chat.requests",
                    unit="1",
                    description="Total chat requests by chat_type, status, and model.",
                ),
                "duration": meter.create_histogram(
                    "spatial_medicine.chat.duration_ms",
                    unit="ms",
                    description="End-to-end chat request latency in milliseconds.",
                ),
                "answer_ttft": meter.create_histogram(
                    "spatial_medicine.chat.answer_ttft_ms",
                    unit="ms",
                    description="Time to first answer token in milliseconds.",
                ),
                "llm_ttft": meter.create_histogram(
                    "spatial_medicine.chat.llm.ttft_ms",
                    unit="ms",
                    description="Per-LLM-call Time to First Token in milliseconds.",
                ),
                "tokens": meter.create_counter(
                    "spatial_medicine.chat.tokens",
                    unit="1",
                    description="Token count by chat_type, token_type, and model.",
                ),
            }
        return _instruments


def record_chat_run(
    chat_type: str,
    model: str,
    status: str,
    duration_ms: float,
    answer_ttft_ms: float | None = None,
) -> None:
    """Record request count, end-to-end duration, and optional answer TTFT."""
    inst = _get_instruments()
    inst["requests"].add(1, {"chat_type": chat_type, "status": status, "model": model})
    inst["duration"].record(duration_ms, {"chat_type": chat_type, "model": model})
    if answer_ttft_ms is not None:
        inst["answer_ttft"].record(answer_ttft_ms, {"chat_type": chat_type, "model": model})


def record_llm_call(
    chat_type: str,
    agent: str,
    model: str,
    *,
    ttft_ms: float | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    cached_tokens: int | None = None,
) -> None:
    """Record per-LLM-call TTFT and token counts."""
    inst = _get_instruments()
    if ttft_ms is not None:
        inst["llm_ttft"].record(ttft_ms, {"chat_type": chat_type, "agent": agent, "model": model})
    for token_type, count in (
        ("input", input_tokens),
        ("output", output_tokens),
        ("reasoning", reasoning_tokens),
        ("cached", cached_tokens),
    ):
        if count:
            inst["tokens"].add(count, {"chat_type": chat_type, "token_type": token_type, "model": model})
