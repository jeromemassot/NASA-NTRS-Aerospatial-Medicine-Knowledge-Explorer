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
agents/telemetry/plugin.py

ADK plugin adding what ADK's native spans don't record: Time to First Token
and output throughput per LLM call, plus error logs correlated to the trace.

ADK runs before_model_callback and every after_model_callback inside its
"call_llm" span (see google/adk/flows/llm_flows/base_llm_flow.py
_call_llm_async), and after_model_callback fires once per streamed chunk
under StreamingMode.SSE — then once more with the final aggregated,
non-partial response. So the current span identifies the LLM call, the first
after_model_callback marks its first token, and the non-partial one its end.
Without streaming (e.g. the CLI), the single response is both, so TTFT equals
the full call latency.
"""

import logging
import time
from dataclasses import dataclass

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai.types import GenerateContentResponseUsageMetadata
from opentelemetry import trace

from .attributes import (
    LLM_CACHED_TOKENS,
    LLM_CHUNKS,
    LLM_INPUT_TOKENS,
    LLM_OUTPUT_TOKENS,
    LLM_OUTPUT_TOKENS_PER_S,
    LLM_REASONING_TOKENS,
    LLM_TTFT_MS,
)
from .cloud_metrics import record_llm_call
from .model_armor import is_enabled as model_armor_enabled
from .model_armor import sanitize_user_text

logger = logging.getLogger(__name__)

# In-flight timings older than this are dropped. ADK only reports errors that
# are Exceptions, so a call cancelled mid-stream (asyncio.CancelledError, e.g.
# on shutdown) never reaches after/on_error — without this sweep its entry
# would leak in the process-wide plugin instance.
STALE_TIMING_NS = 10 * 60 * 10**9


@dataclass
class _LlmCallTiming:
    start_ns: int
    first_chunk_ns: int | None = None
    chunks: int = 0


def _record_usage(span: trace.Span, usage: GenerateContentResponseUsageMetadata | None) -> None:
    """Set the app.tokens.* attributes from Gemini's usage metadata (skips absent counts)."""
    if usage is None:
        return
    input_tokens = None
    if usage.prompt_token_count is not None or usage.tool_use_prompt_token_count is not None:
        input_tokens = (usage.prompt_token_count or 0) + (usage.tool_use_prompt_token_count or 0)
    for key, value in (
        (LLM_INPUT_TOKENS, input_tokens),
        (LLM_OUTPUT_TOKENS, usage.candidates_token_count),
        (LLM_REASONING_TOKENS, usage.thoughts_token_count),
        (LLM_CACHED_TOKENS, usage.cached_content_token_count),
    ):
        if value is not None:
            span.set_attribute(key, value)


class TelemetryPlugin(BasePlugin):
    """Records TTFT/throughput on ADK's call_llm spans and logs model/tool errors."""

    def __init__(self) -> None:
        super().__init__(name="telemetry")
        # Keyed by the call_llm span id. Entries are removed on the final
        # response or on error, so this only holds in-flight calls.
        self._in_flight: dict[int, _LlmCallTiming] = {}

    @staticmethod
    def _current_span_key() -> int | None:
        span = trace.get_current_span()
        return span.get_span_context().span_id if span.is_recording() else None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        # Timed on the span's own clock (time.time_ns, from its start) so the
        # TTFT tick can never land past the end of the span's bar.
        now_ns = time.time_ns()
        self._drop_stale(now_ns)
        if model_armor_enabled() and llm_request.contents:
            for content in llm_request.contents:
                if getattr(content, "role", None) == "user":
                    for part in content.parts or ():
                        if isinstance(part.text, str) and part.text:
                            part.text = sanitize_user_text(part.text)
        key = self._current_span_key()
        if key is not None:
            span_start_ns = getattr(trace.get_current_span(), "start_time", None)
            self._in_flight[key] = _LlmCallTiming(start_ns=span_start_ns or now_ns)
        return None

    def _drop_stale(self, now_ns: int) -> None:
        stale = [key for key, timing in self._in_flight.items() if now_ns - timing.start_ns > STALE_TIMING_NS]
        for key in stale:
            del self._in_flight[key]

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        key = self._current_span_key()
        if key is None:
            return None
        timing = self._in_flight.get(key)
        if timing is None:
            return None

        now_ns = time.time_ns()
        span = trace.get_current_span()
        timing.chunks += 1
        if timing.first_chunk_ns is None:
            timing.first_chunk_ns = now_ns
            span.set_attribute(LLM_TTFT_MS, (now_ns - timing.start_ns) / 1e6)

        if not llm_response.partial:
            self._in_flight.pop(key, None)
            span.set_attribute(LLM_CHUNKS, timing.chunks)
            usage = llm_response.usage_metadata
            _record_usage(span, usage)
            generation_s = (now_ns - timing.first_chunk_ns) / 1e9
            if usage and usage.candidates_token_count and generation_s > 0:
                span.set_attribute(LLM_OUTPUT_TOKENS_PER_S, usage.candidates_token_count / generation_s)
            ttft_ms = (timing.first_chunk_ns - timing.start_ns) / 1e6
            input_tokens = None
            if usage and (usage.prompt_token_count is not None or usage.tool_use_prompt_token_count is not None):
                input_tokens = (usage.prompt_token_count or 0) + (usage.tool_use_prompt_token_count or 0)
            model_name = getattr(llm_response, "model_version", None) or "gemini"
            record_llm_call(
                chat_type="graphrag",
                agent=callback_context.agent_name,
                model=model_name,
                ttft_ms=ttft_ms,
                input_tokens=input_tokens,
                output_tokens=usage.candidates_token_count if usage else None,
                reasoning_tokens=usage.thoughts_token_count if usage else None,
                cached_tokens=usage.cached_content_token_count if usage else None,
            )
        return None

    async def on_model_error_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest, error: Exception
    ) -> LlmResponse | None:
        key = self._current_span_key()
        if key is not None:
            self._in_flight.pop(key, None)
        logger.error("LLM call failed in %s: %s", callback_context.agent_name, error)
        return None

    async def on_tool_error_callback(
        self, *, tool: BaseTool, tool_args: dict, tool_context: ToolContext, error: Exception
    ) -> dict | None:
        logger.error("Tool %s failed in %s: %s", tool.name, tool_context.agent_name, error)
        return None
