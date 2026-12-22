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
agents/telemetry/attributes.py

Span name and attribute keys this app adds on top of ADK's native
OpenTelemetry instrumentation — shared by the writers (server.py, plugin.py)
and the reader (exporter.py) so the two sides can't drift.
"""

# Request-level root span, one per /api/ask call (server.py).
RUN_SPAN_NAME = "api.ask"
CHAT_SPAN_NAME = "api.chat"
CHAT_TYPE = "app.chat_type"
RUN_MODEL = "app.model"
RUN_SESSION_ID = "app.session_id"
RUN_QUERY = "app.query"               # only set when TELEMETRY_CAPTURE_CONTENT
RUN_CONTEXT = "app.retrieved_context" # only set when TELEMETRY_CAPTURE_CONTENT
RUN_ANSWER = "app.answer"             # only set when TELEMETRY_CAPTURE_CONTENT
RUN_ANSWER_CHARS = "app.answer_chars"
ANSWER_TTFT_MS = "app.answer_ttft_ms"  # request start -> first synthesis_agent chunk

# Set on ADK's "call_llm" span by plugin.py.
LLM_TTFT_MS = "app.ttft_ms"            # model request -> first streamed chunk
LLM_CHUNKS = "app.chunks"              # streamed chunks received
LLM_OUTPUT_TOKENS_PER_S = "app.output_tokens_per_s"
# Token usage from Gemini's raw usage_metadata on the final response — recorded
# by the plugin rather than read from ADK's gen_ai.usage.* attributes, whose
# names and meaning differ across ADK versions (1.x: output excludes reasoning;
# 2.x: output includes it, reasoning under a different key).
LLM_INPUT_TOKENS = "app.tokens.input"          # prompt + tool-use prompt
LLM_OUTPUT_TOKENS = "app.tokens.output"        # visible output (candidates), excludes reasoning
LLM_REASONING_TOKENS = "app.tokens.reasoning"  # thinking tokens
LLM_CACHED_TOKENS = "app.tokens.cached"        # cached input tokens
