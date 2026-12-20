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
agents/tool_agent.py

ToolAgent: a deterministic ADK agent that runs a fixed sequence of tool
functions directly, with no LLM call.

Several pipeline steps (initial retrieval, graph hop, similarity boost,
merge, FAQ lookup) always call the same tool with the same arguments. As
LlmAgents they each spent two to four model round-trips — at MEDIUM thinking,
several seconds apiece — deciding to make that call and then describing its
result. A ToolAgent makes the call immediately.

To stay interchangeable with an LlmAgent tool call, each step emits:
  1. a function_call event (server.py turns it into a "tool" SSE status), then
  2. a function_response event carrying the tool's state changes, which the
     Runner persists before the next step runs (so later steps see them).
The last response is marked skip_summarization so it counts as the agent's
final response. Each step also opens an "execute_tool <name>" span, the same
name ADK uses, so the telemetry dashboard shows it like any tool call.
"""

import inspect
import uuid
from collections.abc import Callable
from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.tools import ToolContext
from google.genai import types
from opentelemetry import trace

_tracer = trace.get_tracer(__name__)


class ToolAgent(BaseAgent):
    """Runs `steps` in order; each step is a tool function taking only `tool_context`."""

    steps: list[Callable]

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        for index, step in enumerate(self.steps):
            call = types.FunctionCall(id=f"tool-agent-{uuid.uuid4().hex}", name=step.__name__, args={})
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(function_call=call)]),
            )

            actions = EventActions(skip_summarization=index == len(self.steps) - 1)
            tool_context = ToolContext(ctx, event_actions=actions, function_call_id=call.id)
            with _tracer.start_as_current_span(f"execute_tool {call.name}") as span:
                span.set_attribute("gen_ai.operation.name", "execute_tool")
                span.set_attribute("gen_ai.tool.name", step.__name__)
                result = step(tool_context=tool_context)
                if inspect.isawaitable(result):
                    result = await result

            response = types.FunctionResponse(id=call.id, name=call.name, response={"result": result})
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                content=types.Content(role="user", parts=[types.Part(function_response=response)]),
                actions=actions,
            )
