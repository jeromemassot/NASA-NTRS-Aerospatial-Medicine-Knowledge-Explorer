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
agents/routing.py

Intent routing in front of the knowledge-base search.

intent_router_agent (an LlmAgent, first in root_agent) classifies each user
message by calling route_query. The search itself (initial_retrieval_agent +
kb_and_faqs) is wrapped in the "retrieval_pipeline" SequentialAgent, whose
before_agent_callback is skip_retrieval_unless_medical: for chitchat or
off-topic input it returns the router's short reply as content, which makes
ADK end the invocation before any embedding, Spanner or Firestore call.

The LLM only classifies; the decision to skip is a deterministic callback.
Everything fails open to "medical": an unknown intent, a router that never
calls route_query, or stale state from an earlier turn all lead to a normal
search, so a real health question is never silently dropped.
"""

from google.adk.agents.callback_context import CallbackContext
from google.adk.tools import ToolContext
from google.genai import types

from .config import DR, QI

INTENT_MEDICAL = "medical"
INTENT_CHITCHAT = "chitchat"
INTENT_OFF_TOPIC = "off_topic"
NON_MEDICAL_INTENTS = frozenset({INTENT_CHITCHAT, INTENT_OFF_TOPIC})

# Name of the gated SequentialAgent; server.py treats its content as the answer.
RETRIEVAL_PIPELINE_NAME = "retrieval_pipeline"

DEFAULT_DIRECT_REPLY = (
    "Hello! I can answer questions about space medicine, aerospace health, "
    "and physiological effects of spaceflight using the NASA Spatial Medicine "
    "knowledge base. What would you like to know?"
)


def route_query(intent: str, reply: str, tool_context: ToolContext) -> str:
    """
    Record whether the user's message needs a knowledge-base search.

    :param intent: "medical" for any health, symptom, condition, treatment or
        care question; "chitchat" for greetings, thanks, small talk or questions
        about the assistant; "off_topic" for requests unrelated to health.
    :param reply: For "chitchat" or "off_topic", a short friendly reply to show
        the user instead of searching. Ignored (pass "") for "medical".
    :param tool_context: Injected by ADK.
    :return: Confirmation of the routing decision.
    """
    normalized = intent.strip().lower()
    tool_context.actions.skip_summarization = True  # the decision is made; no summarizing LLM call
    if normalized not in NON_MEDICAL_INTENTS:
        tool_context.state[QI] = INTENT_MEDICAL
        tool_context.state[DR] = ""
        return "Routed to the knowledge-base search."

    tool_context.state[QI] = normalized
    tool_context.state[DR] = reply.strip() or DEFAULT_DIRECT_REPLY
    return f"Routed as {normalized}; the reply will be shown without searching."


def reset_route(callback_context: CallbackContext) -> None:
    """
    before_agent_callback for intent_router_agent: default every turn to
    "medical" so a previous turn's chitchat verdict can never block a search.
    """
    callback_context.state[QI] = INTENT_MEDICAL
    callback_context.state[DR] = ""


def skip_retrieval_unless_medical(callback_context: CallbackContext) -> types.Content | None:
    """
    before_agent_callback for retrieval_pipeline: return the direct reply (which
    ends the invocation) for non-medical input, or None to run the search.
    """
    if callback_context.state.get(QI, INTENT_MEDICAL) not in NON_MEDICAL_INTENTS:
        return None
    reply = callback_context.state.get(DR) or DEFAULT_DIRECT_REPLY
    return types.Content(role="model", parts=[types.Part(text=reply)])
