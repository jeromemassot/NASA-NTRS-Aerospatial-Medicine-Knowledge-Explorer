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
agents/sub_agents.py

Factory for every agent in the retrieval pipeline. build_agents() is called
once at import time with config.py's default AGENT_MODEL to build the
module-level agents below, and again per-request by pipeline.build_pipeline()
whenever a caller (e.g. server.py's /api/ask, overridden from the frontend's
model selector) asks for a different model — each call gets its own Gemini
instance and its own fresh agent graph, so concurrent requests using different
models never share (and race on) the same client.

Latency design: only the four steps that need judgment are LlmAgents, and
each finishes in a single model call (see prompts.py):
  intent_router_agent, condition_extraction_agent, context_checker_agent,
  synthesis_agent.
The five steps that always call the same tool the same way are ToolAgents
(tool_agent.py), which run their tools directly with no model call:
  initial_retrieval_agent, graph_hop_agent, similarity_boost_agent,
  merge_agent, faqs_agent.
"""

from dataclasses import dataclass
from functools import cached_property

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent
from google.adk.models.google_llm import Gemini
from google.genai import Client, types

from .config import AGENT_LOCATION, AGENT_MODEL, AGENT_THINKING_LEVEL, MAX_REFINEMENT_LOOPS
from .faqs_tools import search_faqs_for_conditions, set_identified_conditions
from .local_models import build_local_llm, is_local_model
from .prompts import INTENT_ROUTER, condition_extraction_instruction, context_checker_instruction, synthesis_instruction
from .retry import RETRY_OPTIONS, install_retry_logging
from .routing import reset_route, route_query
from .tool_agent import ToolAgent
from .tools import (
    confirm_context_sufficient,
    expand_via_graph,
    initialize_query,
    merge_expansion_results,
    request_more_context,
    search_atomic_facts,
    search_with_higher_k,
)

install_retry_logging()

# Every LlmAgent thinks at the same level (config.AGENT_THINKING_LEVEL).
THINKING_CONFIG = types.GenerateContentConfig(
    thinking_config=types.ThinkingConfig(thinking_level=AGENT_THINKING_LEVEL),
)


class RegionalGemini(Gemini):
    """
    ADK's Gemini model pinned to one Vertex AI location (config.AGENT_LOCATION),
    independently of GOOGLE_CLOUD_LOCATION, which governs the embedding client.

    Builds its client from ADK's own HTTP options, so retry_options (429 and
    transient-error backoff, see retry.py) and ADK's tracking headers still apply.
    """

    location: str

    @cached_property
    def api_client(self) -> Client:
        http_options = types.HttpOptions(headers=self._tracking_headers(), retry_options=self.retry_options)
        return Client(vertexai=True, location=self.location, http_options=http_options)


@dataclass(frozen=True)
class PipelineAgents:
    """Every agent in one build_agents() graph, keyed by role."""

    intent_router_agent: LlmAgent
    initial_retrieval_agent: ToolAgent
    condition_extraction_agent: LlmAgent
    faqs_agent: ToolAgent
    context_checker_agent: LlmAgent
    graph_hop_agent: ToolAgent
    similarity_boost_agent: ToolAgent
    context_expansion_agent: ParallelAgent
    merge_agent: ToolAgent
    context_refinement_loop: LoopAgent
    synthesis_agent: LlmAgent


def build_agents(model: str) -> PipelineAgents:
    """
    Build one fresh copy of every agent in the retrieval pipeline, with the
    LlmAgents wired to a US-endpoint Gemini client for `model`.

    :param model: Gemini model name (e.g. "gemini-4-hydrogen"), or a local
        LM Studio selector id (e.g. "lmstudio/qwen3-8b", see local_models.py).
    :return: PipelineAgents bundling the agents pipeline.py assembles into root_agent.
    """
    # One model instance shared by every LlmAgent in *this* graph only: the US
    # regional endpoint plus exponential-backoff retry (429/transient errors) —
    # or, for a local model, LM Studio's OpenAI-compatible server via LiteLlm,
    # where Gemini's thinking level doesn't apply.
    if is_local_model(model):
        agent_model = build_local_llm(model)
        content_config = None
    else:
        agent_model = RegionalGemini(model=model, location=AGENT_LOCATION, retry_options=RETRY_OPTIONS)
        content_config = THINKING_CONFIG

    # ── Tier 0: intent routing ────────────────────────────────────────────────
    # Classifies the message; routing.skip_retrieval_unless_medical (on
    # pipeline.py's retrieval_pipeline) then skips the search for chitchat and
    # off-topic input. Keeps conversation history (the default) so a CLI
    # follow-up like "thanks!" is read in context.

    intent_router_agent = LlmAgent(
        name="intent_router_agent",
        model=agent_model,
        generate_content_config=content_config,
        description=(
            "Classifies the user's message as a medical question, chitchat or "
            "off-topic, and writes a short direct reply when no search is needed."
        ),
        instruction=INTENT_ROUTER,
        tools=[route_query],
        before_agent_callback=reset_route,
    )

    # ── Tier 1: initial retrieval (deterministic) ─────────────────────────────

    initial_retrieval_agent = ToolAgent(
        name="initial_retrieval_agent",
        description=(
            "Stores the query, then performs the first two-tier vector search over "
            "the Spanner knowledge graph to populate the initial atomic facts."
        ),
        steps=[initialize_query, search_atomic_facts],
    )

    # ── FAQs branch ───────────────────────────────────────────────────────────
    # Runs in parallel with the refinement + synthesis tiers below (see
    # pipeline.py) so matched FAQ tiles can reach the UI well before the
    # Spanner-graph-based main answer is synthesized.

    condition_extraction_agent = LlmAgent(
        name="condition_extraction_agent",
        model=agent_model,
        generate_content_config=content_config,
        description=(
            "Identifies medical condition(s) named or implied in the user's query, "
            "if any, so the FAQs agent can filter its Firestore lookup by them."
        ),
        instruction=condition_extraction_instruction,
        tools=[set_identified_conditions],
        # No agent here needs conversation history — everything flows through
        # session state, and the query is in the instruction. Isolating context
        # also prevents a real failure mode: under a ParallelAgent, ADK's
        # default full-history injection includes plain-text "[other_agent]
        # called tool `X`" mentions for sibling tool calls, and Gemini can echo
        # one of those names as its own call — "Tool 'X' not found".
        include_contents="none",
    )

    faqs_agent = ToolAgent(
        name="faqs_agent",
        description=(
            "Queries the Firestore FAQs collection for question/answer pairs "
            "matching the identified condition(s), ranked by similarity to the "
            "user's query. No-ops if no condition was identified."
        ),
        steps=[search_faqs_for_conditions],
    )

    # ── Tier 2: sufficiency check ─────────────────────────────────────────────

    context_checker_agent = LlmAgent(
        name="context_checker_agent",
        model=agent_model,
        generate_content_config=content_config,
        description=(
            "Evaluates whether the currently accumulated atomic facts are sufficient "
            "to answer the user's question, records the verdict, and stops the "
            "refinement loop once SUFFICIENT."
        ),
        instruction=context_checker_instruction,
        tools=[confirm_context_sufficient, request_more_context],
        include_contents="none",  # see condition_extraction_agent above
    )

    # ── Tier 3: parallel expansion (deterministic) ────────────────────────────

    graph_hop_agent = ToolAgent(
        name="graph_hop_agent",
        description=(
            "Expands the atomic facts context by traversing 1-hop graph neighbors "
            "(sibling atomic facts within the same documents) of all facts currently in context."
        ),
        steps=[expand_via_graph],
    )

    similarity_boost_agent = ToolAgent(
        name="similarity_boost_agent",
        description=(
            "Expands the atomic facts context by re-running semantic similarity "
            "search with increased top_k parameters to capture more distant matches."
        ),
        steps=[search_with_higher_k],
    )

    context_expansion_agent = ParallelAgent(
        name="context_expansion_agent",
        description=(
            "Runs graph traversal (1-hop neighbors) and broader similarity search "
            "concurrently to expand the atomic facts context when initial retrieval "
            "is insufficient. Results are staged separately and merged by merge_agent."
        ),
        sub_agents=[graph_hop_agent, similarity_boost_agent],
    )

    # ── Tier 4: merge (deterministic) + synthesis ─────────────────────────────

    merge_agent = ToolAgent(
        name="merge_agent",
        description="Merges graph_hop_facts and similarity_boost_facts into the main atomic_facts accumulator.",
        steps=[merge_expansion_results],
    )

    # ── Tier 2-4 wrapped in a loop: check → expand → merge → re-check ──────────
    # Repeats until context_checker_agent confirms SUFFICIENT (escalate) or
    # MAX_REFINEMENT_LOOPS passes are exhausted, whichever comes first.

    context_refinement_loop = LoopAgent(
        name="context_refinement_loop",
        description=(
            "Repeatedly checks context sufficiency and, while insufficient, expands "
            "the atomic facts context (graph hop + similarity boost) and merges the "
            "results, until sufficient or the iteration cap is reached."
        ),
        sub_agents=[context_checker_agent, context_expansion_agent, merge_agent],
        max_iterations=MAX_REFINEMENT_LOOPS,
    )

    synthesis_agent = LlmAgent(
        name="synthesis_agent",
        model=agent_model,
        generate_content_config=content_config,
        description=(
            "Synthesizes a grounded, cited answer from all accumulated atomic facts "
            "once the context has been deemed sufficient."
        ),
        # The facts and the checker's verdict are in the instruction, so the
        # answer streams from the first (and only) model call.
        instruction=synthesis_instruction,
        include_contents="none",  # see condition_extraction_agent above
    )

    return PipelineAgents(
        intent_router_agent=intent_router_agent,
        initial_retrieval_agent=initial_retrieval_agent,
        condition_extraction_agent=condition_extraction_agent,
        faqs_agent=faqs_agent,
        context_checker_agent=context_checker_agent,
        graph_hop_agent=graph_hop_agent,
        similarity_boost_agent=similarity_boost_agent,
        context_expansion_agent=context_expansion_agent,
        merge_agent=merge_agent,
        context_refinement_loop=context_refinement_loop,
        synthesis_agent=synthesis_agent,
    )


# Default agent graph, built from config.py's AGENT_MODEL —
# what every existing import of e.g. `synthesis_agent` from this module gets,
# and what pipeline.py's build_pipeline() reuses when not overridden per-request.
DEFAULT_AGENTS = build_agents(AGENT_MODEL)

intent_router_agent = DEFAULT_AGENTS.intent_router_agent
initial_retrieval_agent = DEFAULT_AGENTS.initial_retrieval_agent
condition_extraction_agent = DEFAULT_AGENTS.condition_extraction_agent
faqs_agent = DEFAULT_AGENTS.faqs_agent
context_checker_agent = DEFAULT_AGENTS.context_checker_agent
graph_hop_agent = DEFAULT_AGENTS.graph_hop_agent
similarity_boost_agent = DEFAULT_AGENTS.similarity_boost_agent
context_expansion_agent = DEFAULT_AGENTS.context_expansion_agent
merge_agent = DEFAULT_AGENTS.merge_agent
context_refinement_loop = DEFAULT_AGENTS.context_refinement_loop
synthesis_agent = DEFAULT_AGENTS.synthesis_agent
