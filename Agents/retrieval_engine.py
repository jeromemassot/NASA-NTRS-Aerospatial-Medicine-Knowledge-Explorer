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
agents/retrieval_engine.py

CLI entry point for the multi-agent retrieval pipeline.

Agent hierarchy
───────────────
orchestrator (SequentialAgent)
  Drives the full pipeline in strict order.

  1. initial_retrieval_agent  — embed query + two-tier Spanner vector search
  2. context_checker_agent    — evaluate sufficiency, write verdict to state
  3. context_expansion_agent  — parallel: graph hop + similarity boost
  4. merge_agent              — consolidate staged facts into atomic_facts
  5. synthesis_agent          — generate grounded, cited final answer

State model
───────────
  "user_query"              str   — original user question
  "atomic_facts"            dict  — {fact_unique_id: fact_dict}, main accumulator
  "expanded_fact_ids"       list  — fact UUIDs already graph-traversed
  "context_sufficient"      str   — "SUFFICIENT …" or "INSUFFICIENT …"
  "graph_hop_facts"         dict  — staging area for graph hop (cleared after merge)
  "similarity_boost_facts"  dict  — staging area for sim boost (cleared after merge)
  "top_k_documents"         int   — current top_k_documents (grows on expansion)
  "top_k_facts"             int   — current top_k_facts (grows on expansion)

Usage
─────
    from agents import build_pipeline

    runner, session_service, session_id = asyncio.run(build_pipeline())
    user_id = "demo"

    from google.genai import types
    message = types.Content(role="user", parts=[types.Part(text="What causes fever?")])

    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
        if event.is_final_response() and event.author == "synthesis_agent":
            print(event.content.parts[0].text)

CLI:
    python -m agents.retrieval_engine
"""

import asyncio

from google.genai import types as genai_types

from .helpers import answer_text
from .pipeline import build_pipeline
from .routing import RETRIEVAL_PIPELINE_NAME
from .streaming import drain_elements, drain_faqs
from .sub_agents import synthesis_agent
from .telemetry import init_telemetry, shutdown_telemetry


async def main() -> None:
    user_id = "cli_user"

    # Build the pipeline and create a fresh session for this user.
    runner, _, session_id = await build_pipeline(user_id=user_id)

    print("NASA Spatial Medicine Knowledge Base — Multi-Agent Retrieval (Google ADK)")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            query = input("Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            break

        print("\nRunning multi-agent pipeline...\n")
        message = genai_types.Content(
            role="user", parts=[genai_types.Part(text=query)]
        )

        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=message
        ):
            # State-only events (e.g. intent_router_agent's reset callback) carry no content.
            text = event.content.parts[0].text if event.content and event.content.parts else None
            if text:
                print(f"Event from {event.author}: {text}\n")

            # Relay any graph element groups streamed by retrieval tools so far —
            # stands in for a future frontend subscribing to the same channel.
            for group in drain_elements(session_id):
                print(f"  [graph stream] document={group['document']['id']} "
                      f"fact={group['atomic_fact']['id']} "
                      f"via={group['retrieval_method']}")

            # Relay any FAQ matches streamed by the parallel faqs_agent branch —
            # these typically arrive well before synthesis_agent's final answer.
            for faq in drain_faqs(session_id):
                print(f"  [faqs stream] document_id={faq['document_id']!r} "
                      f"question={faq['question']!r} distance={faq['distance']:.4f}")

            # synthesis_agent after a search, or the retrieval gate's direct
            # reply when the router found no medical question (see routing.py).
            if event.is_final_response() and event.author in (synthesis_agent.name, RETRIEVAL_PIPELINE_NAME):
                print("═" * 72)
                print(answer_text(event.content))
                print("═" * 72)
        print()


if __name__ == "__main__":
    # Traces CLI runs too (no Gemini streaming here, so each LLM call's TTFT
    # equals its full latency) — review them in frontend/telemetry.html.
    init_telemetry()
    try:
        asyncio.run(main())
    finally:
        shutdown_telemetry()
