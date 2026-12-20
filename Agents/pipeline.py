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
agents/pipeline.py

Root SequentialAgent and async pipeline factory.

Why SequentialAgent instead of an LlmAgent orchestrator:
  An LlmAgent orchestrator relies on the model following multi-step control
  flow instructions reliably. In practice the model may stop after the
  parallel expansion without calling merge + synthesis. SequentialAgent
  executes each sub-agent in strict order regardless of LLM decisions,
  guaranteeing the pipeline always completes.

Pipeline order:
  0. intent_router_agent       — classify the message (medical / chitchat /
                                 off_topic) via route_query (see routing.py)
  retrieval_pipeline (SequentialAgent) wraps steps 1–2. Its
  before_agent_callback (routing.skip_retrieval_unless_medical) returns the
  router's direct reply for chitchat/off-topic input, which ends the run
  before any search; medical (or unsure) input runs steps 1–2 as usual:
  1. initial_retrieval_agent   — initialize state + first vector search
  2. kb_and_faqs (ParallelAgent) — runs two independent branches concurrently:
       a. kb_answer_pipeline — context_refinement_loop then synthesis_agent:
            i.  context_refinement_loop — LoopAgent repeating, per pass:
                  - context_checker_agent   — evaluate sufficiency (writes to
                                               state[CS]); confirm_context_sufficient
                                               stops the loop
                  - context_expansion_agent — parallel: graph hop + similarity boost
                  - merge_agent             — consolidate staged facts into atomic_facts
                Repeats until the checker confirms SUFFICIENT or MAX_REFINEMENT_LOOPS passes are used.
            ii. synthesis_agent — generate the final grounded answer
       b. faqs_pipeline — condition_extraction_agent then faqs_agent:
            i.  condition_extraction_agent — identify medical condition(s) named
                in the query, if any (writes to state[IC])
            ii. faqs_agent — Firestore FAQs lookup filtered to those condition(s);
                no-ops if none were identified. Since this branch is far shorter
                than kb_answer_pipeline, its results typically reach the UI well
                before the synthesized answer is ready.

The final context_checker_agent verdict is available in
state["context_sufficient"] and is referenced by synthesis_agent to calibrate
confidence language in its answer.
"""

from google.adk.sessions import InMemorySessionService
from google.adk.agents import ParallelAgent, SequentialAgent
from google.adk.apps import App
from google.adk.runners import Runner

from .config import AGENT_MODEL, APP_NAME
from .routing import RETRIEVAL_PIPELINE_NAME, skip_retrieval_unless_medical
from .sub_agents import DEFAULT_AGENTS, PipelineAgents, build_agents
from .telemetry import TelemetryPlugin

# Records TTFT/throughput on ADK's call_llm spans (see telemetry/plugin.py).
# Stateless across requests apart from in-flight timings keyed by span id, so
# one instance is shared by every Runner. A no-op when no TracerProvider is set.
_TELEMETRY_PLUGIN = TelemetryPlugin()


def _build_root_agent(
    agents: PipelineAgents,
) -> tuple[SequentialAgent, SequentialAgent, ParallelAgent, SequentialAgent, SequentialAgent]:
    """
    Assemble one root_agent tree (see module docstring for pipeline order)
    from a PipelineAgents bundle. Used both for the module-level default
    below and for each per-request custom build in build_pipeline().

    :param agents: Agent bundle from sub_agents.build_agents().
    :return: (root_agent, retrieval_pipeline, kb_and_faqs, kb_answer_pipeline, faqs_pipeline).
    """
    kb_answer_pipeline = SequentialAgent(
        name="kb_answer_pipeline",
        description="Refines the atomic-facts context and synthesizes the final grounded answer.",
        sub_agents=[agents.context_refinement_loop, agents.synthesis_agent],
    )

    faqs_pipeline = SequentialAgent(
        name="faqs_pipeline",
        description=(
            "Identifies medical condition(s) in the user query and looks up "
            "matching FAQ pairs from Firestore — independent of, and typically "
            "much faster than, kb_answer_pipeline."
        ),
        sub_agents=[agents.condition_extraction_agent, agents.faqs_agent],
    )

    kb_and_faqs = ParallelAgent(
        name="kb_and_faqs",
        description=(
            "Runs the main answer-synthesis pipeline and the FAQs lookup "
            "concurrently, so FAQ tiles can reach the UI before the synthesized "
            "answer is ready."
        ),
        sub_agents=[kb_answer_pipeline, faqs_pipeline],
    )

    retrieval_pipeline = SequentialAgent(
        name=RETRIEVAL_PIPELINE_NAME,
        description=(
            "Knowledge-base search: initialize + first search → "
            "(refine + synthesize) concurrently with (identify conditions + FAQ lookup). "
            "Skipped, with a direct reply, when the router found no medical question."
        ),
        sub_agents=[
            agents.initial_retrieval_agent,
            kb_and_faqs,
        ],
        before_agent_callback=skip_retrieval_unless_medical,
    )

    root_agent = SequentialAgent(
        name="root_agent",
        description="Routes the message, then searches the knowledge base only for medical questions.",
        sub_agents=[agents.intent_router_agent, retrieval_pipeline],
    )
    return root_agent, retrieval_pipeline, kb_and_faqs, kb_answer_pipeline, faqs_pipeline


# Default agent graph — built once from config.py's AGENT_MODEL
# (via sub_agents.DEFAULT_AGENTS). build_pipeline() reuses root_agent whenever
# the caller doesn't override the model, instead of rebuilding an
# identical graph on every request.
root_agent, retrieval_pipeline, kb_and_faqs, kb_answer_pipeline, faqs_pipeline = _build_root_agent(DEFAULT_AGENTS)


async def build_pipeline(
    app_name: str = APP_NAME,
    user_id:  str = "default_user",
    model:    str | None = None,
) -> tuple[Runner, InMemorySessionService, str]:
    """
    Construct the ADK Runner and a fresh session for one retrieval conversation.

    Returns:
        runner          — ADK Runner wired to root_agent (or a freshly built
                          equivalent, if `model` overrides the default)
        session_service — InMemorySessionService (holds all session state)
        session_id      — ID of the newly created session

    Example (notebook — event loop already running):
        runner, sessions, sid = await build_pipeline()
        msg = types.Content(role="user", parts=[types.Part(text="What causes fever?")])
        async for event in runner.run_async(user_id="u1", session_id=sid, new_message=msg):
            if event.is_final_response() and event.author == "synthesis_agent":
                print(event.content.parts[0].text)

    Example (script):
        runner, sessions, sid = asyncio.run(build_pipeline())

    :param app_name: The name of the app, used for session namespacing and
        logging. Must be a valid identifier (required by ADK's App).
    :param user_id: The ID of the user, used for session namespacing and logging.
    :param model: Gemini model name to use for this run only; falls back to
        config.AGENT_MODEL when None. Passing a non-default value builds a
        fresh agent graph (see sub_agents.build_agents) scoped to this call —
        the shared `root_agent` singleton above is never mutated, so
        concurrent requests using different models never race on each other.
    :return: Tuple of (runner, session_service, session_id)
    """
    model = model or AGENT_MODEL
    if model == AGENT_MODEL:
        agent = root_agent
    else:
        agent, *_ = _build_root_agent(build_agents(model))

    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name=app_name, user_id=user_id)
    # Plugins are registered on an App: ADK deprecates Runner(plugins=...).
    # App requires an identifier-style name (config.APP_NAME).
    app = App(name=app_name, root_agent=agent, plugins=[_TELEMETRY_PLUGIN])
    runner = Runner(app=app, session_service=session_service)
    return runner, session_service, session.id
