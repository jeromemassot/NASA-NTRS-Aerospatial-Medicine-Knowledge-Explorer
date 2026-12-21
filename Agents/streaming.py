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
agents/streaming.py

Thread-safe pub/sub channels that stream pipeline activity out of the
retrieval engine as it runs, decoupled from ADK session state:

  - the "elements" channel carries newly discovered graph elements
    (documents and atomic facts) out of the retrieval tools as soon as they
    are found.
  - the "agent" channel carries sub-agent lifecycle events (active / tool
    call / done) out of the pipeline runner loop, so a frontend can
    animate which agent is currently working.
  - the "faqs" channel carries matched FAQ question/answer pairs out of the
    Firestore FAQs lookup tool as soon as they are found — independent of,
    and typically well before, the Spanner-graph-based main answer, so a
    frontend can render them as tiles while the main pipeline is still
    running.

Each channel is a dict of queues keyed by ADK session id, not a single
global queue — the API serves one request per retrieval session, and a
shared queue would let one request's events leak into another's SSE
stream whenever two queries overlap on the same process (two browser tabs
locally, or concurrent requests to one Cloud Run instance). Callers pass
the session id (from `tool_context.session.id` inside a tool, or the
`session_id` returned by `build_pipeline()` in server.py) into every
publish/drain call; `close_session()` drops a session's queues once its
request finishes so a long-lived server process doesn't accumulate them.

Each published element group carries, for the document and atomic-fact
discovered together: its unique id, its kind, and the display text a
frontend needs to render and inspect the node (document abstract, fact text)
— so the frontend never has to query Spanner directly.

A future frontend (e.g. the knowledge graph visualizer) can subscribe to
these channels — via the drain_*() polling functions below, or by wrapping
them in a websocket/SSE relay — to incrementally render pipeline activity
while the retrieval pipeline is still running, instead of waiting for the
final synthesized answer.
"""

import queue
from typing import Literal, TypedDict


def _get_queue(channels: "dict[str, queue.Queue]", session_id: str) -> "queue.Queue":
    """
    Return the queue for one session, creating it on first use.

    :param channels: The per-channel `{session_id: Queue}` dict to look up.
    :param session_id: The ADK session id owning the queue.
    :return: The session's queue (existing or newly created).
    """
    if session_id not in channels:
        channels[session_id] = queue.Queue()
    return channels[session_id]


def _drain(q: "queue.Queue") -> list:
    """
    Non-blockingly pop every item currently queued.

    :param q: The queue to drain.
    :return: Items in publish order; empty if none pending.
    """
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


class GraphElement(TypedDict):
    id:    str
    kind:  str   # "document" | "atomic_fact"
    title: str   # document title — empty for atomic facts, which have no natural title
    text:  str   # document abstract / atomic fact text — for display on node inspection


class GraphElementGroup(TypedDict):
    retrieval_method: str
    document:         GraphElement
    atomic_fact:      GraphElement


_channels: "dict[str, queue.Queue[GraphElementGroup]]" = {}


def publish_elements(session_id: str, groups: list[GraphElementGroup]) -> None:
    """
    Push newly discovered graph element groups onto one session's channel.

    :param session_id: The ADK session id these elements belong to.
    :param groups: List of {retrieval_method, document, atomic_fact}
        dicts — each inner value a {id, kind, title, text} GraphElement —
        describing graph nodes (and the edges between them) that a frontend
        should render.
    """
    q = _get_queue(_channels, session_id)
    for item in groups:
        q.put(item)


def drain_elements(session_id: str) -> list[GraphElementGroup]:
    """
    Non-blockingly retrieve every element group queued for one session.

    :param session_id: The ADK session id to drain.
    :return: List of GraphElementGroup dicts published since the last drain,
        in publish order. Empty if none pending.
    """
    return _drain(_get_queue(_channels, session_id))


class FaqResult(TypedDict):
    id:          str
    document_id: str
    question:    str
    answer:      str
    distance:    float | None   # None only if Firestore omitted the distance; sorted last


_faqs_channels: "dict[str, queue.Queue[FaqResult]]" = {}


def publish_faqs(session_id: str, results: list[FaqResult]) -> None:
    """
    Push newly matched FAQ question/answer pairs onto one session's FAQs channel.

    :param session_id: The ADK session id these FAQ matches belong to.
    :param results: List of {id, condition, question, answer, distance} dicts
        — one per matched FAQ document — to render as tiles in the UI.
    """
    q = _get_queue(_faqs_channels, session_id)
    for item in results:
        q.put(item)


def drain_faqs(session_id: str) -> list[FaqResult]:
    """
    Non-blockingly retrieve every FAQ result queued for one session.

    :param session_id: The ADK session id to drain.
    :return: List of FaqResult dicts published since the last drain, in
        publish order. Empty if none pending.
    """
    return _drain(_get_queue(_faqs_channels, session_id))


class AgentEvent(TypedDict):
    agent:          str
    status:         Literal["active", "tool", "done"]
    tool:           str   # tool name when status == "tool", else ""
    iteration:      int   # context_refinement_loop pass number (0 outside the loop)
    max_iterations: int   # the loop's configured cap (0 outside the loop)


_agent_channels: "dict[str, queue.Queue[AgentEvent]]" = {}


def publish_agent_event(session_id: str, event: AgentEvent) -> None:
    """
    Push one sub-agent lifecycle event onto one session's agent activity channel.

    :param session_id: The ADK session id this event belongs to.
    :param event: {agent, status, tool} describing which agent became
        active, invoked a tool, or finished its turn.
    """
    _get_queue(_agent_channels, session_id).put(event)


def drain_agent_events(session_id: str) -> list[AgentEvent]:
    """
    Non-blockingly retrieve every agent event queued for one session.

    :param session_id: The ADK session id to drain.
    :return: List of AgentEvent dicts published since the last drain, in
        publish order. Empty if none pending.
    """
    return _drain(_get_queue(_agent_channels, session_id))


def close_session(session_id: str) -> None:
    """
    Drop one session's queues from every channel once its request is done.

    Prevents unbounded growth of these dicts on a long-lived server process
    handling many sequential requests. Safe to call even if the session
    never published anything on some channel.

    :param session_id: The ADK session id whose queues should be discarded.
    """
    _channels.pop(session_id, None)
    _faqs_channels.pop(session_id, None)
    _agent_channels.pop(session_id, None)
