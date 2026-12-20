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
agents/faqs_tools.py

ADK tool functions for the FAQs lookup branch of the pipeline:

  - condition_extraction_agent (one LLM call; the query is in its
    instruction) records which medical condition(s), if any, the question
    names with set_identified_conditions, which ends its turn.
  - faqs_agent, a deterministic ToolAgent, runs search_faqs_for_conditions to, for every identified
    condition, pre-filter the Firestore FAQs collection to that condition
    (resolved case-insensitively) and rank the filtered subset by cosine
    similarity between the embedded user query and each document's stored
    embedding — a dual-index search requiring a Firestore composite vector
    index on (condition ASC, vector VECTOR). Matches are streamed to the UI
    as soon as they're found, independent of (and typically before) the
    Spanner-graph-based main answer.

If no condition was identified upstream, search_faqs_for_conditions no-ops:
there is nothing to pre-filter on, and firing an unfiltered similarity search
across every FAQ in the collection would not be a meaningful "same condition"
lookup.
"""

import asyncio
from typing import Any

from google.adk.tools import ToolContext
from google.cloud.firestore_v1.base_query import FieldFilter
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector

from .config import FAQS_COLLECTION, FAQS_TOP_K, IC, Q
from .faqs_clients import embed_for_faqs, get_faqs_db, resolve_condition_case
from .streaming import FaqResult, publish_faqs


def set_identified_conditions(conditions: list[str], tool_context: ToolContext) -> str:
    """
    Store the medical condition(s) identified in the user's query, for the
    FAQs agent to resolve against the Firestore collection and query with.

    :param conditions: Condition name(s) as named or implied in the user's
        query, in any casing — exact Firestore casing is resolved later by
        search_faqs_for_conditions. Pass an empty list if no specific
        medical condition was identified.
    :param tool_context: The ADK ToolContext object, which provides access to session state and other utilities.
    :return: A confirmation message summarizing what was stored.
    """
    cleaned = [c.strip() for c in conditions if c and c.strip()]
    tool_context.state[IC] = cleaned
    tool_context.actions.skip_summarization = True  # the decision is made; no summarizing LLM call

    if cleaned:
        return f"Identified {len(cleaned)} condition(s): {', '.join(cleaned)}."
    return "No specific medical condition identified in the query."


def _run_faq_search(condition_name: str, query_embedding: list[float], top_k: int) -> list[FaqResult]:
    """
    Blocking dual-index Firestore search for one condition: pre-filter by
    exact (resolved-case) condition, then rank the filtered subset by
    cosine distance to query_embedding via find_nearest. Runs off the event
    loop thread via asyncio.to_thread so it doesn't stall sibling agents.

    :param condition_name: Exact, Firestore-cased condition name to filter on.
    :param query_embedding: The embedded user query, already computed once
        and shared across every identified condition.
    :param top_k: Number of nearest-neighbor documents to return.
    :return: List of dicts (id, condition, question, answer, distance),
        sorted by ascending vector distance (most similar first).
    """
    db = get_faqs_db()
    condition_filtered = db.collection(FAQS_COLLECTION).where(
        filter=FieldFilter("condition", "==", condition_name)
    )
    vector_query = condition_filtered.find_nearest(
        vector_field="vector",
        query_vector=Vector(query_embedding),
        limit=top_k,
        distance_measure=DistanceMeasure.COSINE,
        distance_result_field="vector_distance",
    )

    results: list[FaqResult] = []
    for doc in vector_query.stream():
        data: dict[str, Any] = doc.to_dict() or {}
        results.append({
            "id":        str(doc.id),  # always set on a streamed document; the SDK types it Optional
            "condition": data.get("condition", ""),
            "question":  data.get("question", ""),
            "answer":    data.get("answer", ""),
            "distance":  data.get("vector_distance"),
        })

    results.sort(key=lambda r: r["distance"] if r["distance"] is not None else float("inf"))
    return results


async def search_faqs_for_conditions(tool_context: ToolContext) -> str:
    """
    For every condition identified earlier in this session, resolve its
    exact Firestore casing and run the dual-index (condition + similarity)
    FAQ search, streaming matched question/answer pairs to the UI as they
    are found. No-ops — reports why, doesn't error — if no condition was
    identified, or if none of the identified condition(s) match a condition
    actually present in the FAQs collection.

    :param tool_context: The ADK ToolContext object, which provides access to session state and other utilities.
    :return: A summary string indicating how many QA pairs were found and
        for which resolved condition(s), or why the lookup was skipped.
    """
    query = tool_context.state.get(Q, "")
    conditions = tool_context.state.get(IC, [])

    if not query:
        return "Error: user_query not in session state; initialize_query has not run."
    if not conditions:
        return "No condition identified in the query — skipping FAQ lookup."

    resolved: list[str] = []
    for candidate in conditions:
        canonical = await asyncio.to_thread(resolve_condition_case, candidate)
        if canonical and canonical not in resolved:
            resolved.append(canonical)

    if not resolved:
        return (
            f"None of the identified condition(s) ({', '.join(conditions)}) "
            f"matched a condition in the FAQs collection — skipping FAQ lookup."
        )

    query_embedding = await asyncio.to_thread(embed_for_faqs, query)

    all_results: list[FaqResult] = []
    for canonical in resolved:
        rows = await asyncio.to_thread(_run_faq_search, canonical, query_embedding, FAQS_TOP_K)
        all_results.extend(rows)

    if all_results:
        publish_faqs(tool_context.session.id, all_results)

    return (
        f"FAQ search complete — {len(all_results)} question/answer pair(s) found "
        f"across condition(s): {', '.join(resolved)}."
    )
