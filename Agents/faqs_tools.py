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

ADK tool function for the FAQs lookup branch of the pipeline:

  - faqs_agent, a deterministic ToolAgent, runs search_faqs_by_similarity to
    embed the user's query and run a Firestore find_nearest cosine similarity
    search on the NASA FAQs collection (`nasa-db` / `faqs`). Matches are
    streamed to the UI as soon as they're found, independent of (and typically
    before) the Spanner-graph-based main answer.
"""

import asyncio
from typing import Any

from google.adk.tools import ToolContext
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector

from .config import FAQS_COLLECTION, FAQS_TOP_K, Q
from .faqs_clients import embed_for_faqs, get_faqs_db
from .streaming import FaqResult, publish_faqs


def _run_faq_search(query_embedding: list[float], top_k: int) -> list[FaqResult]:
    """
    Blocking Firestore vector search: rank the FAQs collection by cosine distance
    to query_embedding via find_nearest. Runs off the event loop thread via
    asyncio.to_thread so it doesn't stall sibling agents.
    """
    db = get_faqs_db()
    vector_query = db.collection(FAQS_COLLECTION).find_nearest(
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
            "id":          str(doc.id),
            "document_id": data.get("document_id", ""),
            "question":    data.get("question", ""),
            "answer":      data.get("answer", ""),
            "distance":    data.get("vector_distance"),
        })

    results.sort(key=lambda r: r["distance"] if r["distance"] is not None else float("inf"))
    return results


async def search_faqs_by_similarity(tool_context: ToolContext) -> str:
    """
    Embed the session's user query and run a Firestore vector similarity search
    on the FAQs collection, streaming matched question/answer pairs to the UI.
    """
    query = tool_context.state.get(Q, "")
    if not query:
        return "Error: user_query not in session state; initialize_query has not run."

    query_embedding = await asyncio.to_thread(embed_for_faqs, query)
    results = await asyncio.to_thread(_run_faq_search, query_embedding, FAQS_TOP_K)

    if results:
        publish_faqs(tool_context.session.id, results)

    return f"FAQ search complete — {len(results)} question/answer pair(s) found."
