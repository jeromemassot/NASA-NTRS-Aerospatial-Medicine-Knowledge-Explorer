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
agents/helpers.py

Pure helper functions for mapping Spanner result rows to fact dicts,
for deduplication when staging new facts, and typed accessors for the
google-genai response fields whose SDK types are Optional.
"""

from google.genai import types

from .streaming import GraphElementGroup


def answer_text(content: types.Content | None) -> str:
    """
    Concatenate a model response's visible text parts.

    :param content: An ADK event's content (may be None, e.g. state-only events).
    :return: The text parts joined in order, skipping model thoughts and
        non-text parts (function calls/responses); "" when there is none.
    """
    if content is None or not content.parts:
        return ""
    return "".join(part.text for part in content.parts if part.text and not part.thought)


def first_embedding(response: types.EmbedContentResponse) -> list[float]:
    """
    Return the first vector of an embed_content response.

    :param response: The response of a single-content embed_content call.
    :return: The embedding values.
    :raises ValueError: If the response carries no embedding vector — fail
        loudly here rather than searching with a missing vector later.
    """
    if not response.embeddings or response.embeddings[0].values is None:
        raise ValueError("embed_content returned no embedding vector")
    return response.embeddings[0].values

def fact_from_vector_row(row: list) -> dict:
    """
    Map a VECTOR_SQL result row to the canonical fact dict.
    :param row: A list of values corresponding to the SELECT clause in VECTOR_SQL:
        [fact_unique_id, atomic_fact, topics, fact_distance,
         document_id, document_title, document_abstract, document_distance].
    :return: A dict with keys matching the canonical fact structure used in session state.
    """
    return {
        "fact_unique_id":    row[0],
        "atomic_fact":       row[1],
        "topics":            row[2],
        "fact_distance":     float(row[3]),
        "document_id":       row[4],
        "document_title":    row[5],
        "document_abstract": row[6],
        "document_distance": float(row[7]) if row[7] is not None else 0.0,
        "retrieval_method":  "vector_search",
    }


def fact_from_graph_row(row: list) -> dict:
    """
    Map a GRAPH_HOP_SQL result row to the canonical fact dict.
    :param row: A list of values corresponding to the SELECT clause in GRAPH_HOP_SQL:
        [fact_unique_id, atomic_fact, topics, fact_distance,
         document_id, document_title, document_abstract, document_distance].
    :return: A dict with keys matching the canonical fact structure used in session state.
    The query scores each neighbor fact (row[3]), so graph-hop facts rank alongside
    vector-search facts by distance; "retrieval_method" still tells them apart.
    """
    return {
        "fact_unique_id":    row[0],
        "atomic_fact":       row[1],
        "topics":            row[2],
        "fact_distance":     float(row[3]),
        "document_id":       row[4],
        "document_title":    row[5],
        "document_abstract": row[6],
        "document_distance": float(row[7]) if row[7] is not None else 0.0,
        "retrieval_method":  "graph_hop",
    }


def extract_graph_elements(facts: list[dict]) -> list[GraphElementGroup]:
    """
    Bundle the document and atomic fact discovered together into one
    streamable group, each carrying the unique id, kind and display text a
    frontend needs to render and inspect graph nodes without further queries.

    :param facts: List of fact dicts produced by fact_from_vector_row / fact_from_graph_row.
    :return: List of dicts shaped as:
        {
            "retrieval_method": str,
            "document":    {"id": str, "kind": "document",    "title": <document title>, "text": <document abstract>},
            "atomic_fact": {"id": str, "kind": "atomic_fact", "title": "",               "text": <atomic fact text>},
        }
        suitable for publishing on the streaming channel (see streaming.py).
        "title" is only populated for documents — atomic facts have no natural
        title, so the frontend falls back to showing just their kind.
    """
    return [
        {
            "retrieval_method": f.get("retrieval_method", ""),
            "document": {
                "id":    f["document_id"],
                "kind":  "document",
                "title": f.get("document_title", ""),
                "text":  f.get("document_abstract", ""),
            },
            "atomic_fact": {
                "id":    f["fact_unique_id"],
                "kind":  "atomic_fact",
                "title": "",
                "text":  f.get("atomic_fact", ""),
            },
        }
        for f in facts
    ]


def add_to_staging(staging: dict, new_facts: list[dict], known_ids: set[str]) -> int:
    """
    Insert facts not already known into a staging dict. Returns count added.
    :param staging: dict of fact_unique_id -> fact_dict representing the current staging area.
    :param new_facts: list of fact dicts to consider for addition to staging.
    :param known_ids: set of fact_unique_id strings representing facts already known (in session state or database).
    :return: The number of facts added to staging.
    This function checks each fact in new_facts against known_ids and the keys of staging.
    If a fact's unique ID is not in either, it is added to staging with its unique ID as the key.
    This ensures that only truly new facts are staged for potential addition to session state and the database,
    preventing duplicates.
    """
    added = 0
    for f in new_facts:
        fid = f["fact_unique_id"]
        if fid not in known_ids and fid not in staging:
            staging[fid] = f
            added += 1
    return added
