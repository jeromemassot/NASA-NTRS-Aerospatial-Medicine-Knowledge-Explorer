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
agents/tools.py

Tool functions for the Spanner knowledge-base branch.

Most run inside deterministic ToolAgents (tool_agent.py), which call them
with only `tool_context`: initialize_query, search_atomic_facts,
expand_via_graph, search_with_higher_k, merge_expansion_results.
confirm_context_sufficient / request_more_context are the
context_checker_agent's decision tools; both end its turn without a
follow-up LLM call. context_summary_json / all_facts_json are plain
functions that prompts.py injects into the checker and synthesis
instructions, so those agents need no extra tool round-trip to read state.
"""

import asyncio
import json
from collections.abc import Mapping

from google.adk.tools import ToolContext
from google.cloud import spanner

from .clients import _clients, embed

from .config import AF, CS, EFI, GHF, Q, SBF, TKD, TKF
"""
Reminder:
Q   = "user_query"              # str
AF  = "atomic_facts"            # dict[fact_unique_id -> fact_dict]
EFI = "expanded_fact_ids"       # list[str]
CS  = "context_sufficient"      # "SUFFICIENT …" | "INSUFFICIENT …"
GHF = "graph_hop_facts"         # dict — staging, cleared after merge
SBF = "similarity_boost_facts"  # dict — staging, cleared after merge
TKD = "top_k_documents"         # int
TKF = "top_k_facts"             # int
"""

from .helpers import add_to_staging, extract_graph_elements, fact_from_graph_row, fact_from_vector_row
from .queries import GRAPH_HOP_SQL, VECTOR_SQL
from .streaming import publish_elements


INITIAL_TOP_K_DOCUMENTS = 5
INITIAL_TOP_K_FACTS     = 10
MAX_TOP_K_DOCUMENTS     = 25
MAX_TOP_K_FACTS         = 60


def initialize_query(tool_context: ToolContext) -> str:
    """
    Store the user's message as the query and reset all retrieval accumulators.
    Runs once at the start of each retrieval session.

    :param tool_context: The ADK ToolContext object; the query is read from its user_content.
    :return: A confirmation message indicating that the query has been initialized and stored in session state.
    """
    parts = tool_context.user_content.parts if tool_context.user_content else None
    query = "".join(part.text or "" for part in parts or []).strip()

    tool_context.state[Q]   = query
    tool_context.state[AF]  = {}
    tool_context.state[EFI] = []
    tool_context.state[GHF] = {}
    tool_context.state[SBF] = {}
    tool_context.state[TKD] = INITIAL_TOP_K_DOCUMENTS
    tool_context.state[TKF] = INITIAL_TOP_K_FACTS
    return f"Session initialized. Query stored: {query!r}"


def _run_vector_search(
    query: str, top_k_documents: int, top_k_facts: int
) -> list[list]:
    """
    Blocking two-tier vector search (embed + Spanner execute_sql). Runs off the
    event loop thread via asyncio.to_thread so it doesn't stall sibling agents
    under a ParallelAgent while it waits on the network.

    :param query: The user's natural language query string.
    :param top_k_documents: Number of top documents to retrieve in tier one.
    :param top_k_facts: Number of top atomic facts to retrieve in tier two.
    :return: Raw Spanner result rows as lists.
    """
    _, db = _clients()
    embedding = embed(query)

    with db.snapshot() as snap:
        return [list(r) for r in snap.execute_sql(
            VECTOR_SQL,
            params={
                "query_embedding": embedding,
                "top_k_documents": top_k_documents,
                "top_k_facts":     top_k_facts,
            },
            param_types={
                "query_embedding": spanner.param_types.Array(spanner.param_types.FLOAT32),
                "top_k_documents": spanner.param_types.INT64,
                "top_k_facts":     spanner.param_types.INT64,
            },
        )]


async def search_atomic_facts(tool_context: ToolContext) -> str:
    """
    Embed the stored query with gemini-embedding-2 and run a two-tier cosine similarity
    search over Spanner: first filters to the most relevant Documents by
    abstract embedding, then retrieves the top atomic facts within those
    documents by fact embedding. Merges results (deduplicated by UUID) into
    the session's atomic_facts accumulator.

    Uses the query and top-k values initialize_query stored in state.

    :param tool_context: The ADK ToolContext object, which provides access to session state and other utilities.
    :return: A summary string indicating:
        - how many facts were retrieved,
        - how many were new, and
        - the total number of unique facts now in context.
    """
    query           = tool_context.state.get(Q, "")
    top_k_documents = max(1, min(int(tool_context.state.get(TKD, INITIAL_TOP_K_DOCUMENTS)), MAX_TOP_K_DOCUMENTS))
    top_k_facts     = max(1, min(int(tool_context.state.get(TKF, INITIAL_TOP_K_FACTS)), MAX_TOP_K_FACTS))

    rows = await asyncio.to_thread(_run_vector_search, query, top_k_documents, top_k_facts)

    current: dict = dict(tool_context.state.get(AF, {}))
    new_facts: list[dict] = []
    for row in rows:
        fid = row[0]
        if fid not in current:
            fact = fact_from_vector_row(row)
            current[fid] = fact
            new_facts.append(fact)

    tool_context.state[AF]  = current
    tool_context.state[TKD] = top_k_documents
    tool_context.state[TKF] = top_k_facts

    publish_elements(tool_context.session.id, extract_graph_elements(new_facts))
    added = len(new_facts)

    return (
        f"Vector search complete — "
        f"returned {len(rows)} facts, {added} new, "
        f"{len(current)} unique facts in context."
    )


CHECKER_MAX_FACTS = 30

# Caps chosen from a worst-case replay of 15 representative questions (initial
# search + 3 refinement rounds, see EVALUATION.md task 12):
#   - one graph hop returned up to 204 facts (median 73); keeping the 50
#     closest left the synthesis input identical for every question;
#   - synthesis received up to 480 facts / 172k chars (median 248 / 94k);
#     the 120 closest bring that to at most 85k chars (median 56k).
GRAPH_HOP_MAX_FACTS = 50
SYNTHESIS_MAX_FACTS = 120


def context_summary_json(state: Mapping) -> str:
    """
    JSON summary of the current atomic facts for the sufficiency check:
    the original query, the fact count and up to CHECKER_MAX_FACTS facts
    sorted by cosine distance, each with its topics, condition title,
    distance and retrieval method (vector search vs. graph hop).

    :param state: Session state (read-only).
    :return: The JSON string injected into context_checker_agent's instruction.
    """
    facts   = state.get(AF, {})
    sorted_ = sorted(facts.values(), key=lambda f: f.get("fact_distance", 999))

    return json.dumps({
        "query":       state.get(Q, ""),
        "total_facts": len(facts),
        "facts": [
            {
                "atomic_fact":    f["atomic_fact"],
                "topics":         f.get("topics", ""),
                "document_title": f.get("document_title", ""),
                "distance":       round(f.get("fact_distance", 999), 4),
                "method":         f.get("retrieval_method", ""),
            }
            for f in sorted_[:CHECKER_MAX_FACTS]
        ],
    }, ensure_ascii=False)


def confirm_context_sufficient(reason: str, tool_context: ToolContext) -> str:
    """
    Record that the facts are SUFFICIENT to answer the query and stop the
    refinement loop: no further expansion round runs.

    :param reason: One sentence explaining why the facts are sufficient.
    :param tool_context: Injected by ADK.
    :return: Confirmation of the verdict.
    """
    tool_context.state[CS] = f"SUFFICIENT — {reason.strip()}"
    tool_context.actions.escalate = True
    tool_context.actions.skip_summarization = True
    return "Context sufficient; refinement loop stopped."


def request_more_context(reason: str, tool_context: ToolContext) -> str:
    """
    Record that the facts are INSUFFICIENT; the refinement loop then runs
    another graph-hop + similarity-boost expansion round (up to its cap).

    :param reason: One sentence explaining what is missing.
    :param tool_context: Injected by ADK.
    :return: Confirmation of the verdict.
    """
    tool_context.state[CS] = f"INSUFFICIENT — {reason.strip()}"
    tool_context.actions.skip_summarization = True
    return "Context insufficient; another expansion round will run."


def _run_graph_hop(query: str, fact_unique_ids: list[str], skip_fact_ids: list[str]) -> list[list]:
    """
    Blocking property-graph traversal query (embed + Spanner execute_sql). Runs
    off the event loop thread via asyncio.to_thread so it doesn't stall the
    sibling similarity_boost_agent under a ParallelAgent while it waits on
    the network.

    :param query: The user's query, embedded to score each neighbor fact.
    :param fact_unique_ids: Fact IDs to expand from via MedicalKnowledgeGraph.
    :param skip_fact_ids: Fact IDs to exclude (already visited / in context).
    :return: Raw Spanner result rows as lists: the GRAPH_HOP_MAX_FACTS
        neighbor facts closest to the query, nearest first.
    """
    _, db = _clients()
    embedding = embed(query)
    with db.snapshot() as snap:
        return [list(r) for r in snap.execute_sql(
            GRAPH_HOP_SQL,
            params={
                "fact_unique_ids": fact_unique_ids,
                "skip_fact_ids":   skip_fact_ids,
                "query_embedding": embedding,
                "max_hop_facts":   GRAPH_HOP_MAX_FACTS,
            },
            param_types={
                "fact_unique_ids": spanner.param_types.Array(spanner.param_types.STRING),
                "skip_fact_ids":   spanner.param_types.Array(spanner.param_types.STRING),
                "query_embedding": spanner.param_types.Array(spanner.param_types.FLOAT32),
                "max_hop_facts":   spanner.param_types.INT64,
            },
        )]


async def expand_via_graph(tool_context: ToolContext) -> str:
    """
    Property-graph traversal from every fact currently in the atomic facts context.

    :param tool_context: The ADK ToolContext object, which provides access to session state and other utilities.
    :return: A summary string indicating:
        - how many facts were traversed,
        - how many neighbor facts were found, and
        - how many were new after deduplication.

    For each un-visited fact, traverses MedicalKnowledgeGraph
    (AtomicFact -[:BelongsToDocument]-> Document -[:HasFact]-> AtomicFact)
    to fetch sibling facts in the same document.
    Keeps only the GRAPH_HOP_MAX_FACTS neighbor facts closest to the query.
    Tracks visited fact IDs in state to prevent re-traversal across iterations.
    Stages new facts in state["graph_hop_facts"] (merged by orchestrator later).
    """
    query = tool_context.state.get(Q, "")
    if not query:
        return "Error: user_query not in session state; initialize_query has not run."

    current: dict  = tool_context.state.get(AF, {})
    expanded: list = list(tool_context.state.get(EFI, []))
    expanded_set   = set(expanded)

    to_expand = [
        fid
        for fid in current
        if fid not in expanded_set
    ]

    if not to_expand:
        return "All facts in context already graph-traversed. No new neighbors."

    # Skip list = already expanded + currently in context (prevents cycles/duplicates)
    known_ids = set(current.keys())
    skip_ids  = list(expanded_set | known_ids)

    rows = await asyncio.to_thread(_run_graph_hop, query, to_expand, skip_ids)

    staging: dict = {}
    added = add_to_staging(staging, [fact_from_graph_row(r) for r in rows], known_ids)

    tool_context.state[GHF] = staging
    tool_context.state[EFI] = list(expanded_set | set(to_expand))

    publish_elements(tool_context.session.id, extract_graph_elements(list(staging.values())))

    return (
        f"Graph hop: traversed {len(to_expand)} facts, "
        f"{len(rows)} neighbor facts found, {added} new staged."
    )


async def search_with_higher_k(tool_context: ToolContext) -> str:
    """
    Re-run vector similarity search with top_k parameters increased by 50%
    to surface atomic facts that were just beyond the initial search radius.
    Stages new facts in state["similarity_boost_facts"] (merged later).

    :param tool_context: The ADK ToolContext object, which provides access to session state and other utilities.
    :return: A summary string indicating:
        - the new top_k values used,
        - how many facts were retrieved,
        - how many were new after deduplication, and
        - the total number of unique facts now staged for merging.
    """
    query = tool_context.state.get(Q, "")
    if not query:
        return "Error: user_query not in session state; initialize_query has not run."

    current: dict = tool_context.state.get(AF, {})
    prev_tkd = int(tool_context.state.get(TKD, INITIAL_TOP_K_DOCUMENTS))
    prev_tkf = int(tool_context.state.get(TKF, INITIAL_TOP_K_FACTS))

    top_k_documents = min(int(prev_tkd * 1.5) + 3, 30)
    top_k_facts     = min(int(prev_tkf * 1.5) + 5, 70)

    rows = await asyncio.to_thread(_run_vector_search, query, top_k_documents, top_k_facts)

    known_ids = set(current.keys())
    staging: dict = {}
    added = add_to_staging(staging, [fact_from_vector_row(r) for r in rows], known_ids)

    tool_context.state[SBF] = staging
    tool_context.state[TKD] = top_k_documents
    tool_context.state[TKF] = top_k_facts

    publish_elements(tool_context.session.id, extract_graph_elements(list(staging.values())))

    return (
        f"Similarity boost: top_k_facts {prev_tkf}→{top_k_facts}, "
        f"{len(rows)} facts retrieved, {added} new staged."
    )


def merge_expansion_results(tool_context: ToolContext) -> str:
    """
    Merge the staged facts from graph_hop_facts and similarity_boost_facts
    into the main atomic_facts accumulator, enforcing deduplication by UUID.
    Clears both staging areas after merging.

    :param tool_context: The ADK ToolContext object, which provides access to session state and other utilities.
    :return: A summary string indicating:
        - how many new unique facts were added from each expansion method, and
        - the new total number of unique facts in context after the merge.
    """
    current: dict       = dict(tool_context.state.get(AF, {}))
    graph_staged: dict  = tool_context.state.get(GHF, {})
    boost_staged: dict  = tool_context.state.get(SBF, {})

    added = 0
    for fid, fdata in {**graph_staged, **boost_staged}.items():
        if fid not in current:
            current[fid] = fdata
            added += 1

    tool_context.state[AF]  = current
    tool_context.state[GHF] = {}
    tool_context.state[SBF] = {}

    return (
        f"Merge complete — "
        f"{len(graph_staged)} from graph hop + {len(boost_staged)} from similarity boost → "
        f"{added} new unique facts added. Total context: {len(current)} facts."
    )


def all_facts_json(state: Mapping) -> str:
    """
    JSON of the SYNTHESIS_MAX_FACTS accumulated atomic facts closest to the
    query, for answer synthesis, sorted by cosine distance, with the source
    chunks' content for grounding and the final context_checker_agent verdict
    for calibrating confidence language. "total_facts" still counts every
    accumulated fact and "facts_omitted" how many were left out.

    Without the cap, a long refinement loop could pass up to ~480 facts
    (~172k chars) and slow the synthesis call's time to first token.

    Many facts come from the same chunk, so each chunk's text is listed once
    under "sources" and facts refer to it by id. Repeating it per fact made
    the synthesis prompt ~2.4x larger (e.g. 221 facts from 47 chunks:
    ~200k chars instead of ~86k), and prompt size drives the single
    synthesis call's time to first token.

    :param state: Session state (read-only).
    :return: The JSON string injected into synthesis_agent's instruction.
    """
    facts   = state.get(AF, {})
    sorted_ = sorted(facts.values(), key=lambda f: f.get("fact_distance", 999))[:SYNTHESIS_MAX_FACTS]

    source_ids: dict[str, str] = {}
    sources: list[dict] = []
    fact_rows: list[dict] = []
    for f in sorted_:
        doc_key = f.get("document_id") or f.get("document_abstract", "")
        if doc_key not in source_ids:
            source_ids[doc_key] = f"S{len(source_ids) + 1}"
            sources.append({
                "id":                source_ids[doc_key],
                "document_title":    f.get("document_title", ""),
                "document_abstract": f.get("document_abstract", ""),
            })
        fact_rows.append({
            "atomic_fact":    f["atomic_fact"],
            "topics":         f.get("topics", ""),
            "document_title": f.get("document_title", ""),
            "source":         source_ids[doc_key],
            "distance":       round(f.get("fact_distance", 999), 4),
            "method":         f.get("retrieval_method", ""),
        })

    return json.dumps({
        "query":              state.get(Q, ""),
        "context_sufficient": state.get(CS, ""),
        "total_facts":        len(facts),
        "facts_omitted":      len(facts) - len(fact_rows),
        "facts":              fact_rows,
        "sources":            sources,
    }, ensure_ascii=False)
