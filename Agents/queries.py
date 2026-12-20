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
agents/queries.py

Spanner SQL queries used by the retrieval tools.
"""

# Two-tier vector search: documents by abstract → atomic facts by fact embedding.
VECTOR_SQL = """
WITH TopDocuments AS (
    SELECT
        d.document_id,
        d.title,
        d.abstract,
        APPROX_COSINE_DISTANCE(
            d.abstract_embedding,
            @query_embedding,
            options => JSON '{"num_leaves_to_search": 10}'
        ) AS document_distance
    FROM Documents@{FORCE_INDEX=DocumentsAbstractEmbeddingIdx} d
    WHERE d.abstract_embedding IS NOT NULL
    ORDER BY document_distance
    LIMIT @top_k_documents
),
TopFacts AS (
    SELECT
        af.fact_unique_id,
        af.atomic_fact,
        af.topics,
        COSINE_DISTANCE(af.embedding, @query_embedding) AS fact_distance,
        td.document_id,
        td.title              AS document_title,
        td.abstract           AS document_abstract,
        td.document_distance
    FROM TopDocuments td
    JOIN AtomicFacts af
        ON af.document_id = td.document_id
    ORDER BY fact_distance
    LIMIT @top_k_facts
)
SELECT
    fact_unique_id,
    atomic_fact,
    topics,
    fact_distance,
    document_id,
    document_title,
    document_abstract,
    document_distance
FROM TopFacts
ORDER BY fact_distance
"""

# Direct ANN vector search over AtomicFacts using AtomicFactsEmbeddingIdx.
FACT_VECTOR_SQL = """
WITH TopFacts AS (
    SELECT
        af.document_id,
        af.fact_unique_id,
        af.atomic_fact,
        af.topics,
        APPROX_COSINE_DISTANCE(
            af.embedding,
            @query_embedding,
            options => JSON '{"num_leaves_to_search": 10}'
        ) AS fact_distance
    FROM AtomicFacts@{FORCE_INDEX=AtomicFactsEmbeddingIdx} af
    ORDER BY fact_distance
    LIMIT @top_k_facts
)
SELECT
    tf.fact_unique_id,
    tf.atomic_fact,
    tf.topics,
    tf.fact_distance,
    tf.document_id,
    d.title    AS document_title,
    d.abstract AS document_abstract,
    IF(
        d.abstract_embedding IS NOT NULL,
        COSINE_DISTANCE(d.abstract_embedding, @query_embedding),
        1.0
    ) AS document_distance
FROM TopFacts tf
JOIN Documents d
    ON d.document_id = tf.document_id
ORDER BY tf.fact_distance
"""

# 2-hop property-graph traversal: AtomicFact → Document → sibling AtomicFacts.
# Each neighbor fact is scored against the query and only the @max_hop_facts
# closest are returned.
GRAPH_HOP_SQL = """
WITH NeighborFacts AS (
    SELECT DISTINCT
        gt.document_id,
        gt.fact_unique_id,
        gt.atomic_fact,
        gt.topics,
        gt.document_title,
        gt.document_abstract
    FROM GRAPH_TABLE(
        MedicalKnowledgeGraph
        MATCH (f1:AtomicFact)-[:BelongsToDocument]->(d:Document)-[:HasFact]->(f2:AtomicFact)
        WHERE f1.fact_unique_id IN UNNEST(@fact_unique_ids)
          AND f2.fact_unique_id != f1.fact_unique_id
          AND f2.fact_unique_id NOT IN UNNEST(@skip_fact_ids)
        COLUMNS (
            f2.document_id    AS document_id,
            f2.fact_unique_id AS fact_unique_id,
            f2.atomic_fact    AS atomic_fact,
            f2.topics         AS topics,
            d.title           AS document_title,
            d.abstract        AS document_abstract
        )
    ) AS gt
)
SELECT
    nf.fact_unique_id,
    nf.atomic_fact,
    nf.topics,
    COSINE_DISTANCE(af.embedding, @query_embedding) AS fact_distance,
    nf.document_id,
    nf.document_title,
    nf.document_abstract,
    IF(
        d.abstract_embedding IS NOT NULL,
        COSINE_DISTANCE(d.abstract_embedding, @query_embedding),
        1.0
    ) AS document_distance
FROM NeighborFacts nf
JOIN AtomicFacts af
    ON  af.document_id    = nf.document_id
    AND af.fact_unique_id = nf.fact_unique_id
JOIN Documents d
    ON d.document_id = nf.document_id
ORDER BY fact_distance
LIMIT @max_hop_facts
"""
