"""Semantic similarity search over the NASA Space Medicine FAQs in Firestore."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.api_core.exceptions import DeadlineExceeded, ServiceUnavailable
from google.cloud import firestore
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector
from google.genai.types import EmbedContentConfig
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "ai-for-good-projects")
REGION = os.getenv("GOOGLE_CLOUD_LOCATION", "us")
EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_DATABASE_ID = os.getenv("FIRESTORE_DATABASE_ID", "nasa-db")
DEFAULT_COLLECTION_ID = os.getenv("FIRESTORE_COLLECTION_ID", "faqs")

_genai_client: genai.Client | None = None
_firestore_clients: dict[tuple[str, str], firestore.Client] = {}


def _get_genai_client() -> genai.Client:
    """Lazily initialize and cache the Vertex AI genai client used to embed queries."""
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client(
            project=PROJECT_ID,
            location=REGION,
            vertexai=True,
        )
    return _genai_client


def _get_firestore_client(project_id: str, database_name: str) -> firestore.Client:
    """Lazily initialize and cache a Firestore client per (project_id, database_name)."""
    key = (project_id, database_name)
    client = _firestore_clients.get(key)
    if client is None:
        client = firestore.Client(project=project_id, database=database_name)
        _firestore_clients[key] = client
    return client


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((DeadlineExceeded, ServiceUnavailable)),
)
def _embed_query(query_text: str) -> list[float]:
    """Embed a query string with gemini-embedding-2 (768d), retrying on transient errors."""
    client = _get_genai_client()
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query_text,
        config=EmbedContentConfig(output_dimensionality=768),
    )
    if not result.embeddings or result.embeddings[0].values is None:
        raise ValueError("embed_content returned no embedding vector.")
    return result.embeddings[0].values


def search_faqs_by_similarity(
    query_text: str,
    project_id: str = PROJECT_ID,
    collection_name: str = DEFAULT_COLLECTION_ID,
    database_name: str = DEFAULT_DATABASE_ID,
    top_k: int = 5,
    vector_field: str = "vector",
    distance_measure: DistanceMeasure = DistanceMeasure.COSINE,
) -> list[dict]:
    """
    Search the Firestore FAQs collection by vector similarity between the embedded
    user query and each FAQ's stored embedding.

    Requires a single-field Firestore vector index on `vector_field`.
    """
    if not query_text or not query_text.strip():
        raise ValueError("query_text must be a non-empty string.")

    top_k = max(1, min(int(top_k), 50))
    db = _get_firestore_client(project_id, database_name)
    query_embedding = _embed_query(query_text)

    vector_query = db.collection(collection_name).find_nearest(
        vector_field=vector_field,
        query_vector=Vector(query_embedding),
        limit=top_k,
        distance_measure=distance_measure,
        distance_result_field="vector_distance",
    )

    results = []
    for doc in vector_query.stream():
        data = doc.to_dict() or {}
        results.append({
            "id": doc.id,
            "question": data.get("question"),
            "answer": data.get("answer"),
            "distance": data.get("vector_distance"),
            "document_id": data.get("document_id"),
        })

    results.sort(key=lambda r: r["distance"] if r["distance"] is not None else float("inf"))
    return results
