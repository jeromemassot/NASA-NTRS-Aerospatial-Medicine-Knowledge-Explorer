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
agents/faqs_clients.py

Lazy-initialized Firestore client for the FAQs collection, plus a
process-cached, case-insensitive lookup of the condition names actually
stored in that collection.

The FAQ documents' "condition" field is capitalized (e.g. "Hip Infection"),
but a user's query — and any condition name an LLM extracts from it — may
use any casing. Firestore has no case-insensitive equality operator, so the
distinct condition values are read once, cached for the life of the process,
and used to resolve a candidate name to its exact on-disk casing before it
is used in a `WHERE condition == ...` filter.
"""

import threading

from google.cloud import firestore
from google.genai.types import EmbedContentConfig

from .clients import _clients
from .config import EMBEDDING_MODEL, FAQS_COLLECTION, FAQS_DATABASE_ID, PROJECT_ID
from .helpers import first_embedding

_faqs_db: firestore.Client | None = None
_condition_case_map: dict[str, str] | None = None
_init_lock = threading.Lock()


def get_faqs_db() -> firestore.Client:
    """
    Get the shared Firestore client for the FAQs database, initializing it if needed.
    :return: A Firestore client scoped to the FAQs database (separate from the
        Spanner knowledge graph used by the rest of the pipeline).
    """
    global _faqs_db
    if _faqs_db is None:
        with _init_lock:
            if _faqs_db is None:
                _faqs_db = firestore.Client(project=PROJECT_ID, database=FAQS_DATABASE_ID)
    return _faqs_db


def embed_for_faqs(query_text: str) -> list[float]:
    """
    Embed a query with the same model config used to generate the FAQ
    collection's stored embeddings (SEMANTIC_SIMILARITY task type, 768
    output dimensions) — the search config must match the ingestion config
    or the resulting cosine distances are not meaningful.
    :param query_text: The user's natural language query.
    :return: The embedding vector as a list of floats.
    """
    client, _ = _clients()
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query_text,
        config=EmbedContentConfig(
            task_type="SEMANTIC_SIMILARITY",
            output_dimensionality=768,
        ),
    )
    return first_embedding(result)


def resolve_condition_case(condition_name: str) -> str | None:
    """
    Case-insensitively resolve a candidate condition name to its exact-case
    form as stored in the FAQs collection's "condition" field.

    Builds and caches a {lowercase: canonical-case} map from the collection
    on first call (reading only the "condition" field to minimize transfer);
    every subsequent call is a plain dict lookup for the life of the process.

    :param condition_name: A condition name in any casing (e.g. as extracted
        by an LLM from the user's query).
    :return: The canonical-case condition string as stored in Firestore, or
        None if no FAQ document has a matching condition.
    """
    global _condition_case_map
    if _condition_case_map is None:
        # Resolve the Firestore client before taking _init_lock — get_faqs_db()
        # acquires the same lock, and threading.Lock is not reentrant, so
        # calling it from inside this "with" block would deadlock the thread.
        db = get_faqs_db()
        with _init_lock:
            if _condition_case_map is None:
                docs = db.collection(FAQS_COLLECTION).select(["condition"]).stream()
                case_map: dict[str, str] = {}
                for doc in docs:
                    value = (doc.to_dict() or {}).get("condition")
                    if value:
                        case_map.setdefault(value.strip().lower(), value)
                _condition_case_map = case_map

    return _condition_case_map.get(condition_name.strip().lower())
