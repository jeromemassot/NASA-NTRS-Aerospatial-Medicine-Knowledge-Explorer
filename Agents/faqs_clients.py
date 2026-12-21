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

Lazy-initialized Firestore client for the NASA Space Medicine FAQs collection
and query embedding helper matching the ingestion config.
"""

import threading

from google.cloud import firestore
from google.genai.types import EmbedContentConfig

from .clients import _clients
from .config import EMBEDDING_MODEL, FAQS_DATABASE_ID, PROJECT_ID
from .helpers import first_embedding

_faqs_db: firestore.Client | None = None
_init_lock = threading.Lock()


def get_faqs_db() -> firestore.Client:
    """
    Get the shared Firestore client for the FAQs database, initializing it if needed.
    :return: A Firestore client scoped to FAQS_DATABASE_ID (nasa-db).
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
    collection's stored embeddings (gemini-embedding-2, 768 dimensions).
    :param query_text: The user's natural language query.
    :return: The embedding vector as a list of floats.
    """
    client, _ = _clients()
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query_text,
        config=EmbedContentConfig(output_dimensionality=768),
    )
    return first_embedding(result)
