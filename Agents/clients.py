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
agents/clients.py

Lazy-initialized Google Cloud clients shared across all tool calls.
Both the Vertex AI genai client and the Spanner database handle are
created once on first access and reused for the lifetime of the process.
"""

import threading

from google import genai
from google.cloud import spanner
from google.cloud.spanner_v1.database import Database as SpannerDatabase
from google.genai import types

from .config import AGENT_LOCATION, DATABASE_ID, EMBEDDING_MODEL, INSTANCE_ID, PROJECT_ID
from .helpers import first_embedding
from .retry import RETRY_OPTIONS, install_retry_logging

_genai_client = None
_spanner_db   = None
_init_lock    = threading.Lock()


def _clients() -> tuple[genai.Client, SpannerDatabase]:
    """
    Get the shared genai client and spanner database handle, initializing them if needed.
    Thread-safe: tool calls now run concurrently via asyncio.to_thread, so the
    lazy singleton init is guarded against a double-init race on first access.
    :param: None
    :return: Tuple of (genai client, spanner database handle)
    """
    global _genai_client, _spanner_db
    if _genai_client is None or _spanner_db is None:
        with _init_lock:
            if _genai_client is None:
                install_retry_logging()
                # GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, and GOOGLE_GENAI_USE_VERTEXAI
                # are already set from .env — Client() picks them up automatically.
                # http_options wires in exponential-backoff retry for 429/transient errors.
                _genai_client = genai.Client(
                    vertexai=True,
                    project=PROJECT_ID,
                    location=AGENT_LOCATION,
                    http_options=types.HttpOptions(retry_options=RETRY_OPTIONS),
                )
            if _spanner_db is None:
                # Chain Spanner client → instance → database to get the database handle.
                _spanner_db = (
                    spanner.Client(project=PROJECT_ID)
                    .instance(INSTANCE_ID)
                    .database(DATABASE_ID)
                )
    return _genai_client, _spanner_db


def embed(text: str) -> list[float]:
    """
    Embed text using gemini-embedding-2 (768 dimensions) via the Vertex AI genai client.
    :param text: The text to embed.
    :return: The embedding vector as a list of floats.
    """
    client, _ = _clients()
    return first_embedding(
        client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
    )
