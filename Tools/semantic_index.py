"""Exact semantic search over the abstract embeddings of documents.jsonl.

The vectors are stored in index/abstracts.npz (unit-length float32, so cosine
similarity is a dot product). The index is rebuilt automatically when
documents.jsonl changes; documents without an embedding are left out.

Queries are embedded with Gemini on Vertex AI, using GOOGLE_CLOUD_PROJECT and
GOOGLE_CLOUD_LOCATION from .env and your Google Cloud application default credentials.

Usage:
    python Tools/semantic_index.py                       # build or refresh the index
    python Tools/semantic_index.py "bone loss in orbit"  # search it
"""
import io
import json
import os
import sys
import threading
from functools import lru_cache
from typing import Any

import numpy as np
from opentelemetry import trace

import settings
from ntrs import DOCUMENTS_PATH, INDEX_PATH

# Must match the model and size used for the abstracts in the Knowledge Base notebook:
# vectors from different models are not comparable.
MODEL = 'gemini-embedding-2'
DIMENSIONS = 768


def source_stamp() -> str:
    """Identify the current version of documents.jsonl."""
    stat = DOCUMENTS_PATH.stat()
    return f'{stat.st_size}:{stat.st_mtime_ns}'


def normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def build_index() -> tuple[list[str], np.ndarray]:
    """Write the index from documents.jsonl and return (ids, vectors)."""
    stamp = source_stamp()
    ids: list[str] = []
    raw_vectors: list[np.ndarray] = []
    with DOCUMENTS_PATH.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc.get('abstract_embeddings'):
                ids.append(str(doc['Document ID']))
                raw_vectors.append(np.array(doc['abstract_embeddings'], dtype=np.float32))
    if not ids:
        raise ValueError(f'no abstract embeddings in {DOCUMENTS_PATH.name}')
    vectors = normalize(np.stack(raw_vectors))
    if vectors.shape[1] != DIMENSIONS:
        raise ValueError(f'expected {DIMENSIONS} dimensions, found {vectors.shape[1]}')
    INDEX_PATH.parent.mkdir(exist_ok=True)
    tmp = INDEX_PATH.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, ids=np.array(ids), vectors=vectors, stamp=np.array(stamp))
    os.replace(tmp, INDEX_PATH)  # never leaves a half-written index
    return ids, vectors


def load_index_from_gcs(gcs_uri: str) -> tuple[list[str], np.ndarray]:
    """Download and load (ids, vectors) from a gs://bucket/path .npz object."""
    if not gcs_uri.startswith('gs://') or '/' not in gcs_uri[5:]:
        raise ValueError(f'Invalid GCS URI: {gcs_uri}')
    bucket_name, blob_name = gcs_uri[5:].split('/', 1)
    from google.cloud import storage
    blob = storage.Client().bucket(bucket_name).blob(blob_name)
    with np.load(io.BytesIO(blob.download_as_bytes())) as data:
        return data['ids'].tolist(), data['vectors']


def load_index() -> tuple[list[str], np.ndarray]:
    """Return (ids, vectors), loading from INDEX_GCS_URI if set, else local INDEX_PATH."""
    gcs_uri = os.environ.get('INDEX_GCS_URI', '').strip()
    if gcs_uri:
        return load_index_from_gcs(gcs_uri)
    if INDEX_PATH.exists():
        with np.load(INDEX_PATH) as data:
            if str(data['stamp']) == source_stamp():
                return data['ids'].tolist(), data['vectors']
    return build_index()


_client: Any = None
_client_key: tuple[str, str] | None = None
_client_lock = threading.Lock()


def get_client() -> Any:
    """Return the Vertex AI client, recreated if the project or location changed in .env."""
    global _client, _client_key
    key = settings.get('GOOGLE_CLOUD_PROJECT'), settings.get('GOOGLE_CLOUD_LOCATION')
    with _client_lock:
        if key != _client_key:
            from google import genai
            _client, _client_key = genai.Client(vertexai=True, project=key[0], location=key[1]), key
        return _client


@lru_cache(maxsize=256)
def embed_query(text: str) -> np.ndarray:
    """Return the unit-length embedding of a query (one Vertex AI call, then cached)."""
    from google.genai.types import EmbedContentConfig
    with trace.get_tracer(__name__).start_as_current_span(
        'semantic_index.embed_query', attributes={'app.model': MODEL}
    ):
        response = get_client().models.embed_content(
            model=MODEL, contents=[text], config=EmbedContentConfig(output_dimensionality=DIMENSIONS))
    return normalize(np.array(response.embeddings[0].values, dtype=np.float32))


class SemanticIndex:
    def __init__(self) -> None:
        self.ids, self.vectors = load_index()

    def search(self, text: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        """Return the k closest documents as [(doc_id, cosine similarity)], best first.

        allowed: set of document ids to search in (default: all).
        """
        with trace.get_tracer(__name__).start_as_current_span('semantic_index.search') as span:
            rows = np.arange(len(self.ids)) if allowed is None else \
                np.array([i for i, doc_id in enumerate(self.ids) if doc_id in allowed], dtype=int)
            span.set_attribute('app.top_k', k)
            span.set_attribute('app.candidate_count', int(rows.size))
            if not rows.size:
                span.set_attribute('app.result_count', 0)
                return []
            scores = self.vectors[rows] @ embed_query(text)
            results = [(self.ids[rows[i]], float(scores[i])) for i in np.argsort(-scores)[:k]]
            span.set_attribute('app.result_count', len(results))
            return results


def main() -> None:
    index = SemanticIndex()
    print(f'{len(index.ids)} abstracts indexed in {INDEX_PATH}')
    if len(sys.argv) > 1:
        for doc_id, score in index.search(' '.join(sys.argv[1:]), settings.top_k()):
            print(f'{score:.3f}  {doc_id}')


if __name__ == '__main__':
    main()
