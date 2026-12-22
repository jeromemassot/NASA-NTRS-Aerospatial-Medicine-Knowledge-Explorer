"""Shared fixtures. Every test runs on temporary files, without network access.

The `isolated` fixture applies to all tests: it redirects each path used by the code
(.env, chat database, Knowledge Base) to a temporary folder and blocks connections to
other machines, so running the tests can never change real data or call Vertex AI.
"""
import json
import os
import socket
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

import chatbot
import explorer
import external_documents
import parsing
import semantic_index
import settings

# Ensure Agents.config can be imported during test collection when Agents/.env is absent (e.g. CI).
os.environ.setdefault('GOOGLE_CLOUD_PROJECT', 'test-project')

LOOPBACK = {'127.0.0.1', '::1', 'localhost'}
ENV_TEXT = ('# Project\nGOOGLE_CLOUD_PROJECT=test-project\nGOOGLE_CLOUD_LOCATION=test-region\n\n'
            '# Chat\nSEMANTIC_TOP_K=2\nAPI_KEY=hunter2\n')

# Collection documents, and related documents that are not in the collection.
BONE, MUSCLE, RADIATION = '20000000001', '20000000002', '20000000003'
EVENT, EXT_WITH_PDF, EXT_MISSING = '19990000001', '19990000002', '19990000003'


def axis(i):
    """Unit vector along one dimension: axis(i) and axis(j) have similarity 0 if i != j."""
    v = np.zeros(semantic_index.DIMENSIONS, dtype=np.float32)
    v[i] = 1
    return v


def related(*items):
    return json.dumps([{'id': i, 'title': t} for i, t in items])


def make_doc(doc_id, **fields):
    """A document as written by the notebook; list fields of the NTRS metadata are JSON strings."""
    return {'Document ID': doc_id, 'Document Type': 'JOURNAL_ARTICLE', 'Title': f'Title {doc_id}',
            'Author Names': '[]', 'Abstract': f'Abstract {doc_id}', 'Publications': '[]', 'Meetings': '[]',
            'Subject Categories': '[]', 'Related Documents': '[]',
            'Record URL': f'https://ntrs.nasa.gov/citations/{doc_id}', **fields}


def sample_documents():
    return [
        make_doc(BONE, **{
            'Title': 'Bone loss in orbit', 'Author Names': '["Smith, Jane", "Doe, Al", "Roe, Bo", "Poe, Cy"]',
            'Abstract': 'Astronauts lose bone, "quickly".',
            'Publications': '[{"publicationDate": "2001-05-06T00:00:00", "publicationName": "Bone Journal"}]',
            'Subject Categories': '["Aerospace Medicine"]',
            'Related Documents': related((MUSCLE, 'Muscle atrophy'), (EVENT, 'Proceedings of the Space Symposium'),
                                         (EXT_MISSING, 'Lost memo')),
            'Keywords': ['Bone', 'Microgravity'],
            'atomic_facts': [{'atomic_fact': 'Bone is lost.', 'topics': 'bone', 'key_elements': ['calcium']}],
            'qas': [{'question': 'Is bone lost?', 'answer': 'Yes.'}],
            'abstract_embeddings': axis(0).tolist()}),
        make_doc(MUSCLE, **{
            'Document Type': 'CONFERENCE_PAPER', 'Title': 'Muscle atrophy', 'Author Names': '["Lee, Kim"]',
            'Abstract': 'Muscles shrink.', 'Meetings': '[{"name": "Muscle Meeting", "startDate": "1995-01-02"}]',
            'Subject Categories': '["Life Sciences"]',
            'Related Documents': related((EVENT, 'Proceedings of the Space Symposium'), (EXT_WITH_PDF, 'Some report')),
            'Keywords': ['Muscle', 'Microgravity'], 'PDF URL': 'https://example.org/muscle.pdf',
            'abstract_embeddings': axis(1).tolist()}),
        make_doc(RADIATION, **{
            'Title': 'Radiation <i>risks</i>', 'Abstract': float('nan'), 'Keywords': ['Radiation'],
            'atomic_facts': None, 'qas': None, 'abstract_embeddings': None}),
    ]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Temporary copies of every file the code uses. Returns their locations."""
    env = tmp_path / '.env'
    env.write_text(ENV_TEXT, encoding='utf-8')
    monkeypatch.setattr(settings, 'ENV_PATH', env)
    for name in ('GOOGLE_CLOUD_PROJECT', 'GOOGLE_CLOUD_LOCATION', 'SEMANTIC_TOP_K', 'API_KEY',
                 'LOCAL_MODEL_URL', 'LOCAL_MODEL_API_KEY', 'LOCAL_MODEL_NAME'):
        monkeypatch.delenv(name, raising=False)

    kb = tmp_path / 'NASA'
    csv_dir, pdf, documents, db = kb / 'csv', kb / 'pdf', kb / 'json' / 'documents.jsonl', tmp_path / 'chat.db'
    for folder in (csv_dir, pdf, documents.parent):
        folder.mkdir(parents=True)
    main_csv, urls = csv_dir / 'main.csv', csv_dir / 'urls.csv'
    ext_csv, ext_urls = csv_dir / 'ext.csv', csv_dir / 'ext-urls.csv'
    for module, values in {
        explorer: {'PDF_URLS_PATH': urls, 'EXT_PDF_URLS_PATH': ext_urls, 'PDF_DIR': pdf, 'DOCUMENTS_PATH': documents},
        parsing: {'CSV_PATH': main_csv, 'OUT_CSV': urls, 'EXT_CSV_PATH': ext_csv, 'EXT_OUT_CSV': ext_urls,
                  'PDF_DIR': pdf, 'ERROR_LOG': kb / 'errors.log', 'DELAY': 0},
        external_documents: {'CSV_PATH': main_csv, 'OUT_CSV': ext_csv},
        semantic_index: {'DOCUMENTS_PATH': documents, 'INDEX_PATH': kb / 'index' / 'abstracts.npz',
                         '_client': None, '_client_key': None},
        chatbot: {'DB_PATH': db},
    }.items():
        for name, value in values.items():
            monkeypatch.setattr(module, name, value)
    # The default path was bound when the class was defined: changing DB_PATH is not enough.
    monkeypatch.setattr(chatbot.SessionStore.__init__, '__defaults__', (db,))
    semantic_index.embed_query.cache_clear()

    connect, getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def check(host):
        if host not in LOOPBACK:
            raise AssertionError(f'a test tried to reach {host}')

    def local_connect(self, address):
        check(address[0])
        return connect(self, address)

    def local_getaddrinfo(host, *args, **kwargs):
        check(host)
        return getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, 'connect', local_connect)
    monkeypatch.setattr(socket, 'getaddrinfo', local_getaddrinfo)
    return SimpleNamespace(env=env, kb=kb, pdf=pdf, documents=documents, db=db, main_csv=main_csv, urls=urls,
                           ext_csv=ext_csv, ext_urls=ext_urls, index=kb / 'index' / 'abstracts.npz',
                           errors=kb / 'errors.log')


@pytest.fixture
def write_documents(isolated):
    def write(docs):
        isolated.documents.write_text(''.join(json.dumps(d) + '\n' for d in docs), encoding='utf-8')
    return write


@pytest.fixture
def collection(isolated, write_documents):
    """The sample documents, with a local PDF for one of them and for one external document."""
    write_documents(sample_documents())
    for doc_id in (BONE, EXT_WITH_PDF):
        (isolated.pdf / f'{doc_id}.pdf').write_bytes(b'%PDF-' + doc_id.encode())
    return isolated


def text_chunk(text):
    return SimpleNamespace(text=text, function_calls=None)


def search_chunk(**args):
    return SimpleNamespace(text=None, function_calls=[SimpleNamespace(args=args)])


class FakeGemini:
    """Replaces the Vertex AI client. `replies` holds the chunks of each successive response;
    an exception among them is raised at that point. Calls are recorded in `calls`."""

    def __init__(self):
        self.models, self.replies, self.calls, self.embedded = self, [], [], []
        self.query_vector = axis(0)

    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        for chunk in self.replies.pop(0):
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def embed_content(self, **kwargs):
        self.embedded.append(kwargs)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=self.query_vector.tolist())])


@pytest.fixture
def gemini(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(chatbot, 'get_client', lambda: fake)
    monkeypatch.setattr(semantic_index, 'get_client', lambda: fake)
    return fake


@pytest.fixture
def serve():
    """Start the explorer server on a free port: serve(chatbot=..., ...) -> port."""
    servers = []

    def start(**attributes):
        # A subclass, so that the state of a test does not stay on explorer.Handler.
        server = ThreadingHTTPServer(('127.0.0.1', 0), type('TestHandler', (explorer.Handler,), attributes))
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
        thread.start()
        servers.append((server, thread))
        return server.server_address[1]

    yield start
    for server, thread in servers:
        server.shutdown()
        thread.join()
        server.server_close()
