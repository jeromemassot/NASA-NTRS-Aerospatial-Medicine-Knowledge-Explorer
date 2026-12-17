import os

import numpy as np
import pytest

import semantic_index
import settings
from conftest import axis, make_doc


def doc(doc_id, vector):
    return make_doc(doc_id, abstract_embeddings=None if vector is None else np.asarray(vector).tolist())


@pytest.fixture
def query(monkeypatch):
    """Set the embedding of the next queries."""
    def set_vector(vector):
        monkeypatch.setattr(semantic_index, 'embed_query', lambda text: semantic_index.normalize(vector))
    return set_vector


def test_normalize():
    assert semantic_index.normalize(np.array([[3., 4.], [0., 2.]])) == pytest.approx(np.array([[.6, .8], [0., 1.]]))


def test_build_index(isolated, write_documents):
    write_documents([doc('1', axis(0) * 5), doc('2', None), doc(3, axis(1)), make_doc('4')])
    with isolated.documents.open('a') as f:
        f.write('\n')  # blank lines are ignored
    ids, vectors = semantic_index.build_index()
    assert ids == ['1', '3']
    assert vectors.dtype == np.float32
    assert np.array_equal(vectors, np.stack([axis(0), axis(1)]))
    assert [p.name for p in isolated.index.parent.iterdir()] == ['abstracts.npz']  # no temporary file left


@pytest.mark.parametrize('docs, message', [
    ([], 'no abstract embeddings'),
    ([doc('1', None)], 'no abstract embeddings'),
    ([doc('1', [1., 2.])], 'expected 768 dimensions, found 2'),
])
def test_build_index_errors(isolated, write_documents, docs, message):
    write_documents(docs)
    with pytest.raises(ValueError, match=message):
        semantic_index.build_index()
    assert not isolated.index.exists()


def test_load_index_reuses_then_refreshes_the_file(write_documents, monkeypatch):
    write_documents([doc('1', axis(0))])
    semantic_index.load_index()
    with monkeypatch.context() as m:
        m.setattr(semantic_index, 'build_index', lambda: pytest.fail('rebuilt although up to date'))
        ids, vectors = semantic_index.load_index()
    assert ids == ['1'] and np.array_equal(vectors, [axis(0)])
    write_documents([doc('1', axis(0)), doc('2', axis(1))])
    assert semantic_index.load_index()[0] == ['1', '2']


def test_source_stamp_changes_with_the_modification_time(isolated, write_documents):
    write_documents([doc('1', axis(0))])
    before = semantic_index.source_stamp()
    os.utime(isolated.documents, (10**9, 10**9))
    assert semantic_index.source_stamp() != before


def test_search_ranks_filters_and_limits(write_documents, query):
    write_documents([doc('far', axis(1)), doc('near', axis(0)), doc('middle', axis(0) + axis(1))])
    index = semantic_index.SemanticIndex()
    query(axis(0))
    assert [i for i, _ in index.search('q', 10)] == ['near', 'middle', 'far']
    assert [s for _, s in index.search('q', 10)] == pytest.approx([1, .5 ** .5, 0], abs=1e-6)
    assert [i for i, _ in index.search('q', 1)] == ['near']
    assert [i for i, _ in index.search('q', 10, {'far', 'middle', 'unknown'})] == ['middle', 'far']


def test_search_without_candidate_does_not_embed_the_query(write_documents, monkeypatch):
    write_documents([doc('1', axis(0))])
    monkeypatch.setattr(semantic_index, 'embed_query', lambda text: pytest.fail('called'))
    assert semantic_index.SemanticIndex().search('q', 5, {'unknown'}) == []


def test_embed_query_is_normalized_and_cached(gemini):
    gemini.query_vector = axis(3) * 4
    assert np.array_equal(semantic_index.embed_query('q'), axis(3))
    semantic_index.embed_query('q')
    [call] = gemini.embedded
    assert (call['model'], call['contents']) == (semantic_index.MODEL, ['q'])
    assert call['config'].output_dimensionality == semantic_index.DIMENSIONS


def test_get_client_is_recreated_when_the_settings_change(monkeypatch):
    from google import genai
    created = []
    monkeypatch.setattr(genai, 'Client', lambda **kwargs: created.append(kwargs) or object())
    first = semantic_index.get_client()
    assert semantic_index.get_client() is first
    settings.update({'GOOGLE_CLOUD_LOCATION': 'elsewhere'})
    assert semantic_index.get_client() is not first
    assert created == [{'vertexai': True, 'project': 'test-project', 'location': 'test-region'},
                       {'vertexai': True, 'project': 'test-project', 'location': 'elsewhere'}]


def test_main(write_documents, query, monkeypatch, capsys):
    write_documents([doc('1', axis(0)), doc('2', axis(1)), doc('3', axis(2))])
    query(axis(1))
    monkeypatch.setattr('sys.argv', ['semantic_index.py'])
    semantic_index.main()
    assert capsys.readouterr().out.startswith('3 abstracts indexed')
    monkeypatch.setattr('sys.argv', ['semantic_index.py', 'bone', 'loss'])
    semantic_index.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == '1.000  2'
    assert len(lines) == 3  # SEMANTIC_TOP_K is 2


def test_load_index_from_gcs(monkeypatch):
    import io

    from google.cloud import storage

    buf = io.BytesIO()
    vecs = np.stack([axis(0), axis(1)])
    np.savez(buf, ids=np.array(['1', '2']), vectors=vecs, stamp=np.array('gcs'))
    payload = buf.getvalue()

    class FakeBlob:
        def download_as_bytes(self):
            return payload

    class FakeBucket:
        def blob(self, name):
            assert name == 'ntrs_documents/data/abstracts.npz'
            return FakeBlob()

    class FakeClient:
        def bucket(self, name):
            assert name == 'nasa_projects'
            return FakeBucket()

    monkeypatch.setattr(storage, 'Client', lambda: FakeClient())
    monkeypatch.setenv('INDEX_GCS_URI', 'gs://nasa_projects/ntrs_documents/data/abstracts.npz')
    monkeypatch.setattr(
        semantic_index,
        'build_index',
        lambda: pytest.fail('should not rebuild when INDEX_GCS_URI is set'),
    )

    ids, loaded = semantic_index.load_index()
    assert ids == ['1', '2']
    assert np.allclose(loaded, vecs)
