"""Loading of the documents, and start-up of the explorer."""
import json
import sys

import pytest

import explorer
from conftest import BONE, EVENT, EXT_MISSING, EXT_WITH_PDF, MUSCLE, RADIATION, make_doc, related


@pytest.mark.parametrize('value, expected', [('[1]', [1]), ('bad', 'default'), (None, 'default'), ('', 'default')])
def test_parse_json(value, expected):
    assert explorer.parse_json(value, 'default') == expected


@pytest.mark.parametrize('url, expected', [
    ('https://x/a.pdf', 'https://x/a.pdf'), ('https://ntrs.nasa.govundefined', ''), ('', ''), (None, '')])
def test_clean_pdf_url(url, expected):
    assert explorer.clean_pdf_url(url) == expected


@pytest.mark.parametrize('title, links, expected', [
    ('Space Symposium', [['9']], {'9': 'event'}),    # a paper pointing to its volume
    ('Space Symposium', [['9', 'a', 'b']], {}),      # a paper inside a volume
    ('Space Symposium', [['9', 'a', 'b'], ['9', 'c', 'd']], {'9': 'event'}),
    ('Mission report', [['9'], ['9']], {}),
    ('', [['9']], {}),
    (None, [['9']], {}),
])
def test_classify_external(title, links, expected):
    assert explorer.classify_external({'9': title}, [{'related': r} for r in links]) == expected


def test_read_documents_removes_embeddings_and_nan(isolated, caplog):
    isolated.documents.write_text('{"a": NaN, "abstract_embeddings": [1.0, 2.0], "x": {"embedding": [3]}}\n'
                                  '\n{broken\n{"b": "é"}\n', encoding='utf-8')
    assert list(explorer.read_documents()) == [{'a': None, 'abstract_embeddings': None, 'x': {'embedding': None}},
                                               {'b': 'é'}]
    assert 'line 3 skipped' in caplog.text


def test_extract_features():
    assert explorer.extract_features({
        'Keywords': ['k'], 'atomic_facts': [{'atomic_fact': 'f', 'topics': 't', 'key_elements': ['e']}, {}, 'bad'],
        'qas': [{'question': 'q', 'answer': 'a'}, None]}) == {
        'keywords': ['k'], 'qas': [{'q': 'q', 'a': 'a'}],
        'facts': [{'text': 'f', 'topics': 't', 'elements': ['e']}, {'text': '', 'topics': '', 'elements': []}]}
    assert explorer.extract_features({'atomic_facts': None}) == {'keywords': [], 'facts': [], 'qas': []}


def test_load_documents(collection):
    records, features = explorer.load_documents()
    bone, muscle, radiation = records
    expected = {
        'id': BONE, 'type': 'JOURNAL_ARTICLE', 'title': 'Bone loss in orbit', 'year': 2001, 'date': '2001-05-06',
        'publication': 'Bone Journal', 'meeting': '', 'subjects': ['Aerospace Medicine'], 'pdfUrl': '',
        'localPdf': True, 'related': [MUSCLE, EVENT, EXT_MISSING]}
    assert {k: bone[k] for k in expected} == expected
    assert (muscle['year'], muscle['meeting'], muscle['localPdf']) == (1995, 'Muscle Meeting', False)
    assert (radiation['abstract'], radiation['year'], radiation['date']) == ('', None, '')
    assert list(bone['raw']) == explorer.FIELDS
    assert features[BONE]['facts'][0]['text'] == 'Bone is lost.'


@pytest.fixture
def load_one(write_documents):
    """Load a single document with the given fields; return its record."""
    def load(**fields):
        write_documents([make_doc('1', **fields)])
        return explorer.load_documents()[0][0]
    return load


@pytest.mark.parametrize('publications, meetings, date, year', [
    ('[{}, {"publicationDate": "1999-01-02T03:04:05"}]', '[{"startDate": "1998"}]', '1999-01-02', 1999),
    ('[{"publicationDate": ""}]', '[{"startDate": "1998-07-01"}]', '1998-07-01', 1998),
    ('[{"publicationDate": "unknown"}]', '[]', 'unknown', None),
    ('{"publicationDate": "1999"}', 'bad', '', None),
])
def test_dates(load_one, publications, meetings, date, year):
    record = load_one(Publications=publications, Meetings=meetings)
    assert (record['date'], record['year']) == (date, year)


def test_metadata_that_is_not_a_list(load_one):
    record = load_one(**{'Author Names': '"Solo"', 'Subject Categories': '12', 'Title': None})
    assert (record['authors'], record['subjects'], record['title']) == (['Solo'], ['12'], '')


def test_pdf_url_of_the_document_wins_over_the_csv(isolated, write_documents):
    write_documents([make_doc('1'), make_doc('2', **{'PDF URL': 'own'}), make_doc('3')])
    base = 'https://ntrs.nasa.gov/citations'
    isolated.urls.write_text(f'record_url,pdf_url\n{base}/1,from-csv\n{base}/2,from-csv\n{base}/3,xundefined\n')
    assert [r['pdfUrl'] for r in explorer.load_documents()[0]] == ['from-csv', 'own', '']


def test_load_data(collection):
    collection.ext_urls.write_text(f'record_url,pdf_url\nhttps://ntrs.nasa.gov/citations/{EVENT},https://x/e.pdf\n'
                                   f'https://ntrs.nasa.gov/citations/{EXT_MISSING},\n')
    data, features = explorer.load_data()
    assert data['external'] == {EVENT: 'Proceedings of the Space Symposium', EXT_WITH_PDF: 'Some report',
                                EXT_MISSING: 'Lost memo'}
    assert data['externalKind'] == {EVENT: 'event'}
    assert data['externalPdf'] == {EVENT: {'local': False, 'url': 'https://x/e.pdf'},
                                   EXT_WITH_PDF: {'local': True, 'url': ''}}
    assert data['features'][BONE] == {'keywords': ['Bone', 'Microgravity'], 'facts': 1, 'qas': 1}
    assert set(features) == {BONE, MUSCLE, RADIATION}
    assert '_related_titles' not in data['records'][0]
    json.dumps(data, allow_nan=False)  # browsers reject NaN


def test_load_data_keeps_the_first_title_that_is_not_empty(write_documents):
    write_documents([make_doc(str(i), **{'Related Documents': related(('9', title))})
                     for i, title in enumerate(['', 'A', 'B'])])
    assert explorer.load_data()[0]['external'] == {'9': 'A'}


# ---------------- Start-up ----------------

@pytest.fixture
def load_tools(monkeypatch):
    monkeypatch.setattr(sys, 'path', list(sys.path))  # load_tools() adds a folder to it
    return explorer.load_tools


def test_load_tools(collection, load_tools):
    settings, bot = load_tools(explorer.load_data()[0]['records'])
    assert settings.top_k() == 2
    assert bot.index.ids == [BONE, MUSCLE]
    assert bot.documents[BONE] == {'title': 'Bone loss in orbit', 'year': 2001,
                                   'abstract': 'Astronauts lose bone, "quickly".'}


def test_load_tools_without_embeddings_keeps_the_settings(write_documents, load_tools, caplog):
    write_documents([make_doc('1')])
    settings, bot = load_tools([])
    assert settings is not None and bot is None
    assert 'chat disabled (no abstract embeddings' in caplog.text


@pytest.fixture
def start(load_tools, monkeypatch):
    """Run main() with a server that stops at once; return its address and the URLs opened in the browser."""
    done = {'opened': []}

    class Server:
        def __init__(self, address, handler, **state):
            done['address'] = address
            done['state'] = state

        def serve_forever(self):
            raise KeyboardInterrupt

    class Timer:
        def __init__(self, delay, function, args):
            self.args = args

        def start(self):
            done['opened'] += self.args

    monkeypatch.setattr(explorer, 'ExplorerServer', Server)
    monkeypatch.setattr(explorer.threading, 'Timer', Timer)

    def run(*args):
        monkeypatch.setattr('sys.argv', ['explorer.py', *args])
        explorer.main()
        return done
    return run


def test_main(collection, start, capsys):
    result = start()
    assert (result['address'], result['opened']) == (('127.0.0.1', 8765), ['http://127.0.0.1:8765/'])
    out = capsys.readouterr().out
    assert 'Loaded 3 records' in out and '1 atomic facts, 1 Q&As' in out and '2 abstracts indexed' in out
    assert len(json.loads(result['state']['data_bytes'])['records']) == 3


def test_main_options(collection, start):
    result = start('--port', '9000', '--no-browser')
    assert (result['address'], result['opened']) == (('127.0.0.1', 9000), [])


def test_main_without_documents(start):
    with pytest.raises(SystemExit, match='run the Knowledge Base notebook'):
        start()
