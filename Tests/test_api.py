import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

import api
import chatbot
import explorer
from conftest import MUSCLE, search_chunk, text_chunk


def make_client(**state_overrides):
    state = {
        'data_bytes': b'{"records":[],"external":{}}',
        'features': {'1': {'keywords': ['bone'], 'facts': [], 'qas': []}},
        'settings': None,
        'chatbot': None,
        'record_count': 2,
        **state_overrides,
    }
    return TestClient(api.create_app(state))


def test_healthz_and_static_index():
    with make_client() as client:
        res = client.get('/healthz')
        assert res.status_code == 200
        assert res.json() == {'status': 'ok', 'records': 2, 'indexed': 0}

        html = client.get('/')
        assert html.status_code == 200
        assert b'NASA NTRS' in html.content

        landing = client.get('/landing')
        assert landing.status_code == 200
        assert b'Sign in' in landing.content
        assert b'not affiliated with, endorsed by, or sponsored by NASA' in landing.content


def test_data_json_etag_and_features():
    with make_client() as client:
        res = client.get('/data.json')
        assert res.status_code == 200
        etag = res.headers['etag']
        assert client.get('/data.json', headers={'If-None-Match': etag}).status_code == 304

        assert client.get('/features/1.json').json()['keywords'] == ['bone']
        assert client.get('/features/999.json').status_code == 404


def test_chat_streaming_and_sessions(collection, gemini):
    records = explorer.load_data()[0]['records']
    bot = chatbot.Chatbot({r['id']: r for r in records})
    gemini.replies = [
        [search_chunk(query='muscle')],
        [text_chunk('Answer')],
        [text_chunk('Muscle atrophy in space')],
    ]
    with make_client(chatbot=bot, record_count=len(records)) as client:
        assert client.get('/healthz').json()['indexed'] == 2
        res = client.post('/chat', json={'question': 'Muscles?', 'ids': [MUSCLE]})
        assert res.status_code == 200
        events = [json.loads(line) for line in res.text.strip().splitlines()]
        assert [s['id'] for s in events[0]['sources']] == [MUSCLE]
        sid = events[-1]['session']

        sessions = client.get('/chat/sessions.json').json()
        assert sessions[0]['id'] == sid
        assert sessions[0]['title'] == 'Muscle atrophy in space'
        assert len(client.get(f'/chat/{sid}.json').json()) == 2


def test_read_only_settings(monkeypatch):
    fake_settings = SimpleNamespace(describe=lambda: [{'name': 'SEMANTIC_TOP_K', 'value': '10'}], update=lambda b: None)
    monkeypatch.setenv('READ_ONLY_SETTINGS', '1')
    with make_client(settings=fake_settings) as client:
        assert client.get('/settings.json').status_code == 403
        assert client.post('/settings', json={'SEMANTIC_TOP_K': '5'}).status_code == 403
        assert client.post('/local-models', json={'url': 'http://169.254.169.254/'}).status_code == 403


def test_public_session_isolation_and_chat_limits(collection, gemini, monkeypatch):
    records = explorer.load_data()[0]['records']
    bot = chatbot.Chatbot({r['id']: r for r in records})
    sid_a = 'a' * 32
    sid_b = 'b' * 32
    bot.store.add_turn(sid_a, 'Q1', 'A1', [], title='Topic A')
    bot.store.add_turn(sid_b, 'Q2', 'A2', [], title='Topic B')

    monkeypatch.setenv('READ_ONLY_SETTINGS', '1')
    with make_client(chatbot=bot, record_count=len(records)) as client:
        assert client.get('/chat/sessions.json').json() == []
        listed = client.get(f'/chat/sessions.json?ids={sid_a}').json()
        assert [s['id'] for s in listed] == [sid_a]

        too_many = client.post('/chat', json={'question': 'Hi', 'ids': ['1'] * (api.MAX_CHAT_IDS + 1)})
        assert too_many.status_code == 400


def test_iap_jwt_verification_when_audience_set(collection, monkeypatch):
    records = explorer.load_data()[0]['records']
    bot = chatbot.Chatbot({r['id']: r for r in records})
    bot.store.add_turn('c' * 32, 'Q', 'A', [], title='Alice topic', user_id='alice_id')

    monkeypatch.setenv('IAP_AUDIENCE', '/projects/123/global/backendServices/456')

    def fake_verify(token: str, audience: str):
        if token == 'valid-jwt' and audience == '/projects/123/global/backendServices/456':
            return {'sub': 'accounts.google.com:alice_id', 'email': 'alice@example.com'}
        raise ValueError('bad signature')

    monkeypatch.setattr(api, '_verify_iap_jwt', fake_verify)

    with make_client(chatbot=bot, record_count=len(records)) as client:
        assert client.get('/chat/sessions.json').status_code == 401
        assert client.get(
            '/chat/sessions.json',
            headers={'x-goog-iap-jwt-assertion': 'bad-jwt'},
        ).status_code == 401
        ok = client.get(
            '/chat/sessions.json',
            headers={'x-goog-iap-jwt-assertion': 'valid-jwt'},
        )
        assert ok.status_code == 200
        assert [s['id'] for s in ok.json()] == ['c' * 32]
