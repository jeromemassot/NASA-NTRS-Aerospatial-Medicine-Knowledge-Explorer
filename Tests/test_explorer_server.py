"""HTTP interface of the explorer, through a real local server."""
import http.client
import json
import threading
from types import SimpleNamespace

import pytest

import chatbot
import explorer
import settings
from conftest import BONE, MUSCLE, search_chunk, text_chunk

SID = 'a' * 32


class StubBot:
    """Chatbot whose answer is the given events; an exception among them is raised."""

    def __init__(self, *events):
        self.events, self.asked = events, []
        self.store = SimpleNamespace(sessions=lambda: [{'id': SID}], messages=lambda i: [{'content': i}])

    def ask(self, session, question, allowed):
        self.asked.append((session, question, allowed))
        for e in self.events:
            if isinstance(e, Exception):
                raise e
            yield e


def request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        conn.request(method, path, body, headers or {})
        res = conn.getresponse()
        return SimpleNamespace(status=res.status, type=res.getheader('Content-Type'),
                               headers=res.headers, body=res.read())
    finally:
        conn.close()


def post(port, path, value, headers=None):
    body = value if isinstance(value, bytes) else json.dumps(value).encode()
    return request(port, 'POST', path, body, {'Content-Type': 'application/json', **(headers or {})})


def events(res):
    return [json.loads(line) for line in res.body.decode().splitlines()]


# ---------------- GET ----------------

def test_page_and_data(serve):
    port = serve(data_bytes=b'{"records": []}')
    page = request(port, 'GET', '/?x=1')
    assert (page.status, page.type) == (200, 'text/html; charset=utf-8')
    assert page.body == (explorer.STATIC_DIR / 'index.html').read_bytes()
    css = request(port, 'GET', '/styles.css')
    assert (css.status, css.type) == (200, 'text/css; charset=utf-8')
    assert css.body == (explorer.STATIC_DIR / 'styles.css').read_bytes()
    js = request(port, 'GET', '/app.js')
    assert (js.status, js.type) == (200, 'application/javascript; charset=utf-8')
    assert js.body == (explorer.STATIC_DIR / 'app.js').read_bytes()
    data = request(port, 'GET', '/data.json')
    assert (data.type, data.body) == ('application/json', b'{"records": []}')


def test_features(serve):
    port = serve(features={'1': {'keywords': ['é']}})
    assert json.loads(request(port, 'GET', '/features/1.json').body) == {'keywords': ['é']}
    assert request(port, 'GET', '/features/2.json').status == 404


def test_pdf(serve, collection):
    port = serve()
    res = request(port, 'GET', f'/pdf/{BONE}.pdf')
    assert (res.status, res.type, res.body) == (200, 'application/pdf', b'%PDF-' + BONE.encode())
    assert request(port, 'GET', f'/pdf/{MUSCLE}.pdf').status == 404


@pytest.mark.parametrize('path', ['/unknown', '/.env', '/pdf/../../.env', '/pdf/..%2F..%2F.env', '/pdf/a.pdf',
                                  '/features/x.json', '/chat/short.json', f'/chat/{"A" * 32}.json'])
def test_unknown_paths(serve, path):
    assert request(serve(), 'GET', path).status == 404


def test_chat_history(serve):
    port = serve(chatbot=StubBot())
    assert json.loads(request(port, 'GET', '/chat/sessions.json').body) == [{'id': SID}]
    assert json.loads(request(port, 'GET', f'/chat/{SID}.json').body) == [{'content': SID}]


def test_get_without_the_optional_tools(serve):
    port = serve()
    assert json.loads(request(port, 'GET', '/chat/sessions.json').body) == []
    assert json.loads(request(port, 'GET', f'/chat/{SID}.json').body) == []
    assert request(port, 'GET', '/settings.json').status == 503


# ---------------- Protection against other websites ----------------

@pytest.mark.parametrize('host', ['evil.example', 'localhost', '127.0.0.1:1', 'localhost.evil.example:{port}'])
def test_other_hosts_are_refused(serve, host):
    bot = StubBot({'text': 'x'})
    port = serve(chatbot=bot)
    headers = {'Host': host.format(port=port)}
    assert request(port, 'GET', '/data.json', headers=headers).status == 403
    assert request(port, 'POST', '/chat', headers={**headers, 'Content-Type': 'application/json'}).status == 403
    assert bot.asked == []


def test_localhost_is_accepted(serve):
    port = serve()
    assert request(port, 'GET', '/', headers={'Host': f'localhost:{port}'}).status == 200


@pytest.mark.parametrize('ctype', ['text/plain', 'application/x-www-form-urlencoded', ''])
def test_post_requires_json(serve, ctype):
    # No body: the server replies without reading it, which can reset the connection on Windows.
    res = request(serve(settings=settings), 'POST', '/settings', headers={'Content-Type': ctype})
    assert res.status == 415


@pytest.mark.parametrize('body', [b'', b'{bad', b'[]', b'null', b'"text"'])
def test_invalid_body(serve, body):
    assert post(serve(), '/chat', body).status == 400


def test_body_size_limit(serve):
    # Only the header is sent: the server must refuse without reading the body.
    res = request(serve(), 'POST', '/chat', headers={'Content-Type': 'application/json',
                                                     'Content-Length': str(explorer.MAX_BODY_BYTES + 1)})
    assert res.status == 400


def test_post_unknown_path(serve):
    assert post(serve(), '/other', {}).status == 404


# ---------------- Chat ----------------

def test_chat_streams_the_events(serve):
    sent = [{'sources': []}, {'text': 'é\n'}, {'session': SID}]
    bot = StubBot(*sent)
    res = post(serve(chatbot=bot), '/chat', {'session': SID, 'question': ' q ', 'ids': ['1', '1', '2']})
    assert (res.status, res.type) == (200, 'application/x-ndjson; charset=utf-8')
    assert events(res) == sent
    assert bot.asked == [(SID, 'q', {'1', '2'})]


def test_chat_without_filter_or_session(serve):
    bot = StubBot({'text': 'x'})
    port = serve(chatbot=bot)
    post(port, '/chat', {'question': 'q'})
    post(port, '/chat', {'question': 'q', 'ids': []})
    assert bot.asked == [(None, 'q', None), (None, 'q', set())]  # an empty filter is not "no filter"


@pytest.mark.parametrize('body, message', [
    ({'question': 'q', 'session': 'x'}, 'Invalid session'),
    ({'question': 'q', 'session': 1}, 'Invalid session'),
    ({'question': 'q', 'session': SID + '\n'}, 'Invalid session'),
    ({}, 'Enter a question'),
    ({'question': ' \n'}, 'Enter a question'),
    ({'question': 5}, 'Enter a question'),
    ({'question': 'x' * 4001}, 'Enter a question'),
    ({'question': 'q', 'ids': 'abc'}, 'Invalid filter'),
    ({'question': 'q', 'ids': [1]}, 'Invalid filter'),
])
def test_chat_invalid_request(serve, body, message):
    bot = StubBot({'text': 'x'})
    res = post(serve(chatbot=bot), '/chat', body)
    assert res.status == 400 and message in json.loads(res.body)['error']
    assert bot.asked == []


def test_chat_accepts_the_longest_question(serve):
    assert post(serve(chatbot=StubBot({'text': 'x'})), '/chat', {'question': 'x' * 4000}).status == 200


def test_chat_disabled(serve):
    assert post(serve(), '/chat', {'question': 'q'}).status == 503


class QuotaError(Exception):
    code = 429


@pytest.mark.parametrize('error, status, message', [
    (chatbot.NoAbstracts('No abstract'), 400, 'No abstract'),
    (OSError('no credentials'), 502, 'Could not answer: no credentials'),
    (QuotaError('details'), 502, 'quota'),
])
def test_chat_error_before_the_answer(serve, error, status, message):
    res = post(serve(chatbot=StubBot(error)), '/chat', {'question': 'q'})
    assert res.status == status and message in json.loads(res.body)['error']


def test_chat_error_during_the_answer(serve):
    res = post(serve(chatbot=StubBot({'text': 'Begin'}, OSError('cut'))), '/chat', {'question': 'q'})
    assert events(res) == [{'text': 'Begin'}, {'error': 'Could not answer: cut'}]


def test_long_errors_are_shortened():
    assert explorer.chat_error(ValueError('x' * 1000)) == 'Could not answer: ' + 'x' * 300


def test_chat_answer_is_finished_after_the_page_is_closed(serve):
    closed, finished = threading.Event(), threading.Event()

    class SlowBot(StubBot):
        def ask(self, *args):
            yield {'text': 'first'}
            closed.wait(10)
            for _ in range(200):  # enough data for the server to notice the closed connection
                yield {'text': 'x' * 10_000}
            finished.set()

    port = serve(chatbot=SlowBot())
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    conn.request('POST', '/chat', b'{"question": "q"}', {'Content-Type': 'application/json'})
    res = conn.getresponse()
    assert res.readline() == b'{"text": "first"}\n'  # received while the rest is still being written
    res.close()
    conn.close()
    closed.set()
    assert finished.wait(10)


def test_chat_with_the_real_chatbot(serve, collection, gemini):
    records = explorer.load_data()[0]['records']
    port = serve(chatbot=chatbot.Chatbot({r['id']: r for r in records}))
    gemini.replies = [
        [search_chunk(query='muscle')], [text_chunk('Answer')], [text_chunk('Muscle atrophy in space')],
        [text_chunk('Thanks!')], [text_chunk('Muscle atrophy in spaceflight')],
    ]
    first = events(post(port, '/chat', {'question': 'Muscles?', 'ids': [MUSCLE]}))
    assert [s['id'] for s in first[0]['sources']] == [MUSCLE]
    session = first[-1]['session']
    assert events(post(port, '/chat', {'question': 'Thanks', 'session': session}))[-1] == {'session': session}
    history = json.loads(request(port, 'GET', f'/chat/{session}.json').body)
    assert [m['content'] for m in history] == ['Muscles?', 'Answer', 'Thanks', 'Thanks!']
    [listed] = json.loads(request(port, 'GET', '/chat/sessions.json').body)
    assert (listed['id'], listed['title']) == (session, 'Muscle atrophy in spaceflight')


# ---------------- Settings ----------------

def test_settings(serve):
    port = serve(settings=settings)
    res = request(port, 'GET', '/settings.json')
    assert json.loads(res.body) == settings.describe() and b'hunter2' not in res.body
    res = post(port, '/settings', {'SEMANTIC_TOP_K': '9', 'API_KEY': 'new-secret'})
    assert res.status == 200 and b'new-secret' not in res.body
    assert (settings.top_k(), settings.get('API_KEY')) == (9, 'new-secret')


def test_settings_errors(serve, isolated):
    port = serve(settings=settings)
    res = post(port, '/settings', {'SEMANTIC_TOP_K': '99'})
    assert res.status == 400 and 'whole number' in json.loads(res.body)['error']
    isolated.env.unlink()
    assert post(port, '/settings', {'API_KEY': 'x'}).status == 400
    assert post(serve(), '/settings', {}).status == 503


def test_data_json_gzip_and_etag(serve):
    import gzip
    port = serve(data_bytes=b'{"records": [1, 2, 3]}')
    gz = request(port, 'GET', '/data.json', headers={'Accept-Encoding': 'gzip'})
    assert gz.status == 200
    assert gz.headers['Content-Encoding'] == 'gzip'
    assert gzip.decompress(gz.body) == b'{"records": [1, 2, 3]}'
    etag = gz.headers['ETag']
    not_mod = request(port, 'GET', '/data.json', headers={'If-None-Match': etag})
    assert not_mod.status == 304 and not_mod.body == b''


def test_post_local_models(serve, monkeypatch):
    import chatbot
    port = serve(settings=settings)
    monkeypatch.setattr(chatbot, 'list_local_models', lambda url, key='': ['m1', 'm2'])
    ok = post(port, '/local-models', {'url': 'http://127.0.0.1:53772'})
    assert ok.status == 200 and json.loads(ok.body) == {'models': ['m1', 'm2']}
    empty = post(port, '/local-models', {'url': ''})
    assert empty.status == 200 and json.loads(empty.body) == {'models': []}
    bad = post(port, '/local-models', {'url': 'ftp://bad'})
    assert bad.status == 400


# ---------------- Telemetry ----------------

def test_telemetry_endpoints(serve, tmp_path, monkeypatch):
    import time

    from Agents import config as agents_config
    from Agents.telemetry.store import LogRow, SpanRow, TelemetryStore

    monkeypatch.setattr(agents_config, 'TELEMETRY_ENABLED', True)
    monkeypatch.setattr(agents_config, 'TELEMETRY_API_ENABLED', True)

    store = TelemetryStore(str(tmp_path / 'telemetry.db'))
    now_ns = time.time_ns()
    trace_id = 'a' * 32
    store.insert_spans([
        SpanRow(
            span_id='1' * 16,
            trace_id=trace_id,
            parent_span_id=None,
            name='api.ask',
            kind='run',
            label='gemini-4-hydrogen',
            start_ns=now_ns - 100_000_000,
            end_ns=now_ns,
            duration_ms=100.0,
            status='OK',
            error=None,
            input_tokens=None,
            output_tokens=None,
            reasoning_tokens=None,
            cached_tokens=None,
            ttft_ms=25.0,
            attributes_json=json.dumps({'app.model': 'gemini-4-hydrogen', 'app.query': 'bone loss?'}),
        ),
        SpanRow(
            span_id='2' * 16,
            trace_id=trace_id,
            parent_span_id='1' * 16,
            name='invoke_agent synthesis_agent',
            kind='agent',
            label='synthesis_agent',
            start_ns=now_ns - 80_000_000,
            end_ns=now_ns - 10_000_000,
            duration_ms=70.0,
            status='OK',
            error=None,
            input_tokens=None,
            output_tokens=None,
            reasoning_tokens=None,
            cached_tokens=None,
            ttft_ms=None,
            attributes_json='{}',
        ),
    ])
    store.insert_log(LogRow(
        ts_ns=now_ns - 50_000_000,
        level='INFO',
        levelno=20,
        logger='Agents.graphrag_chat',
        message='GraphRAG request started',
        trace_id=trace_id,
        span_id='1' * 16,
        session_id=SID,
    ))

    try:
        port = serve(telemetry_store=store)

        runs = request(port, 'GET', '/api/telemetry/runs?limit=10')
        assert runs.status == 200
        runs_data = json.loads(runs.body)['runs']
        assert len(runs_data) == 1
        assert runs_data[0]['trace_id'] == trace_id
        assert runs_data[0]['query'] == 'bone loss?'

        detail = request(port, 'GET', f'/api/telemetry/runs/{trace_id}')
        assert detail.status == 200
        detail_data = json.loads(detail.body)
        assert len(detail_data['spans']) == 2
        assert len(detail_data['logs']) == 1

        logs = request(port, 'GET', '/api/telemetry/logs?level=INFO&q=started')
        assert logs.status == 200
        assert len(json.loads(logs.body)['logs']) == 1

        metrics = request(port, 'GET', '/api/telemetry/metrics?window=24h')
        assert metrics.status == 200
        assert json.loads(metrics.body)['kpis']['runs'] == 1

        assert request(port, 'GET', '/api/telemetry/runs/bad').status == 422
        assert request(port, 'GET', f'/api/telemetry/runs/{"b" * 32}').status == 404
        assert request(port, 'GET', '/api/telemetry/metrics?window=bad').status == 400
    finally:
        store.close()


def test_telemetry_adk2_agent_tokens_and_ttft(tmp_path):
    import time

    from Agents.telemetry.metrics import compute_metrics
    from Agents.telemetry.store import SpanRow, TelemetryStore

    store = TelemetryStore(str(tmp_path / 'telemetry_adk2.db'))
    now_ns = time.time_ns()
    trace_id = 'c' * 32
    store.insert_spans([
        SpanRow(
            span_id='1' * 16, trace_id=trace_id, parent_span_id=None, name='api.ask',
            kind='run', label='gemini-4-hydrogen', start_ns=now_ns - 200_000_000, end_ns=now_ns,
            duration_ms=200.0, status='OK', error=None, input_tokens=None, output_tokens=None,
            reasoning_tokens=None, cached_tokens=None, ttft_ms=80.0, attributes_json='{}',
        ),
        SpanRow(
            span_id='2' * 16, trace_id=trace_id, parent_span_id='1' * 16, name='invoke_agent synthesis_agent',
            kind='agent', label='synthesis_agent', start_ns=now_ns - 180_000_000, end_ns=now_ns - 10_000_000,
            duration_ms=170.0, status='OK', error=None, input_tokens=1000, output_tokens=200,
            reasoning_tokens=300, cached_tokens=50, ttft_ms=45.0, attributes_json='{}',
        ),
        SpanRow(
            span_id='3' * 16, trace_id=trace_id, parent_span_id='2' * 16, name='generate_content gemini-4-hydrogen',
            kind='inference', label='gemini-4-hydrogen', start_ns=now_ns - 170_000_000, end_ns=now_ns - 20_000_000,
            duration_ms=150.0, status='OK', error=None, input_tokens=None, output_tokens=None,
            reasoning_tokens=None, cached_tokens=None, ttft_ms=None, attributes_json='{}',
        ),
    ])
    try:
        [run] = store.list_runs()
        assert (
            run['llm_calls'],
            run['input_tokens'],
            run['output_tokens'],
            run['reasoning_tokens'],
            run['cached_tokens'],
        ) == (1, 1000, 200, 300, 50)
        m = compute_metrics(store.spans_since(0), store.runs_since(0), 0, now_ns)
        assert m['kpis']['llm_calls'] == 1
        assert m['kpis']['llm_ttft_ms']['p50'] == 45.0
        assert m['kpis']['tokens'] == {
            'input_tokens': 1000,
            'reasoning_tokens': 300,
            'output_tokens': 200,
            'cached_tokens': 50,
        }
        assert m['agents'][0]['llm_calls'] == 1
        assert m['agents'][0]['ttft_ms']['p50'] == 45.0
    finally:
        store.close()


def test_post_chat_and_graphrag_force_gemini(serve):
    seen = []

    class ForceAwareBot(StubBot):
        def ask(self, session, question, allowed, *, force_gemini=None):
            seen.append(('chat', force_gemini))
            yield from super().ask(session, question, allowed)

    class ForceAwareGr:
        def __init__(self):
            self.store = SimpleNamespace(sessions=lambda: [], messages=lambda i: [])

        def ask(self, session, question, *, force_gemini=None):
            seen.append(('graphrag', force_gemini))
            yield {'session': SID, 'text': 'ok'}

    port = serve(chatbot=ForceAwareBot({'session': SID, 'text': 'ok'}), graphrag_chat=ForceAwareGr())
    assert post(port, '/chat', {'question': 'Hi?', 'forceGemini': True}).status == 200
    assert post(port, '/graphrag-chat', {'question': 'Hi?', 'forceGemini': False}).status == 200
    assert seen == [('chat', True), ('graphrag', False)]
    assert post(port, '/chat', {'question': 'Hi?', 'forceGemini': 'yes'}).status == 400
    assert post(port, '/graphrag-chat', {'question': 'Hi?', 'forceGemini': 1}).status == 400


def test_delete_sessions(serve, tmp_path):
    chat_store = chatbot.SessionStore(tmp_path / 'chat.db')
    gr_store = chatbot.SessionStore(tmp_path / 'gr.db')
    chat_store.add_turn(SID, 'Q1', 'A1', [], title='Chat 1')
    gr_store.add_turn(SID, 'Q2', 'A2', [], title='GR 1')

    bot = SimpleNamespace(store=chat_store)
    gr = SimpleNamespace(store=gr_store, _adk_sessions={SID})
    port = serve(chatbot=bot, graphrag_chat=gr)

    res1 = request(port, 'DELETE', f'/chat/{SID}')
    assert res1.status == 200 and json.loads(res1.body) == {'deleted': SID}
    assert chat_store.sessions() == []
    assert request(port, 'DELETE', f'/chat/{SID}').status == 404

    res2 = request(port, 'DELETE', f'/graphrag-chat/{SID}')
    assert res2.status == 200 and json.loads(res2.body) == {'deleted': SID}
    assert gr_store.sessions() == []
    assert SID not in gr._adk_sessions
    assert request(port, 'DELETE', f'/graphrag-chat/{SID}').status == 404

    assert request(serve(), 'DELETE', f'/chat/{SID}').status == 503
    assert request(port, 'DELETE', '/chat/not-a-sid').status == 404
