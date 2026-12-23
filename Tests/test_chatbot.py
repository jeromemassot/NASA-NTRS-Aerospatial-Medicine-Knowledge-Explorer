import sqlite3
from contextlib import closing

import pytest

import chatbot
import settings
from conftest import BONE, MUSCLE, RADIATION, search_chunk, text_chunk

SID = 'a' * 32


@pytest.fixture
def store():
    return chatbot.SessionStore()


@pytest.fixture
def bot(collection, gemini):
    return chatbot.Chatbot({BONE: {'title': 'Bone loss', 'year': 2001, 'abstract': 'Bone abstract'},
                            MUSCLE: {'title': 'Muscle atrophy', 'year': None, 'abstract': 'Muscle abstract'}})


def sent(call):
    """(role, text) of the messages sent to the model."""
    return [(c['role'], c['parts'][0]['text']) for c in call['contents']]


# ---------------- SessionStore ----------------

def test_store_round_trip(store):
    assert store.messages(SID) == [] and store.sessions() == []
    sources = [{'id': '1', 'title': 'é'}]
    store.add_turn(SID, 'q1', 'a1', sources)
    store.add_turn(SID, 'q2', 'a2', [])
    assert chatbot.SessionStore().messages(SID) == [  # still there after a restart
        {'role': 'user', 'content': 'q1', 'sources': []}, {'role': 'model', 'content': 'a1', 'sources': sources},
        {'role': 'user', 'content': 'q2', 'sources': []}, {'role': 'model', 'content': 'a2', 'sources': []}]


def test_sessions_are_sorted_by_last_use_and_titled_by_first_question(store):
    store.add_turn('old', 'x' * 300, 'a', [])
    store.add_turn('new', 'second', 'a', [], title='Bone density in space')
    assert [(s['id'], s['title']) for s in store.sessions()] == [('new', 'Bone density in space'), ('old', 'x' * 200)]
    store.add_turn('old', 'follow-up', 'a', [], title='Radiation exposure')
    assert [(s['id'], s['title']) for s in store.sessions()] == [('old', 'Radiation exposure'),
                                                                 ('new', 'Bone density in space')]
    assert all(s['updated'] for s in store.sessions())


def test_session_store_migrates_legacy_db_without_title(isolated):
    with closing(sqlite3.connect(isolated.db)) as db, db:
        db.executescript("""
            CREATE TABLE sessions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
            INSERT INTO sessions (id) VALUES ('legacy');
            INSERT INTO messages (session_id, role, content) VALUES ('legacy', 'user', 'First question');""")
    store = chatbot.SessionStore()
    assert [(s['id'], s['title']) for s in store.sessions()] == [('legacy', 'First question')]
    store.add_turn('legacy', 'Follow-up', 'Answer', [], title='Microgravity muscle loss')
    assert [(s['id'], s['title']) for s in store.sessions()] == [('legacy', 'Microgravity muscle loss')]


def test_ask_names_session_by_main_topic(bot, gemini):
    gemini.replies = [
        [text_chunk('Hello!')],
        [text_chunk('"General greeting."')],
        [search_chunk(query='bone loss')],
        [text_chunk(f'Yes [{BONE}].')],
        [text_chunk('Bone loss in microgravity')],
    ]
    *_, last = bot.ask(None, 'Hi')
    sid = last['session']
    assert [(s['id'], s['title']) for s in bot.store.sessions()] == [(sid, 'General greeting')]
    list(bot.ask(sid, 'Is bone lost in space?'))
    assert [(s['id'], s['title']) for s in bot.store.sessions()] == [(sid, 'Bone loss in microgravity')]
    assert gemini.calls[-1]['config'].system_instruction == chatbot.TITLE_PROMPT
    assert gemini.calls[-1]['contents'][-1]['role'] == 'user'


def test_add_turn_is_all_or_nothing(store, isolated):
    with pytest.raises(sqlite3.IntegrityError):
        store.add_turn(SID, 'question', None, [])
    assert store.messages(SID) == []
    with closing(sqlite3.connect(isolated.db)) as db:
        assert db.execute('SELECT COUNT(*) FROM sessions').fetchone() == (0,)


# ---------------- Chatbot.ask ----------------

def test_direct_reply(bot, gemini):
    gemini.replies = [[text_chunk('Hel'), text_chunk(None), text_chunk('lo ')]]
    *pieces, last = bot.ask(None, 'Hi')
    assert pieces == [{'text': 'Hel'}, {'text': 'lo '}]
    assert len(last['session']) == 32
    assert [m['content'] for m in bot.store.messages(last['session'])] == ['Hi', 'Hello']
    assert gemini.embedded == []
    config = gemini.calls[0]['config']
    assert config.system_instruction == chatbot.INTENT_PROMPT
    assert config.tools[0].function_declarations[0].name == 'search_abstracts'
    assert 'Never answer off-topic' in chatbot.INTENT_PROMPT
    assert 'politely decline' in chatbot.ANSWER_PROMPT


def test_question_searches_then_answers(bot, gemini):
    gemini.replies = [[search_chunk(query='bone loss')], [text_chunk(f'Yes [{BONE}].')]]
    events = list(bot.ask(SID, 'Is bone lost?'))
    sources = [{'id': BONE, 'title': 'Bone loss', 'year': 2001, 'score': 1.0},
               {'id': MUSCLE, 'title': 'Muscle atrophy', 'year': None, 'score': 0.0}]
    assert events == [{'sources': sources}, {'text': f'Yes [{BONE}].'}, {'session': SID}]
    assert gemini.embedded[0]['contents'] == ['bone loss']
    answer = gemini.calls[1]
    assert answer['config'].system_instruction == chatbot.ANSWER_PROMPT
    assert answer['config'].tools is None
    assert sent(answer) == [('user', f'<abstracts>\n[{BONE}] Bone loss (2001)\nBone abstract\n\n'
                                     f'[{MUSCLE}] Muscle atrophy (no date)\nMuscle abstract\n</abstracts>\n\n'
                                     'Question: Is bone lost?')]
    assert bot.store.messages(SID)[0]['content'] == 'Is bone lost?'  # saved without the abstracts
    assert bot.store.messages(SID)[1]['sources'] == sources


def test_text_written_before_a_search_is_not_saved(bot, gemini):
    gemini.replies = [[text_chunk('Let me look'), search_chunk(query='q')], [text_chunk('Answer')]]
    assert [next(iter(e)) for e in bot.ask(SID, 'Q')] == ['text', 'sources', 'text', 'session']
    assert bot.store.messages(SID)[1]['content'] == 'Answer'


@pytest.mark.parametrize('first_reply', [[], [text_chunk('  ')], [search_chunk()], [search_chunk(query='')]])
def test_without_reply_or_query_the_question_is_searched(bot, gemini, first_reply):
    gemini.replies = [first_reply, [text_chunk('Answer')]]
    list(bot.ask(SID, 'My question'))
    assert gemini.embedded[0]['contents'] == ['My question']


def test_history_is_sent_and_limited(bot, gemini):
    for i in range(12):
        bot.store.add_turn(SID, f'q{i}', f'a{i}', [])
    bot.store.add_turn('other', 'private', 'private', [])
    gemini.replies = [[text_chunk('ok')]]
    list(bot.ask(SID, 'latest'))
    messages = sent(gemini.calls[0])
    assert len(messages) == chatbot.HISTORY_MESSAGES + 1
    assert messages[:2] == [('user', 'q2'), ('model', 'a2')]
    assert messages[-1] == ('user', 'latest')


def test_empty_answer_is_an_error_and_is_not_saved(bot, gemini):
    gemini.replies = [[search_chunk(query='q')], [text_chunk(' ')]]
    with pytest.raises(RuntimeError, match='empty answer'):
        list(bot.ask(SID, 'Q'))
    assert bot.store.messages(SID) == []


def test_failure_in_the_middle_of_an_answer_is_not_saved(bot, gemini):
    gemini.replies = [[search_chunk(query='q')], [text_chunk('Beginning'), OSError('network')]]
    with pytest.raises(OSError, match='network'):
        list(bot.ask(SID, 'Q'))
    assert bot.store.messages(SID) == []


# ---------------- Retrieval ----------------

def test_retrieval_follows_the_filters_and_top_k(bot):
    assert [s['id'] for s in bot.retrieve('q', {MUSCLE, RADIATION})[0]] == [MUSCLE]
    settings.update({'SEMANTIC_TOP_K': '1'})
    assert [s['id'] for s in bot.retrieve('q', None)[0]] == [BONE]


@pytest.mark.parametrize('allowed', [set(), {RADIATION}])
def test_filters_without_abstract(bot, gemini, allowed):
    gemini.replies = [[search_chunk(query='q')]]
    with pytest.raises(chatbot.NoAbstracts, match='No abstract matches'):
        list(bot.ask(SID, 'Q', allowed))


def test_indexed_document_missing_from_the_collection_is_skipped(bot):
    del bot.documents[BONE]
    sources, abstracts = bot.retrieve('q', None)
    assert [s['id'] for s in sources] == [MUSCLE]
    assert BONE not in abstracts


# ---------------- Local OpenAI-compatible model ----------------

@pytest.mark.parametrize('raw, expected', [
    ('http://localhost:11434', 'http://localhost:11434/v1/chat/completions'),
    ('http://localhost:11434/v1/', 'http://localhost:11434/v1/chat/completions'),
    ('http://localhost:1234/v1/chat/completions', 'http://localhost:1234/v1/chat/completions'),
])
def test_chat_completions_url_normalization(raw, expected):
    assert chatbot._chat_completions_url(raw) == expected


def test_local_model_tool_call_and_answer(bot, gemini, isolated, monkeypatch):
    import io
    import json
    isolated.env.write_text(
        isolated.env.read_text() + 'LOCAL_MODEL_URL=http://localhost:11434/v1\nLOCAL_MODEL_NAME=llama3.2\n'
    )
    requests = []
    sse_replies = [
        [
            'data: ' + json.dumps({'choices': [{'delta': {'tool_calls': [
                {'index': 0, 'function': {'name': 'search_abstracts', 'arguments': '{"query":'}}]}}]}),
            'data: ' + json.dumps({'choices': [{'delta': {'tool_calls': [
                {'index': 0, 'function': {'arguments': '"bone loss"}'}}]}}]}),
            'data: [DONE]',
        ],
        [
            'data: ' + json.dumps({'choices': [{'delta': {'content': 'Local '}}]}),
            'data: ' + json.dumps({'choices': [{'delta': {'content': f'answer [{BONE}].'}}]}),
            'data: [DONE]',
        ],
    ]

    def fake_urlopen(req, timeout):
        requests.append((req.full_url, json.loads(req.data.decode('utf-8'))))
        lines = sse_replies.pop(0)
        return io.BytesIO(('\n'.join(lines) + '\n').encode('utf-8'))

    monkeypatch.setattr(chatbot.urllib.request, 'urlopen', fake_urlopen)
    events = list(bot.ask(SID, 'Is bone lost?'))
    assert events[0]['sources'][0]['id'] == BONE
    assert events[1:-1] == [{'text': 'Local '}, {'text': f'answer [{BONE}].'}]
    assert events[-1] == {'session': SID}
    assert requests[0][0] == 'http://localhost:11434/v1/chat/completions'
    assert requests[0][1]['model'] == 'llama3.2'
    assert requests[0][1]['tools'][0]['function']['name'] == 'search_abstracts'
    assert 'tools' not in requests[1][1]
    assert gemini.calls == []


def test_local_model_falls_back_when_tools_unsupported(bot, gemini, isolated, monkeypatch):
    import io
    import json
    isolated.env.write_text(
        isolated.env.read_text() + 'LOCAL_MODEL_URL=http://localhost:11434\nLOCAL_MODEL_API_KEY=secret-key\n'
    )
    seen_urls = []

    def fake_urlopen(req, timeout):
        seen_urls.append((req.full_url, req.get_header('Authorization')))
        if req.full_url.endswith('/v1/models'):
            return io.BytesIO(json.dumps({'data': [{'id': 'auto-model'}]}).encode('utf-8'))
        body = json.loads(req.data.decode('utf-8'))
        assert body['model'] == 'auto-model'
        if 'tools' in body:
            raise chatbot.urllib.error.HTTPError(req.full_url, 400, 'tools unsupported', None, None)
        line = 'data: ' + json.dumps({'choices': [{'delta': {'content': f'Direct [{BONE}].'}}]})
        return io.BytesIO((line + '\ndata: [DONE]\n').encode('utf-8'))

    monkeypatch.setattr(chatbot.urllib.request, 'urlopen', fake_urlopen)
    events = list(bot.ask(SID, 'Bone loss?'))
    assert [e.get('text') for e in events if 'text' in e] == [f'Direct [{BONE}].']
    assert gemini.embedded[0]['contents'] == ['Bone loss?']
    assert all(auth == 'Bearer secret-key' for _, auth in seen_urls)


def test_list_local_models(monkeypatch):
    import io
    import json

    def fake_urlopen(req, timeout):
        assert req.full_url == 'http://127.0.0.1:53772/v1/models'
        return io.BytesIO(json.dumps({'data': [{'id': 'model-a'}, {'id': 'model-b'}]}).encode('utf-8'))

    monkeypatch.setattr(chatbot.urllib.request, 'urlopen', fake_urlopen)
    assert chatbot.list_local_models('http://127.0.0.1:53772') == ['model-a', 'model-b']


def test_session_store_delete(tmp_path):
    store = chatbot.SessionStore(tmp_path / 'sessions.db')
    store.add_turn(SID, 'Q1', 'A1', [], title='First')
    assert len(store.sessions()) == 1
    assert store.delete(SID) is True
    assert store.sessions() == []
    assert store.messages(SID) == []
    assert store.delete(SID) is False


def test_session_store_user_isolation(tmp_path):
    store = chatbot.SessionStore(tmp_path / 'sessions.db')
    store.add_turn(SID, 'User A Q', 'User A A', [], title='A', user_id='user-a')
    assert [s['id'] for s in store.sessions(user_id='user-a')] == [SID]
    assert store.sessions(user_id='user-b') == []
    assert store.messages(SID, user_id='user-b') == []
    assert store.delete(SID, user_id='user-b') is False
    assert store.delete(SID, user_id='user-a') is True


def test_vertex_session_store(monkeypatch):
    from types import SimpleNamespace

    import vertex_sessions

    sessions_db = {}

    class FakeVertexService:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def create_session(self, *, app_name, user_id, state=None, **kwargs):
            sid = 'v-sess-1'
            s = SimpleNamespace(
                id=sid, app_name=app_name, user_id=user_id,
                state=dict(state or {}), last_update_time=1700000000.0,
                events=[], ttl=kwargs.get('ttl'),
            )
            sessions_db[(user_id, sid)] = s
            return s

        async def get_session(self, *, app_name, user_id, session_id):
            return sessions_db.get((user_id, session_id))

        async def list_sessions(self, *, app_name, user_id=None):
            return SimpleNamespace(
                sessions=[s for (uid, _), s in sessions_db.items() if uid == user_id]
            )

        async def append_event(self, session, event):
            session.events.append(event)
            if event.actions and event.actions.state_delta:
                session.state.update(event.actions.state_delta)
            return event

        async def delete_session(self, *, app_name, user_id, session_id):
            sessions_db.pop((user_id, session_id), None)

    monkeypatch.setattr(vertex_sessions, 'VertexAiSessionService', FakeVertexService)
    store = vertex_sessions.VertexSessionStore(
        project='p', location='us-central1', agent_engine_id='eng-1',
        chat_type='abstracts', app_name='nasa_abstracts_chat',
    )
    sid = store.add_turn(None, 'Bone loss?', 'Yes.', [{'id': BONE}], title='Bone', user_id='alice')
    assert sid == 'v-sess-1'
    assert sessions_db[('alice', sid)].ttl == '2592000s'
    assert [s['title'] for s in store.sessions(user_id='alice')] == ['Bone']
    assert store.sessions(user_id='bob') == []
    msgs = store.messages(sid, user_id='alice')
    assert [m['role'] for m in msgs] == ['user', 'model']
    assert msgs[1]['sources'] == [{'id': BONE}]
    assert store.delete(sid, user_id='bob') is False
    assert store.delete(sid, user_id='alice') is True
