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
    store.add_turn('new', 'second', 'a', [])
    assert [(s['id'], s['title']) for s in store.sessions()] == [('new', 'second'), ('old', 'x' * 200)]
    store.add_turn('old', 'follow-up', 'a', [])
    assert [s['id'] for s in store.sessions()] == ['old', 'new']
    assert all(s['updated'] for s in store.sessions())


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
