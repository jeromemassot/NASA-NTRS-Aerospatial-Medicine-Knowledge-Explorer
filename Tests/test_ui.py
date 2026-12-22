"""The web page in a real browser, against the real server with a fake Gemini.

Uses the installed Edge or Chrome, or Chromium from `playwright install chromium`.
Skipped if there is none. Run the other tests only with: pytest -m "not ui"
"""
import csv
import io
import json
import re

import pytest

import chatbot
import explorer
import settings
from conftest import (
    BONE,
    EVENT,
    EXT_MISSING,
    EXT_WITH_PDF,
    MUSCLE,
    RADIATION,
    make_doc,
    sample_documents,
    search_chunk,
    text_chunk,
)

sync_api = pytest.importorskip('playwright.sync_api')
expect = sync_api.expect
pytestmark = pytest.mark.ui


@pytest.fixture(scope='module')
def browser():
    with sync_api.sync_playwright() as p:
        for channel in ('msedge', 'chrome', None):
            try:
                browser = p.chromium.launch(channel=channel)
                break
            except sync_api.Error:
                continue
        else:
            pytest.skip('no browser: install Edge or Chrome, or run "playwright install chromium"')
        yield browser
        browser.close()


@pytest.fixture
def open_page(browser, collection, gemini, serve):
    """Open the explorer in a new browser profile. Any JavaScript error fails the test."""
    contexts, errors = [], []

    def start(suffix='', **attributes):
        data, features = explorer.load_data()
        bot = chatbot.Chatbot({r['id']: r for r in data['records']})
        port = serve(**{'data_bytes': json.dumps(data).encode(), 'features': features, 'settings': settings,
                        'chatbot': bot, **attributes})
        context = browser.new_context(viewport={'width': 1400, 'height': 900})
        contexts.append(context)
        context.route(lambda url: not url.startswith(f'http://127.0.0.1:{port}/'), lambda route: route.abort())
        page = context.new_page()
        page.set_default_timeout(5000)
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(f'http://127.0.0.1:{port}/{suffix}')
        expect(page.locator('#count')).to_contain_text('records')
        return page

    yield start
    for context in contexts:
        context.close()
    assert errors == []


@pytest.fixture
def page(open_page):
    return open_page()


def rows(page):
    return page.locator('#tb tr').evaluate_all('trs => trs.map(tr => tr.dataset.id)')


def expect_rows(page, *ids):
    """Wait for the table (filters are applied after a short delay), ignoring the order."""
    page.wait_for_function('ids => JSON.stringify([...document.querySelectorAll("#tb tr")].map(t => t.dataset.id)'
                           '.sort()) === ids', arg=json.dumps(sorted(ids), separators=(',', ':')))


# ---------------- Table and filters ----------------

def test_table(page):
    assert rows(page) == [BONE, MUSCLE, RADIATION]  # most recent first, without a date last
    expect(page.locator('#count')).to_have_text('3 of 3 records')
    cells = page.locator(f'tr[data-id="{BONE}"] td')
    assert cells.all_inner_texts() == [BONE, '2001', 'journal article', 'Bone loss in orbit',
                                       'Smith, Jane, Doe, Al, Roe, Bo +1', '📄']
    expect(page.locator(f'tr[data-id="{RADIATION}"] .t')).to_have_text('Radiation <i>risks</i>')  # escaped


def test_sort(page):
    year = page.locator('th[data-k=year]')
    expect(year).to_have_text('Year ▼')
    year.click()
    expect(year).to_have_text('Year ▲')
    assert rows(page) == [MUSCLE, BONE, RADIATION]
    page.click('th[data-k=title]')
    expect(year).to_have_text('Year')
    assert rows(page) == [BONE, MUSCLE, RADIATION]


@pytest.mark.parametrize('selector, value, expected', [
    ('#q', 'ORBIT astronauts', [BONE]),  # all the words, in any field
    ('#q', 'orbit muscle', []),
    ('#author', 'lee', [MUSCLE]),
    ('#y0', '1996', [BONE]),
    ('#y1', '1995', [MUSCLE]),
    ('#subj', 'Life Sciences', [MUSCLE]),
    ('#pdf', 'local', [BONE]),
    ('#pdf', 'remote', [MUSCLE]),
    ('#pdf', 'missing', [MUSCLE]),
    ('#pdf', 'none', [BONE, RADIATION]),
    ('#rel', 'yes', [BONE, MUSCLE]),
    ('#rel', 'no', [RADIATION]),
])
def test_filters_and_reset(page, selector, value, expected):
    field = page.locator(selector)
    if field.evaluate('e => e.tagName') == 'SELECT':
        field.select_option(value)
    else:
        field.fill(value)
    expect_rows(page, *expected)
    expect(page.locator('#count')).to_have_text(f'{len(expected)} of 3 records')
    page.click('#reset')
    expect_rows(page, BONE, MUSCLE, RADIATION)
    assert field.input_value() == ''


def test_search_in_one_field(page):
    page.fill('#q', 'muscles')  # only in an abstract
    expect_rows(page, MUSCLE)
    page.select_option('#qf', 'title')
    expect_rows(page)
    page.fill('#q', BONE)
    page.select_option('#qf', 'id')
    expect_rows(page, BONE)


def test_document_types(page):
    page.click('#typesNone')
    expect_rows(page)
    page.check('#types input[value=CONFERENCE_PAPER]')
    expect_rows(page, MUSCLE)
    page.click('#typesAll')
    expect_rows(page, BONE, MUSCLE, RADIATION)


def test_keywords(page):
    page.fill('#kw', 'micro')
    suggestions = page.locator('#kwSug [data-i]')
    expect(suggestions).to_have_text(['contains “micro”2', 'microgravity2'])
    page.press('#kw', 'ArrowDown')
    page.press('#kw', 'Enter')
    expect_rows(page, BONE, MUSCLE)
    page.fill('#kw', 'bone')
    expect(suggestions).to_have_count(2)
    page.press('#kw', 'Enter')  # first suggestion: contains the text
    expect_rows(page, BONE)
    expect(page.locator('#kwSel .chip')).to_contain_text(['microgravity', 'contains “bone”'])
    page.select_option('#kwMode', 'any')
    expect_rows(page, BONE, MUSCLE)
    page.locator('#kwSel button').first.click()
    expect_rows(page, BONE)


def test_unknown_keyword(page):
    page.fill('#kw', 'zzz')
    expect(page.locator('#kwSug')).to_have_text('No matching keyword')
    page.press('#kw', 'Escape')
    expect(page.locator('#kwSug')).to_be_hidden()


def test_pagination(open_page, write_documents):
    write_documents(sample_documents() + [make_doc(str(30000000000 + i)) for i in range(150)])
    page = open_page()
    expect(page.locator('#page')).to_have_text('1 / 2')
    page.click('#prev')
    expect(page.locator('#page')).to_have_text('1 / 2')
    page.click('#next')
    page.click('#next')
    expect(page.locator('#page')).to_have_text('2 / 2')
    assert len(rows(page)) == 53
    page.click('#prev')
    page.fill('#findId', '30000000149')
    page.press('#findId', 'Enter')  # opens the page of the table that contains the document
    expect(page.locator('#page')).to_have_text('2 / 2')
    expect(page.locator('tr[data-id="30000000149"]')).to_have_class(re.compile('flash'))


def test_export_csv(page):
    page.fill('#author', 'smith')
    expect_rows(page, BONE)
    with page.expect_download() as download:
        page.click('#export')
    assert download.value.suggested_filename == 'ntrs-filtered.csv'
    text = download.value.path().read_text(encoding='utf-8-sig')
    [row] = csv.DictReader(io.StringIO(text, newline=''))
    assert list(row) == explorer.FIELDS + ['pdf_url', 'local_pdf']
    assert (row['Document ID'], row['Abstract'], row['local_pdf']) == (BONE, 'Astronauts lose bone, "quickly".', 'yes')


# ---------------- Detail panel ----------------

def test_detail(page):
    page.click(f'tr[data-id="{BONE}"]')
    detail = page.locator('#detail')
    expect(detail.locator('h2')).to_have_text('Bone loss in orbit')
    expect(detail).to_contain_text('Bone Journal')
    expect(detail).to_contain_text('Atomic facts (1)')
    expect(detail).to_contain_text('Bone is lost.')
    expect(detail.locator('.rel li')).to_have_count(3)
    expect(detail.get_by_text('Local PDF', exact=True)).to_have_count(0)
    expect(detail.locator('a[href^="pdf/"]')).to_have_count(0)
    detail.locator('[data-kw=Bone]').click()
    expect_rows(page, BONE)
    page.click('#close')
    expect(detail).not_to_have_class(re.compile('open'))


def test_detail_without_abstract(page):
    page.click(f'tr[data-id="{RADIATION}"]')
    expect(page.locator('#detail h2')).to_have_text('Radiation <i>risks</i>')
    expect(page.locator('#detail')).to_contain_text('No abstract')
    expect(page.locator('#detail .rel')).to_have_count(0)


@pytest.mark.parametrize('doc_id, title, text', [
    (EVENT, 'Proceedings of the Space Symposium', 'event / proceedings volume'),
    (EXT_WITH_PDF, 'Some report', 'external document'),
    (EXT_MISSING, 'Lost memo', 'no PDF found'),
])
def test_detail_of_external_documents(page, doc_id, title, text):
    page.fill('#findId', f'https://ntrs.nasa.gov/citations/{doc_id}')
    page.press('#findId', 'Enter')
    expect(page.locator('#detail h2')).to_have_text(title)
    expect(page.locator('#detail')).to_contain_text(text)
    expect(page.locator('#detail').get_by_text('Local PDF', exact=True)).to_have_count(0)
    expect(page.locator('#detail a[href^="pdf/"]')).to_have_count(0)
    expect(page.locator('#findMsg')).to_contain_text('no table row')


def test_related_document_link(page):
    page.click(f'tr[data-id="{BONE}"]')
    page.click(f'#detail [data-goto="{MUSCLE}"]')
    expect(page.locator('#detail h2')).to_have_text('Muscle atrophy')
    expect(page.locator(f'#detail [data-goto="{BONE}"]')).to_be_visible()  # links work both ways


# ---------------- Find a document ----------------

@pytest.mark.parametrize('text, message', [('abc', 'Enter a numeric document ID'), ('99999999999', 'No document')])
def test_find_errors(page, text, message):
    page.fill('#findId', text)
    page.press('#findId', 'Enter')
    expect(page.locator('#findMsg')).to_contain_text(message)
    expect(page.locator('#findMsg')).to_have_class('findmsg err')


def test_find_a_filtered_document(page):
    page.fill('#author', 'lee')
    expect_rows(page, MUSCLE)
    page.fill('#findId', BONE)
    page.press('#findId', 'Enter')
    expect(page.locator('#findMsg')).to_contain_text('Excluded by the current filters.')
    page.click('#findFix')
    expect_rows(page, BONE, MUSCLE, RADIATION)
    expect(page.locator(f'tr[data-id="{BONE}"]')).to_have_class(re.compile('flash'))


# ---------------- Graph ----------------

def graph(page):
    """{id: kind} of the nodes, and the links as sorted pairs."""
    return page.evaluate('''() => [Object.fromEntries(G.nodes.map(n => [n.id, n.kind])),
                                   G.edges.map(e => e.map(n => n.id).sort()).sort()]''')


def test_graph(page):
    page.click('#tabGraph')
    page.uncheck('#gChat')
    nodes, edges = graph(page)
    assert nodes == {BONE: 'in', MUSCLE: 'in', EVENT: 'event', EXT_WITH_PDF: 'ext', EXT_MISSING: 'notfound'}
    assert edges == sorted(sorted(e) for e in [(BONE, MUSCLE), (BONE, EVENT), (BONE, EXT_MISSING), (MUSCLE, EVENT),
                                               (MUSCLE, EXT_WITH_PDF)])
    expect(page.locator('#gstats')).to_have_text('2 filtered docs · 3 other · 5 links')
    page.uncheck('#gExt')
    assert graph(page) == [{BONE: 'in', MUSCLE: 'in'}, [[BONE, MUSCLE]]]
    page.check('#gIso')
    assert graph(page)[0] == {BONE: 'in', MUSCLE: 'in', RADIATION: 'in'}


def test_graph_follows_the_filters(page):
    page.click('#tabGraph')
    page.uncheck('#gChat')
    page.fill('#author', 'smith')
    page.wait_for_function('view.length === 1')
    assert graph(page)[0] == {BONE: 'in', EVENT: 'event', EXT_MISSING: 'notfound'}
    page.check('#gNbr')
    assert graph(page)[0][MUSCLE] == 'nbr'
    page.click('#typesNone')
    expect(page.locator('#gempty')).to_be_visible()


def test_graph_click_on_a_node(page):
    page.click('#tabGraph')
    page.uncheck('#gChat')
    page.evaluate('() => { G.alpha = 0; }')  # stop the layout, so that the node stays in place

    def click_node():
        x, y = page.evaluate(
            '''id => { const n = G.nodes[G.idx.get(id)], b = $('gc').getBoundingClientRect();
                       return [b.left + n.x * G.scale + G.tx, b.top + n.y * G.scale + G.ty]; }''',
            BONE,
        )
        page.mouse.click(x, y)

    page.evaluate('() => { fit(); }')
    click_node()
    expect(page.locator('#detail')).to_have_class(re.compile('open'))
    expect(page.locator('#detail h2')).to_have_text('Bone loss in orbit')
    page.evaluate('() => { G.alpha = 0; }')
    click_node()
    expect(page.locator('#detail')).not_to_have_class(re.compile('open'))


def test_link_to_a_document_in_the_graph(open_page):
    page = open_page(f'#graph&id={MUSCLE}')
    expect(page.locator('#split')).to_be_visible()
    expect(page.locator('#detail h2')).to_have_text('Muscle atrophy')


def test_resize_the_chat_with_the_keyboard(page):
    page.click('#tabGraph')
    before = page.locator('#chat').bounding_box()['height']
    page.press('#divider', 'ArrowUp')
    assert page.locator('#chat').bounding_box()['height'] > before
    assert page.evaluate("localStorage.getItem('chatShare')") is not None


# ---------------- Chat ----------------

@pytest.fixture
def chat(open_page):
    return open_page('#graph')


def ask(page, question):
    page.fill('#chatQ', question)
    page.press('#chatQ', 'Enter')


def test_chat_answer_sources_and_history(chat, gemini):
    gemini.replies = [[text_chunk('Draft'), search_chunk(query='bone')],
                      [text_chunk('Bone is **lo'), text_chunk(f'st** [{BONE}]\n- <i>one</i>\n- two')]]
    expect(chat.locator('#sessions')).to_be_disabled()
    ask(chat, 'Is <b>bone</b> lost?')
    answer = chat.locator('.msg.model')
    expect(answer.locator('summary')).to_have_text('2 abstracts retrieved')
    expect(chat.locator('.msg.user')).to_have_text('Is <b>bone</b> lost?')
    expect(answer.locator('b')).to_have_text('lost')
    expect(answer.locator('p')).to_have_text(f'Bone is lost [{BONE}]')
    expect(answer.locator('li').first).to_have_text('<i>one</i>')
    expect(chat.locator('#chatSend')).to_be_enabled()

    answer.locator(f'p [data-goto="{BONE}"]').click()
    expect(chat.locator('#detail h2')).to_have_text('Bone loss in orbit')

    chat.reload()  # the session is restored
    expect(chat.locator('.msg.model summary')).to_have_text('2 abstracts retrieved')
    chat.click('#newSession')
    expect(chat.locator('.msg.user')).to_have_count(0)
    chat.select_option('#sessions', index=1)
    expect(chat.locator('.msg.user')).to_have_text('Is <b>bone</b> lost?')


def test_chat_follow_up_stays_in_the_session(chat, gemini):
    gemini.replies = [
        [text_chunk('Hello')], [text_chunk('General greeting')],
        [text_chunk('Bone loss occurs.')], [text_chunk('Bone loss in microgravity')],
    ]
    ask(chat, 'Hi')
    expect(chat.locator('.msg.model')).to_have_text(['Hello'])
    expect(chat.locator('#chatSend')).to_be_enabled()
    expect(chat.locator('#sessions option').nth(1)).to_contain_text('General greeting')
    ask(chat, 'What happens to bones?')
    expect(chat.locator('.msg.model')).to_have_text(['Hello', 'Bone loss occurs.'])
    assert len(gemini.calls[2]['contents']) == 3
    expect(chat.locator('#sessions option')).to_have_count(2)
    expect(chat.locator('#sessions option').nth(1)).to_contain_text('Bone loss in microgravity')


def test_graph_shows_conversation_citations_by_default(chat, gemini):
    expect(chat.locator('#gChat')).to_be_checked()
    expect(chat.locator('#gempty')).to_be_visible()
    expect(chat.locator('#gempty')).to_have_text('No documents cited in the conversation yet.')
    assert graph(chat) == [{}, []]

    gemini.replies = [
        [search_chunk(query='bone')], [text_chunk(f'Bone loss [{BONE}].')], [text_chunk('Bone loss')],
        [search_chunk(query='muscle')], [text_chunk(f'Muscle atrophy [{MUSCLE}].')], [text_chunk('Bone and muscle')],
    ]
    ask(chat, 'What happens to bones?')
    expect(chat.locator('#gstats')).to_have_text('1 cited doc · 0 links')
    assert graph(chat) == [{BONE: 'in'}, []]

    ask(chat, 'And muscles?')
    expect(chat.locator('#gstats')).to_have_text('2 cited docs · 1 link')
    assert graph(chat) == [{BONE: 'in', MUSCLE: 'in'}, [[BONE, MUSCLE]]]

    # User can overwrite by unchecking #gChat, then return to the conversation sub-graph.
    chat.uncheck('#gChat')
    expect(chat.locator('#gstats')).to_have_text('2 filtered docs · 3 other · 5 links')
    chat.check('#gChat')
    expect(chat.locator('#gstats')).to_have_text('2 cited docs · 1 link')

    # Switching sessions updates the sub-graph accordingly.
    chat.click('#newSession')
    expect(chat.locator('#gempty')).to_be_visible()
    assert graph(chat) == [{}, []]
    chat.select_option('#sessions', index=1)
    expect(chat.locator('#gstats')).to_have_text('2 cited docs · 1 link')
    assert graph(chat) == [{BONE: 'in', MUSCLE: 'in'}, [[BONE, MUSCLE]]]


def test_chat_uses_the_filters(chat, gemini):
    expect(chat.locator('#chatScope')).to_contain_text('Searches all 2 abstracts')
    chat.fill('#author', 'lee')
    expect(chat.locator('#chatScope')).to_contain_text('Searches the 1 abstract matching')
    gemini.replies = [[search_chunk(query='q')], [text_chunk('ok')]]
    ask(chat, 'Q')
    expect(chat.locator('.msg.model details li')).to_contain_text(['Muscle atrophy'])


@pytest.mark.parametrize('replies', [
    [[OSError('network down')]],                                                       # before the answer
    [[search_chunk(query='q')], [text_chunk('Beginning'), OSError('network down')]]])  # during the answer
def test_chat_error_gives_the_question_back(chat, gemini, replies):
    gemini.replies = replies
    ask(chat, 'My question')
    expect(chat.locator('.msg.err')).to_have_text('Could not answer: network down')
    expect(chat.locator('#msgs .msg.model, #msgs .msg.user, #msgs .msg.wait')).to_have_count(0)
    expect(chat.locator('#chatQ')).to_have_value('My question')
    expect(chat.locator('#chatSend')).to_be_enabled()


def test_chat_shift_enter_and_empty_question(chat, gemini):
    ask(chat, '   ')
    chat.fill('#chatQ', 'a')
    chat.press('#chatQ', 'Shift+Enter')
    expect(chat.locator('#chatQ')).to_have_value('a\n')
    assert gemini.calls == []


@pytest.mark.parametrize('text, html', [
    ('a\n\nb', '<p>a</p><p>b</p>'),
    ('* a\n\n• b\nc', '<ul><li>a</li><li>b</li></ul><p>c</p>'),
    ('<script>', '<p>&lt;script&gt;</p>'),
    ('99999999999', '<p>99999999999</p>'),  # unknown document: no link
])
def test_answer_format(page, text, html):
    assert page.evaluate('answerHtml', text) == html


@pytest.mark.parametrize('text, html', [
    ('a **b', '<p>a <b>b</b></p>'), ('a **', '<p>a </p>'), ('a **b**', '<p>a <b>b</b></p>')])
def test_partial_answer_format(page, text, html):
    assert page.evaluate('partialHtml', text) == html


# ---------------- Settings ----------------

def test_settings_window(page):
    page.click('#settings')
    expect(page.get_by_label('GOOGLE_CLOUD_PROJECT')).to_have_value('test-project')
    secret = page.get_by_label('API_KEY')
    expect(secret).to_have_value('')
    expect(secret).to_have_attribute('type', 'password')
    page.get_by_label('GOOGLE_CLOUD_PROJECT').fill('changed')
    page.click('#setSave')
    expect(page.locator('#setDlg')).to_be_hidden()
    assert settings.get('GOOGLE_CLOUD_PROJECT') == 'changed'
    assert settings.get('API_KEY') == 'hunter2'  # left empty: kept


def test_settings_error_and_cancel(page, isolated):
    before = isolated.env.read_bytes()
    page.click('#settings')
    page.get_by_label('SEMANTIC_TOP_K').fill('99')
    page.click('#setSave')  # refused by the browser (max=50)
    expect(page.locator('#setDlg')).to_be_visible()
    page.eval_on_selector('#setForm', 'f => { f.noValidate = true; }')
    page.click('#setSave')  # refused by the server
    expect(page.locator('#setMsg')).to_contain_text('whole number from 1 to 50')
    page.click('#setCancel')
    expect(page.locator('#setDlg')).to_be_hidden()
    assert isolated.env.read_bytes() == before


def test_page_without_the_optional_tools(open_page):
    page = open_page('#graph', settings=None, chatbot=None)
    ask(page, 'Q')
    expect(page.locator('.msg.err')).to_contain_text('Chat is disabled')
    page.click('#settings')
    expect(page.locator('#setMsg')).to_contain_text('Settings are unavailable')
    expect(page.locator('#setSave')).to_be_disabled()


def test_theme_switch(page):
    expect(page.locator('#theme button[data-theme="system"]')).to_have_attribute('aria-pressed', 'true')
    page.click('#theme button[data-theme="dark"]')
    expect(page.locator('html')).to_have_attribute('data-theme', 'dark')
    expect(page.locator('#theme button[data-theme="dark"]')).to_have_attribute('aria-pressed', 'true')
    assert page.evaluate("localStorage.getItem('theme')") == 'dark'
    page.reload()
    expect(page.locator('#theme button[data-theme="dark"]')).to_have_attribute('aria-pressed', 'true')
    expect(page.locator('html')).to_have_attribute('data-theme', 'dark')
    page.click('#theme button[data-theme="light"]')
    expect(page.locator('html')).to_have_attribute('data-theme', 'light')
    page.click('#theme button[data-theme="system"]')
    expect(page.locator('#theme button[data-theme="system"]')).to_have_attribute('aria-pressed', 'true')
