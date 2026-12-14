import csv
import io

import pytest

import parsing

PDF = b'%PDF-1.4 content'


def meta(url):
    return f'<html><head><meta name="citation_pdf_url" content="{url}"></head></html>'.encode()


def page(n):
    return f'https://ntrs.test/{n}'


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.reader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows(rows)


class FakeWeb(dict):
    """{url: bytes or exception to raise}. Requested URLs are recorded in `requests`."""

    def __init__(self):
        super().__init__()
        self.requests = []

    def fetch(self, url, timeout=30):
        self.requests.append(url)
        if isinstance(self[url], Exception):
            raise self[url]
        return self[url]


@pytest.fixture
def web(monkeypatch):
    fake = FakeWeb()
    monkeypatch.setattr(parsing, 'fetch', fake.fetch)
    return fake


@pytest.fixture
def run(isolated, monkeypatch):
    """Run main() on a CSV listing the given document ids."""
    def run(ids=('1',), *args):
        target = isolated.ext_csv if '--external' in args else isolated.main_csv
        write_csv(target, [['Document ID', 'Title', 'Record URL']] + [[i, 't', page(i)] for i in ids])
        monkeypatch.setattr('sys.argv', ['parsing.py', *args])
        parsing.main()
    return run


@pytest.mark.parametrize('html, expected', [
    (meta('https://x/a.pdf'), 'https://x/a.pdf'),
    (meta('first') + meta('second'), 'first'),
    (b'<meta name="citation_pdf_url" content="">' + meta('next'), 'next'),
    (b'<meta content="a?b=1&amp;c=2" name="citation_pdf_url"/>', 'a?b=1&c=2'),
    (b'<meta name="citation_title" content="x"><a content="y" name="citation_pdf_url">', None),
    (b'\xff\xfe invalid utf-8 ' + meta('ok'), 'ok'),
    (b'', None),
])
def test_get_pdf_url(web, html, expected):
    web['u'] = html
    assert parsing.get_pdf_url('u') == expected


def test_fetch_sends_the_user_agent_and_timeout(monkeypatch):
    seen = {}

    def urlopen(req, timeout):
        seen.update(url=req.full_url, agent=req.get_header('User-agent'), timeout=timeout)
        return io.BytesIO(b'body')

    monkeypatch.setattr(parsing.urllib.request, 'urlopen', urlopen)
    assert parsing.fetch('https://x/', timeout=7) == b'body'
    assert seen == {'url': 'https://x/', 'agent': parsing.HEADERS['User-Agent'], 'timeout': 7}


def test_fetch_retries_transient_http_and_network_errors(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(parsing.time, 'sleep', sleeps.append)

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise parsing.urllib.error.HTTPError(req.full_url, 429, 'Too Many Requests', {'Retry-After': '2'}, None)
        if len(calls) == 2:
            raise parsing.urllib.error.URLError('temporary')
        return io.BytesIO(b'ok')

    monkeypatch.setattr(parsing.urllib.request, 'urlopen', urlopen)
    assert parsing.fetch('https://x/', retries=3, backoff=0.5) == b'ok'
    assert len(calls) == 3
    assert sleeps == [2.0, 1.0]


def test_fetch_does_not_retry_404(monkeypatch):
    calls = []

    def urlopen(req, timeout):
        calls.append(1)
        raise parsing.urllib.error.HTTPError(req.full_url, 404, 'Not Found', None, None)

    monkeypatch.setattr(parsing.urllib.request, 'urlopen', urlopen)
    with pytest.raises(parsing.urllib.error.HTTPError):
        parsing.fetch('https://x/', retries=3, backoff=0.1)
    assert len(calls) == 1


def test_read_records_uses_first_and_last_columns(tmp_path):
    path = tmp_path / 'a.csv'
    write_csv(path, [['id', 'x', 'url'], [' 1 ', 'multi\nline, é', 'https://a '], [], ['2', 'x', 'no link'],
                     ['3', 'x', ''], ['4', 'http://b']])
    assert list(parsing.read_records(path)) == [('1', 'https://a'), ('4', 'http://b')]


@pytest.mark.parametrize('doc_id, expected', [('123', '123'), ('a/b\\c:d', 'a_b_c_d'), ('v1.2-x', 'v1.2-x')])
def test_safe_name(doc_id, expected):
    assert parsing.safe_name(doc_id) == expected


def test_load_known_urls(tmp_path):
    path = tmp_path / 'known.csv'
    assert parsing.load_known_urls(path) == {}
    path.write_text('record_url,pdf_url\na,b\nc,\nbroken\n')
    known = parsing.load_known_urls(path)
    assert (known['a'], known['c'], 'broken' in known) == ('b', '', False)


def test_download_pdf(web, isolated):
    web['u'] = PDF
    parsing.download_pdf('u', isolated.pdf / '1.pdf')
    assert [(p.name, p.read_bytes()) for p in isolated.pdf.iterdir()] == [('1.pdf', PDF)]


def test_download_pdf_refuses_other_content(web, isolated):
    web['u'] = b'<html>Not found</html>'
    with pytest.raises(ValueError, match='not a PDF'):
        parsing.download_pdf('u', isolated.pdf / '1.pdf')
    assert list(isolated.pdf.iterdir()) == []


def test_main_downloads_and_saves_the_links(isolated, web, run):
    web.update({page(1): meta('pdf1'), 'pdf1': PDF, page(2): b'<html></html>', page(3): meta('https://x.govundefined')})
    run(['1', '2', '3'])
    assert [p.name for p in isolated.pdf.iterdir()] == ['1.pdf']
    assert read_csv(isolated.urls) == [['record_url', 'pdf_url'], [page(1), 'pdf1'], [page(2), ''],
                                       [page(3), 'https://x.govundefined']]
    assert isolated.errors.read_text() == ''


def test_main_second_run_requests_nothing(isolated, web, run):
    web.update({page(1): meta('pdf1'), 'pdf1': PDF, page(2): b''})
    run(['1', '2'])
    saved = isolated.urls.read_bytes()
    web.requests.clear()
    run(['1', '2'])
    assert web.requests == []
    assert isolated.urls.read_bytes() == saved


def test_main_logs_page_errors_and_retries_them(isolated, web, run, capsys):
    web.update({page(1): OSError('timeout'), page(2): meta('pdf2'), 'pdf2': PDF})
    run(['1', '2'])
    assert '1\tpage\ttimeout' in isolated.errors.read_text()
    assert '1 error(s)' in capsys.readouterr().out
    assert (isolated.pdf / '2.pdf').exists()  # an error does not stop the run
    assert page(1) not in parsing.load_known_urls(isolated.urls)
    web.update({page(1): meta('pdf1'), 'pdf1': PDF})
    run(['1', '2'])
    assert (isolated.pdf / '1.pdf').exists()


def test_main_retries_a_failed_download_from_the_saved_link(isolated, web, run):
    web.update({page(1): meta('pdf1'), 'pdf1': b'oops'})
    run()
    assert '1\tdownload\tresponse is not a PDF' in isolated.errors.read_text()
    web['pdf1'] = PDF
    web.requests.clear()
    run()
    assert web.requests == ['pdf1']
    assert (isolated.pdf / '1.pdf').read_bytes() == PDF


def test_main_external_uses_its_own_files(isolated, web, run):
    web.update({page(9): meta('pdf9'), 'pdf9': PDF})
    run(['9'], '--external')
    assert (isolated.pdf / '9.pdf').exists()
    assert read_csv(isolated.ext_urls)[1] == [page(9), 'pdf9']
    assert not isolated.urls.exists()
