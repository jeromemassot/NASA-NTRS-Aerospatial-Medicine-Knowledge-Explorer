"""Local web UI to explore and filter the NASA NTRS documents.

All document data comes from json/documents.jsonl (written by the Knowledge Base
notebook): NTRS metadata, keywords, atomic facts and questions/answers.
PDF links come from the 'PDF URL' field when present, otherwise from
space-medicine-ntrs-pdf-urls.csv; PDFs already downloaded in pdf/ are flagged.
The 'Related Documents' field is cleaned into links between documents,
shown in a Graph tab that follows the active filters.
A chat below the graph answers questions from the abstracts (Tools/chatbot.py) and a settings
window edits the .env file (Tools/settings.py). Both are optional: the rest of the UI
only needs the standard library.

Usage:
    python "Explorer UI/explorer.py" [--port 8765] [--no-browser]
"""
import argparse
import gzip
import hashlib
import json
import logging
import re
import shutil
import sys
import threading
import time
import webbrowser
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT_DIR / 'Tools'
for _p in (ROOT_DIR, TOOLS_DIR):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import data_loader  # noqa: E402
from data_loader import FIELDS, classify_external, extract_features, parse_json  # noqa: E402, F401
from ntrs import (  # noqa: E402, F401
    DOCUMENTS_PATH,
    EVENT_RE,
    EXT_PDF_URLS_PATH,
    PDF_DIR,
    PDF_URLS_PATH,
    clean_pdf_url,
    clean_related,
)

STATIC_DIR = Path(__file__).resolve().parent / 'static'
MAX_QUESTION_CHARS = 4000
MAX_BODY_BYTES = 2_000_000  # a question can list the ids of all filtered documents


def read_documents() -> Iterator[dict[str, Any]]:
    return data_loader.read_documents(DOCUMENTS_PATH)


def load_documents() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    return data_loader.load_documents(DOCUMENTS_PATH, PDF_URLS_PATH, PDF_DIR)


def load_data() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    return data_loader.load_data(DOCUMENTS_PATH, PDF_URLS_PATH, EXT_PDF_URLS_PATH, PDF_DIR)


def load_tools(records: list[dict[str, Any]]) -> tuple[Any, Any]:
    """Return (settings module, chatbot), with None for what is unavailable."""
    settings_mod: Any = None
    bot: Any = None
    try:
        import settings as settings_mod
        from chatbot import Chatbot
        bot = Chatbot({r['id']: {k: r[k] for k in ('title', 'year', 'abstract')} for r in records})
    except Exception as e:
        logger.warning('chat disabled (%s).', e)
    return settings_mod, bot


def load_graphrag_chat() -> Any:
    """Return GraphRAGChat instance, or None if unavailable."""
    try:
        from graphrag_chat import GraphRAGChat
        return GraphRAGChat()
    except Exception as e:
        logger.warning('GraphRAG chat disabled (%s).', e)
        return None


def chat_error(e: Exception) -> str:
    """Return the message shown in the chat for a failed answer."""
    if getattr(e, 'code', None) == 429:
        return (
            'Vertex AI is overloaded or your quota is used up (error 429). '
            'Wait a moment, then send the question again.'
        )
    return f'Could not answer: {str(e)[:300]}'


class ExplorerServer(ThreadingHTTPServer):
    """ThreadingHTTPServer storing application state on the server instance."""

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        data_bytes: bytes = b'',
        features: dict[str, dict[str, Any]] | None = None,
        settings: Any = None,
        chatbot: Any = None,
        graphrag_chat: Any = None,
        telemetry_store: Any = None,
    ) -> None:
        self.data_bytes = data_bytes
        self.data_etag = f'"{hashlib.sha256(data_bytes).hexdigest()[:16]}"' if data_bytes else ''
        self.data_gzip = gzip.compress(data_bytes, compresslevel=6) if data_bytes else b''
        self.features = features if features is not None else {}
        self.settings = settings
        self.chatbot = chatbot
        self.graphrag_chat = graphrag_chat
        self.telemetry_store = telemetry_store
        super().__init__(server_address, RequestHandlerClass)


class Handler(BaseHTTPRequestHandler):
    data_bytes: bytes = b''
    features: dict[str, dict[str, Any]] = {}
    settings: Any = None
    chatbot: Any = None
    graphrag_chat: Any = None
    telemetry_store: Any = None

    def _state(self, name: str) -> Any:
        return getattr(self.server, name, getattr(self, name))

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug('%s %s', self.address_string(), fmt % args)

    def send(self, body: bytes, ctype: str, status: int = 200, *, no_cache: bool = False) -> None:
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        if no_cache:
            self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, value: Any, status: int = 200) -> None:
        self.send(json.dumps(value, ensure_ascii=False).encode('utf-8'), 'application/json', status)

    def is_local(self) -> bool:
        """Refuse requests made through another host name (DNS rebinding by a website)."""
        addr = self.server.server_address
        port = addr[1] if isinstance(addr, tuple) else 0
        if self.headers.get('Host') in (f'127.0.0.1:{port}', f'localhost:{port}'):
            return True
        self.send(b'Forbidden', 'text/plain', 403)
        return False

    def do_POST(self) -> None:
        if not self.is_local():
            return
        # Requiring JSON stops other websites from sending questions or changing settings.
        if self.headers.get_content_type() != 'application/json':
            self.send_json({'error': 'JSON expected'}, 415)
            return
        length = self.headers.get('Content-Length', '')
        raw_body = self.rfile.read(int(length)) if length.isdigit() and int(length) <= MAX_BODY_BYTES else None
        body = parse_json(raw_body.decode('utf-8', errors='replace') if raw_body is not None else None, None)
        if not isinstance(body, dict):
            self.send_json({'error': 'Invalid request'}, 400)
        elif self.path == '/chat':
            self.post_chat(body)
        elif self.path == '/graphrag-chat':
            self.post_graphrag_chat(body)
        elif self.path == '/settings':
            self.post_settings(body)
        elif self.path == '/local-models':
            self.post_local_models(body)
        else:
            self.send_json({'error': 'Not found'}, 404)

    def post_chat(self, body: dict[str, Any]) -> None:
        """{"session": id or null, "question": text, "ids": filtered documents or null if no filter}
        -> one JSON object per line, as the answer is written (see Chatbot.ask), or {"error"}"""
        session, question, ids = body.get('session'), body.get('question'), body.get('ids')
        force_gemini = body.get('forceGemini')
        bot = self._state('chatbot')
        if session is not None and not (isinstance(session, str) and re.fullmatch(r'[0-9a-f]{32}', session)):
            self.send_json({'error': 'Invalid session'}, 400)
        elif not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION_CHARS:
            self.send_json({'error': f'Enter a question of 1 to {MAX_QUESTION_CHARS} characters.'}, 400)
        elif ids is not None and not (isinstance(ids, list) and all(isinstance(i, str) for i in ids)):
            self.send_json({'error': 'Invalid filter'}, 400)
        elif force_gemini is not None and not isinstance(force_gemini, bool):
            self.send_json({'error': 'Invalid forceGemini flag'}, 400)
        elif bot is None:
            self.send_json({'error': 'Chat is disabled: see the server console.'}, 503)
        else:
            try:
                allowed = None if ids is None else set(ids)
                events = (
                    bot.ask(session, question.strip(), allowed, force_gemini=force_gemini)
                    if force_gemini is not None
                    else bot.ask(session, question.strip(), allowed)
                )
                first = next(events)  # retrieval errors are raised here, while a status can still be sent
            except sys.modules['chatbot'].NoAbstracts as e:
                self.send_json({'error': str(e)}, 400)
            except Exception as e:  # missing credentials, network, quota...
                logger.exception('Chat failed: %s', e)
                self.send_json({'error': chat_error(e)}, 502)
            else:
                self.stream_events(first, events)

    def post_graphrag_chat(self, body: dict[str, Any]) -> None:
        """{"session": id or null, "question": text} -> NDJSON stream from ADK GraphRAG agents."""
        session, question = body.get('session'), body.get('question')
        force_gemini = body.get('forceGemini')
        gr = self._state('graphrag_chat')
        if session is not None and not (isinstance(session, str) and re.fullmatch(r'[0-9a-f]{32}', session)):
            self.send_json({'error': 'Invalid session'}, 400)
        elif not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION_CHARS:
            self.send_json({'error': f'Enter a question of 1 to {MAX_QUESTION_CHARS} characters.'}, 400)
        elif force_gemini is not None and not isinstance(force_gemini, bool):
            self.send_json({'error': 'Invalid forceGemini flag'}, 400)
        elif gr is None:
            self.send_json({'error': 'GraphRAG chat is disabled: see the server console.'}, 503)
        else:
            try:
                events = (
                    gr.ask(session, question.strip(), force_gemini=force_gemini)
                    if force_gemini is not None
                    else gr.ask(session, question.strip())
                )
                first = next(events)
            except Exception as e:
                logger.exception('GraphRAG chat failed: %s', e)
                self.send_json({'error': chat_error(e)}, 502)
            else:
                self.stream_events(first, events)

    def stream_events(self, first: dict[str, Any], events: Iterator[dict[str, Any]]) -> None:
        self.send_response(200)
        self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()  # no Content-Length: the end of the reply closes the connection
        connected = True

        def write(event):
            nonlocal connected
            try:
                if connected:
                    self.wfile.write(json.dumps(event, ensure_ascii=False).encode('utf-8') + b'\n')
            except OSError:  # the page was closed: keep going, so that the answer is saved
                connected = False

        write(first)
        try:
            for event in events:
                write(event)
        except Exception as e:
            logger.exception('Chat failed: %s', e)
            write({'error': chat_error(e)})

    def post_settings(self, body: dict[str, Any]) -> None:
        """{name: new value} for the changed parameters -> the updated list"""
        settings_mod = self._state('settings')
        if settings_mod is None:
            self.send_json({'error': 'Settings are unavailable: see the server console.'}, 503)
            return
        try:
            settings_mod.update(body)
            self.send_json(settings_mod.describe())
        except (ValueError, OSError) as e:
            self.send_json({'error': str(e)}, 400)

    def post_local_models(self, body: dict[str, Any]) -> None:
        """{"url": endpoint, "apiKey": optional} -> {"models": [...]}"""
        settings_mod = self._state('settings')
        url = body.get('url')
        if not isinstance(url, str) or not url.strip():
            self.send_json({'models': []})
            return
        try:
            if settings_mod is not None:
                url = settings_mod.validate_url(url.strip())
            api_key = body.get('apiKey')
            if not isinstance(api_key, str) or not api_key.strip():
                api_key = settings_mod.get_optional(settings_mod.LOCAL_MODEL_API_KEY) if settings_mod else ''
            from chatbot import list_local_models
            self.send_json({'models': list_local_models(url, api_key.strip())})
        except ValueError as e:
            self.send_json({'error': str(e)}, 400)
        except Exception as e:
            self.send_json({'error': f'Could not list models: {e}'}, 502)

    def do_GET(self) -> None:
        if not self.is_local():
            return
        parsed = urlsplit(self.path)
        path = parsed.path
        settings_mod = self._state('settings')
        bot = self._state('chatbot')
        gr = self._state('graphrag_chat')
        if path == '/settings.json':
            if settings_mod:
                self.send_json(settings_mod.describe())
            else:
                self.send_json({'error': 'Settings are unavailable: see the server console.'}, 503)
        elif path == '/chat/sessions.json':
            self.send_json(bot.store.sessions() if bot else [])
        elif m := re.fullmatch(r'/chat/([0-9a-f]{32})\.json', path):
            self.send_json(bot.store.messages(m.group(1)) if bot else [])
        elif path == '/graphrag-chat/sessions.json':
            self.send_json(gr.store.sessions() if gr else [])
        elif m := re.fullmatch(r'/graphrag-chat/([0-9a-f]{32})\.json', path):
            self.send_json(gr.store.messages(m.group(1)) if gr else [])
        elif path.startswith('/api/telemetry/'):
            self.get_telemetry(path, parse_qs(parsed.query))
        elif path == '/':
            self.send((STATIC_DIR / 'index.html').read_bytes(), 'text/html; charset=utf-8', no_cache=True)
        elif path == '/styles.css':
            self.send((STATIC_DIR / 'styles.css').read_bytes(), 'text/css; charset=utf-8', no_cache=True)
        elif path == '/app.js':
            self.send((STATIC_DIR / 'app.js').read_bytes(), 'application/javascript; charset=utf-8', no_cache=True)
        elif path == '/data.json':
            self.send_data_json()
        elif m := re.fullmatch(r'/features/(\d+)\.json', path):
            feat = self._state('features').get(m.group(1))
            if feat:
                self.send(json.dumps(feat, ensure_ascii=False).encode('utf-8'), 'application/json')
            else:
                self.send(b'Not found', 'text/plain', 404)
        elif m := re.fullmatch(r'/pdf/(\d+)\.pdf', path):
            pdf = PDF_DIR / f'{m.group(1)}.pdf'
            if pdf.is_file():
                self.send_file_stream(pdf, 'application/pdf')
            else:
                self.send(b'Not found', 'text/plain', 404)
        else:
            self.send(b'Not found', 'text/plain', 404)

    def do_DELETE(self) -> None:
        if not self.is_local():
            return
        path = urlsplit(self.path).path
        bot = self._state('chatbot')
        gr = self._state('graphrag_chat')
        if m := re.fullmatch(r'/chat/([0-9a-f]{32})', path):
            if bot is None:
                self.send_json({'error': 'Chat is disabled: see the server console.'}, 503)
            elif bot.store.delete(m.group(1)):
                self.send_json({'deleted': m.group(1)})
            else:
                self.send_json({'error': 'Session not found'}, 404)
        elif m := re.fullmatch(r'/graphrag-chat/([0-9a-f]{32})', path):
            if gr is None:
                self.send_json({'error': 'GraphRAG chat is disabled: see the server console.'}, 503)
            elif gr.store.delete(m.group(1)):
                if hasattr(gr, '_adk_sessions'):
                    gr._adk_sessions.discard(m.group(1))
                self.send_json({'deleted': m.group(1)})
            else:
                self.send_json({'error': 'Session not found'}, 404)
        else:
            self.send_json({'error': 'Not found'}, 404)

    def get_telemetry(self, path: str, query: dict[str, list[str]]) -> None:
        """Serve read-only /api/telemetry/* endpoints when telemetry is enabled."""
        try:
            from Agents.config import TELEMETRY_API_ENABLED, TELEMETRY_ENABLED
            from Agents.telemetry.api import _TRACE_ID_PATTERN, WINDOWS_NS, _run_summary
            from Agents.telemetry.metrics import compute_metrics, resolve_agents
            from Agents.telemetry.setup import get_store
            from Agents.telemetry.store import MAX_PAGE_SIZE
        except Exception:
            self.send_json({'error': 'Telemetry is unavailable'}, 404)
            return

        if not (TELEMETRY_ENABLED and TELEMETRY_API_ENABLED):
            self.send_json({'error': 'Telemetry API is disabled'}, 404)
            return

        store = self._state('telemetry_store') or get_store()
        if store is None:
            self.send_json({'error': 'Telemetry is not initialized'}, 503)
            return

        def _int_param(name: str, default: int, min_val: int, max_val: int | None = None) -> int:
            raw = query.get(name, [None])[0]
            if raw is None:
                return default
            try:
                val = int(raw)
            except ValueError as exc:
                raise ValueError(f'{name} must be an integer') from exc
            if val < min_val or (max_val is not None and val > max_val):
                raise ValueError(f'{name} out of range')
            return val

        try:
            if path == '/api/telemetry/runs':
                limit = _int_param('limit', 50, 1, MAX_PAGE_SIZE)
                offset = _int_param('offset', 0, 0)
                status = query.get('status', [None])[0]
                if status is not None and status not in ('OK', 'ERROR', 'UNSET'):
                    raise ValueError('Invalid status filter')
                self.send_json({'runs': [_run_summary(row) for row in store.list_runs(limit, offset, status)]})
            elif m := re.fullmatch(r'/api/telemetry/runs/([^/]+)', path):
                trace_id = m.group(1)
                if not _TRACE_ID_PATTERN.match(trace_id):
                    self.send_json({'error': 'trace_id must be 32 lowercase hex characters'}, 422)
                    return
                spans = store.get_trace_spans(trace_id)
                if not spans:
                    self.send_json({'error': 'Trace not found'}, 404)
                    return
                agent_of = resolve_agents(spans)
                for span in spans:
                    span['attributes'] = json.loads(span.pop('attributes_json') or '{}')
                    span['agent'] = agent_of.get(span['span_id'])
                logs = store.list_logs(trace_id=trace_id, limit=MAX_PAGE_SIZE)
                self.send_json({'trace_id': trace_id, 'spans': spans, 'logs': list(reversed(logs))})
            elif path == '/api/telemetry/logs':
                level = query.get('level', [None])[0]
                if level is not None and level not in ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'):
                    raise ValueError('Invalid log level')
                trace_id = query.get('trace_id', [None])[0]
                q = query.get('q', [None])[0]
                if q is not None and len(q) > 200:
                    raise ValueError('q exceeds 200 characters')
                window = query.get('window', [None])[0]
                if window is not None and window not in WINDOWS_NS:
                    raise ValueError('Invalid window')
                limit = _int_param('limit', 200, 1, MAX_PAGE_SIZE)
                offset = _int_param('offset', 0, 0)
                since_ns = time.time_ns() - WINDOWS_NS[window] if window else None
                logs = store.list_logs(level, trace_id, q, since_ns, limit, offset)
                self.send_json({'logs': logs})
            elif path == '/api/telemetry/metrics':
                window = query.get('window', ['24h'])[0]
                if window not in WINDOWS_NS:
                    raise ValueError('Invalid window')
                until_ns = time.time_ns()
                since_ns = until_ns - WINDOWS_NS[window]
                metrics = compute_metrics(store.spans_since(since_ns), store.runs_since(since_ns), since_ns, until_ns)
                self.send_json({'window': window, 'since_ns': since_ns, 'until_ns': until_ns, **metrics})
            else:
                self.send_json({'error': 'Not found'}, 404)
        except ValueError as exc:
            self.send_json({'error': str(exc)}, 400)

    def send_data_json(self) -> None:
        raw = self._state('data_bytes')
        etag = getattr(self.server, 'data_etag', None)
        if etag is None:
            etag = f'"{hashlib.sha256(raw).hexdigest()[:16]}"' if raw else ''
        if etag and self.headers.get('If-None-Match') == etag:
            self.send_response(304)
            self.send_header('ETag', etag)
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            return
        accept_gzip = 'gzip' in self.headers.get('Accept-Encoding', '').lower()
        if accept_gzip and raw:
            body = getattr(self.server, 'data_gzip', None) or gzip.compress(raw, compresslevel=6)
        else:
            body = raw
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Vary', 'Accept-Encoding')
        self.send_header('Cache-Control', 'no-cache')
        if etag:
            self.send_header('ETag', etag)
        if accept_gzip and raw:
            self.send_header('Content-Encoding', 'gzip')
        self.end_headers()
        self.wfile.write(body)

    def send_file_stream(self, path: Path, ctype: str, chunk_size: int = 64 * 1024) -> None:
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(path.stat().st_size))
        self.end_headers()
        with path.open('rb') as f:
            shutil.copyfileobj(f, self.wfile, chunk_size)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()

    if not DOCUMENTS_PATH.exists():
        sys.exit(f'{DOCUMENTS_PATH} not found: run the Knowledge Base notebook to create it.')
    data, features = load_data()
    records = data['records']
    data_bytes = json.dumps(data, ensure_ascii=False).encode('utf-8')
    print(f'Loaded {len(records)} records from {DOCUMENTS_PATH.name} '
          f'({sum(r["localPdf"] for r in records)} with local PDF, '
          f'{sum(len(r["related"]) for r in records)} related-document links, '
          f'{len(data["external"])} related documents not in the collection, '
          f'{len(data["externalKind"])} of them events, '
          f'{sum(p["local"] for p in data["externalPdf"].values())} with local PDF).')
    print(f'Features: '
          f'{sum(len(f["facts"]) for f in features.values())} atomic facts, '
          f'{sum(len(f["qas"]) for f in features.values())} Q&As.')

    telemetry_shutdown = None
    try:
        from Agents.telemetry import init_telemetry, shutdown_telemetry
        if init_telemetry() is not None:
            telemetry_shutdown = shutdown_telemetry
            print('Telemetry: enabled (SQLite + /api/telemetry/*).')
    except Exception as e:
        logger.warning('Telemetry disabled (%s).', e)

    settings_mod, chatbot = load_tools(records)
    if chatbot:
        print(f'Chat: {len(chatbot.index.ids)} abstracts indexed.')
    graphrag_chat = load_graphrag_chat()
    if graphrag_chat:
        print('GraphRAG chat: ADK pipeline ready.')

    server = ExplorerServer(('127.0.0.1', args.port), Handler,
                            data_bytes=data_bytes, features=features,
                            settings=settings_mod, chatbot=chatbot,
                            graphrag_chat=graphrag_chat)
    url = f'http://127.0.0.1:{args.port}/'
    print(f'Serving on {url}  (Ctrl+C to stop)')
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if telemetry_shutdown is not None:
            telemetry_shutdown()


if __name__ == '__main__':
    main()
