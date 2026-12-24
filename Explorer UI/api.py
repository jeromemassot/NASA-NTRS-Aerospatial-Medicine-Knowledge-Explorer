"""FastAPI backend and static frontend host for the NASA NTRS Space Medicine Explorer.

Designed for Google Cloud Run (single-service deployment): loads documents and the
NumPy semantic index from GCS (or local disk) at startup, exposes the JSON/NDJSON
API, and serves the static Explorer UI at /.
"""
import gzip
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

EXPLORER_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXPLORER_DIR.parent
TOOLS_DIR = ROOT_DIR / 'Tools'
if str(EXPLORER_DIR) not in sys.path:
    sys.path.insert(0, str(EXPLORER_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))
if str(TOOLS_DIR) not in sys.path:
    sys.path.append(str(TOOLS_DIR))

import explorer  # noqa: E402
from ntrs import PDF_DIR  # noqa: E402

STATIC_DIR = EXPLORER_DIR / 'static'
LANDING_HTML = EXPLORER_DIR.parent / 'landing' / 'index.html'
MAX_QUESTION_CHARS = explorer.MAX_QUESTION_CHARS
MAX_CHAT_IDS = 50_000
MAX_BODY_BYTES = explorer.MAX_BODY_BYTES
CHAT_RATE_LIMIT_PER_MIN = int(os.environ.get('CHAT_RATE_LIMIT_PER_MIN', '20'))


class ChatRequest(BaseModel):
    session: str | None = None
    question: str
    ids: list[str] | None = None


class LocalModelsRequest(BaseModel):
    url: str = ''
    apiKey: str | None = Field(default=None)


_SESSION_ID_RE = re.compile(r'[A-Za-z0-9_-]{1,64}')


def _read_only_settings() -> bool:
    return os.environ.get('READ_ONLY_SETTINGS', '').strip().lower() in ('1', 'true', 'yes')


_iap_request: Any = None


def _verify_iap_jwt(token: str, audience: str) -> dict[str, Any]:
    """Verify an IAP-signed JWT against Google's IAP public keys and expected audience."""
    global _iap_request
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    if _iap_request is None:
        _iap_request = google_requests.Request()
    claims = id_token.verify_token(
        token,
        _iap_request,
        audience=audience,
        certs_url='https://www.gstatic.com/iap/verify/public_key',
    )
    return dict(claims)


def _current_user_id(request: Request) -> str:
    """Return the authenticated IAP user id, or 'local_user' when running locally."""
    audience = os.environ.get('IAP_AUDIENCE', '').strip()
    if audience:
        iap_jwt = request.headers.get('x-goog-iap-jwt-assertion', '').strip()
        if not iap_jwt:
            raise HTTPException(status_code=401, detail='Missing IAP assertion')
        try:
            claims = _verify_iap_jwt(iap_jwt, audience)
        except Exception as exc:
            logger.warning('IAP JWT verification failed: %s', exc)
            raise HTTPException(status_code=401, detail='Invalid IAP credentials') from exc
        raw = str(claims.get('sub') or claims.get('email') or '').strip()
    else:
        raw = (
            request.headers.get('x-goog-authenticated-user-id')
            or request.headers.get('x-goog-authenticated-user-email')
            or ''
        ).strip()
    if ':' in raw:
        raw = raw.split(':', 1)[1]
    cleaned = re.sub(r'[^A-Za-z0-9_.@-]', '_', raw)[:128]
    return cleaned or 'local_user'


def _vertex_sessions_enabled() -> bool:
    return bool(os.environ.get('AGENT_ENGINE_ID', '').strip())


def _build_state() -> dict[str, Any]:
    data, features = explorer.load_data()
    data['readOnlySettings'] = _read_only_settings()
    records = data['records']
    data_bytes = json.dumps(data, ensure_ascii=False).encode('utf-8')
    settings_mod, bot = explorer.load_tools(records)
    gr = explorer.load_graphrag_chat()
    return {
        'data_bytes': data_bytes,
        'data_etag': f'"{hashlib.sha256(data_bytes).hexdigest()[:16]}"' if data_bytes else '',
        'data_gzip': gzip.compress(data_bytes, compresslevel=6) if data_bytes else b'',
        'features': features,
        'settings': settings_mod,
        'chatbot': bot,
        'graphrag_chat': gr,
        'record_count': len(records),
    }


def create_app(initial_state: dict[str, Any] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        telemetry_shutdown = None
        try:
            from Agents.telemetry import init_telemetry, shutdown_telemetry
            init_telemetry()
            telemetry_shutdown = shutdown_telemetry
        except Exception as exc:
            logger.warning('Telemetry disabled (%s).', exc)

        if initial_state is not None:
            data_bytes = initial_state.get('data_bytes', b'')
            application.state.data = {
                'data_bytes': data_bytes,
                'data_etag': initial_state.get(
                    'data_etag',
                    f'"{hashlib.sha256(data_bytes).hexdigest()[:16]}"' if data_bytes else '',
                ),
                'data_gzip': initial_state.get(
                    'data_gzip',
                    gzip.compress(data_bytes, compresslevel=6) if data_bytes else b'',
                ),
                'features': initial_state.get('features', {}),
                'settings': initial_state.get('settings'),
                'chatbot': initial_state.get('chatbot'),
                'graphrag_chat': initial_state.get('graphrag_chat'),
                'record_count': initial_state.get('record_count', 0),
            }
        else:
            application.state.data = _build_state()
        try:
            yield
        finally:
            if telemetry_shutdown is not None:
                telemetry_shutdown()

    application = FastAPI(title='NASA NTRS Space Medicine Explorer', lifespan=lifespan)
    rate_lock = threading.Lock()
    rate_hits: dict[str, list[float]] = defaultdict(list)

    def _check_rate_limit(request: Request) -> bool:
        if CHAT_RATE_LIMIT_PER_MIN <= 0:
            return True
        fwd = request.headers.get('x-forwarded-for', '')
        ip = fwd.split(',')[0].strip() if fwd else (request.client.host if request.client else 'unknown')
        now = time.monotonic()
        cutoff = now - 60.0
        with rate_lock:
            hits = [t for t in rate_hits[ip] if t > cutoff]
            if len(hits) >= CHAT_RATE_LIMIT_PER_MIN:
                rate_hits[ip] = hits
                return False
            hits.append(now)
            rate_hits[ip] = hits
            return True

    @application.get('/healthz')
    def healthz(request: Request) -> dict[str, Any]:
        st = request.app.state.data
        bot = st.get('chatbot')
        return {
            'status': 'ok',
            'records': st.get('record_count', 0),
            'indexed': len(bot.index.ids) if bot and getattr(bot, 'index', None) else 0,
        }

    @application.get('/data.json')
    def get_data(request: Request) -> Response:
        st = request.app.state.data
        raw = st['data_bytes']
        etag = st['data_etag']
        if etag and request.headers.get('if-none-match') == etag:
            return Response(status_code=304, headers={'ETag': etag, 'Cache-Control': 'no-cache'})
        accept_enc = request.headers.get('accept-encoding', '')
        use_gzip = bool(st['data_gzip'] and 'gzip' in accept_enc)
        body = st['data_gzip'] if use_gzip else raw
        headers = {'Vary': 'Accept-Encoding', 'Cache-Control': 'no-cache'}
        if etag:
            headers['ETag'] = etag
        if use_gzip:
            headers['Content-Encoding'] = 'gzip'
        return Response(content=body, media_type='application/json', headers=headers)

    @application.get('/features/{doc_id}.json')
    def get_features(doc_id: str, request: Request) -> JSONResponse:
        if not doc_id.isdigit():
            raise HTTPException(status_code=404, detail='Not found')
        feat = request.app.state.data['features'].get(doc_id)
        if not feat:
            raise HTTPException(status_code=404, detail='Not found')
        return JSONResponse(content=feat)

    @application.get('/chat/sessions.json')
    def get_sessions(request: Request, ids: str | None = None) -> Response:
        bot = request.app.state.data.get('chatbot')
        if not bot:
            return JSONResponse([], headers={'Cache-Control': 'no-store'})
        user_id = _current_user_id(request)
        sessions = bot.store.sessions(user_id=user_id)
        if _read_only_settings() and not _vertex_sessions_enabled():
            if not ids:
                return JSONResponse([], headers={'Cache-Control': 'no-store'})
            allowed_ids = {s for s in ids.split(',') if _SESSION_ID_RE.fullmatch(s)}
            sessions = [s for s in sessions if s['id'] in allowed_ids]
        return JSONResponse(sessions, headers={'Cache-Control': 'no-store'})

    @application.get('/chat/{session_id}.json')
    def get_session_messages(session_id: str, request: Request) -> list[dict[str, Any]]:
        if not _SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail='Not found')
        bot = request.app.state.data.get('chatbot')
        return bot.store.messages(session_id, user_id=_current_user_id(request)) if bot else []

    @application.delete('/chat/{session_id}')
    def delete_chat_session(session_id: str, request: Request) -> Response:
        if not _SESSION_ID_RE.fullmatch(session_id):
            return JSONResponse({'error': 'Not found'}, status_code=404)
        bot = request.app.state.data.get('chatbot')
        if not bot:
            return JSONResponse({'error': 'Chat is disabled: see the server console.'}, status_code=503)
        if bot.store.delete(session_id, user_id=_current_user_id(request)):
            return JSONResponse({'deleted': session_id})
        return JSONResponse({'error': 'Session not found'}, status_code=404)

    @application.post('/chat')
    def post_chat(body: ChatRequest, request: Request) -> Response:
        cl = request.headers.get('content-length', '')
        if cl.isdigit() and int(cl) > MAX_BODY_BYTES:
            return JSONResponse({'error': 'Request body too large'}, status_code=413)
        if not _check_rate_limit(request):
            return JSONResponse({'error': 'Too many requests. Wait a minute and try again.'}, status_code=429)
        bot = request.app.state.data.get('chatbot')
        if body.session is not None and not _SESSION_ID_RE.fullmatch(body.session):
            return JSONResponse({'error': 'Invalid session'}, status_code=400)
        if body.ids is not None and len(body.ids) > MAX_CHAT_IDS:
            return JSONResponse({'error': 'Too many document IDs in filter'}, status_code=400)
        if not body.question.strip() or len(body.question) > MAX_QUESTION_CHARS:
            return JSONResponse(
                {'error': f'Enter a question of 1 to {MAX_QUESTION_CHARS} characters.'},
                status_code=400,
            )
        if bot is None:
            return JSONResponse({'error': 'Chat is disabled: see the server logs.'}, status_code=503)

        allowed = None if body.ids is None else set(body.ids)
        user_id = _current_user_id(request)
        try:
            events = bot.ask(body.session, body.question.strip(), allowed, user_id=user_id)
            first = next(events)
        except Exception as e:
            if type(e).__name__ in ('NoAbstracts', 'PromptBlockedError'):
                return JSONResponse({'error': str(e)}, status_code=400)
            logger.exception('Chat failed: %s', e)
            return JSONResponse({'error': explorer.chat_error(e)}, status_code=502)

        def ndjson_stream() -> Iterator[bytes]:
            yield json.dumps(first, ensure_ascii=False).encode('utf-8') + b'\n'
            try:
                for event in events:
                    yield json.dumps(event, ensure_ascii=False).encode('utf-8') + b'\n'
            except Exception as e:
                logger.exception('Chat failed: %s', e)
                yield json.dumps({'error': explorer.chat_error(e)}, ensure_ascii=False).encode('utf-8') + b'\n'

        return StreamingResponse(
            ndjson_stream(),
            media_type='application/x-ndjson; charset=utf-8',
            headers={'Cache-Control': 'no-store'},
        )

    @application.get('/graphrag-chat/sessions.json')
    def get_graphrag_sessions(request: Request, ids: str | None = None) -> Response:
        gr = request.app.state.data.get('graphrag_chat')
        if not gr:
            return JSONResponse([], headers={'Cache-Control': 'no-store'})
        user_id = _current_user_id(request)
        sessions = gr.store.sessions(user_id=user_id)
        if _read_only_settings() and not _vertex_sessions_enabled():
            if not ids:
                return JSONResponse([], headers={'Cache-Control': 'no-store'})
            allowed_ids = {s for s in ids.split(',') if _SESSION_ID_RE.fullmatch(s)}
            sessions = [s for s in sessions if s['id'] in allowed_ids]
        return JSONResponse(sessions, headers={'Cache-Control': 'no-store'})

    @application.get('/graphrag-chat/{session_id}.json')
    def get_graphrag_session_messages(session_id: str, request: Request) -> list[dict[str, Any]]:
        if not _SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=404, detail='Not found')
        gr = request.app.state.data.get('graphrag_chat')
        return gr.store.messages(session_id, user_id=_current_user_id(request)) if gr else []

    @application.delete('/graphrag-chat/{session_id}')
    def delete_graphrag_session(session_id: str, request: Request) -> Response:
        if not _SESSION_ID_RE.fullmatch(session_id):
            return JSONResponse({'error': 'Not found'}, status_code=404)
        gr = request.app.state.data.get('graphrag_chat')
        if not gr:
            return JSONResponse({'error': 'GraphRAG chat is disabled: see the server console.'}, status_code=503)
        if gr.store.delete(session_id, user_id=_current_user_id(request)):
            if hasattr(gr, '_adk_sessions'):
                gr._adk_sessions.discard(session_id)
            return JSONResponse({'deleted': session_id})
        return JSONResponse({'error': 'Session not found'}, status_code=404)

    @application.post('/graphrag-chat')
    def post_graphrag_chat(body: ChatRequest, request: Request) -> Response:
        cl = request.headers.get('content-length', '')
        if cl.isdigit() and int(cl) > MAX_BODY_BYTES:
            return JSONResponse({'error': 'Request body too large'}, status_code=413)
        if not _check_rate_limit(request):
            return JSONResponse({'error': 'Too many requests. Wait a minute and try again.'}, status_code=429)
        gr = request.app.state.data.get('graphrag_chat')
        if body.session is not None and not _SESSION_ID_RE.fullmatch(body.session):
            return JSONResponse({'error': 'Invalid session'}, status_code=400)
        if not body.question.strip() or len(body.question) > MAX_QUESTION_CHARS:
            return JSONResponse(
                {'error': f'Enter a question of 1 to {MAX_QUESTION_CHARS} characters.'},
                status_code=400,
            )
        if gr is None:
            return JSONResponse({'error': 'GraphRAG chat is disabled: see the server logs.'}, status_code=503)

        user_id = _current_user_id(request)
        try:
            events = gr.ask(body.session, body.question.strip(), user_id=user_id)
            first = next(events)
        except Exception as e:
            if type(e).__name__ == 'PromptBlockedError':
                return JSONResponse({'error': str(e)}, status_code=400)
            logger.exception('GraphRAG chat failed: %s', e)
            return JSONResponse({'error': explorer.chat_error(e)}, status_code=502)

        def ndjson_stream() -> Iterator[bytes]:
            yield json.dumps(first, ensure_ascii=False).encode('utf-8') + b'\n'
            try:
                for event in events:
                    yield json.dumps(event, ensure_ascii=False).encode('utf-8') + b'\n'
            except Exception as e:
                logger.exception('GraphRAG chat failed: %s', e)
                yield json.dumps({'error': explorer.chat_error(e)}, ensure_ascii=False).encode('utf-8') + b'\n'

        return StreamingResponse(
            ndjson_stream(),
            media_type='application/x-ndjson; charset=utf-8',
            headers={'Cache-Control': 'no-store'},
        )

    @application.get('/settings.json')
    def get_settings(request: Request) -> Response:
        if _read_only_settings():
            return JSONResponse({'error': 'Settings are read-only in this deployment.'}, status_code=403)
        settings_mod = request.app.state.data.get('settings')
        if not settings_mod:
            return JSONResponse({'error': 'Settings are unavailable.'}, status_code=503)
        return JSONResponse(settings_mod.describe())

    @application.post('/settings')
    def post_settings(body: dict[str, Any], request: Request) -> Response:
        if _read_only_settings():
            return JSONResponse({'error': 'Settings are read-only in this deployment.'}, status_code=403)
        settings_mod = request.app.state.data.get('settings')
        if settings_mod is None:
            return JSONResponse({'error': 'Settings are unavailable.'}, status_code=503)
        try:
            settings_mod.update(body)
            return JSONResponse(settings_mod.describe())
        except (ValueError, OSError) as e:
            return JSONResponse({'error': str(e)}, status_code=400)

    @application.post('/local-models')
    def post_local_models(body: LocalModelsRequest, request: Request) -> Response:
        if _read_only_settings():
            return JSONResponse({'error': 'Local model discovery is disabled in this deployment.'}, status_code=403)
        settings_mod = request.app.state.data.get('settings')
        url = body.url.strip()
        if not url:
            return JSONResponse({'models': []})
        try:
            if settings_mod is not None:
                url = settings_mod.validate_url(url)
            api_key = (body.apiKey or '').strip()
            if not api_key and settings_mod is not None:
                api_key = settings_mod.get_optional(settings_mod.LOCAL_MODEL_API_KEY)
            from chatbot import list_local_models
            return JSONResponse({'models': list_local_models(url, api_key.strip())})
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        except Exception as e:
            return JSONResponse({'error': f'Could not list models: {e}'}, status_code=502)

    @application.get('/pdf/{doc_id}.pdf')
    def get_pdf(doc_id: str) -> Response:
        if not doc_id.isdigit():
            raise HTTPException(status_code=404, detail='Not found')
        pdf = PDF_DIR / f'{doc_id}.pdf'
        if not pdf.is_file():
            raise HTTPException(status_code=404, detail='Not found')
        return FileResponse(pdf, media_type='application/pdf')

    @application.get('/landing')
    def get_landing() -> Response:
        if not LANDING_HTML.is_file():
            raise HTTPException(status_code=404, detail='Not found')
        return FileResponse(LANDING_HTML, media_type='text/html; charset=utf-8')

    @application.get('/')
    def get_index() -> Response:
        return FileResponse(
            STATIC_DIR / 'index.html',
            media_type='text/html; charset=utf-8',
            headers={'Cache-Control': 'no-cache'},
        )

    @application.get('/app.js')
    def get_app_js() -> Response:
        return FileResponse(
            STATIC_DIR / 'app.js',
            media_type='application/javascript; charset=utf-8',
            headers={'Cache-Control': 'no-cache'},
        )

    @application.get('/styles.css')
    def get_styles_css() -> Response:
        return FileResponse(
            STATIC_DIR / 'styles.css',
            media_type='text/css; charset=utf-8',
            headers={'Cache-Control': 'no-cache'},
        )

    application.mount('/', StaticFiles(directory=STATIC_DIR, html=True), name='static')
    return application


app = create_app()
