"""
Copyright 2026 Jerome Massot (jerome.massot.78@gmail.com)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
agents/live_proxy.py

WebSocket relay between a browser and the Vertex AI Gemini Live API,
authenticated with this server's Application Default Credentials — so the
frontend's voice assistant (frontend/avatar/) needs no API key.

  WS /ws/live
      The browser's @google/genai client connects here in "custom base URL"
      mode (vertexai: true, apiKey: '', httpOptions.baseUrl pointing at this
      server), which makes it open this URL as-is and send no credentials.
      This route opens the real Vertex AI BidiGenerateContent socket with an
      ADC bearer token and pipes frames both ways unchanged, except for one
      rewrite: in that mode the SDK leaves the setup message's model as
      "publishers/google/models/...", which Vertex AI only accepts
      project-qualified — so the first message's model gets a
      "projects/{PROJECT_ID}/locations/{LIVE_LOCATION}/" prefix.

Browsers don't apply CORS to WebSockets, so the Origin header is checked
against config.ALLOWED_ORIGINS here instead — otherwise any web page the user
visits could spend this server's Vertex AI quota through it. Allowed origins
are bounded too: at most config.LIVE_MAX_SESSIONS concurrent sessions per
instance (others are closed with 1013, try again later), each lasting at most
config.LIVE_MAX_SESSION_SECONDS (then closed with 4001). Message content
(audio, video, transcripts) is never logged.
"""

import asyncio
import json
import logging
import threading

import google.auth
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from google.auth.credentials import Credentials
from google.auth.transport.requests import Request
from starlette.websockets import WebSocketState
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from .config import ALLOWED_ORIGINS, LIVE_LOCATION, LIVE_MAX_SESSION_SECONDS, LIVE_MAX_SESSIONS, PROJECT_ID

LIVE_API_VERSION = "v1beta1"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

# WebSocket close codes (RFC 6455 §7.4.1).
NORMAL_CLOSURE = 1000
POLICY_VIOLATION = 1008
INTERNAL_ERROR = 1011
TRY_AGAIN_LATER = 1013
# Application-defined (4000-4999): the session reached LIVE_MAX_SESSION_SECONDS.
SESSION_TIME_LIMIT = 4001
BUSY_REASON = "Too many voice sessions are open. Try again later."
TIME_LIMIT_REASON = "Voice session time limit reached."
# Codes that describe a close but may never be sent in a close frame.
UNSENDABLE_CLOSE_CODES = {1005, 1006, 1015}
MAX_CLOSE_REASON_BYTES = 123

logger = logging.getLogger(__name__)

router = APIRouter()

# Sessions currently relayed by this process. A plain counter is enough: the
# check and the increment in live_proxy() run with no await between them.
_active_sessions = 0

_credentials: Credentials | None = None
_credentials_lock = threading.Lock()


def vertex_live_url(location: str) -> str:
    """
    Vertex AI Gemini Live (BidiGenerateContent) WebSocket URL for a location.

    :param location: Vertex AI location, e.g. "global" or "us-central1".
    :return: The wss:// endpoint URL.
    """
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return f"wss://{host}/ws/google.cloud.aiplatform.{LIVE_API_VERSION}.LlmBidiService/BidiGenerateContent"


def qualify_setup_message(message: str | bytes, project: str, location: str) -> str | bytes:
    """
    Project-qualify the model of a Live API setup message.

    :param message: A client frame as received from the browser.
    :param project: Google Cloud project id.
    :param location: Vertex AI location.
    :return: The setup message with "publishers/..." expanded to
        "projects/{project}/locations/{location}/publishers/...", or `message`
        unchanged if it is not such a setup message.
    """
    try:
        payload = json.loads(message)
    except (ValueError, UnicodeDecodeError):
        return message
    setup = payload.get("setup") if isinstance(payload, dict) else None
    if not isinstance(setup, dict):
        return message
    model = setup.get("model")
    if not isinstance(model, str) or not model.startswith("publishers/"):
        return message
    qualified_model = f"projects/{project}/locations/{location}/{model}"
    return json.dumps({**payload, "setup": {**setup, "model": qualified_model}})


def _access_token() -> str:
    """Return a valid ADC access token, refreshing it when expired (blocking — run off the event loop)."""
    global _credentials
    with _credentials_lock:
        credentials = _credentials
        if credentials is None:
            credentials, _ = google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
            _credentials = credentials
        if not credentials.valid:
            credentials.refresh(Request())
        token = credentials.token
        if not token:
            raise RuntimeError("Application Default Credentials returned no access token.")
        return token


async def _browser_to_vertex(websocket: WebSocket, upstream: ClientConnection) -> None:
    """Forward browser frames to Vertex AI until either side closes."""
    is_first_message = True
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message["text"] if message.get("text") is not None else message["bytes"]
            if is_first_message:
                data = qualify_setup_message(data, PROJECT_ID, LIVE_LOCATION)
                is_first_message = False
            await upstream.send(data)
    except ConnectionClosed:
        return


async def _vertex_to_browser(websocket: WebSocket, upstream: ClientConnection) -> None:
    """Forward Vertex AI frames to the browser until either side closes."""
    try:
        async for data in upstream:
            if isinstance(data, bytes):
                await websocket.send_bytes(data)
            else:
                await websocket.send_text(data)
    except (ConnectionClosed, WebSocketDisconnect):
        return


async def _close_browser(websocket: WebSocket, code: int | None, reason: str) -> None:
    """Close the browser socket if still open, mapping codes that can't be sent on the wire."""
    if websocket.client_state != WebSocketState.CONNECTED or websocket.application_state != WebSocketState.CONNECTED:
        return
    if code is None:
        code = NORMAL_CLOSURE
    elif code in UNSENDABLE_CLOSE_CODES:
        code = INTERNAL_ERROR
    truncated_reason = reason.encode()[:MAX_CLOSE_REASON_BYTES].decode(errors="ignore")
    try:
        await websocket.close(code=code, reason=truncated_reason)
    except RuntimeError as error:  # browser went away between the state check and the close
        logger.debug("Live proxy: browser socket already closed: %s", error)


async def _relay(websocket: WebSocket, upstream: ClientConnection) -> None:
    """Pipe frames both ways; when Vertex AI closes first, pass its close code/reason on to the browser."""
    tasks = {
        asyncio.create_task(_browser_to_vertex(websocket, upstream)),
        asyncio.create_task(_vertex_to_browser(websocket, upstream)),
    }
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Also reached when the session time limit cancels this coroutine:
        # cancelling the wait does not cancel the tasks it was waiting on.
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for task in done:
        task.result()  # re-raise unexpected errors
    await _close_browser(websocket, upstream.close_code, upstream.close_reason or "")


@router.websocket("/ws/live")
async def live_proxy(websocket: WebSocket) -> None:
    """
    Relay one Gemini Live session between the browser and Vertex AI.

    Closes with 1008 (policy violation) for an Origin outside
    config.ALLOWED_ORIGINS, 1013 (try again later) when LIVE_MAX_SESSIONS
    sessions are already open, 4001 when the session reaches
    LIVE_MAX_SESSION_SECONDS, 1011 (internal error) if ADC or the upstream
    connection fails, and otherwise mirrors Vertex AI's own close code/reason
    (e.g. 1007 for an invalid setup message).
    """
    global _active_sessions
    origin = websocket.headers.get("origin")
    if origin not in ALLOWED_ORIGINS:
        logger.warning("Live proxy: rejected connection from origin %r", origin)
        await websocket.close(code=POLICY_VIOLATION)
        return

    if _active_sessions >= LIVE_MAX_SESSIONS:
        logger.warning("Live proxy: refused a session, %d already open", _active_sessions)
        await websocket.accept()  # a close code reaches the browser only after the handshake
        await _close_browser(websocket, TRY_AGAIN_LATER, BUSY_REASON)
        return

    _active_sessions += 1
    try:
        await websocket.accept()
        logger.info("Live proxy: session opened (origin=%s, location=%s)", origin, LIVE_LOCATION)
        await _open_and_relay(websocket)
    finally:
        _active_sessions -= 1


async def _open_and_relay(websocket: WebSocket) -> None:
    """Open the Vertex AI socket with ADC and relay until either side closes or the time limit hits."""
    try:
        token = await asyncio.to_thread(_access_token)
        async with connect(
            vertex_live_url(LIVE_LOCATION),
            additional_headers={"Authorization": f"Bearer {token}"},
            max_size=None,  # Live API frames (video, long transcripts) can exceed the 1 MiB default
        ) as upstream:
            session_timer = asyncio.timeout(LIVE_MAX_SESSION_SECONDS)
            try:
                async with session_timer:
                    await _relay(websocket, upstream)
            except TimeoutError:
                if not session_timer.expired():
                    raise  # a network timeout inside the relay, not the session limit
                logger.info("Live proxy: session reached the %.0f s time limit", LIVE_MAX_SESSION_SECONDS)
                await _close_browser(websocket, SESSION_TIME_LIMIT, TIME_LIMIT_REASON)
                return
            logger.info("Live proxy: session closed (upstream code=%s)", upstream.close_code)
    except Exception as error:
        logger.exception("Live proxy: session failed")
        await _close_browser(websocket, INTERNAL_ERROR, f"Gemini Live proxy error: {type(error).__name__}")
