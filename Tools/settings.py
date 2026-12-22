"""Read and edit the parameters of the .env file at the root of the project.

Values are read from the file at each call, so edits apply without a restart.
Variables missing from the file are looked up in the environment.
"""
import os
import re
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import dotenv_values

ENV_PATH = Path(__file__).resolve().parent.parent / '.env'
TOP_K = 'SEMANTIC_TOP_K'
TOP_K_MAX = 50
LOCAL_MODEL_URL = 'LOCAL_MODEL_URL'
LOCAL_MODEL_API_KEY = 'LOCAL_MODEL_API_KEY'
LOCAL_MODEL_NAME = 'LOCAL_MODEL_NAME'
FORCE_GEMINI = 'FORCE_GEMINI'
SECRET_RE = re.compile(r'KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE', re.I)
_lock = threading.Lock()


def get(name: str) -> str:
    """Return a required parameter."""
    value = dotenv_values(ENV_PATH, interpolate=False).get(name) or os.environ.get(name)
    if not value:
        raise ValueError(f'{name} is not set in .env')
    return value


def get_optional(name: str, default: str = '') -> str:
    """Return an optional parameter, or default when unset or empty."""
    if not ENV_PATH.exists():
        return os.environ.get(name) or default
    return dotenv_values(ENV_PATH, interpolate=False).get(name) or os.environ.get(name) or default


def validate_url(value: str) -> str:
    """Validate an optional HTTP(S) endpoint URL."""
    if not value:
        return ''
    parts = urlsplit(value)
    if parts.scheme not in ('http', 'https') or not parts.netloc:
        raise ValueError(f'{LOCAL_MODEL_URL} must be a valid http:// or https:// URL.')
    return value


def parse_top_k(value: int | str) -> int:
    if not re.fullmatch(r'\d{1,4}', str(value)) or not 1 <= int(value) <= TOP_K_MAX:
        raise ValueError(f'{TOP_K} must be a whole number from 1 to {TOP_K_MAX}.')
    return int(value)


def parse_bool(value: bool | int | str) -> str:
    """Normalize a boolean setting to 'true' or 'false'."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    norm = str(value).strip().lower()
    if norm in ('1', 'true', 'yes', 'on'):
        return 'true'
    if norm in ('0', 'false', 'no', 'off', ''):
        return 'false'
    raise ValueError(f'{FORCE_GEMINI} must be true or false.')


def force_gemini() -> bool:
    """Return True when Gemini should be used even if a local model server is configured."""
    return parse_bool(get_optional(FORCE_GEMINI, 'false')) == 'true'


def top_k() -> int:
    """Return the number of abstracts retrieved for each question."""
    return parse_top_k(get(TOP_K))


def describe() -> list[dict[str, Any]]:
    """Return the parameters for display. The value of a secret is never included."""
    out = []
    values = dotenv_values(ENV_PATH, interpolate=False)
    for name, value in values.items():
        secret = bool(SECRET_RE.search(name))
        item = {'name': name, 'secret': secret, 'isSet': bool(value), 'value': '' if secret else value or ''}
        if name == TOP_K:
            item.update(min=1, max=TOP_K_MAX)
        elif name == FORCE_GEMINI:
            norm = (value or '').strip().lower()
            item.update(type='bool', value='true' if norm in ('1', 'true', 'yes', 'on') else 'false')
        out.append(item)
    return out


def quote(value: str) -> str:
    if re.fullmatch(r'[\w./:@+,=-]*', value):
        return value
    return "'" + value.replace('\\', '\\\\').replace("'", "\\'") + "'"


def _split_comment(rhs: str) -> str:
    """Return the trailing inline comment (including leading whitespace) from a raw .env value."""
    quote_char, escaped = None, False
    for i, ch in enumerate(rhs):
        if quote_char:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == quote_char:
                quote_char = None
        elif ch in ("'", '"'):
            quote_char = ch
        elif ch == '#' and (i == 0 or rhs[i - 1] in (' ', '\t')):
            start = i
            while start > 0 and rhs[start - 1] in (' ', '\t'):
                start -= 1
            return rhs[start:]
    return ''


def update(changes: dict[str, Any]) -> None:
    """Write changed values to .env, keeping comments and all other lines as they are."""
    with _lock:
        current = dotenv_values(ENV_PATH, interpolate=False)
        with ENV_PATH.open(encoding='utf-8', newline='') as f:
            text = f.read()
        for name, value in changes.items():
            if name not in current:
                raise ValueError(f'Unknown parameter: {name}')
            if not isinstance(value, str) or re.search(r'[\x00-\x1f\x7f]', value) or '\n' in (current[name] or ''):
                raise ValueError(f'{name}: only single-line text values can be edited.')
            value = value.strip()
            if name == TOP_K:
                value = str(parse_top_k(value))
            elif name == LOCAL_MODEL_URL:
                value = validate_url(value)
            elif name == FORCE_GEMINI:
                value = parse_bool(value)
            line = re.compile(rf'^([ \t]*(?:export[ \t]+)?{re.escape(name)}[ \t]*)(?:=([^\r\n]*))?(?=\r?$)', re.M)
            def replace_line(m: re.Match[str], v: str = value) -> str:
                return f'{m.group(1)}={quote(v)}{_split_comment(m.group(2) or "")}'

            text, n = line.subn(replace_line, text)
            if not n:
                raise ValueError(f'{name}: line not found in .env')
        tmp = ENV_PATH.with_name('.env.tmp')
        with tmp.open('w', encoding='utf-8', newline='') as f:
            f.write(text)
        os.replace(tmp, ENV_PATH)
