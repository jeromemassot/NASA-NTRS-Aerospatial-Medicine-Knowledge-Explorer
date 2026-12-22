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
agents/telemetry/store.py

SQLite persistence for telemetry: finished OpenTelemetry spans (written by
exporter.py) and log records (written by logging_handler.py), plus the read
queries behind the dashboard API (api.py).

One connection guarded by a lock, WAL mode so the dashboard's reads don't
block the exporter's writes. Modeled on ADK's own
google/adk/telemetry/sqlite_span_exporter.py, but with the extra columns the
dashboard needs (kind, status/error, token counts, TTFT) and a logs table.

Token columns: `output_tokens` is the *visible* output only — reasoning
(thinking) tokens are stored separately in `reasoning_tokens`, whereas the
OTel attribute gen_ai.usage.output_tokens includes them.
"""

import sqlite3
import threading
import time
from dataclasses import astuple, dataclass, fields
from pathlib import Path

MAX_PAGE_SIZE = 500
NANOS_PER_DAY = 86_400 * 1_000_000_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
  span_id          TEXT PRIMARY KEY,
  trace_id         TEXT NOT NULL,
  parent_span_id   TEXT,
  name             TEXT NOT NULL,
  kind             TEXT NOT NULL,
  label            TEXT,
  start_ns         INTEGER NOT NULL,
  end_ns           INTEGER NOT NULL,
  duration_ms      REAL NOT NULL,
  status           TEXT NOT NULL,
  error            TEXT,
  input_tokens     INTEGER,
  output_tokens    INTEGER,
  reasoning_tokens INTEGER,
  cached_tokens    INTEGER,
  ttft_ms          REAL,
  attributes_json  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS spans_trace_idx ON spans(trace_id);
CREATE INDEX IF NOT EXISTS spans_start_idx ON spans(start_ns);
CREATE INDEX IF NOT EXISTS spans_kind_start_idx ON spans(kind, start_ns);

CREATE TABLE IF NOT EXISTS logs (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  ts_ns      INTEGER NOT NULL,
  level      TEXT NOT NULL,
  levelno    INTEGER NOT NULL,
  logger     TEXT NOT NULL,
  message    TEXT NOT NULL,
  trace_id   TEXT,
  span_id    TEXT,
  session_id TEXT
);
CREATE INDEX IF NOT EXISTS logs_ts_idx ON logs(ts_ns);
CREATE INDEX IF NOT EXISTS logs_trace_idx ON logs(trace_id);
"""


@dataclass(frozen=True)
class SpanRow:
    """One finished span, flattened for the `spans` table (column order matters)."""

    span_id: str
    trace_id: str
    parent_span_id: str | None
    name: str
    kind: str          # run | invocation | agent | llm | inference | tool | db | other
    label: str | None  # agent name / model / tool name, depending on kind
    start_ns: int
    end_ns: int
    duration_ms: float
    status: str        # OK | ERROR | UNSET
    error: str | None
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    cached_tokens: int | None
    ttft_ms: float | None
    attributes_json: str


@dataclass(frozen=True)
class LogRow:
    """One log record, flattened for the `logs` table (column order matters)."""

    ts_ns: int
    level: str
    levelno: int
    logger: str
    message: str
    trace_id: str | None
    span_id: str | None
    session_id: str | None


_SPAN_COLUMNS = [f.name for f in fields(SpanRow)]
_LOG_COLUMNS = [f.name for f in fields(LogRow)]
_INSERT_SPAN = (
    f"INSERT OR REPLACE INTO spans ({', '.join(_SPAN_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _SPAN_COLUMNS)})"
)
_INSERT_LOG = (
    f"INSERT INTO logs ({', '.join(_LOG_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _LOG_COLUMNS)})"
)

# One row per request trace: the root "api.ask" span, with token totals and
# span counts aggregated over every span sharing its trace_id.
_RUNS_SELECT = """
SELECT r.trace_id, r.span_id, r.start_ns, r.duration_ms, r.status, r.error,
       r.ttft_ms AS answer_ttft_ms, r.attributes_json,
       (SELECT COUNT(*) FROM spans s WHERE s.trace_id = r.trace_id) AS span_count,
       CASE WHEN EXISTS (SELECT 1 FROM spans s WHERE s.trace_id = r.trace_id AND s.kind = 'llm')
            THEN (SELECT COUNT(*) FROM spans s WHERE s.trace_id = r.trace_id AND s.kind = 'llm')
            ELSE (SELECT COUNT(*) FROM spans s WHERE s.trace_id = r.trace_id AND s.kind = 'inference')
       END AS llm_calls,
       (SELECT COUNT(*) FROM spans s WHERE s.trace_id = r.trace_id AND s.kind = 'tool') AS tool_calls,
       (SELECT COALESCE(SUM(input_tokens), 0) FROM spans s
         WHERE s.trace_id = r.trace_id AND s.kind IN ('llm', 'agent')) AS input_tokens,
       (SELECT COALESCE(SUM(output_tokens), 0) FROM spans s
         WHERE s.trace_id = r.trace_id AND s.kind IN ('llm', 'agent')) AS output_tokens,
       (SELECT COALESCE(SUM(reasoning_tokens), 0) FROM spans s
         WHERE s.trace_id = r.trace_id AND s.kind IN ('llm', 'agent')) AS reasoning_tokens,
       (SELECT COALESCE(SUM(cached_tokens), 0) FROM spans s
         WHERE s.trace_id = r.trace_id AND s.kind IN ('llm', 'agent')) AS cached_tokens
FROM spans r
WHERE r.kind = 'run'
"""


def clamp_limit(limit: int) -> int:
    """Bound a caller-supplied page size to [1, MAX_PAGE_SIZE]."""
    return max(1, min(limit, MAX_PAGE_SIZE))


class TelemetryStore:
    """Thread-safe SQLite store for spans and logs."""

    def __init__(self, db_path: str) -> None:
        """
        Open (creating if needed) the SQLite database at `db_path`.

        :param db_path: Filesystem path of the database file; its parent
            directory is created if missing.
        """
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # ── Writes ────────────────────────────────────────────────────────────────

    def insert_spans(self, rows: list[SpanRow]) -> None:
        """Insert (or replace, by span_id) a batch of finished spans."""
        if not rows:
            return
        with self._lock:
            self._conn.executemany(_INSERT_SPAN, [astuple(row) for row in rows])
            self._conn.commit()

    def insert_log(self, row: LogRow) -> None:
        """Insert one log record."""
        with self._lock:
            self._conn.execute(_INSERT_LOG, astuple(row))
            self._conn.commit()

    def prune(self, retention_days: int, now_ns: int | None = None) -> None:
        """
        Delete spans and logs older than `retention_days`.

        :param retention_days: Age cutoff in days; <= 0 disables pruning.
        :param now_ns: Current time in ns since epoch (injectable for tests).
        """
        if retention_days <= 0:
            return
        cutoff = (now_ns or time.time_ns()) - retention_days * NANOS_PER_DAY
        with self._lock:
            self._conn.execute("DELETE FROM spans WHERE start_ns < ?", (cutoff,))
            self._conn.execute("DELETE FROM logs WHERE ts_ns < ?", (cutoff,))
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying connection."""
        with self._lock:
            self._conn.close()

    # ── Reads ─────────────────────────────────────────────────────────────────

    def _query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, params).fetchall()]

    def list_runs(self, limit: int = 50, offset: int = 0, status: str | None = None) -> list[dict]:
        """
        Most recent request traces first.

        :param limit: Page size (clamped to MAX_PAGE_SIZE).
        :param offset: Rows to skip.
        :param status: Optional filter on the run span's status ("OK" | "ERROR").
        :return: One dict per run — see _RUNS_SELECT for the columns.
        """
        sql = _RUNS_SELECT
        params: list = []
        if status:
            sql += " AND r.status = ?"
            params.append(status)
        sql += " ORDER BY r.start_ns DESC LIMIT ? OFFSET ?"
        params += [clamp_limit(limit), max(0, offset)]
        return self._query(sql, params)

    def get_trace_spans(self, trace_id: str) -> list[dict]:
        """Every span in one trace, in start order."""
        return self._query("SELECT * FROM spans WHERE trace_id = ? ORDER BY start_ns", (trace_id,))

    def list_logs(
        self,
        level: str | None = None,
        trace_id: str | None = None,
        text: str | None = None,
        since_ns: int | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[dict]:
        """
        Log records, newest first, with optional filters.

        :param level: Minimum level name (e.g. "WARNING" returns WARNING+).
        :param trace_id: Only records emitted inside this trace.
        :param text: Case-insensitive substring match on message or logger name.
        :param since_ns: Only records at or after this timestamp.
        :param limit: Page size (clamped to MAX_PAGE_SIZE).
        :param offset: Rows to skip.
        """
        clauses: list[str] = []
        params: list = []
        if level:
            clauses.append("levelno >= ?")
            params.append(_level_number(level))
        if trace_id:
            clauses.append("trace_id = ?")
            params.append(trace_id)
        if text:
            clauses.append("(message LIKE ? OR logger LIKE ?)")
            params += [f"%{text}%", f"%{text}%"]
        if since_ns is not None:
            clauses.append("ts_ns >= ?")
            params.append(since_ns)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM logs {where} ORDER BY ts_ns DESC, id DESC LIMIT ? OFFSET ?"
        params += [clamp_limit(limit), max(0, offset)]
        return self._query(sql, params)

    def spans_since(self, since_ns: int) -> list[dict]:
        """
        Lightweight span rows (no attributes JSON) for every trace whose run
        started at or after `since_ns` — the input to metrics.compute_metrics().
        """
        return self._query(
            """
            SELECT span_id, trace_id, parent_span_id, name, kind, label, start_ns,
                   duration_ms, status, input_tokens, output_tokens,
                   reasoning_tokens, cached_tokens, ttft_ms
            FROM spans
            WHERE trace_id IN (SELECT trace_id FROM spans WHERE kind = 'run' AND start_ns >= ?)
            """,
            (since_ns,),
        )

    def runs_since(self, since_ns: int) -> list[dict]:
        """Run rows (as list_runs) started at or after `since_ns`, oldest first."""
        return self._query(_RUNS_SELECT + " AND r.start_ns >= ? ORDER BY r.start_ns", (since_ns,))


_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}


def _level_number(level: str) -> int:
    """Map a level name to its logging number; unknown names mean DEBUG (no filtering)."""
    return _LEVELS.get(level.upper(), 10)
