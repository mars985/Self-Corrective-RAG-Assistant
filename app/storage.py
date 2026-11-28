"""SQLite feedback log and in-memory conversation history."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.rag.state import ChatTurn

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    request_id TEXT PRIMARY KEY,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    query_type TEXT,
    route      TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    rating     TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    comment    TEXT,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class FeedbackStore:
    """Logs answered queries so feedback can be tied back to them."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        # One connection per call: SQLite connections aren't thread-safe.
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def log_query(self, result: dict):
        workflow = result.get("workflow", {})
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO queries "
                "(request_id, question, answer, query_type, route, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (
                    result["request_id"],
                    result["question"],
                    result["answer"],
                    workflow.get("query_type"),
                    workflow.get("route_decision"),
                    _now(),
                ),
            )

    def query_exists(self, request_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM queries WHERE request_id = ?", (request_id,)
            ).fetchone()
        return row is not None

    def add_feedback(self, request_id: str, rating: str, comment: str = "") -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO feedback (request_id, rating, comment, created_at) VALUES (?,?,?,?)",
                (request_id, rating, comment or None, _now()),
            )
            return int(cursor.lastrowid or 0)

    def list_feedback(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT f.id, f.request_id, f.rating, f.comment, f.created_at, "
                "q.question, q.query_type, q.route "
                "FROM feedback f LEFT JOIN queries q ON q.request_id = f.request_id "
                "ORDER BY f.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(rating = 'up'), 0) AS up, "
                "COALESCE(SUM(rating = 'down'), 0) AS down, COUNT(*) AS total FROM feedback"
            ).fetchone()
            queries = conn.execute("SELECT COUNT(*) AS n FROM queries").fetchone()["n"]

        total = row["total"] or 0
        return {
            "queries_logged": queries,
            "feedback_total": total,
            "thumbs_up": row["up"],
            "thumbs_down": row["down"],
            "satisfaction_rate": round(row["up"] / total, 3) if total else None,
        }


class SessionStore:
    """Chat history per session, capped so it can't grow without bound."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._sessions: dict[str, list[ChatTurn]] = {}

    def history(self, session_id: str) -> list[ChatTurn]:
        return list(self._sessions.get(session_id, [])) if session_id else []

    def append(self, session_id: str, question: str, answer: str):
        if not session_id:
            return
        turns = self._sessions.get(session_id, []) + [
            ChatTurn(role="user", content=question),
            ChatTurn(role="assistant", content=answer),
        ]
        # Cap history so old turns don't dominate the analysis prompt.
        self._sessions[session_id] = turns[-self.max_turns :]

    def clear(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def active_sessions(self) -> int:
        return len(self._sessions)


_feedback: FeedbackStore | None = None
_sessions: SessionStore | None = None


def get_feedback_store() -> FeedbackStore:
    global _feedback
    if _feedback is None:
        from app.config import get_settings

        _feedback = FeedbackStore(get_settings().feedback_db)
    return _feedback


def get_session_store() -> SessionStore:
    global _sessions
    if _sessions is None:
        _sessions = SessionStore()
    return _sessions
