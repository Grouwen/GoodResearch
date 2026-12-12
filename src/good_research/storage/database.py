"""SQLite persistence for research tasks and full conversation turns."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

TaskStatus = Literal["pending", "running", "waiting_user", "completed", "failed"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """Metadata row for a single product research task."""

    task_id: str
    thread_id: str
    product_url: str
    platform: str
    status: str
    workspace_dir: str
    report_path: str | None
    error_message: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """Serialized complete conversation turn stored for historical recall."""

    thread_id: str
    turn_number: int
    user_input: str
    messages_json: str
    created_at: str


@dataclass(frozen=True, slots=True)
class TurnSummary:
    """User-input-only summary of an older turn injected into system context."""

    turn_number: int
    user_input: str


class SQLiteStorage:
    """Lightweight SQLite persistence layer coexisting with LangGraph checkpoints."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create application tables and indexes idempotently."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    product_url TEXT NOT NULL,
                    platform TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    workspace_dir TEXT NOT NULL,
                    report_path TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_thread_id
                    ON tasks (thread_id);

                CREATE INDEX IF NOT EXISTS idx_tasks_created_at
                    ON tasks (created_at DESC);

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    turn_number INTEGER NOT NULL,
                    user_input TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (thread_id, turn_number)
                );

                CREATE INDEX IF NOT EXISTS idx_turns_thread_turn
                    ON conversation_turns (thread_id, turn_number);

                CREATE TABLE IF NOT EXISTS task_events (
                    task_id TEXT NOT NULL,
                    offset INTEGER NOT NULL,
                    type TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (task_id, offset)
                );
                """
            )

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            task_id=row["task_id"],
            thread_id=row["thread_id"],
            product_url=row["product_url"],
            platform=row["platform"],
            status=row["status"],
            workspace_dir=row["workspace_dir"],
            report_path=row["report_path"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_task(
        self,
        task_id: str,
        thread_id: str,
        product_url: str,
        workspace_dir: str | Path,
        platform: str = "",
        status: TaskStatus = "pending",
    ) -> TaskRecord:
        """Insert a new task row and return the persisted record."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, thread_id, product_url, platform, status,
                    workspace_dir, report_path, error_message, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                """,
                (task_id, thread_id, product_url, platform, status, str(workspace_dir), now, now),
            )
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            assert row is not None
            return self._row_to_task(row)

    def update_task(
        self,
        task_id: str,
        *,
        status: TaskStatus | None = None,
        platform: str | None = None,
        report_path: str | Path | None = None,
        error_message: str | None = None,
    ) -> TaskRecord:
        """Update mutable fields on an existing task record."""
        fields: list[str] = ["updated_at = ?"]
        params: list[object] = [_utc_now_iso()]

        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if platform is not None:
            fields.append("platform = ?")
            params.append(platform)
        if report_path is not None:
            fields.append("report_path = ?")
            params.append(str(report_path))
        if error_message is not None:
            fields.append("error_message = ?")
            params.append(error_message)

        params.append(task_id)
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE tasks SET {', '.join(fields)} WHERE task_id = ?",
                params,
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Task not found: {task_id}")
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            assert row is not None
            return self._row_to_task(row)

    def get_task(self, task_id: str) -> TaskRecord | None:
        """Fetch a task by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return self._row_to_task(row) if row is not None else None

    def list_tasks(self, limit: int = 50) -> list[TaskRecord]:
        """List recent tasks ordered by creation time descending."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_task(row) for row in rows]

    def save_turn(
        self,
        thread_id: str,
        turn_number: int,
        user_input: str,
        messages_json: str,
    ) -> TurnRecord:
        """Persist or update a complete user turn (user + tool calls + final reply)."""
        if turn_number < 1:
            raise ValueError("turn_number must be >= 1")
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_turns (
                    thread_id, turn_number, user_input, messages_json, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(thread_id, turn_number) DO UPDATE SET
                    user_input = excluded.user_input,
                    messages_json = excluded.messages_json
                """,
                (thread_id, turn_number, user_input, messages_json, now),
            )
            row = conn.execute(
                """
                SELECT thread_id, turn_number, user_input, messages_json, created_at
                FROM conversation_turns
                WHERE thread_id = ? AND turn_number = ?
                """,
                (thread_id, turn_number),
            ).fetchone()
            assert row is not None
            return TurnRecord(
                thread_id=row["thread_id"],
                turn_number=row["turn_number"],
                user_input=row["user_input"],
                messages_json=row["messages_json"],
                created_at=row["created_at"],
            )

    def get_turn(self, thread_id: str, turn_number: int) -> TurnRecord | None:
        """Retrieve a specific historical turn by thread ID and turn number."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT thread_id, turn_number, user_input, messages_json, created_at
                FROM conversation_turns
                WHERE thread_id = ? AND turn_number = ?
                """,
                (thread_id, turn_number),
            ).fetchone()
            if row is None:
                return None
            return TurnRecord(
                thread_id=row["thread_id"],
                turn_number=row["turn_number"],
                user_input=row["user_input"],
                messages_json=row["messages_json"],
                created_at=row["created_at"],
            )

    def get_latest_turn_number(self, thread_id: str) -> int:
        """Return the highest saved turn number for a thread, or 0 if none."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_number), 0) AS max_turn FROM conversation_turns WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            return int(row["max_turn"]) if row is not None else 0

    def get_older_user_inputs(
        self,
        thread_id: str,
        current_turn_number: int,
        recent_window: int = 20,
    ) -> list[TurnSummary]:
        """Return user inputs older than the recent window, ordered by turn_number ASC."""
        cutoff = current_turn_number - recent_window
        if cutoff < 1:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT turn_number, user_input
                FROM conversation_turns
                WHERE thread_id = ? AND turn_number <= ?
                ORDER BY turn_number ASC
                """,
                (thread_id, cutoff),
            ).fetchall()
            return [
                TurnSummary(
                    turn_number=int(row["turn_number"]),
                    user_input=str(row["user_input"]),
                )
                for row in rows
            ]

    def append_task_event(self, task_id: str, offset: int, event: dict[str, Any]) -> None:
        """Persist a single task stream event for history replay."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO task_events (task_id, offset, type, payload, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    offset,
                    str(event.get("type", "")),
                    json.dumps(event, ensure_ascii=False),
                    _utc_now_iso(),
                ),
            )

    def list_task_events(self, task_id: str) -> list[dict[str, Any]]:
        """Return persisted task events ordered by offset: [{"offset": n, "event": {...}}]."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT offset, payload FROM task_events WHERE task_id = ? ORDER BY offset ASC",
                (task_id,),
            ).fetchall()
            return [
                {"offset": int(row["offset"]), "event": json.loads(str(row["payload"]))}
                for row in rows
            ]
