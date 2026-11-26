"""SQLite telemetry persistence layer for Mini-CRS runs and task metrics."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_ALLOWED_TASK_RESULT_FIELDS: frozenset[str] = frozenset(
    {
        "stage_1_poc_found",
        "stage_1_duration_sec",
        "stage_2_patch_generated",
        "stage_2_duration_sec",
        "stage_3_poc_mitigated",
        "stage_3_tests_passed",
        "stage_3_duration_sec",
        "retry_count",
        "total_tokens",
        "avg_tokens_per_sec",
        "asan_summary",
        "patch_diff",
        "agent_trace",
        "error_log",
    }
)

_BOOL_FIELDS: frozenset[str] = frozenset(
    {
        "stage_1_poc_found",
        "stage_2_patch_generated",
        "stage_3_poc_mitigated",
        "stage_3_tests_passed",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TelemetryDB:
    """Thread-safe/WAL-enabled SQLite telemetry store for benchmark runs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    model_arch_label TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    status TEXT NOT NULL DEFAULT 'running'
                );

                CREATE TABLE IF NOT EXISTS task_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
                    task_id TEXT NOT NULL,
                    repo_name TEXT NOT NULL,
                    stage_1_poc_found INTEGER NOT NULL DEFAULT 0,
                    stage_1_duration_sec REAL NOT NULL DEFAULT 0.0,
                    stage_2_patch_generated INTEGER NOT NULL DEFAULT 0,
                    stage_2_duration_sec REAL NOT NULL DEFAULT 0.0,
                    stage_3_poc_mitigated INTEGER NOT NULL DEFAULT 0,
                    stage_3_tests_passed INTEGER NOT NULL DEFAULT 0,
                    stage_3_duration_sec REAL NOT NULL DEFAULT 0.0,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    avg_tokens_per_sec REAL NOT NULL DEFAULT 0.0,
                    asan_summary TEXT NOT NULL DEFAULT '',
                    patch_diff TEXT NOT NULL DEFAULT '',
                    agent_trace TEXT NOT NULL DEFAULT '',
                    error_log TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_task_results_run_id
                    ON task_results(run_id);
                CREATE INDEX IF NOT EXISTS idx_task_results_task_id
                    ON task_results(task_id);
                """
            )

    def create_run(
        self,
        model_name: str,
        model_arch_label: str,
        run_id: str | None = None,
    ) -> str:
        """Insert a new benchmark run row and return its ID."""
        resolved_id = run_id or uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_runs (id, model_name, model_arch_label, started_at, status)
                VALUES (?, ?, ?, ?, 'running')
                """,
                (resolved_id, model_name, model_arch_label, _utc_now_iso()),
            )
        return resolved_id

    def finish_run(self, run_id: str, status: str = "completed") -> None:
        """Mark a benchmark run finished with status and timestamp."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE benchmark_runs
                SET finished_at = ?, status = ?
                WHERE id = ?
                """,
                (_utc_now_iso(), status, run_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"benchmark_run not found: {run_id}")

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a single benchmark run by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM benchmark_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_runs(self, model_name: str | None = None) -> list[dict[str, Any]]:
        """List benchmark runs ordered newest first, optionally filtered by model."""
        with self._connect() as conn:
            if model_name:
                rows = conn.execute(
                    """
                    SELECT * FROM benchmark_runs
                    WHERE model_name = ?
                    ORDER BY started_at DESC
                    """,
                    (model_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM benchmark_runs ORDER BY started_at DESC"
                ).fetchall()
            return [dict(row) for row in rows]

    def create_task_result(self, run_id: str, task_id: str, repo_name: str) -> int:
        """Insert a task_results row for a run and return its integer ID."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO task_results (run_id, task_id, repo_name)
                VALUES (?, ?, ?)
                """,
                (run_id, task_id, repo_name),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("Failed to retrieve inserted task_results row id")
            return int(cursor.lastrowid)

    def update_task_result(self, result_id: int, **kwargs: Any) -> None:
        """Update allowed columns on a task_results row."""
        if not kwargs:
            return
        invalid_keys = set(kwargs) - _ALLOWED_TASK_RESULT_FIELDS
        if invalid_keys:
            raise ValueError(
                f"Invalid task_results fields: {', '.join(sorted(invalid_keys))}"
            )

        assignments: list[str] = []
        values: list[Any] = []
        for key, value in kwargs.items():
            assignments.append(f"{key} = ?")
            if key in _BOOL_FIELDS:
                values.append(1 if bool(value) else 0)
            else:
                values.append(value)
        values.append(result_id)

        sql = f"UPDATE task_results SET {', '.join(assignments)} WHERE id = ?"
        with self._connect() as conn:
            cursor = conn.execute(sql, values)
            if cursor.rowcount == 0:
                raise KeyError(f"task_results row not found: {result_id}")

    def get_task_result(self, result_id: int) -> dict[str, Any] | None:
        """Fetch a single task_results row by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM task_results WHERE id = ?",
                (result_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_task_results(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """List task_results rows, optionally filtered by run_id."""
        with self._connect() as conn:
            if run_id is not None:
                rows = conn.execute(
                    "SELECT * FROM task_results WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM task_results ORDER BY id ASC"
                ).fetchall()
            return [dict(row) for row in rows]
