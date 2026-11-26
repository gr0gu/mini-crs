"""Unit tests for SQLite telemetry schema and operations."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mini_crs.db import TelemetryDB


def test_schema_creation_wal_and_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "runs.db"
    db = TelemetryDB(db_path)
    db.init_schema()

    assert db_path.exists()

    conn = sqlite3.connect(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"

        run_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(benchmark_runs);").fetchall()
        }
        assert run_cols == {
            "id",
            "model_name",
            "model_arch_label",
            "started_at",
            "finished_at",
            "status",
        }

        task_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(task_results);").fetchall()
        }
        assert task_cols == {
            "id",
            "run_id",
            "task_id",
            "repo_name",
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
    finally:
        conn.close()


def test_run_and_task_lifecycle_and_cascade(tmp_path: Path) -> None:
    db = TelemetryDB(tmp_path / "runs.db")
    db.init_schema()

    run_id = db.create_run("gemma4:26b-mlx", "26B-A4B MLX", run_id="run-001")
    run_row = db.get_run(run_id)
    assert run_row is not None
    assert run_row["status"] == "running"
    assert run_row["finished_at"] is None

    result_id = db.create_task_result(run_id, "arvo:47101", "arvo-47101")
    db.update_task_result(
        result_id,
        stage_1_poc_found=True,
        stage_1_duration_sec=14.2,
        stage_2_patch_generated=True,
        stage_2_duration_sec=22.5,
        stage_3_poc_mitigated=True,
        stage_3_tests_passed=True,
        stage_3_duration_sec=18.9,
        retry_count=1,
        total_tokens=4096,
        avg_tokens_per_sec=48.3,
        asan_summary="heap-buffer-overflow",
        patch_diff="--- a/foo.c\n+++ b/foo.c\n",
        agent_trace="step 1",
        error_log="",
    )

    row = db.get_task_result(result_id)
    assert row is not None
    assert row["stage_1_poc_found"] == 1
    assert row["stage_3_tests_passed"] == 1
    assert row["retry_count"] == 1
    assert row["avg_tokens_per_sec"] == pytest.approx(48.3)

    db.finish_run(run_id, status="completed")
    finished = db.get_run(run_id)
    assert finished is not None
    assert finished["status"] == "completed"
    assert finished["finished_at"] is not None

    assert len(db.list_runs(model_name="gemma4:26b-mlx")) == 1
    assert len(db.list_task_results(run_id=run_id)) == 1

    with pytest.raises(ValueError, match="Invalid task_results fields"):
        db.update_task_result(result_id, bogus_column="x")

    # Verify ON DELETE CASCADE removes child task_results rows
    with db._connect() as conn:
        conn.execute("DELETE FROM benchmark_runs WHERE id = ?", (run_id,))
    assert db.list_task_results(run_id=run_id) == []
