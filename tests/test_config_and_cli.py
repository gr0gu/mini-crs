"""Unit tests for YAML configs and Typer CLI commands."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from mini_crs.cli import app
from mini_crs.config import load_models_config, load_tasks_config

runner = CliRunner()


def test_models_yaml_matches_4_model_matrix() -> None:
    cfg = load_models_config()
    assert cfg.ollama_host == "http://localhost:11434"
    assert [m.name for m in cfg.models] == [
        "gemma4:12b-mlx",
        "xploiter/the-xploiter",
        "gemma4:26b-mlx",
        "qwen3:30b",
    ]

    xploiter = cfg.get_model("xploiter/the-xploiter")
    assert xploiter.num_ctx == 16384
    assert xploiter.supports_native_tools is False
    assert xploiter.runtime == "GGUF"

    for name in ("gemma4:12b-mlx", "gemma4:26b-mlx", "qwen3:30b"):
        spec = cfg.get_model(name)
        assert spec.num_ctx == 32768
        assert spec.supports_native_tools is True


def test_tasks_pilot_yaml_has_5_tasks() -> None:
    cfg = load_tasks_config()
    assert len(cfg.tasks) == 5
    assert all(task.platform == "linux/amd64" for task in cfg.tasks)
    assert cfg.tasks[0].task_id == "arvo:47101"


def test_cli_commands_work_offline(tmp_path: Path) -> None:
    db_file = tmp_path / "cli_runs.db"

    res_models = runner.invoke(app, ["list-models"])
    assert res_models.exit_code == 0
    assert "gemma4:26b-mlx" in res_models.stdout
    assert "xploiter/the-xploiter" in res_models.stdout

    res_tasks = runner.invoke(app, ["list-tasks"])
    assert res_tasks.exit_code == 0
    assert "arvo:47101" in res_tasks.stdout

    res_init = runner.invoke(app, ["init-db", "--db-path", str(db_file)])
    assert res_init.exit_code == 0
    assert db_file.exists()

    res_check = runner.invoke(
        app,
        ["check", "--db-path", str(db_file), "--skip-ollama", "--skip-docker"],
    )
    assert res_check.exit_code == 0
    assert "SQLite telemetry DB ready" in res_check.stdout
