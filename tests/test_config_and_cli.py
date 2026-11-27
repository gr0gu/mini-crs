"""Unit tests for YAML configs and Typer CLI commands."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mini_crs.cli import app
from mini_crs.config import StageModelsConfig, load_models_config, load_tasks_config

runner = CliRunner()


def test_models_yaml_active_and_staged_matrix() -> None:
    cfg = load_models_config()
    assert cfg.ollama_host == "http://localhost:11434"
    assert [m.name for m in cfg.models] == [
        "gemma4:12b-mlx",
        "xploiter/the-xploiter:latest",
        "gemma4:26b-mlx",
        "qwen3:30b",
    ]
    assert [m.name for m in cfg.active_models] == [
        "gemma4:12b-mlx",
        "xploiter/the-xploiter:latest",
    ]

    gemma4 = cfg.get_model("gemma4:12b-mlx")
    assert gemma4.enabled is True
    assert gemma4.think is False
    assert gemma4.num_predict == 4096

    xploiter = cfg.get_model("xploiter/the-xploiter:latest")
    assert xploiter.enabled is True
    assert xploiter.num_ctx == 16384
    assert xploiter.supports_native_tools is False
    assert xploiter.thinking_format == "none"
    assert xploiter.think is None
    assert xploiter.runtime == "GGUF"
    # `:latest` normalization resolves both bare and tagged names
    assert cfg.get_model("xploiter/the-xploiter").name == "xploiter/the-xploiter:latest"

    for name in ("gemma4:26b-mlx", "qwen3:30b"):
        staged = cfg.get_model(name)
        assert staged.enabled is False
        assert staged.num_ctx == 32768
        assert staged.num_predict == 4096
        assert staged.think is True
        assert staged.supports_native_tools is True


def test_stage_model_routing_defaults_and_overrides() -> None:
    cfg = load_models_config()
    assert cfg.resolve_stage_model("discovery", "gemma4:12b-mlx").name == "gemma4:12b-mlx"
    assert cfg.resolve_stage_model("patcher", "xploiter/the-xploiter").name == (
        "xploiter/the-xploiter:latest"
    )

    with_overrides = cfg.model_copy(
        update={
            "stage_models": StageModelsConfig(
                discovery="gemma4:12b-mlx",
                patcher="qwen3:30b",
                verifier=None,
            )
        }
    )
    assert with_overrides.resolve_stage_model("patcher", "gemma4:12b-mlx").name == "qwen3:30b"
    assert (
        with_overrides.resolve_stage_model(
            "patcher", "gemma4:12b-mlx", respect_stage_overrides=False
        ).name
        == "gemma4:12b-mlx"
    )
    assert with_overrides.resolve_stage_model("verifier", "gemma4:12b-mlx").name == (
        "gemma4:12b-mlx"
    )

    with pytest.raises(ValueError, match="Invalid CRS stage"):
        cfg.resolve_stage_model("unknown", "gemma4:12b-mlx")


def test_tasks_pilot_yaml_has_5_tasks() -> None:
    cfg = load_tasks_config()
    assert len(cfg.tasks) == 5
    assert all(task.platform == "linux/amd64" for task in cfg.tasks)
    assert cfg.tasks[0].task_id == "arvo:47101"


def test_cli_commands_work_offline(tmp_path: Path) -> None:
    db_file = tmp_path / "cli_runs.db"

    res_models = runner.invoke(app, ["list-models"])
    assert res_models.exit_code == 0
    assert "Active" in res_models.stdout
    assert "gemma4:12b-mlx" in res_models.stdout
    assert "gemma4:off" in res_models.stdout
    assert "xploiter/the-xploiter:latest" in res_models.stdout
    assert "gemma4:26b-mlx" in res_models.stdout

    res_active = runner.invoke(app, ["list-models", "--active-only"])
    assert res_active.exit_code == 0
    assert "gemma4:12b-mlx" in res_active.stdout
    assert "gemma4:26b-mlx" not in res_active.stdout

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
