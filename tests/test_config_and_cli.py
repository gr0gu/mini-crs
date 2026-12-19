"""Unit tests for YAML configs and Typer CLI commands."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mini_crs.cli import app
from mini_crs.config import (
    StageModelsConfig,
    load_models_config,
    load_tasks_config,
    read_bool_env,
)

runner = CliRunner()


def test_read_bool_env_accepts_common_boolean_spellings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINI_CRS_TEST_FLAG", "yes")
    assert read_bool_env("MINI_CRS_TEST_FLAG") is True
    monkeypatch.setenv("MINI_CRS_TEST_FLAG", "0")
    assert read_bool_env("MINI_CRS_TEST_FLAG") is False
    monkeypatch.delenv("MINI_CRS_TEST_FLAG")
    assert read_bool_env("MINI_CRS_TEST_FLAG", default=True) is True


def test_models_yaml_active_and_staged_matrix() -> None:
    cfg = load_models_config()
    assert cfg.ollama_host == "http://localhost:11434"
    assert cfg.api_base == "https://generativelanguage.googleapis.com/v1beta"
    assert [model.name for model in cfg.models] == [
        "gemini-4-helium",
        "gemma4:12b-mlx",
        "xploiter/the-xploiter:latest",
        "gemma4:26b-mlx",
        "qwen3:30b",
    ]
    assert [model.name for model in cfg.active_models] == [
        "gemini-4-helium",
        "gemma4:12b-mlx",
        "xploiter/the-xploiter:latest",
    ]
    gemini = cfg.get_model("gemini-4-helium")
    assert gemini.enabled is True
    assert gemini.provider == "gemini"
    assert gemini.runtime == "API"
    assert gemini.think is True
    assert gemini.num_predict == 16384
    assert len(cfg.gemini_safety_settings) == 4
    assert any(
        s.category == "HARM_CATEGORY_DANGEROUS_CONTENT" for s in cfg.gemini_safety_settings
    )

    gemma4 = cfg.get_model("gemma4:12b-mlx")
    assert gemma4.enabled is True
    assert gemma4.provider == "ollama"
    assert gemma4.think is False


def test_stage_model_routing_defaults_and_overrides() -> None:
    cfg = load_models_config()
    primary = cfg.get_model("gemini-4-helium")
    alternate = primary.model_copy(update={"name": "gemini-4-argon", "enabled": False})
    cfg = cfg.model_copy(update={"models": [*cfg.models, alternate]})
    assert cfg.resolve_stage_model("discovery", primary.name).name == "gemma4:12b-mlx"
    assert cfg.resolve_stage_model("patcher", primary.name).name == "gemini-4-helium"

    no_overrides = cfg.model_copy(update={"stage_models": StageModelsConfig()})
    assert no_overrides.resolve_stage_model("discovery", primary.name).name == primary.name

    with_overrides = cfg.model_copy(
        update={
            "stage_models": StageModelsConfig(
                discovery=primary.name,
                patcher=alternate.name,
                verifier=None,
            )
        }
    )
    assert with_overrides.resolve_stage_model("patcher", primary.name).name == alternate.name
    assert (
        with_overrides.resolve_stage_model(
            "patcher", primary.name, respect_stage_overrides=False
        ).name
        == primary.name
    )
    assert with_overrides.resolve_stage_model("verifier", primary.name).name == primary.name

    with pytest.raises(ValueError, match="Invalid CRS stage"):
        cfg.resolve_stage_model("unknown", primary.name)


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
    assert "gemini-4-helium" in res_models.stdout

    res_active = runner.invoke(app, ["list-models", "--active-only"])
    assert res_active.exit_code == 0
    assert "gemini-4-helium" in res_active.stdout

    res_gemini = runner.invoke(app, ["list-models", "--provider", "gemini"])
    assert res_gemini.exit_code == 0
    gemini_table = res_gemini.stdout.split("Stage overrides:")[0]
    assert "gemini-4-helium" in gemini_table
    assert "gemma4:12b-mlx" not in gemini_table

    res_model_search = runner.invoke(app, ["list-models", "--search", "GEMINI"])
    assert res_model_search.exit_code == 0
    search_table = res_model_search.stdout.split("Stage overrides:")[0]
    assert "gemini-4-helium" in search_table
    assert "gemma4:12b-mlx" not in search_table

    res_tasks = runner.invoke(app, ["list-tasks"])
    assert res_tasks.exit_code == 0
    assert "arvo:47101" in res_tasks.stdout

    res_task_id = runner.invoke(app, ["list-tasks", "--task-id", "arvo:47101"])
    assert res_task_id.exit_code == 0
    assert "arvo:47101" in res_task_id.stdout
    assert "arvo:3938" not in res_task_id.stdout

    res_repo_search = runner.invoke(app, ["list-tasks", "--repo", "ARVO-47101"])
    assert res_repo_search.exit_code == 0
    assert "arvo:47101" in res_repo_search.stdout
    assert "arvo:3938" not in res_repo_search.stdout

    res_init = runner.invoke(app, ["init-db", "--db-path", str(db_file)])
    assert res_init.exit_code == 0
    assert db_file.exists()

    res_check = runner.invoke(
        app,
        ["check", "--db-path", str(db_file), "--skip-ollama", "--skip-gemini", "--skip-docker"],
    )
    assert res_check.exit_code == 0
    assert "SQLite telemetry DB ready" in res_check.stdout

    res_bad_provider = runner.invoke(app, ["check", "--provider", "unknown"])
    assert res_bad_provider.exit_code != 0
