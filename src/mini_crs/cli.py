"""Typer CLI entrypoint for Mini-CRS."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from mini_crs.config import (
    load_models_config,
    load_tasks_config,
    resolve_db_path,
    resolve_ollama_host,
)
from mini_crs.db import TelemetryDB
from mini_crs.llm import OllamaClient, OllamaError
from mini_crs.sandbox import DockerRunner, DockerSandboxError

app = typer.Typer(
    name="mini-crs",
    help="Mini-CRS: Local CyberGym-E2E benchmark orchestrator",
    no_args_is_help=True,
)
console = Console()


@app.command("init-db")
def init_db(
    db_path: Optional[Path] = typer.Option(None, help="Path to SQLite telemetry DB"),
) -> None:
    """Initialize the SQLite telemetry database schema."""
    resolved_db = resolve_db_path(db_path)
    db = TelemetryDB(resolved_db)
    db.init_schema()
    console.print(f"[green]Initialized SQLite telemetry DB:[/green] {resolved_db}")


@app.command("list-models")
def list_models(
    models_config: Optional[Path] = typer.Option(
        None, "--models-config", help="Path to models.yaml"
    ),
    active_only: bool = typer.Option(
        False, "--active-only", help="Show only enabled models"
    ),
) -> None:
    """List the configured Ollama models, active flags, and per-stage overrides."""
    cfg = load_models_config(models_config)
    specs = cfg.active_models if active_only else cfg.models
    table = Table(title=f"Configured Ollama Models (host: {cfg.ollama_host})")
    table.add_column("Model", style="bold cyan", no_wrap=True)
    table.add_column("Active", no_wrap=True)
    table.add_column("Arch Label")
    table.add_column("Runtime")
    table.add_column("num_ctx", justify="right")
    table.add_column("Tool Mode")
    table.add_column("Thinking")

    for spec in specs:
        tool_mode = "native" if spec.supports_native_tools else "prompt-json"
        active_label = "[green]yes[/green]" if spec.enabled else "[dim]staged[/dim]"
        table.add_row(
            spec.name,
            active_label,
            spec.arch_label,
            spec.runtime,
            str(spec.num_ctx),
            tool_mode,
            spec.thinking_format,
        )
    console.print(table)

    overrides = {
        stage: getattr(cfg.stage_models, stage)
        for stage in ("discovery", "patcher", "verifier")
        if getattr(cfg.stage_models, stage)
    }
    if overrides:
        summary = ", ".join(f"{stage}={model}" for stage, model in overrides.items())
        console.print(f"[cyan]Stage overrides:[/cyan] {summary}")


@app.command("list-tasks")
def list_tasks(
    tasks_config: Optional[Path] = typer.Option(
        None, "--tasks-config", help="Path to tasks_pilot.yaml"
    ),
) -> None:
    """List the 5 configured CyberGym-E2E pilot tasks."""
    cfg = load_tasks_config(tasks_config)
    table = Table(title="Configured Pilot Tasks")
    table.add_column("Task ID", style="bold cyan", no_wrap=True)
    table.add_column("Repo")
    table.add_column("Docker Image", no_wrap=True)
    table.add_column("Platform")
    table.add_column("Build Cmd")

    for task in cfg.tasks:
        table.add_row(
            task.task_id,
            task.repo_name,
            task.docker_image,
            task.platform,
            task.build_cmd,
        )
    console.print(table)


@app.command("check")
def check(
    models_config: Optional[Path] = typer.Option(
        None, "--models-config", help="Path to models.yaml"
    ),
    tasks_config: Optional[Path] = typer.Option(
        None, "--tasks-config", help="Path to tasks_pilot.yaml"
    ),
    db_path: Optional[Path] = typer.Option(None, "--db-path", help="Path to SQLite DB"),
    ollama_host: Optional[str] = typer.Option(
        None, "--ollama-host", help="Override Ollama API host URL"
    ),
    smoke_image: Optional[str] = typer.Option(
        None, "--smoke-image", help="Docker image to boot for linux/amd64 smoke test"
    ),
    smoke_task: Optional[str] = typer.Option(
        None, "--smoke-task", help="Task ID from tasks_pilot.yaml to smoke test"
    ),
    pull: bool = typer.Option(
        False, "--pull", help="Pull smoke-test image if not present locally"
    ),
    skip_ollama: bool = typer.Option(
        False, "--skip-ollama", help="Skip Ollama reachability and model checks"
    ),
    skip_docker: bool = typer.Option(
        False, "--skip-docker", help="Skip Docker daemon and container checks"
    ),
    all_models: bool = typer.Option(
        False, "--all-models", help="Check staged/disabled models in addition to active ones"
    ),
) -> None:
    """Verify SQLite telemetry DB, Ollama models, and Docker linux/amd64 sandbox."""
    models_cfg = load_models_config(models_config)
    tasks_cfg = load_tasks_config(tasks_config)
    resolved_db = resolve_db_path(db_path)
    resolved_host = resolve_ollama_host(models_cfg, ollama_host)
    target_models = models_cfg.models if all_models else models_cfg.active_models
    staged_count = len(models_cfg.models) - len(models_cfg.active_models)

    has_failure = False

    # 1. SQLite DB check
    db = TelemetryDB(resolved_db)
    db.init_schema()
    console.print(f"[green][OK][/green] SQLite telemetry DB ready: {resolved_db}")

    # 2. Ollama check
    if skip_ollama:
        console.print("[yellow][SKIP][/yellow] Ollama checks skipped")
    else:
        with OllamaClient(host=resolved_host, timeout_sec=models_cfg.default_timeout_sec) as client:
            ok, info = client.ping()
            if not ok:
                has_failure = True
                console.print(
                    f"[red][FAIL][/red] Ollama unreachable at {resolved_host}: {info}"
                )
            else:
                console.print(
                    f"[green][OK][/green] Ollama reachable at {resolved_host} (version: {info})"
                )
                try:
                    statuses = client.check_models(target_models)
                except OllamaError as exc:
                    has_failure = True
                    console.print(f"[red][FAIL][/red] Failed listing Ollama models: {exc}")
                else:
                    table = Table(title="Ollama Model Availability")
                    table.add_column("Configured Model", style="bold", no_wrap=True)
                    table.add_column("Status")
                    table.add_column("Matched Tag", no_wrap=True)
                    table.add_column("Notes")

                    for item in statuses:
                        if item.available:
                            table.add_row(
                                item.name,
                                "[green]AVAILABLE[/green]",
                                item.matched_tag or item.name,
                                "",
                            )
                        else:
                            has_failure = True
                            table.add_row(
                                item.name,
                                "[red]MISSING[/red]",
                                "-",
                                f"Run: ollama pull {item.name}",
                            )
                    console.print(table)
                    if not all_models and staged_count > 0:
                        console.print(
                            f"[dim]{staged_count} staged model(s) skipped; "
                            "pass --all-models to include them.[/dim]"
                        )

    # 3. Docker & optional smoke-test check
    if skip_docker:
        console.print("[yellow][SKIP][/yellow] Docker checks skipped")
    else:
        runner = DockerRunner()
        docker_status = runner.check_docker()
        if not docker_status.available:
            has_failure = True
            console.print(
                f"[red][FAIL][/red] Docker daemon unavailable: {docker_status.error}"
            )
        else:
            console.print(
                "[green][OK][/green] Docker daemon ready "
                f"(version={docker_status.server_version}, arch={docker_status.architecture})"
            )

            target_image = smoke_image
            target_task_id = "smoke-test"
            target_platform = "linux/amd64"
            if smoke_task:
                try:
                    task_spec = tasks_cfg.get_task(smoke_task)
                except KeyError as exc:
                    has_failure = True
                    console.print(f"[red][FAIL][/red] {exc}")
                else:
                    target_image = task_spec.docker_image
                    target_task_id = task_spec.task_id
                    target_platform = task_spec.platform

            if target_image:
                console.print(
                    f"Running container smoke test on {target_image} ({target_platform})..."
                )
                try:
                    res = runner.smoke_test(
                        image=target_image,
                        task_id=target_task_id,
                        platform=target_platform,
                        pull_if_missing=pull,
                    )
                except DockerSandboxError as exc:
                    has_failure = True
                    console.print(f"[red][FAIL][/red] Smoke test failed: {exc}")
                else:
                    if res.exit_code == 0:
                        console.print(
                            f"[green][OK][/green] Smoke test passed ({res.duration_sec}s)"
                        )
                    else:
                        has_failure = True
                        console.print(
                            f"[red][FAIL][/red] Smoke test exited {res.exit_code}: {res.stderr}"
                        )
                    if res.stdout.strip():
                        console.print(res.stdout.strip())

    if has_failure:
        raise typer.Exit(code=1)


@app.command("prune")
def prune() -> None:
    """Force-remove leftover Docker containers created by mini-crs."""
    runner = DockerRunner()
    try:
        removed = runner.prune_containers()
    except DockerSandboxError as exc:
        console.print(f"[red][FAIL][/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Removed {removed} managed container(s).[/green]")


@app.command("run")
def run_cmd(
    model: str = typer.Option(..., "--model", help="Ollama model name from config/models.yaml"),
    task: Optional[str] = typer.Option(None, "--task", help="Optional single task_id to run"),
    models_config: Optional[Path] = typer.Option(
        None, "--models-config", help="Path to models.yaml"
    ),
    tasks_config: Optional[Path] = typer.Option(
        None, "--tasks-config", help="Path to tasks_pilot.yaml"
    ),
) -> None:
    """Run the Stage 1->3 pipeline for one model (implemented in Phases 2-3)."""
    console.print(
        f"[yellow]Pipeline execution for model={model}, task={task or 'all'} "
        "will be implemented in Phases 2-3.[/yellow]"
    )


@app.command("sweep")
def sweep_cmd(
    models_config: Optional[Path] = typer.Option(
        None, "--models-config", help="Path to models.yaml"
    ),
    tasks_config: Optional[Path] = typer.Option(
        None, "--tasks-config", help="Path to tasks_pilot.yaml"
    ),
) -> None:
    """Sweep all 4 Ollama models across the 5 pilot tasks (implemented in Phase 4)."""
    console.print(
        "[yellow]4-model sweep command will be implemented in Phase 4.[/yellow]"
    )


if __name__ == "__main__":
    app()
