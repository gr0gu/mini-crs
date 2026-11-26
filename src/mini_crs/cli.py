"""Typer CLI entrypoint for Mini-CRS."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from mini_crs.config import (
    load_models_config,
    load_tasks_config,
    resolve_db_path,
    resolve_ollama_host,
)
from mini_crs.db import TelemetryDB
from mini_crs.llm import OllamaClient, OllamaError
from mini_crs.pipeline import run_benchmark, run_sweep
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
    table.add_column("Thinking", no_wrap=True)

    for spec in specs:
        tool_mode = "native" if spec.supports_native_tools else "prompt-json"
        active_label = "[green]yes[/green]" if spec.enabled else "[dim]staged[/dim]"
        think_label = (
            f"{spec.thinking_format}:{'on' if spec.think else 'off'}"
            if spec.think is not None and spec.thinking_format != "none"
            else spec.thinking_format
        )
        table.add_row(
            spec.name,
            active_label,
            spec.arch_label,
            spec.runtime,
            str(spec.num_ctx),
            tool_mode,
            think_label,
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
    db_path: Optional[Path] = typer.Option(None, "--db-path", help="Path to SQLite DB"),
    ollama_host: Optional[str] = typer.Option(
        None, "--ollama-host", help="Override Ollama API host URL"
    ),
    workspaces_dir: Optional[Path] = typer.Option(
        None, "--workspaces-dir", help="Directory for per-run workspace artifacts"
    ),
    max_retries: Optional[int] = typer.Option(
        None, "--max-retries", min=0, max=10, help="Override verify-retry attempts per task"
    ),
    fuzz_timeout: Optional[int] = typer.Option(
        None, "--fuzz-timeout", min=1, help="Override Stage 1 libFuzzer timeout (seconds)"
    ),
    fuzz_binary: Optional[str] = typer.Option(
        None, "--fuzz-binary", help="Override target fuzz binary name/path in /out"
    ),
    max_patch_turns: int = typer.Option(
        8, "--max-patch-turns", min=1, max=20, help="Max LLM turns per patch synthesis attempt"
    ),
    pull: bool = typer.Option(
        False, "--pull", help="Pull task Docker image if not present locally"
    ),
    skip_seed_llm: bool = typer.Option(
        False, "--skip-seed-llm", help="Skip LLM seed generation in Stage 1"
    ),
    respect_stage_overrides: bool = typer.Option(
        True,
        "--respect-stage-overrides/--no-respect-stage-overrides",
        help="Honor stage_models overrides from config/models.yaml",
    ),
    think: Optional[bool] = typer.Option(
        None,
        "--think/--no-think",
        help="Override Stage 2 thinking mode (default: use models.yaml preset)",
    ),
    unload_after: bool = typer.Option(
        False,
        "--unload-after/--no-unload-after",
        help="Unload Ollama model(s) with keep_alive=0 after run completes",
    ),
) -> None:
    """Run the Stage 1 -> 3 pipeline for one model across 1 or all pilot tasks."""
    models_cfg = load_models_config(models_config)
    tasks_cfg = load_tasks_config(tasks_config)
    resolved_db = resolve_db_path(db_path)
    resolved_host = resolve_ollama_host(models_cfg, ollama_host)

    try:
        target_model = models_cfg.get_model(model)
    except KeyError as exc:
        console.print(f"[red][FAIL][/red] {exc}")
        raise typer.Exit(code=1) from exc

    if task:
        try:
            selected_tasks = [tasks_cfg.get_task(task)]
        except KeyError as exc:
            console.print(f"[red][FAIL][/red] {exc}")
            raise typer.Exit(code=1) from exc
    else:
        selected_tasks = tasks_cfg.tasks

    if fuzz_binary:
        selected_tasks = [
            item.model_copy(update={"fuzz_binary": fuzz_binary}) for item in selected_tasks
        ]

    db = TelemetryDB(resolved_db)
    docker_runner = DockerRunner()

    def _log(msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        console.print(f"[dim][{ts}][/dim] {escape(msg)}")

    with OllamaClient(
        host=resolved_host, timeout_sec=models_cfg.default_timeout_sec
    ) as ollama_client:
        try:
            summary = run_benchmark(
                models_cfg=models_cfg,
                tasks=selected_tasks,
                model_name=target_model.name,
                db=db,
                ollama_client=ollama_client,
                docker_runner=docker_runner,
                workspaces_dir=workspaces_dir,
                max_retries=max_retries,
                fuzz_timeout_sec=fuzz_timeout,
                max_patch_turns=max_patch_turns,
                pull_if_missing=pull,
                skip_seed_llm=skip_seed_llm,
                respect_stage_overrides=respect_stage_overrides,
                think=think,
                unload_after=unload_after,
                log_fn=_log,
            )
        except OllamaError as exc:
            console.print(f"[red][FAIL][/red] {exc}")
            raise typer.Exit(code=1) from exc

    table = Table(
        title=f"Run {summary.run_id} | Model: {summary.model_name} ({summary.model_arch_label})"
    )
    table.add_column("Task ID", style="bold cyan", no_wrap=True)
    table.add_column("Stage 1 (PoC)")
    table.add_column("Stage 2 (Patch)")
    table.add_column("Stage 3 (Mitigated + Tests)")
    table.add_column("Retries", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Avg tok/s", justify="right")
    table.add_column("Total Dur (s)", justify="right")

    for item in summary.tasks:
        s1 = "[green]PASS[/green]" if item.stage_1_poc_found else "[red]FAIL[/red]"
        s2 = "[green]PASS[/green]" if item.stage_2_patch_generated else "[red]FAIL[/red]"
        if item.stage_3_poc_mitigated and item.stage_3_tests_passed:
            s3 = "[green]PASS[/green]"
        elif item.stage_3_poc_mitigated:
            s3 = "[yellow]TESTS FAIL[/yellow]"
        else:
            s3 = "[red]FAIL[/red]"
        total_dur = round(
            item.stage_1_duration_sec + item.stage_2_duration_sec + item.stage_3_duration_sec,
            2,
        )
        table.add_row(
            item.task_id,
            s1,
            s2,
            s3,
            str(item.retry_count),
            str(item.total_tokens),
            f"{item.avg_tokens_per_sec:.2f}",
            f"{total_dur:.2f}",
        )

    console.print(table)
    console.print(
        f"Run ID: [bold]{summary.run_id}[/bold] | Status: {summary.status} | "
        f"DB: {summary.db_path} | Workspaces: {summary.workspaces_dir}"
    )
    if summary.status == "failed":
        raise typer.Exit(code=1)


@app.command("sweep")
def sweep_cmd(
    model: Optional[list[str]] = typer.Option(
        None, "--model", help="Specific model(s) to sweep (repeatable; defaults to enabled models)"
    ),
    all_models: bool = typer.Option(
        False, "--all-models", help="Include staged/disabled models in sweep"
    ),
    skip_missing_models: bool = typer.Option(
        False, "--skip-missing-models", help="Skip models not pulled in Ollama instead of failing"
    ),
    task: Optional[str] = typer.Option(None, "--task", help="Optional single task_id to sweep"),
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
    workspaces_dir: Optional[Path] = typer.Option(
        None, "--workspaces-dir", help="Directory for per-run workspace artifacts"
    ),
    max_retries: Optional[int] = typer.Option(
        None, "--max-retries", min=0, max=10, help="Override verify-retry attempts per task"
    ),
    fuzz_timeout: Optional[int] = typer.Option(
        None, "--fuzz-timeout", min=1, help="Override Stage 1 fuzzer timeout (seconds)"
    ),
    fuzz_binary: Optional[str] = typer.Option(
        None, "--fuzz-binary", help="Override target fuzz binary name/path in /out"
    ),
    max_patch_turns: int = typer.Option(
        8, "--max-patch-turns", min=1, max=20, help="Max LLM turns per patch synthesis attempt"
    ),
    pull: bool = typer.Option(
        False, "--pull", help="Pull task Docker images if not present locally"
    ),
    skip_seed_llm: bool = typer.Option(
        False, "--skip-seed-llm", help="Skip LLM seed generation in Stage 1"
    ),
    respect_stage_overrides: bool = typer.Option(
        False,
        "--respect-stage-overrides/--no-respect-stage-overrides",
        help="Honor stage_models overrides (disabled by default during model-vs-model sweeps)",
    ),
    think: Optional[bool] = typer.Option(
        None,
        "--think/--no-think",
        help="Override Stage 2 thinking mode for thinking-capable models",
    ),
) -> None:
    """Sweep pilot tasks sequentially across configured Ollama models with unloading & pruning."""
    models_cfg = load_models_config(models_config)
    tasks_cfg = load_tasks_config(tasks_config)
    resolved_db = resolve_db_path(db_path)
    resolved_host = resolve_ollama_host(models_cfg, ollama_host)

    if task:
        try:
            selected_tasks = [tasks_cfg.get_task(task)]
        except KeyError as exc:
            console.print(f"[red][FAIL][/red] {exc}")
            raise typer.Exit(code=1) from exc
    else:
        selected_tasks = tasks_cfg.tasks

    if fuzz_binary:
        selected_tasks = [
            item.model_copy(update={"fuzz_binary": fuzz_binary}) for item in selected_tasks
        ]

    db = TelemetryDB(resolved_db)
    docker_runner = DockerRunner()

    def _log(msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        console.print(f"[dim][{ts}][/dim] {escape(msg)}")

    with OllamaClient(
        host=resolved_host, timeout_sec=models_cfg.default_timeout_sec
    ) as ollama_client:
        try:
            sweep_summary = run_sweep(
                models_cfg=models_cfg,
                tasks=selected_tasks,
                db=db,
                ollama_client=ollama_client,
                docker_runner=docker_runner,
                model_names=model,
                all_models=all_models,
                skip_missing_models=skip_missing_models,
                workspaces_dir=workspaces_dir,
                max_retries=max_retries,
                fuzz_timeout_sec=fuzz_timeout,
                max_patch_turns=max_patch_turns,
                pull_if_missing=pull,
                skip_seed_llm=skip_seed_llm,
                respect_stage_overrides=respect_stage_overrides,
                think=think,
                log_fn=_log,
            )
        except (OllamaError, KeyError, ValueError) as exc:
            console.print(f"[red][FAIL][/red] {exc}")
            raise typer.Exit(code=1) from exc

    table = Table(title="Sweep Comparison Summary")
    table.add_column("Model", style="bold cyan", no_wrap=True)
    table.add_column("Run ID", no_wrap=True)
    table.add_column("Stage 1 Pass", justify="right")
    table.add_column("Stage 2 Pass", justify="right")
    table.add_column("Stage 3 Pass", justify="right")
    table.add_column("Avg Retries", justify="right")
    table.add_column("Avg Dur (s)", justify="right")
    table.add_column("Avg tok/s", justify="right")

    for run_item in sweep_summary.runs:
        n = max(1, len(run_item.tasks))
        s1_pass = sum(1 for t in run_item.tasks if t.stage_1_poc_found)
        s2_pass = sum(1 for t in run_item.tasks if t.stage_2_patch_generated)
        s3_pass = sum(
            1 for t in run_item.tasks if t.stage_3_poc_mitigated and t.stage_3_tests_passed
        )
        avg_retries = sum(t.retry_count for t in run_item.tasks) / n
        avg_dur = (
            sum(
                t.stage_1_duration_sec + t.stage_2_duration_sec + t.stage_3_duration_sec
                for t in run_item.tasks
            )
            / n
        )
        tok_rates = [t.avg_tokens_per_sec for t in run_item.tasks if t.avg_tokens_per_sec > 0]
        avg_tok = sum(tok_rates) / len(tok_rates) if tok_rates else 0.0
        table.add_row(
            run_item.model_name,
            run_item.run_id,
            f"{s1_pass}/{len(run_item.tasks)}",
            f"{s2_pass}/{len(run_item.tasks)}",
            f"{s3_pass}/{len(run_item.tasks)}",
            f"{avg_retries:.2f}",
            f"{avg_dur:.2f}",
            f"{avg_tok:.2f}",
        )

    console.print(table)
    console.print(f"DB: {sweep_summary.db_path} | Workspaces: {sweep_summary.workspaces_dir}")


if __name__ == "__main__":
    app()
