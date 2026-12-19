"""Single-process Stage 1 -> 3 benchmark pipeline orchestrator."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from mini_crs.agents import (
    TraceEvent,
    generate_patch,
    run_discovery,
    verify_patch,
)
from mini_crs.config import (
    ModelsConfig,
    ModelSpec,
    TaskSpec,
    find_repo_root,
)
from mini_crs.db import TelemetryDB
from mini_crs.llm import OllamaClient, OllamaError
from mini_crs.sandbox import DockerRunner, DockerSandboxError, ManagedContainer


class TaskRunSummary(BaseModel):
    """Telemetry summary for a single task inside a benchmark run."""

    task_id: str
    repo_name: str
    workspace_dir: str
    stage_1_poc_found: bool = False
    stage_1_duration_sec: float = 0.0
    stage_2_patch_generated: bool = False
    stage_2_duration_sec: float = 0.0
    stage_3_poc_mitigated: bool = False
    stage_3_tests_passed: bool = False
    stage_3_duration_sec: float = 0.0
    retry_count: int = 0
    total_tokens: int = 0
    avg_tokens_per_sec: float = 0.0
    asan_summary: str = ""
    patch_diff: str = ""
    error_log: str = ""


class BenchmarkRunSummary(BaseModel):
    """Summary for an entire benchmark run across 1..N tasks."""

    run_id: str
    model_name: str
    model_arch_label: str
    status: str
    db_path: str
    workspaces_dir: str
    tasks: list[TaskRunSummary] = Field(default_factory=list)


class SweepSummary(BaseModel):
    """Summary across all models executed in a multi-model sweep."""

    models: list[str] = Field(default_factory=list)
    runs: list[BenchmarkRunSummary] = Field(default_factory=list)
    db_path: str
    workspaces_dir: str


def sanitize_task_dir(task_id: str) -> str:
    """Convert task IDs like `arvo:47101` into cross-platform directory names."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (task_id or "").strip()).strip("_")
    return cleaned or "task"


def format_duration(seconds: float) -> str:
    """Format a duration for concise CLI and telemetry output."""
    value = max(0.0, float(seconds))
    if value < 60:
        return f"{value:.2f}s"
    if value < 3600:
        minutes, remainder = divmod(value, 60)
        return f"{int(minutes)}m {remainder:.1f}s"
    hours, remainder = divmod(value, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours)}h {int(minutes)}m {seconds:.1f}s"


def resolve_effective_source_dir(
    container: ManagedContainer,
    configured_source_dir: str,
) -> str:
    """Verify configured source_dir inside container, with `/src` or `/srs` fallback."""
    configured = (configured_source_dir or "/src").rstrip("/") or "/src"
    candidates = [configured]
    for fallback in ("/src", "/srs"):
        if fallback not in candidates:
            candidates.append(fallback)
    checks = " ; ".join(
        f"if [ -d {shlex.quote(path)} ]; then echo {shlex.quote(path)}; exit 0; fi"
        for path in candidates
    )
    res = container.exec(checks, timeout_sec=10)
    found = res.stdout.strip().splitlines()
    if found and found[0].strip():
        return found[0].strip()
    return configured


def _persist_trace(workspace_dir: Path, trace: list[TraceEvent]) -> str:
    trace_payload = json.dumps(
        [event.model_dump() for event in trace],
        indent=2,
    )
    (workspace_dir / "agent_trace.json").write_text(trace_payload, encoding="utf-8")
    return trace_payload


def _apply_think_override(spec: ModelSpec, think_override: bool | None) -> ModelSpec:
    """Apply optional `--think/--no-think` override only to thinking-capable models."""
    if think_override is None or spec.thinking_format == "none":
        return spec
    return spec.model_copy(update={"think": think_override})


def _resolve_client_for_model(
    model: ModelSpec,
    default_client: OllamaClient,
    provider_clients: dict[str, OllamaClient] | None,
) -> OllamaClient:
    if provider_clients and model.provider in provider_clients:
        return provider_clients[model.provider]
    return default_client


def run_single_task(
    *,
    db: TelemetryDB,
    run_id: str,
    task: TaskSpec,
    models_cfg: ModelsConfig,
    primary_model_name: str,
    ollama_client: OllamaClient,
    docker_runner: DockerRunner,
    workspaces_dir: Path,
    provider_clients: dict[str, OllamaClient] | None = None,
    max_retries: int | None = None,
    fuzz_timeout_sec: int | None = None,
    max_patch_turns: int = 8,
    pull_if_missing: bool = False,
    skip_seed_llm: bool = False,
    respect_stage_overrides: bool = True,
    think: bool | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[TaskRunSummary, bool]:
    """Execute Stages 1 -> 3 for one task and log telemetry to SQLite.

    Returns `(summary, had_unhandled_error)`.
    """
    task_workspace = workspaces_dir / run_id / sanitize_task_dir(task.task_id)
    task_workspace.mkdir(parents=True, exist_ok=True)
    result_id = db.create_task_result(run_id, task.task_id, task.repo_name)

    discovery_model = models_cfg.resolve_stage_model(
        "discovery",
        primary_model_name,
        respect_stage_overrides=respect_stage_overrides,
    )
    patcher_model = _apply_think_override(
        models_cfg.resolve_stage_model(
            "patcher",
            primary_model_name,
            respect_stage_overrides=respect_stage_overrides,
        ),
        think,
    )
    discovery_client = _resolve_client_for_model(discovery_model, ollama_client, provider_clients)
    patcher_client = _resolve_client_for_model(patcher_model, ollama_client, provider_clients)
    effective_retries = task.max_retries if max_retries is None else max(0, int(max_retries))
    if log_fn is not None:
        log_fn(f"Starting task {task.task_id} ({task.docker_image})...")

    trace: list[TraceEvent] = []
    stage_1_found = False
    stage_1_dur = 0.0
    stage_2_gen = False
    stage_2_dur = 0.0
    stage_3_mitigated = False
    stage_3_tests = False
    stage_3_duration_sec = 0.0
    retry_count = 0
    total_tokens = 0
    tok_samples: list[float] = []
    asan_summary = ""
    last_patch_diff = ""
    error_log = ""
    unhandled_error = False

    try:
        with docker_runner.start_container(
            image=task.docker_image,
            task_id=task.task_id,
            platform=task.platform,
            pull_if_missing=pull_if_missing,
        ) as container:
            effective_source = resolve_effective_source_dir(container, task.source_dir)
            if effective_source != task.source_dir:
                trace.append(
                    TraceEvent(
                        stage="pipeline",
                        event="source_dir_resolved",
                        detail={
                            "configured": task.source_dir,
                            "resolved": effective_source,
                        },
                    )
                )

            # Stage 1: Discovery
            disc = run_discovery(
                container=container,
                task=task,
                workspace_dir=task_workspace,
                ollama_client=discovery_client,
                model=discovery_model,
                source_dir=effective_source,
                fuzz_timeout_sec=fuzz_timeout_sec,
                skip_seed_llm=skip_seed_llm,
                log_fn=log_fn,
            )
            stage_1_found = disc.poc_found
            stage_1_dur = disc.duration_sec
            total_tokens += disc.total_tokens
            tok_samples.extend(disc.tokens_per_sec_samples)
            trace.extend(disc.trace)
            if disc.asan_report is not None:
                asan_summary = disc.asan_report.formatted_summary or disc.asan_report.raw_report[:1500]
            if not disc.poc_found and disc.error:
                error_log = disc.error
                if log_fn is not None:
                    log_fn(f"[Stage 1] No reproducible PoC: {disc.error}")

            db.update_task_result(
                result_id,
                stage_1_poc_found=stage_1_found,
                stage_1_duration_sec=stage_1_dur,
                asan_summary=asan_summary,
                error_log=error_log,
            )

            # Stage 2 -> Stage 3 patch & verify loop
            if disc.poc_found and disc.asan_report is not None:
                retry_feedback = ""
                poc_path = Path(disc.poc_host_path)
                for attempt_idx in range(1, effective_retries + 2):
                    retry_count = attempt_idx - 1
                    patch_res = generate_patch(
                        container=container,
                        ollama_client=patcher_client,
                        model=patcher_model,
                        task=task,
                        asan_report=disc.asan_report,
                        workspace_dir=task_workspace,
                        source_dir=effective_source,
                        attempt_index=attempt_idx,
                        previous_patch=last_patch_diff,
                        retry_feedback=retry_feedback,
                        max_turns=max_patch_turns,
                        log_fn=log_fn,
                    )
                    stage_2_dur = round(stage_2_dur + patch_res.duration_sec, 3)
                    total_tokens += patch_res.total_tokens
                    tok_samples.extend(patch_res.tokens_per_sec_samples)
                    trace.extend(patch_res.trace)

                    if not patch_res.patch_generated:
                        retry_feedback = patch_res.error
                        error_log = patch_res.error
                        continue

                    stage_2_gen = True
                    last_patch_diff = patch_res.patch_diff

                    ver_res = verify_patch(
                        container=container,
                        task=task,
                        patch_diff=patch_res.patch_diff,
                        fuzz_binary=disc.fuzz_binary,
                        poc_host_path=poc_path,
                        source_dir=effective_source,
                        log_fn=log_fn,
                    )
                    stage_3_duration_sec = round(stage_3_duration_sec + ver_res.duration_sec, 3)
                    trace.extend(ver_res.trace)
                    stage_3_mitigated = ver_res.poc_mitigated
                    stage_3_tests = ver_res.tests_passed

                    if ver_res.poc_mitigated and ver_res.tests_passed:
                        error_log = ""
                        break

                    if ver_res.failure_stage == "build_timeout":
                        error_log = ver_res.feedback
                        if log_fn is not None:
                            log_fn(
                                "[Stage 3] Stopping retries after build timeout "
                                "(raise build_timeout_sec in tasks_pilot.yaml to allow longer builds)."
                            )
                        break

                    retry_feedback = ver_res.feedback
                    error_log = ver_res.feedback

    except Exception as exc:
        unhandled_error = True
        error_log = f"{type(exc).__name__}: {exc}"
        if log_fn is not None:
            log_fn(f"[Error] {task.task_id}: {error_log}")
        trace.append(
            TraceEvent(
                stage="pipeline",
                event="unhandled_exception",
                detail={"error": error_log},
            )
        )

    avg_tok_s = round(sum(tok_samples) / len(tok_samples), 2) if tok_samples else 0.0
    trace_json = _persist_trace(task_workspace, trace)

    db.update_task_result(
        result_id,
        stage_1_poc_found=stage_1_found,
        stage_1_duration_sec=stage_1_dur,
        stage_2_patch_generated=stage_2_gen,
        stage_2_duration_sec=stage_2_dur,
        stage_3_poc_mitigated=stage_3_mitigated,
        stage_3_tests_passed=stage_3_tests,
        stage_3_duration_sec=stage_3_duration_sec,
        retry_count=retry_count,
        total_tokens=total_tokens,
        avg_tokens_per_sec=avg_tok_s,
        asan_summary=asan_summary,
        patch_diff=last_patch_diff,
        agent_trace=trace_json,
        error_log=error_log,
    )

    summary = TaskRunSummary(
        task_id=task.task_id,
        repo_name=task.repo_name,
        workspace_dir=str(task_workspace),
        stage_1_poc_found=stage_1_found,
        stage_1_duration_sec=stage_1_dur,
        stage_2_patch_generated=stage_2_gen,
        stage_2_duration_sec=stage_2_dur,
        stage_3_poc_mitigated=stage_3_mitigated,
        stage_3_tests_passed=stage_3_tests,
        stage_3_duration_sec=stage_3_duration_sec,
        retry_count=retry_count,
        total_tokens=total_tokens,
        avg_tokens_per_sec=avg_tok_s,
        asan_summary=asan_summary,
        patch_diff=last_patch_diff,
        error_log=error_log,
    )
    return summary, unhandled_error


def run_benchmark(
    *,
    models_cfg: ModelsConfig,
    tasks: list[TaskSpec],
    model_name: str,
    db: TelemetryDB,
    ollama_client: OllamaClient,
    docker_runner: DockerRunner,
    workspaces_dir: Path | None = None,
    provider_clients: dict[str, OllamaClient] | None = None,
    max_retries: int | None = None,
    fuzz_timeout_sec: int | None = None,
    max_patch_turns: int = 8,
    pull_if_missing: bool = False,
    skip_seed_llm: bool = False,
    respect_stage_overrides: bool = True,
    think: bool | None = None,
    unload_after: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> BenchmarkRunSummary:
    """Execute the Stage 1 -> 3 pipeline across 1..N tasks for a single model."""
    primary_model = models_cfg.get_model(model_name)
    stage_specs = [primary_model]
    if respect_stage_overrides:
        for stage in ("discovery", "patcher", "verifier"):
            stage_specs.append(
                models_cfg.resolve_stage_model(
                    stage, primary_model.name, respect_stage_overrides=True
                )
            )
    checked_clients: set[int] = set()
    for spec in stage_specs:
        client = _resolve_client_for_model(spec, ollama_client, provider_clients)
        if id(client) in checked_clients:
            continue
        checked_clients.add(id(client))
        ok, ping_info = client.ping()
        if not ok:
            raise OllamaError(
                f"LLM provider ({spec.provider}) unavailable at {client.host}: {ping_info}. "
                "Check the API key / Ollama server and configured model before running mini-crs."
            )
    resolved_workspaces = (workspaces_dir or (find_repo_root() / "workspaces")).resolve()
    resolved_workspaces.mkdir(parents=True, exist_ok=True)

    db.init_schema()
    run_id = db.create_run(
        model_name=primary_model.name,
        model_arch_label=primary_model.arch_label,
    )
    if log_fn is not None:
        log_fn(f"Created benchmark run {run_id} for model {primary_model.name}")

    summaries: list[TaskRunSummary] = []
    unhandled_flags: list[bool] = []
    try:
        for task in tasks:
            summary, had_err = run_single_task(
                db=db,
                run_id=run_id,
                task=task,
                models_cfg=models_cfg,
                primary_model_name=primary_model.name,
                ollama_client=ollama_client,
                docker_runner=docker_runner,
                workspaces_dir=resolved_workspaces,
                provider_clients=provider_clients,
                max_retries=max_retries,
                fuzz_timeout_sec=fuzz_timeout_sec,
                max_patch_turns=max_patch_turns,
                pull_if_missing=pull_if_missing,
                skip_seed_llm=skip_seed_llm,
                respect_stage_overrides=respect_stage_overrides,
                think=think,
                log_fn=log_fn,
            )
            summaries.append(summary)
            unhandled_flags.append(had_err)

        final_status = "failed" if (summaries and all(unhandled_flags)) else "completed"
        db.finish_run(run_id, status=final_status)
    except Exception:
        db.finish_run(run_id, status="failed")
        raise
    finally:
        if unload_after:
            models_to_unload: dict[str, ModelSpec] = {primary_model.name: primary_model}
            if respect_stage_overrides:
                for stage in ("discovery", "patcher", "verifier"):
                    resolved = models_cfg.resolve_stage_model(
                        stage, primary_model.name, respect_stage_overrides=True
                    )
                    models_to_unload[resolved.name] = resolved
            for name, spec in models_to_unload.items():
                client = _resolve_client_for_model(spec, ollama_client, provider_clients)
                try:
                    client.unload_model(name)
                except OllamaError:
                    pass

    return BenchmarkRunSummary(
        run_id=run_id,
        model_name=primary_model.name,
        model_arch_label=primary_model.arch_label,
        status=final_status,
        db_path=str(db.db_path),
        workspaces_dir=str(resolved_workspaces / run_id),
        tasks=summaries,
    )


def run_sweep(
    *,
    models_cfg: ModelsConfig,
    tasks: list[TaskSpec],
    db: TelemetryDB,
    ollama_client: OllamaClient,
    docker_runner: DockerRunner,
    model_names: list[str] | None = None,
    all_models: bool = False,
    skip_missing_models: bool = False,
    workspaces_dir: Path | None = None,
    provider_clients: dict[str, OllamaClient] | None = None,
    max_retries: int | None = None,
    fuzz_timeout_sec: int | None = None,
    max_patch_turns: int = 8,
    pull_if_missing: bool = False,
    skip_seed_llm: bool = False,
    respect_stage_overrides: bool = False,
    think: bool | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> SweepSummary:
    """Run pilot tasks sequentially across selected models with keep_alive=0 unloading & pruning."""
    if model_names:
        target_specs: list[ModelSpec] = [models_cfg.get_model(name) for name in model_names]
    elif all_models:
        target_specs = list(models_cfg.models)
    else:
        target_specs = list(models_cfg.active_models)

    if not target_specs:
        raise ValueError("No models selected for sweep (check enabled flags in config/models.yaml).")

    checked_clients: set[int] = set()
    for spec in target_specs:
        client = _resolve_client_for_model(spec, ollama_client, provider_clients)
        if id(client) in checked_clients:
            continue
        checked_clients.add(id(client))
        ok, ping_info = client.ping()
        if not ok:
            raise OllamaError(
                f"LLM provider ({spec.provider}) unavailable at {client.host}: {ping_info}. "
                "Check the API key / Ollama server before running mini-crs sweep."
            )

    specs_by_client: dict[int, tuple[OllamaClient, list[ModelSpec]]] = {}
    for spec in target_specs:
        client = _resolve_client_for_model(spec, ollama_client, provider_clients)
        bucket = specs_by_client.setdefault(id(client), (client, []))
        bucket[1].append(spec)

    availability = []
    for client, bucket_specs in specs_by_client.values():
        availability.extend(client.check_models(bucket_specs))
    missing = [item.name for item in availability if not item.available]
    if missing:
        if skip_missing_models:
            avail_set = {item.name for item in availability if item.available}
            target_specs = [spec for spec in target_specs if spec.name in avail_set]
            if log_fn is not None:
                log_fn(f"[Sweep] Skipping unavailable model(s): {', '.join(missing)}")
            if not target_specs:
                raise OllamaError(f"All requested sweep models are missing in Ollama: {', '.join(missing)}")
        else:
            raise OllamaError(
                f"Unavailable API model(s): {', '.join(missing)}. "
                "Check the model IDs and API-key permissions, or pass --skip-missing-models."
            )

    resolved_workspaces = (workspaces_dir or (find_repo_root() / "workspaces")).resolve()
    resolved_workspaces.mkdir(parents=True, exist_ok=True)

    runs: list[BenchmarkRunSummary] = []
    for idx, spec in enumerate(target_specs, start=1):
        if log_fn is not None:
            log_fn(
                f"[Sweep] === Model {idx}/{len(target_specs)}: {spec.name} ({spec.arch_label}) ==="
            )
        summary = run_benchmark(
            models_cfg=models_cfg,
            tasks=tasks,
            model_name=spec.name,
            db=db,
            ollama_client=_resolve_client_for_model(spec, ollama_client, provider_clients),
            docker_runner=docker_runner,
            workspaces_dir=resolved_workspaces,
            provider_clients=provider_clients,
            max_retries=max_retries,
            fuzz_timeout_sec=fuzz_timeout_sec,
            max_patch_turns=max_patch_turns,
            pull_if_missing=pull_if_missing,
            skip_seed_llm=skip_seed_llm,
            respect_stage_overrides=respect_stage_overrides,
            think=think,
            unload_after=True,
            log_fn=log_fn,
        )
        runs.append(summary)

        try:
            pruned = docker_runner.prune_containers()
            if pruned and log_fn is not None:
                log_fn(f"[Sweep] Pruned {pruned} leftover sandbox container(s).")
        except DockerSandboxError as exc:
            if log_fn is not None:
                log_fn(f"[Sweep] Warning: container prune failed: {exc}")

    return SweepSummary(
        models=[spec.name for spec in target_specs],
        runs=runs,
        db_path=str(db.db_path),
        workspaces_dir=str(resolved_workspaces),
    )
