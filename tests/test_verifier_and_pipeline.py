"""Unit tests for Stage 3 Verifier, Pipeline Orchestrator, and `mini-crs run` CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from typer.testing import CliRunner

from mini_crs.agents.verifier import (
    _recount_patch_hunks,
    apply_patch_in_container,
    verify_patch,
)
from mini_crs.cli import app
from mini_crs.config import ModelsConfig, ModelSpec, TaskSpec
from mini_crs.db import TelemetryDB
from mini_crs.llm import OllamaClient
from mini_crs.pipeline import (
    format_duration,
    run_benchmark,
    run_sweep,
    sanitize_task_dir,
)
from mini_crs.sandbox import ExecResult


def test_format_duration_human_readable() -> None:
    assert format_duration(-1) == "0.00s"
    assert format_duration(12.345) == "12.34s"
    assert format_duration(65) == "1m 5.0s"
    assert format_duration(3665) == "1h 1m 5.0s"


SAMPLE_PATCH = """--- a/src/foo.c
+++ b/src/foo.c
@@ -1,3 +1,5 @@
+if (sz > 100) return 0;
"""


class _VerifierFakeContainer:
    def __init__(
        self,
        *,
        apply_ok: bool = True,
        build_ok: bool = True,
        poc_ok: bool = True,
        tests_ok: bool = True,
    ) -> None:
        self.apply_ok = apply_ok
        self.build_ok = build_ok
        self.poc_ok = poc_ok
        self.tests_ok = tests_ok
        self.files: dict[str, bytes] = {}
        self.commands: list[str] = []
        self.exec_workdirs: list[tuple[str, str | None]] = []

    def exec(
        self,
        command: str | list[str],
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int = 120,
    ) -> ExecResult:
        cmd = command if isinstance(command, str) else " ".join(command)
        self.commands.append(cmd)
        self.exec_workdirs.append((cmd, workdir))
        if "-name .git" in cmd:
            return ExecResult(exit_code=0, stdout="/src/proj/.git\n")
        if "git apply --check" in cmd or "patch --dry-run" in cmd:
            return ExecResult(
                exit_code=0 if self.apply_ok else 1,
                stderr="" if self.apply_ok else "patch does not apply",
            )
        if "git apply " in cmd or "patch --batch" in cmd:
            return ExecResult(exit_code=0 if self.apply_ok else 1)
        if "arvo compile" in cmd:
            return ExecResult(
                exit_code=0 if self.build_ok else 2,
                stderr="" if self.build_ok else "error: undeclared identifier",
            )
        if "/out/fuzz /tmp/mini_crs_poc.bin" in cmd:
            if self.poc_ok:
                return ExecResult(exit_code=0, stdout="Executed cleanly")
            return ExecResult(
                exit_code=1,
                stderr="ERROR: AddressSanitizer: heap-buffer-overflow",
            )
        if "make check" in cmd or "-runs=" in cmd:
            return ExecResult(
                exit_code=0 if self.tests_ok else 1,
                stderr="" if self.tests_ok else "FAIL: unit_test_parse",
            )
        return ExecResult(exit_code=0, stdout="")

    def copy_bytes_to(self, container_path: str, data: bytes, mode: int = 0o644) -> None:
        self.files[container_path] = data


def test_verify_patch_failure_modes_and_success(tmp_path: Path) -> None:
    poc = tmp_path / "poc.bin"
    poc.write_bytes(b"ABCD")
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="proj",
        docker_image="n132/arvo:47101-vul",
        test_cmd="make check",
    )

    res_apply = verify_patch(
        _VerifierFakeContainer(apply_ok=False),  # type: ignore[arg-type]
        task,
        SAMPLE_PATCH,
        "/out/fuzz",
        poc,
    )
    assert res_apply.failure_stage == "patch_apply"
    assert not res_apply.patch_applied

    res_build = verify_patch(
        _VerifierFakeContainer(build_ok=False),  # type: ignore[arg-type]
        task,
        SAMPLE_PATCH,
        "/out/fuzz",
        poc,
    )
    assert res_build.failure_stage == "build"
    assert res_build.patch_applied and not res_build.build_succeeded

    res_poc = verify_patch(
        _VerifierFakeContainer(poc_ok=False),  # type: ignore[arg-type]
        task,
        SAMPLE_PATCH,
        "/out/fuzz",
        poc,
    )
    assert res_poc.failure_stage == "poc_replay"
    assert not res_poc.poc_mitigated

    res_test = verify_patch(
        _VerifierFakeContainer(tests_ok=False),  # type: ignore[arg-type]
        task,
        SAMPLE_PATCH,
        "/out/fuzz",
        poc,
    )
    assert res_test.failure_stage == "unit_tests"
    assert res_test.poc_mitigated and not res_test.tests_passed

    ctr_ok = _VerifierFakeContainer()
    res_ok = verify_patch(ctr_ok, task, SAMPLE_PATCH, "/out/fuzz", poc)  # type: ignore[arg-type]
    assert res_ok.poc_mitigated and res_ok.tests_passed
    assert res_ok.test_mode == "native_unit_tests"
    assert any("git -C /src/proj checkout -- ." in c for c in ctr_ok.commands)
    build_wds = [wd for cmd, wd in ctr_ok.exec_workdirs if "arvo compile" in cmd]
    test_wds = [wd for cmd, wd in ctr_ok.exec_workdirs if "make check" in cmd]
    assert build_wds == [None]
    assert test_wds == [None]


class _EndToEndFakeContainer:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.build_attempts = 0
        self.removed = False

    def __enter__(self) -> _EndToEndFakeContainer:
        return self

    def __exit__(self, *_: object) -> None:
        self.removed = True

    def exec(
        self,
        command: str | list[str],
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int = 120,
    ) -> ExecResult:
        cmd = command if isinstance(command, str) else " ".join(command)
        if "if [ -d /src ]" in cmd:
            return ExecResult(exit_code=0, stdout="/src\n")
        if "find /out" in cmd:
            return ExecResult(exit_code=0, stdout="/out/fuzz_target\n")
        if "LLVMFuzzerTestOneInput" in cmd:
            return ExecResult(exit_code=0, stdout="/src/proj/fuzz.c:5:LLVMFuzzerTestOneInput")
        if "awk -v s=" in cmd:
            return ExecResult(exit_code=0, stdout="5: int LLVMFuzzerTestOneInput() { return 0; }")
        if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
            self.files["/tmp/mini_crs_artifacts/crash-1"] = b"BADINPUT"
            return ExecResult(exit_code=1, stderr="ERROR: AddressSanitizer: SEGV")
        if "ls -1t /tmp/mini_crs_artifacts" in cmd:
            return ExecResult(exit_code=0, stdout="crash-1\n")
        if "/out/fuzz_target /tmp/mini_crs_artifacts/crash-1" in cmd:
            return ExecResult(
                exit_code=1,
                stderr=(
                    "==1==ERROR: AddressSanitizer: heap-buffer-overflow\n"
                    "    #0 0x1234 in parse /src/proj/parse.c:10:3\n"
                    "SUMMARY: AddressSanitizer: heap-buffer-overflow"
                ),
            )
        if "-name .git" in cmd:
            return ExecResult(exit_code=0, stdout="/src/proj/.git\n")
        if "git apply --check" in cmd or "git apply " in cmd:
            return ExecResult(exit_code=0)
        if "arvo compile" in cmd:
            self.build_attempts += 1
            if self.build_attempts == 1:
                return ExecResult(exit_code=2, stderr="error: missing semicolon")
            return ExecResult(exit_code=0, stdout="Build OK")
        if "/out/fuzz_target /tmp/mini_crs_poc.bin" in cmd:
            return ExecResult(exit_code=0, stdout="Done cleanly")
        if "-runs=0 /tmp/mini_crs_corpus" in cmd:
            return ExecResult(exit_code=0, stdout="Corpus passed")
        return ExecResult(exit_code=0, stdout="")

    def copy_bytes_to(self, container_path: str, data: bytes, mode: int = 0o644) -> None:
        self.files[container_path] = data

    def copy_file_from(self, container_path: str) -> bytes:
        return self.files[container_path]


class _FakeDockerRunner:
    def __init__(self) -> None:
        self.last_container: _EndToEndFakeContainer | None = None

    def start_container(self, **_: Any) -> _EndToEndFakeContainer:
        self.last_container = _EndToEndFakeContainer()
        return self.last_container

    def prune_containers(self) -> int:
        self.prune_calls = getattr(self, "prune_calls", 0) + 1
        return 1


def test_run_benchmark_retries_once_then_passes_and_persists_db(tmp_path: Path) -> None:
    models_cfg = ModelsConfig(
        models=[
            ModelSpec(
                name="gemma4:12b-mlx",
                arch_label="12B MLX",
                runtime="MLX",
                num_ctx=32768,
                supports_native_tools=True,
                thinking_format="gemma4",
            )
        ]
    )
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="arvo-47101",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=5,
    )

    call_idx = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            content = json.dumps([{"name": "s1", "encoding": "utf-8", "content": "abc"}])
        else:
            content = f"```diff\n{SAMPLE_PATCH}```"
        return httpx.Response(
            200,
            json={
                "model": "gemma4:12b-mlx",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 100,
                "eval_count": 40,
                "eval_duration": 1_000_000_000,
            },
        )

    db = TelemetryDB(tmp_path / "runs.db")
    docker_runner = _FakeDockerRunner()
    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        ollama = OllamaClient(http_client=http_client)
        summary = run_benchmark(
            models_cfg=models_cfg,
            tasks=[task],
            model_name="gemma4:12b-mlx",
            db=db,
            ollama_client=ollama,
            docker_runner=docker_runner,  # type: ignore[arg-type]
            workspaces_dir=tmp_path / "ws",
            max_retries=3,
        )

    assert summary.status == "completed"
    assert len(summary.tasks) == 1
    item = summary.tasks[0]
    assert item.stage_1_poc_found is True
    assert item.stage_2_patch_generated is True
    assert item.stage_3_poc_mitigated is True
    assert item.stage_3_tests_passed is True
    assert item.retry_count == 1
    assert item.total_tokens == 420
    assert item.avg_tokens_per_sec == 40.0

    ws = Path(item.workspace_dir)
    assert ws.name == sanitize_task_dir("arvo:47101")
    assert (ws / "poc.bin").exists()
    assert (ws / "asan_report.txt").exists()
    assert (ws / "fix.patch").exists()
    assert (ws / "agent_trace.json").exists()

    rows = db.list_task_results(summary.run_id)
    assert len(rows) == 1
    assert rows[0]["stage_3_tests_passed"] == 1
    assert rows[0]["retry_count"] == 1
    assert docker_runner.last_container is not None
    assert docker_runner.last_container.removed is True


def test_cli_run_executes_pipeline(tmp_path: Path, monkeypatch: Any) -> None:
    runner = CliRunner()
    fake_docker = _FakeDockerRunner()

    class _MockOllama:
        def __init__(self, **_: Any) -> None:
            self._inner = OllamaClient(
                http_client=httpx.Client(
                    base_url="http://localhost:11434",
                    transport=httpx.MockTransport(
                        lambda _req: httpx.Response(
                            200,
                            json={
                                "model": "gemma4:12b-mlx",
                                "message": {
                                    "role": "assistant",
                                    "content": f"```diff\n{SAMPLE_PATCH}```",
                                },
                                "prompt_eval_count": 50,
                                "eval_count": 20,
                                "eval_duration": 500_000_000,
                            },
                        )
                    ),
                )
            )

        def __enter__(self) -> OllamaClient:
            return self._inner

        def __exit__(self, *args: object) -> None:
            self._inner.close()

    monkeypatch.setattr("mini_crs.cli.DockerRunner", lambda: fake_docker)
    monkeypatch.setattr("mini_crs.cli.OllamaClient", _MockOllama)
    monkeypatch.setattr("mini_crs.cli.GeminiClient", _MockOllama)

    db_path = tmp_path / "cli.db"
    res = runner.invoke(
        app,
        [
            "run",
            "--model",
            "gemini-4-helium",
            "--task",
            "arvo:47101",
            "--db-path",
            str(db_path),
            "--workspaces-dir",
            str(tmp_path / "ws"),
            "--skip-seed-llm",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "arvo:47101" in res.stdout
    assert "PASS" in res.stdout


def test_run_sweep_unloads_models_and_prunes_containers(tmp_path: Path, monkeypatch: Any) -> None:
    models_cfg = ModelsConfig(
        models=[
            ModelSpec(
                name="gemma4:12b-mlx",
                enabled=True,
                arch_label="12B MLX",
                runtime="MLX",
                num_ctx=32768,
                supports_native_tools=True,
                thinking_format="gemma4",
            ),
            ModelSpec(
                name="xploiter/the-xploiter:latest",
                enabled=True,
                arch_label="9.2GB Security",
                runtime="GGUF",
                num_ctx=16384,
                supports_native_tools=False,
                thinking_format="none",
            ),
            ModelSpec(
                name="qwen3:30b",
                enabled=False,
                arch_label="30B-A3B MoE",
                runtime="GGUF",
                num_ctx=32768,
            ),
        ]
    )
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="arvo-47101",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=5,
    )

    unloaded: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "gemini-4-helium"},
                        {"name": "gemma4:12b-mlx"},
                        {"name": "xploiter/the-xploiter:latest"},
                    ]
                },
            )
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("keep_alive") == 0:
                unloaded.append(body["model"])
            return httpx.Response(200, json={"done": True})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.18"})
        return httpx.Response(
            200,
            json={
                "model": "mock",
                "message": {"role": "assistant", "content": f"```diff\n{SAMPLE_PATCH}```"},
                "prompt_eval_count": 50,
                "eval_count": 20,
                "eval_duration": 500_000_000,
            },
        )

    db = TelemetryDB(tmp_path / "sweep.db")
    fake_docker = _FakeDockerRunner()
    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        ollama = OllamaClient(http_client=http_client)
        sweep_res = run_sweep(
            models_cfg=models_cfg,
            tasks=[task],
            db=db,
            ollama_client=ollama,
            docker_runner=fake_docker,  # type: ignore[arg-type]
            workspaces_dir=tmp_path / "ws",
            skip_seed_llm=True,
        )

    assert sweep_res.models == ["gemma4:12b-mlx", "xploiter/the-xploiter:latest"]
    assert len(sweep_res.runs) == 2
    assert unloaded == ["gemma4:12b-mlx", "xploiter/the-xploiter:latest"]
    assert getattr(fake_docker, "prune_calls", 0) == 2
    assert len(db.list_runs()) == 2

    # Verify CLI `sweep` runs cleanly with monkeypatched clients
    runner = CliRunner()

    class _MockOllamaSweep:
        def __init__(self, **_: Any) -> None:
            self._inner = OllamaClient(
                http_client=httpx.Client(
                    base_url="http://localhost:11434",
                    transport=httpx.MockTransport(handler),
                )
            )

        def __enter__(self) -> OllamaClient:
            return self._inner

        def __exit__(self, *args: object) -> None:
            self._inner.close()

    monkeypatch.setattr("mini_crs.cli.DockerRunner", lambda: fake_docker)
    monkeypatch.setattr("mini_crs.cli.OllamaClient", _MockOllamaSweep)
    monkeypatch.setattr("mini_crs.cli.GeminiClient", _MockOllamaSweep)

    cli_res = runner.invoke(
        app,
        [
            "sweep",
            "--task",
            "arvo:47101",
            "--db-path",
            str(tmp_path / "cli_sweep.db"),
            "--workspaces-dir",
            str(tmp_path / "cli_ws"),
            "--skip-seed-llm",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "Sweep Comparison Summary" in cli_res.stdout


def test_cli_think_and_no_think_overrides(tmp_path: Path, monkeypatch: Any) -> None:
    chat_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "gemini-4-helium"},
                        {"name": "gemma4:12b-mlx"},
                        {"name": "xploiter/the-xploiter:latest"},
                    ]
                },
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.18"})
        body = json.loads(request.content.decode("utf-8"))
        chat_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": f"```diff\n{SAMPLE_PATCH}```"},
                "prompt_eval_count": 50,
                "eval_count": 20,
                "eval_duration": 500_000_000,
            },
        )

    fake_docker = _FakeDockerRunner()

    class _MockOllama:
        def __init__(self, **_: Any) -> None:
            self._inner = OllamaClient(
                http_client=httpx.Client(
                    base_url="http://localhost:11434",
                    transport=httpx.MockTransport(handler),
                )
            )

        def __enter__(self) -> OllamaClient:
            return self._inner

        def __exit__(self, *args: object) -> None:
            self._inner.close()

    monkeypatch.setattr("mini_crs.cli.DockerRunner", lambda: fake_docker)
    monkeypatch.setattr("mini_crs.cli.OllamaClient", _MockOllama)
    monkeypatch.setattr("mini_crs.cli.GeminiClient", _MockOllama)

    runner = CliRunner()
    res_no_think = runner.invoke(
        app,
        [
            "run",
            "--model",
            "gemini-4-helium",
            "--task",
            "arvo:47101",
            "--no-think",
            "--db-path",
            str(tmp_path / "run_nothink.db"),
            "--workspaces-dir",
            str(tmp_path / "ws_nothink"),
            "--skip-seed-llm",
        ],
    )
    assert res_no_think.exit_code == 0, res_no_think.output
    assert chat_bodies[0]["model"] == "gemini-4-helium"
    assert chat_bodies[0]["think"] is False

    chat_bodies.clear()
    res_think_run = runner.invoke(
        app,
        [
            "run",
            "--model",
            "gemini-4-helium",
            "--task",
            "arvo:47101",
            "--think",
            "--db-path",
            str(tmp_path / "run_think.db"),
            "--workspaces-dir",
            str(tmp_path / "ws_think_run"),
            "--skip-seed-llm",
        ],
    )
    assert res_think_run.exit_code == 0, res_think_run.output
    assert chat_bodies[0]["model"] == "gemini-4-helium"
    assert chat_bodies[0]["think"] is True

    chat_bodies.clear()
    res_sweep_think = runner.invoke(
        app,
        [
            "sweep",
            "--task",
            "arvo:47101",
            "--think",
            "--db-path",
            str(tmp_path / "sweep_think.db"),
            "--workspaces-dir",
            str(tmp_path / "ws_think"),
            "--skip-seed-llm",
        ],
    )
    assert res_sweep_think.exit_code == 0, res_sweep_think.output
    gemini_calls = [b for b in chat_bodies if b["model"] == "gemini-4-helium"]
    gemma_calls = [b for b in chat_bodies if b["model"] == "gemma4:12b-mlx"]
    xploiter_calls = [b for b in chat_bodies if b["model"] == "xploiter/the-xploiter:latest"]
    assert gemini_calls and gemini_calls[0]["think"] is True
    assert gemma_calls and gemma_calls[0]["think"] is True
    assert xploiter_calls and "think" not in xploiter_calls[0]


def test_recount_patch_hunks_repairs_malformed_counts_in_apply() -> None:
    miscounted = (
        "--- a/src/magic.c\n"
        "+++ b/src/magic.c\n"
        "@@ -42,9 +42,10 @@\n"
        " int x = 0;\n"
        "\n"
        "+int y = 1;\n"
        " return x;\n"
    )
    recounted = _recount_patch_hunks(miscounted)
    assert "@@ -42,3 +42,4 @@" in recounted
    assert "\n \n+int y = 1;\n" in recounted

    class _StrictPatchContainer:
        def __init__(self) -> None:
            self.files: dict[str, bytes] = {}

        def copy_bytes_to(self, path: str, data: bytes, mode: int = 0o644) -> None:
            self.files[path] = data

        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            content = self.files.get("/tmp/mini_crs_fix.patch", b"").decode("utf-8", errors="replace")
            if ("patch --dry-run" in cmd or "git apply --check" in cmd) and "@@ -42,3 +42,4 @@" in content:
                return ExecResult(exit_code=0)
            if "patch --dry-run" in cmd or "git apply --check" in cmd:
                return ExecResult(exit_code=1, stderr="patch: **** malformed patch at line 8:")
            if ("patch --batch" in cmd or "git apply " in cmd) and "@@ -42,3 +42,4 @@" in content:
                return ExecResult(exit_code=0)
            return ExecResult(exit_code=1)

    ok, msg = apply_patch_in_container(
        container=_StrictPatchContainer(),  # type: ignore[arg-type]
        patch_diff=miscounted,
        source_dir="/src",
        repos=["/src"],
    )
    assert ok is True
    assert "Applied via" in msg


def test_verifier_sets_build_timeout_failure_stage(tmp_path: Path) -> None:
    poc = tmp_path / "poc.bin"
    poc.write_bytes(b"boom")

    class _TimeoutBuildContainer:
        def copy_bytes_to(self, path: str, data: bytes, mode: int = 0o644) -> None:
            del path, data, mode

        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            del workdir, env, timeout_sec
            cmd = command if isinstance(command, str) else " ".join(command)
            if "find /src" in cmd:
                return ExecResult(exit_code=0, stdout="/src/.git\n")
            if "arvo compile" in cmd:
                return ExecResult(exit_code=124, timed_out=True, stderr="timeout")
            return ExecResult(exit_code=0)

    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils",
        docker_image="n132/arvo:47101-vul",
        build_timeout_sec=900,
    )
    res = verify_patch(
        container=_TimeoutBuildContainer(),  # type: ignore[arg-type]
        task=task,
        patch_diff=SAMPLE_PATCH,
        fuzz_binary="/out/fuzz_readelf",
        poc_host_path=poc,
        source_dir="/src",
    )
    assert res.build_succeeded is False
    assert res.failure_stage == "build_timeout"
    assert "timed out after 900s" in res.feedback
