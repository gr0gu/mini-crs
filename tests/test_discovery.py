"""Unit tests for Stage 1 Discovery Agent (ASan parsing, binary discovery, seeds, PoC capture)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from mini_crs.agents.discovery import (
    discover_fuzz_binary,
    parse_asan_report,
    parse_seed_specs,
    run_discovery,
)
from mini_crs.config import ModelSpec, TaskSpec
from mini_crs.llm import OllamaClient
from mini_crs.sandbox import ExecResult

SAMPLE_ASAN = """
==1234==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000018 at pc 0x000000512345 bp 0x7fff0000 sp 0x7ffefff0
READ of size 4 at 0x602000000018 thread T0
    #0 0x512344 in display_debug_lines_decoded /src/binutils-gdb/binutils/dwarf.c:4710:12
    #1 0x501111 in LLVMFuzzerTestOneInput /src/fuzz_dwarf.c:38:5
    #2 0x450000 in fuzzer::Fuzzer::ExecuteCallback (/out/fuzz_dwarf+0x450000)

SUMMARY: AddressSanitizer: heap-buffer-overflow /src/binutils-gdb/binutils/dwarf.c:4710:12 in display_debug_lines_decoded
"""


def test_parse_asan_report_extracts_type_and_frames() -> None:
    report = parse_asan_report(SAMPLE_ASAN)
    assert report.crash_type == "heap-buffer-overflow"
    assert "AddressSanitizer: heap-buffer-overflow" in report.summary_line
    assert len(report.frames) == 3
    assert report.frames[0].function == "display_debug_lines_decoded"
    assert report.frames[0].file_path == "/src/binutils-gdb/binutils/dwarf.c"
    assert report.frames[0].line == 4710
    assert "Crash Type: heap-buffer-overflow" in report.formatted_summary

    ubsan = parse_asan_report("/src/a.c:19:5: runtime error: signed integer overflow")
    assert ubsan.crash_type == "undefined-behavior"


def test_parse_seed_specs_handles_encodings_and_malformed_items() -> None:
    raw = (
        "Here are the seeds:\n"
        "```json\n"
        '[\n'
        '  {"name": "elf_hdr", "encoding": "hex", "content": "7f 45 4c 46"},\n'
        '  {"name": "b64_seed", "encoding": "base64", "content": "AQIDBA=="},\n'
        '  {"name": "text_seed", "encoding": "utf-8", "content": "HELLO"},\n'
        '  {"name": "bad_hex", "encoding": "hex", "content": "ZZZZ"}\n'
        "]\n"
        "```"
    )
    seeds = parse_seed_specs(raw)
    assert seeds == [
        ("elf_hdr", b"\x7fELF"),
        ("b64_seed", b"\x01\x02\x03\x04"),
        ("text_seed", b"HELLO"),
    ]


class _DiscoveryFakeContainer:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.commands: list[str] = []

    def exec(
        self,
        command: str | list[str],
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int = 120,
    ) -> ExecResult:
        cmd = command if isinstance(command, str) else " ".join(command)
        self.commands.append(cmd)
        if "find /out" in cmd:
            return ExecResult(
                exit_code=0,
                stdout="/out/helper.so\n/out/fuzz_dwarf\n/out/llvm-symbolizer\n/out/other_tool\n",
            )
        if "command -v arvo" in cmd:
            return ExecResult(exit_code=0, stdout="#!/bin/sh\n/out/fuzz_dwarf /tmp/poc\n")
        if "LLVMFuzzerTestOneInput" in cmd:
            return ExecResult(
                exit_code=0,
                stdout="/src/fuzz_dwarf.c:10:int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {",
            )
        if "awk -v s=1" in cmd:
            return ExecResult(
                exit_code=0,
                stdout="10: int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return 0; }",
            )
        if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
            self.files["/tmp/mini_crs_artifacts/crash-deadbeef"] = b"\x7fELFCRASH"
            return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
        if "ls -1t /tmp/mini_crs_artifacts" in cmd:
            return ExecResult(exit_code=0, stdout="crash-deadbeef\n")
        if "/out/fuzz_dwarf /tmp/mini_crs_artifacts/crash-deadbeef" in cmd:
            return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
        return ExecResult(exit_code=0, stdout="")

    def copy_bytes_to(self, container_path: str, data: bytes, mode: int = 0o644) -> None:
        self.files[container_path] = data

    def copy_file_from(self, container_path: str) -> bytes:
        return self.files[container_path]


def test_discover_fuzz_binary_auto_prefers_arvo_target() -> None:
    ctr = _DiscoveryFakeContainer()
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
    )
    assert discover_fuzz_binary(ctr, task) == "/out/fuzz_dwarf"  # type: ignore[arg-type]


def test_run_discovery_captures_poc_and_asan_report(tmp_path: Path) -> None:
    ctr = _DiscoveryFakeContainer()
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=10,
    )
    model = ModelSpec(
        name="gemma4:12b-mlx",
        arch_label="12B MLX",
        runtime="MLX",
        num_ctx=32768,
        supports_native_tools=True,
        thinking_format="gemma4",
    )

    seen_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "gemma4:12b-mlx",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        [{"name": "s1", "encoding": "hex", "content": "7f454c46"}]
                    ),
                },
                "prompt_eval_count": 80,
                "eval_count": 30,
                "eval_duration": 1_000_000_000,
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        ollama = OllamaClient(http_client=http_client)
        res = run_discovery(
            container=ctr,  # type: ignore[arg-type]
            task=task,
            workspace_dir=tmp_path,
            ollama_client=ollama,
            model=model,
        )

    assert res.poc_found is True
    assert res.fuzz_binary == "/out/fuzz_dwarf"
    assert res.total_tokens == 110
    assert seen_requests[0]["think"] is False
    assert seen_requests[0]["options"]["num_predict"] == 1024
    assert any("-rss_limit_mb=0" in c for c in ctr.commands)
    assert (tmp_path / "poc.bin").read_bytes() == b"\x7fELFCRASH"
    assert "heap-buffer-overflow" in (tmp_path / "asan_report.txt").read_text(encoding="utf-8")
    assert res.asan_report is not None
    assert res.asan_report.crash_type == "heap-buffer-overflow"


def test_run_discovery_rejects_non_reproducible_oom_artifact(tmp_path: Path) -> None:
    class _FalsePositiveOomContainer(_DiscoveryFakeContainer):
        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            self.commands.append(cmd)
            if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
                self.files["/tmp/mini_crs_artifacts/oom-49c4"] = b"zzmzmmm"
                return ExecResult(exit_code=77, stderr="ERROR: libFuzzer: out-of-memory")
            if "ls -1t /tmp/mini_crs_artifacts" in cmd:
                return ExecResult(exit_code=0, stdout="oom-49c4\n")
            if "/out/fuzz_dwarf /tmp/mini_crs_artifacts/oom-49c4" in cmd:
                # Replays cleanly with exit 0 and no sanitizer error -> false positive!
                return ExecResult(exit_code=0, stderr="Executed /tmp/mini_crs_artifacts/oom-49c4 in 16 ms")
            return super().exec(command, workdir=workdir, env=env, timeout_sec=timeout_sec)

    ctr = _FalsePositiveOomContainer()
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=10,
    )
    res = run_discovery(
        container=ctr,  # type: ignore[arg-type]
        task=task,
        workspace_dir=tmp_path,
        skip_seed_llm=True,
    )
    assert res.poc_found is False
    assert "non-reproducible" in res.error
    assert not (tmp_path / "poc.bin").exists()
    assert any(ev.event == "non_reproducible_artifact_ignored" for ev in res.trace)
