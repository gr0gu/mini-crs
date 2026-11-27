"""Unit tests for Stage 2 Root-Cause Patcher Agent (diff extraction and tool-calling loops)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from mini_crs.agents.discovery import AsanReport, StackFrame
from mini_crs.agents.patcher import (
    compact_messages_if_needed,
    extract_unified_diff,
    generate_patch,
)
from mini_crs.config import ModelSpec, TaskSpec
from mini_crs.llm import OllamaClient
from mini_crs.sandbox import ExecResult

VALID_DIFF = """--- a/binutils/dwarf.c
+++ b/binutils/dwarf.c
@@ -4708,6 +4708,8 @@ display_debug_lines_decoded (void)
+  if (data >= end)
+    return;
   val = *data;
"""


def test_extract_unified_diff_fenced_raw_and_invalid() -> None:
    fenced = f"Here is the root-cause fix:\n```diff\n{VALID_DIFF}```\nHope this helps."
    assert extract_unified_diff(fenced) == VALID_DIFF

    raw = f"Explanation:\n{VALID_DIFF}\nTrailing commentary that should be stripped."
    assert extract_unified_diff(raw) == VALID_DIFF

    assert extract_unified_diff("No patch here, just text.") is None
    assert extract_unified_diff("--- a/x.c\n+++ b/x.c\nno hunk") is None


class _PatcherFakeContainer:
    def exec(
        self,
        command: str | list[str],
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int = 120,
    ) -> ExecResult:
        cmd = command if isinstance(command, str) else " ".join(command)
        if "awk -v s=" in cmd:
            return ExecResult(exit_code=0, stdout="4708:   val = *data;")
        if "command -v rg" in cmd:
            return ExecResult(exit_code=0, stdout="/src/binutils/dwarf.c:4700:end = buf + len;")
        return ExecResult(exit_code=0, stdout="")


def test_generate_patch_native_tools_multi_turn(tmp_path: Path) -> None:
    turn_counter = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "model": "gemma4:12b-mlx",
                    "message": {
                        "role": "assistant",
                        "content": "<|channel>thought\nNeed to check end variable\n<channel|>",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "function": {
                                    "name": "search_code",
                                    "arguments": {"query": "end = buf"},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 30,
                    "eval_duration": 500_000_000,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "gemma4:12b-mlx",
                "message": {
                    "role": "assistant",
                    "content": f"```diff\n{VALID_DIFF}```",
                },
                "prompt_eval_count": 140,
                "eval_count": 50,
                "eval_duration": 1_000_000_000,
            },
        )

    asan = AsanReport(
        crash_type="heap-buffer-overflow",
        summary_line="AddressSanitizer: heap-buffer-overflow",
        frames=[
            StackFrame(
                index=0,
                function="display_debug_lines_decoded",
                file_path="/src/binutils/dwarf.c",
                line=4710,
            )
        ],
        formatted_summary="Crash Type: heap-buffer-overflow",
    )
    model = ModelSpec(
        name="gemma4:12b-mlx",
        arch_label="12B MLX",
        runtime="MLX",
        num_ctx=32768,
        supports_native_tools=True,
        thinking_format="gemma4",
    )
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
    )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        ollama = OllamaClient(http_client=http_client)
        res = generate_patch(
            container=_PatcherFakeContainer(),  # type: ignore[arg-type]
            ollama_client=ollama,
            model=model,
            task=task,
            asan_report=asan,
            workspace_dir=tmp_path,
        )

    assert res.patch_generated is True
    assert res.turns_used == 2
    assert res.total_tokens == 320
    assert res.patch_diff == VALID_DIFF
    assert (tmp_path / "fix.patch").read_text(encoding="utf-8") == VALID_DIFF
    assert (tmp_path / "fix_attempt_1.patch").exists()


def test_generate_patch_xploiter_fallback_and_retry_feedback(tmp_path: Path) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "xploiter/the-xploiter:latest",
                    "message": {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "read_file", "arguments": {"path": "/src/binutils/dwarf.c", "start_line": 4700, "end_line": 4720}}</tool_call>',
                    },
                    "prompt_eval_count": 90,
                    "eval_count": 20,
                    "eval_duration": 500_000_000,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "xploiter/the-xploiter:latest",
                "message": {
                    "role": "assistant",
                    "content": f"```diff\n{VALID_DIFF}```",
                },
                "prompt_eval_count": 120,
                "eval_count": 40,
                "eval_duration": 1_000_000_000,
            },
        )

    asan = AsanReport(crash_type="heap-buffer-overflow", formatted_summary="overflow")
    xploiter = ModelSpec(
        name="xploiter/the-xploiter:latest",
        arch_label="9.2GB Security",
        runtime="GGUF",
        num_ctx=16384,
        supports_native_tools=False,
        thinking_format="none",
    )
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
    )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        ollama = OllamaClient(http_client=http_client)
        res = generate_patch(
            container=_PatcherFakeContainer(),  # type: ignore[arg-type]
            ollama_client=ollama,
            model=xploiter,
            task=task,
            asan_report=asan,
            workspace_dir=tmp_path,
            attempt_index=2,
            previous_patch="--- a/old\n+++ b/old\n",
            retry_feedback="Build failed: implicit declaration",
        )

    assert res.patch_generated is True
    assert "tools" not in seen_payloads[0]
    assert "Build failed: implicit declaration" in seen_payloads[0]["messages"][1]["content"]
    assert "[TOOL_RESULT name=read_file]" in seen_payloads[1]["messages"][-1]["content"]


def test_compact_messages_if_needed_trims_old_tool_outputs() -> None:
    long_old = "A" * 500
    long_recent = "B" * 500
    messages = [
        {"role": "system", "content": "System instructions"},
        {"role": "user", "content": "Initial crash prompt"},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "name": "read_file", "content": long_old},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "name": "search_code", "content": long_recent},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "user", "content": "Final reminder"},
    ]
    # Below 75% threshold -> no compaction
    assert compact_messages_if_needed(messages, prompt_tokens=10_000, num_ctx=16384) is False
    assert messages[3]["content"] == long_old

    # At >= 75% threshold -> compacts older tool output, preserves system & recent tail
    assert compact_messages_if_needed(messages, prompt_tokens=13_000, num_ctx=16384) is True
    assert messages[0]["content"] == "System instructions"
    assert messages[3]["content"].startswith("[compacted tool output: ")
    assert messages[5]["content"] == long_recent


def test_generate_patch_via_edit_file_collects_git_diff(tmp_path: Path) -> None:
    class _GitEditFakeContainer:
        def __init__(self) -> None:
            self.edited = False

        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            if "-name .git" in cmd:
                return ExecResult(exit_code=0, stdout="/src/binutils-gdb/.git\n")
            if "python3 -c" in cmd:
                self.edited = True
                return ExecResult(exit_code=0, stdout="OK\n")
            if "git -C /src/binutils-gdb diff" in cmd and self.edited:
                return ExecResult(exit_code=0, stdout=VALID_DIFF)
            return ExecResult(exit_code=0, stdout="")

    turn = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        turn["n"] += 1
        if turn["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "model": "gemma4:12b-mlx",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_edit",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": {
                                        "path": "/src/binutils-gdb/binutils/dwarf.c",
                                        "target_text": "val = *data;",
                                        "replacement_text": "if (data >= end)\n    return;\n  val = *data;",
                                    },
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 40,
                    "eval_duration": 1_000_000_000,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "gemma4:12b-mlx",
                "message": {
                    "role": "assistant",
                    "content": "Applied bounds check in dwarf.c via edit_file.",
                },
                "prompt_eval_count": 120,
                "eval_count": 15,
                "eval_duration": 500_000_000,
            },
        )

    asan = AsanReport(crash_type="heap-buffer-overflow", formatted_summary="overflow")
    model = ModelSpec(
        name="gemma4:12b-mlx",
        arch_label="12B MLX",
        runtime="MLX",
        num_ctx=32768,
        supports_native_tools=True,
        thinking_format="gemma4",
    )
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
    )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        ollama = OllamaClient(http_client=http_client)
        res = generate_patch(
            container=_GitEditFakeContainer(),  # type: ignore[arg-type]
            ollama_client=ollama,
            model=model,
            task=task,
            asan_report=asan,
            workspace_dir=tmp_path,
        )

    assert res.patch_generated is True
    assert res.patch_diff == VALID_DIFF
    assert (tmp_path / "fix.patch").read_text(encoding="utf-8") == VALID_DIFF
    assert any(
        ev.event == "patch_extracted" and ev.detail.get("source") == "git_diff"
        for ev in res.trace
    )


def test_generate_patch_final_turn_disables_tools_and_thinking(tmp_path: Path) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        turn = len(seen_payloads)
        if turn < 3:
            return httpx.Response(
                200,
                json={
                    "model": "gemma4:12b-mlx",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "thinking": "Reasoning before reading code",
                        "tool_calls": [
                            {
                                "id": f"tc_{turn}",
                                "function": {
                                    "name": "search_code",
                                    "arguments": {"query": "end = buf"},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                    "eval_duration": 500_000_000,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "gemma4:12b-mlx",
                "message": {
                    "role": "assistant",
                    "content": f"```diff\n{VALID_DIFF}```",
                },
                "prompt_eval_count": 150,
                "eval_count": 35,
                "eval_duration": 750_000_000,
            },
        )

    asan = AsanReport(crash_type="heap-buffer-overflow", formatted_summary="overflow")
    model = ModelSpec(
        name="gemma4:12b-mlx",
        arch_label="12B MLX",
        runtime="MLX",
        num_ctx=32768,
        supports_native_tools=True,
        thinking_format="gemma4",
        think=True,
    )
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
    )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        ollama = OllamaClient(http_client=http_client)
        res = generate_patch(
            container=_PatcherFakeContainer(),  # type: ignore[arg-type]
            ollama_client=ollama,
            model=model,
            task=task,
            asan_report=asan,
            workspace_dir=tmp_path,
            max_turns=3,
        )

    assert res.patch_generated is True
    assert res.turns_used == 3
    assert seen_payloads[0]["think"] is True and "tools" in seen_payloads[0]
    assert seen_payloads[1]["think"] is True and "tools" in seen_payloads[1]
    assert seen_payloads[2]["think"] is False and "tools" not in seen_payloads[2]


def test_generate_patch_dedupes_repeated_reads_and_enforces_edit_only_penultimate_turn(
    tmp_path: Path,
) -> None:
    seen_payloads: list[dict[str, Any]] = []
    search_exec_count = {"n": 0}

    class _CountingContainer(_PatcherFakeContainer):
        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            if "command -v rg" in cmd:
                search_exec_count["n"] += 1
            return super().exec(command, workdir=workdir, env=env, timeout_sec=timeout_sec)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        turn = len(seen_payloads)
        if turn in (1, 2):
            return httpx.Response(
                200,
                json={
                    "model": "gemma4:12b-mlx",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"tc_dup_{turn}",
                                "function": {
                                    "name": "search_code",
                                    "arguments": {"query": "end = buf"},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                    "eval_duration": 400_000_000,
                },
            )
        if turn == 3:
            return httpx.Response(
                200,
                json={
                    "model": "gemma4:12b-mlx",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_blocked_read",
                                "function": {
                                    "name": "read_file",
                                    "arguments": {"path": "/src/binutils/dwarf.c", "start_line": 1, "end_line": 10},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 115,
                    "eval_count": 20,
                    "eval_duration": 400_000_000,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "gemma4:12b-mlx",
                "message": {
                    "role": "assistant",
                    "content": f"```diff\n{VALID_DIFF}```",
                },
                "prompt_eval_count": 120,
                "eval_count": 25,
                "eval_duration": 500_000_000,
            },
        )

    asan = AsanReport(crash_type="heap-buffer-overflow", formatted_summary="overflow")
    model = ModelSpec(
        name="gemma4:12b-mlx",
        arch_label="12B MLX",
        runtime="MLX",
        num_ctx=32768,
        supports_native_tools=True,
        thinking_format="gemma4",
        think=False,
    )
    task = TaskSpec(
        task_id="arvo:1065",
        repo_name="file",
        docker_image="n132/arvo:1065-vul",
    )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        ollama = OllamaClient(http_client=http_client)
        res = generate_patch(
            container=_CountingContainer(),  # type: ignore[arg-type]
            ollama_client=ollama,
            model=model,
            task=task,
            asan_report=asan,
            workspace_dir=tmp_path,
            max_turns=4,
        )

    assert res.patch_generated is True
    assert res.turns_used == 4
    assert search_exec_count["n"] == 1
    assert "Duplicate search_code call skipped" in seen_payloads[2]["messages"][-2]["content"]
    penultimate_tool_names = [t["function"]["name"] for t in seen_payloads[2]["tools"]]
    assert penultimate_tool_names == ["edit_file"]
    assert "read_file is disabled on this edit-only turn" in seen_payloads[3]["messages"][-2]["content"]


def test_preload_stack_context_includes_origin_regions_same_file() -> None:
    from mini_crs.agents.patcher import _preload_stack_context

    class _PreloadContainer:
        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            if "find /src" in cmd:
                return ExecResult(exit_code=0, stdout="/src/file/src/softmagic.c\n")
            if "awk -v s=223" in cmd:
                return ExecResult(exit_code=0, stdout="253: use_uninit_match();")
            if "awk -v s=1874" in cmd:
                return ExecResult(exit_code=0, stdout="1904: store_pmatch();")
            if "awk -v s=1676" in cmd:
                return ExecResult(exit_code=0, stdout="1706: regmatch_t pmatch[1];")
            return ExecResult(exit_code=0, stdout="other_line();")

    report = AsanReport(
        crash_type="use-of-uninitialized-value",
        frames=[
            StackFrame(index=0, function="match", file_path="/src/file/src/softmagic.c", line=253),
            StackFrame(index=1, function="file_softmagic", file_path="/src/file/src/softmagic.c", line=108),
            StackFrame(index=0, function="magiccheck", file_path="/src/file/src/softmagic.c", line=1904),
            StackFrame(index=0, function="magiccheck", file_path="/src/file/src/softmagic.c", line=1706),
        ],
    )
    preloaded = _preload_stack_context(_PreloadContainer(), report, "/src")  # type: ignore[arg-type]
    assert "/src/file/src/softmagic.c (around line 253)" in preloaded
    assert "/src/file/src/softmagic.c (around line 1904)" in preloaded
    assert "/src/file/src/softmagic.c (around line 1706)" in preloaded
    assert "regmatch_t pmatch[1];" in preloaded
