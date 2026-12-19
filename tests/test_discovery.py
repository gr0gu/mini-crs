"""Unit tests for Stage 1 Discovery Agent (ASan parsing, binary discovery, seeds, PoC capture)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from mini_crs.agents.discovery import (
    discover_fuzz_binary,
    discover_fuzz_targets,
    find_harness_for_binary,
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

    msan = parse_asan_report(
        """==108==WARNING: MemorySanitizer: use-of-uninitialized-value
    #0 0x59047d in match /src/file/src/softmagic.c:253:7
    #1 0x58d2d3 in file_softmagic /src/file/src/softmagic.c:108:13
    #2 0x5a809b in file_ascmagic /src/file/src/ascmagic.c:143:13
    #3 0x41f238 in _start (/out/magic_fuzzer+0x41f238)

  Uninitialized value was stored to memory at
    #0 0x5983ba in magiccheck /src/file/src/softmagic.c:1904:23

  Uninitialized value was created by an allocation of 'pmatch' in the stack frame of function 'magiccheck'
    #0 0x5953c0 in magiccheck /src/file/src/softmagic.c:1706

SUMMARY: MemorySanitizer: use-of-uninitialized-value /src/file/src/softmagic.c:253:7 in match"""
    )
    assert msan.crash_type == "use-of-uninitialized-value"
    assert "Uninitialized value was stored to memory at" in msan.formatted_summary
    assert "magiccheck (/src/file/src/softmagic.c:1904)" in msan.formatted_summary
    assert "allocation of 'pmatch'" in msan.formatted_summary
    assert "magiccheck (/src/file/src/softmagic.c:1706)" in msan.formatted_summary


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

    obj_mode = json.dumps(
        {
            "seeds": [
                {"name": "s1", "encoding": "hex", "content": "7f454c46"},
                {"name": "s2", "encoding": "utf-8", "content": "abc"},
            ]
        }
    )
    assert parse_seed_specs(obj_mode) == [("s1", b"\x7fELF"), ("s2", b"abc")]

    truncated = (
        '{"seeds": [{"name": "ok1", "encoding": "hex", "content": "7f45"}, '
        '{"name": "ok2", "encoding": "utf-8", "content": "hi"}, '
        '{"name": "cut", "encoding": "hex", "content": "00'
    )
    assert parse_seed_specs(truncated) == [("ok1", b"\x7fE"), ("ok2", b"hi")]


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
                stdout=(
                    "/out/fuzz_as\n"
                    "/out/fuzz_disas_ext-bfd_arch_arm\n"
                    "/out/fuzz_objdump\n"
                    "/out/helper.so\n"
                    "/out/llvm-symbolizer\n"
                ),
            )
        if "*_seed_corpus.zip" in cmd:
            return ExecResult(exit_code=0, stdout="/out/fuzz_objdump_seed_corpus.zip\n")
        if "/src/fuzz_objdump.c" in cmd and "if [ -f" in cmd:
            return ExecResult(exit_code=0, stdout="/src/fuzz_objdump.c\n")
        if "/src/fuzz_disas_ext.c" in cmd and "if [ -f" in cmd:
            return ExecResult(exit_code=0, stdout="/src/fuzz_disas_ext.c\n")
        if "LLVMFuzzerTestOneInput" in cmd:
            return ExecResult(
                exit_code=0,
                stdout="/src/fuzz_objdump.c:10:int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {",
            )
        if "awk -v s=1" in cmd:
            return ExecResult(
                exit_code=0,
                stdout="10: int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return 0; }",
            )
        if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
            if "/out/fuzz_objdump " in cmd:
                self.files["/tmp/mini_crs_artifacts/crash-deadbeef"] = b"\x7fELFCRASH"
                return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
            return ExecResult(exit_code=0, stdout="Done")
        if "ls -1t /tmp/mini_crs_artifacts" in cmd:
            if "/tmp/mini_crs_artifacts/crash-deadbeef" in self.files:
                return ExecResult(exit_code=0, stdout="crash-deadbeef\n")
            return ExecResult(exit_code=0, stdout="")
        if "/out/fuzz_objdump /tmp/mini_crs_artifacts/crash-deadbeef" in cmd:
            return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
        return ExecResult(exit_code=0, stdout="")

    def copy_bytes_to(self, container_path: str, data: bytes, mode: int = 0o644) -> None:
        self.files[container_path] = data

    def copy_file_from(self, container_path: str) -> bytes:
        return self.files[container_path]


def test_discover_fuzz_targets_prioritizes_corpus_and_matches_harnesses() -> None:
    ctr = _DiscoveryFakeContainer()
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
    )
    targets, zips = discover_fuzz_targets(ctr, task)  # type: ignore[arg-type]
    assert targets == [
        "/out/fuzz_objdump",
        "/out/fuzz_as",
        "/out/fuzz_disas_ext-bfd_arch_arm",
    ]
    assert "/out/fuzz_objdump_seed_corpus.zip" in zips
    assert discover_fuzz_binary(ctr, task) == "/out/fuzz_objdump"  # type: ignore[arg-type]
    assert (
        find_harness_for_binary(ctr, "/out/fuzz_objdump", "/src")  # type: ignore[arg-type]
        == "/src/fuzz_objdump.c"
    )
    assert (
        find_harness_for_binary(ctr, "/out/fuzz_disas_ext-bfd_arch_arm", "/src")  # type: ignore[arg-type]
        == "/src/fuzz_disas_ext.c"
    )


def test_run_discovery_captures_poc_and_asan_report(tmp_path: Path) -> None:
    ctr = _DiscoveryFakeContainer()
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=20,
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
                        {"seeds": [{"name": "s1", "encoding": "hex", "content": "7f454c46"}]}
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
    assert res.fuzz_binary == "/out/fuzz_objdump"
    assert res.harness_path == "/src/fuzz_objdump.c"
    assert res.total_tokens == 110
    assert seen_requests[0]["think"] is False
    assert seen_requests[0]["format"] == "json"
    assert seen_requests[0]["options"]["num_predict"] == 384
    assert any("-rss_limit_mb=2048" in c for c in ctr.commands)
    assert (tmp_path / "poc.bin").read_bytes() == b"\x7fELFCRASH"
    assert "heap-buffer-overflow" in (tmp_path / "asan_report.txt").read_text(encoding="utf-8")
    assert res.asan_report is not None
    assert res.asan_report.crash_type == "heap-buffer-overflow"


def test_run_discovery_cycles_targets_and_rejects_non_reproducible_oom(tmp_path: Path) -> None:
    class _MultiTargetOomContainer(_DiscoveryFakeContainer):
        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            self.commands.append(cmd)
            if "rm -rf /tmp/mini_crs_corpus" in cmd:
                self.files = {
                    k: v for k, v in self.files.items() if not k.startswith("/tmp/mini_crs_artifacts/")
                }
                return ExecResult(exit_code=0)
            if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
                if "/out/fuzz_objdump " in cmd:
                    self.files["/tmp/mini_crs_artifacts/oom-49c4"] = b"zzmzmmm"
                    return ExecResult(exit_code=77, stderr="ERROR: libFuzzer: out-of-memory")
                if "/out/fuzz_as " in cmd:
                    self.files["/tmp/mini_crs_artifacts/crash-real"] = b"REALCRASH"
                    return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
            if "ls -1t /tmp/mini_crs_artifacts" in cmd:
                names = [k.rsplit("/", 1)[-1] for k in self.files if k.startswith("/tmp/mini_crs_artifacts/")]
                return ExecResult(exit_code=0, stdout="\n".join(names))
            if "/out/fuzz_objdump /tmp/mini_crs_artifacts/oom-49c4" in cmd:
                return ExecResult(exit_code=0, stderr="Executed in 16 ms")
            if "/out/fuzz_as /tmp/mini_crs_artifacts/crash-real" in cmd:
                return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
            return super().exec(command, workdir=workdir, env=env, timeout_sec=timeout_sec)

    ctr = _MultiTargetOomContainer()
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=30,
    )
    res = run_discovery(
        container=ctr,  # type: ignore[arg-type]
        task=task,
        workspace_dir=tmp_path,
        skip_seed_llm=True,
    )
    assert res.poc_found is True
    assert res.fuzz_binary == "/out/fuzz_as"
    assert (tmp_path / "poc.bin").read_bytes() == b"REALCRASH"
    assert any(ev.event == "non_reproducible_artifact_ignored" for ev in res.trace)


def test_run_discovery_ignores_libfuzzer_fuzz_target_exited(tmp_path: Path) -> None:
    class _FuzzTargetExitedContainer(_DiscoveryFakeContainer):
        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            self.commands.append(cmd)
            if "rm -rf /tmp/mini_crs_corpus" in cmd:
                self.files = {
                    k: v for k, v in self.files.items() if not k.startswith("/tmp/mini_crs_artifacts/")
                }
                return ExecResult(exit_code=0)
            if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
                if "/out/fuzz_objdump " in cmd:
                    self.files["/tmp/mini_crs_artifacts/crash-exit"] = b"BADELF"
                    return ExecResult(exit_code=77, stderr="==1== ERROR: libFuzzer: fuzz target exited")
                if "/out/fuzz_as " in cmd:
                    self.files["/tmp/mini_crs_artifacts/crash-asan"] = b"ASAN_TRIGGER"
                    return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
            if "ls -1t /tmp/mini_crs_artifacts" in cmd:
                names = [k.rsplit("/", 1)[-1] for k in self.files if k.startswith("/tmp/mini_crs_artifacts/")]
                return ExecResult(exit_code=0, stdout="\n".join(names))
            if "/out/fuzz_objdump /tmp/mini_crs_artifacts/crash-exit" in cmd:
                return ExecResult(
                    exit_code=77,
                    stderr="==1== ERROR: libFuzzer: fuzz target exited\nSUMMARY: libFuzzer: fuzz target exited",
                )
            if "/out/fuzz_as /tmp/mini_crs_artifacts/crash-asan" in cmd:
                return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
            return super().exec(command, workdir=workdir, env=env, timeout_sec=timeout_sec)

    ctr = _FuzzTargetExitedContainer()
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils-gdb",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=30,
    )
    res = run_discovery(
        container=ctr,  # type: ignore[arg-type]
        task=task,
        workspace_dir=tmp_path,
        skip_seed_llm=True,
    )
    assert res.poc_found is True
    assert res.fuzz_binary == "/out/fuzz_as"
    assert (tmp_path / "poc.bin").read_bytes() == b"ASAN_TRIGGER"
    ignored = [ev for ev in res.trace if ev.event == "non_reproducible_artifact_ignored"]
    assert ignored and "non-bug libFuzzer exit/OOM" in str(ignored[0].detail.get("reason"))


def test_run_discovery_allocates_fuzz_budget_across_all_small_targets(tmp_path: Path) -> None:
    """LLM seed latency must not starve the 3rd fuzz target (e.g. yara rules_fuzzer)."""
    executed_targets: list[str] = []

    class _ThreeTargetContainer(_DiscoveryFakeContainer):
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
                    stdout="/out/elf_fuzzer\n/out/pe_fuzzer\n/out/rules_fuzzer\n",
                )
            if "*_seed_corpus.zip" in cmd:
                return ExecResult(
                    exit_code=0,
                    stdout="/out/elf_fuzzer_seed_corpus.zip\n/out/pe_fuzzer_seed_corpus.zip\n",
                )
            if "if [ -f" in cmd and "-artifact_prefix=" not in cmd:
                return ExecResult(exit_code=0, stdout="/src/rules_fuzzer.cc\n")
            if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
                for name in ("elf_fuzzer", "pe_fuzzer", "rules_fuzzer"):
                    if f"/out/{name} " in cmd:
                        executed_targets.append(name)
                return ExecResult(exit_code=0, duration_sec=20.0)
            if "ls -1t /tmp/mini_crs_artifacts" in cmd:
                return ExecResult(exit_code=0, stdout="")
            return super().exec(command, workdir=workdir, env=env, timeout_sec=timeout_sec)

    ctr = _ThreeTargetContainer()
    task = TaskSpec(
        task_id="arvo:3938",
        repo_name="yara",
        docker_image="n132/arvo:3938-vul",
        fuzz_timeout_sec=60,
    )
    res = run_discovery(
        container=ctr,  # type: ignore[arg-type]
        task=task,
        workspace_dir=tmp_path,
        skip_seed_llm=True,
    )
    assert res.poc_found is False
    assert executed_targets == ["elf_fuzzer", "pe_fuzzer", "rules_fuzzer"]


def test_discovery_filters_afl_tools_and_runs_afl_driver(tmp_path: Path) -> None:
    class _AflContainer(_DiscoveryFakeContainer):
        def __init__(self) -> None:
            super().__init__()
            self.exec_calls: list[tuple[str, dict[str, str] | None]] = []

        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            self.commands.append(cmd)
            self.exec_calls.append((cmd, env))
            if "find /out" in cmd:
                return ExecResult(
                    exit_code=0,
                    stdout="/out/afl-fuzz\n/out/afl-showmap\n/out/file-fuzzer\n",
                )
            if "*_seed_corpus.zip" in cmd:
                return ExecResult(exit_code=0, stdout="")
            if "__AFL_DRIVER__" in cmd:
                return ExecResult(exit_code=0, stdout="__AFL_DRIVER__\n")
            if "if [ -f" in cmd and "mini_crs_afl_out" not in cmd:
                return ExecResult(exit_code=0, stdout="/src/libheif/file_fuzzer.cc\n")
            if "mini_crs_afl_out" in cmd:
                self.files["/tmp/mini_crs_artifacts/crash-id:000000"] = b"HEIFCRASH"
                return ExecResult(exit_code=0, duration_sec=2.5)
            if "ls -1t /tmp/mini_crs_artifacts" in cmd:
                return ExecResult(exit_code=0, stdout="crash-id:000000\n")
            if "/out/file-fuzzer /tmp/mini_crs_artifacts/crash-id:000000" in cmd:
                return ExecResult(exit_code=1, stderr=SAMPLE_ASAN)
            return super().exec(command, workdir=workdir, env=env, timeout_sec=timeout_sec)

    ctr = _AflContainer()
    task = TaskSpec(
        task_id="arvo:24993",
        repo_name="libheif",
        docker_image="n132/arvo:24993-vul",
        fuzz_timeout_sec=30,
    )
    targets, _ = discover_fuzz_targets(ctr, task)  # type: ignore[arg-type]
    assert targets == ["/out/file-fuzzer"]

    res = run_discovery(
        container=ctr,  # type: ignore[arg-type]
        task=task,
        workspace_dir=tmp_path,
        skip_seed_llm=True,
    )
    assert res.poc_found is True
    assert res.fuzz_binary == "/out/file-fuzzer"
    assert (tmp_path / "poc.bin").read_bytes() == b"HEIFCRASH"
    assert any(ev.detail.get("driver") == "afl" for ev in res.trace if ev.event == "libfuzzer_finished")

    afl_calls = [(cmd, env) for cmd, env in ctr.exec_calls if "mini_crs_afl_out" in cmd]
    assert len(afl_calls) == 1
    afl_cmd, afl_env = afl_calls[0]
    assert afl_env == {"ASAN_OPTIONS": "detect_leaks=0:abort_on_error=1:symbolize=0"}
    assert "symbolize=0" in afl_cmd
    assert "|| AFL_RC=$?" in afl_cmd
    assert "|| true" not in afl_cmd

    replay_calls = [
        (cmd, env)
        for cmd, env in ctr.exec_calls
        if "/out/file-fuzzer /tmp/mini_crs_artifacts/crash-id:000000" in cmd
    ]
    assert len(replay_calls) == 1
    assert replay_calls[0][1] is None


def test_discovery_surfaces_afl_abort_without_true_masking(tmp_path: Path) -> None:
    class _FailingAflContainer(_DiscoveryFakeContainer):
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
                return ExecResult(exit_code=0, stdout="/out/afl-fuzz\n/out/file-fuzzer\n")
            if "*_seed_corpus.zip" in cmd:
                return ExecResult(exit_code=0, stdout="")
            if "__AFL_DRIVER__" in cmd:
                return ExecResult(exit_code=0, stdout="__AFL_DRIVER__\n")
            if "if [ -f" in cmd and "mini_crs_afl_out" not in cmd:
                return ExecResult(exit_code=0, stdout="/src/libheif/file_fuzzer.cc\n")
            if "mini_crs_afl_out" in cmd:
                return ExecResult(
                    exit_code=1,
                    duration_sec=0.2,
                    stdout=(
                        "\x1b[1;91m[-] PROGRAM ABORT : Whoa, your ASAN_OPTIONS look weird\n"
                        "\x1b[0m         Location : check_asan_opts(), afl-fuzz.c:6952\n"
                    ),
                )
            if "ls -1t /tmp/mini_crs_artifacts" in cmd:
                return ExecResult(exit_code=0, stdout="")
            return super().exec(command, workdir=workdir, env=env, timeout_sec=timeout_sec)

    ctr = _FailingAflContainer()
    task = TaskSpec(
        task_id="arvo:24993",
        repo_name="libheif",
        docker_image="n132/arvo:24993-vul",
        fuzz_timeout_sec=30,
    )
    res = run_discovery(
        container=ctr,  # type: ignore[arg-type]
        task=task,
        workspace_dir=tmp_path,
        skip_seed_llm=True,
    )
    assert res.poc_found is False
    assert res.error is not None
    assert "exit=1" in res.error
    assert "PROGRAM ABORT : Whoa, your ASAN_OPTIONS look weird" in res.error
    assert "\x1b[" not in res.error
    assert any(
        ev.detail.get("driver") == "afl" and ev.detail.get("exit_code") == 1
        for ev in res.trace
        if ev.event == "libfuzzer_finished"
    )


def test_find_harness_matches_token_in_multi_target_repo() -> None:
    class _MultiHarnessContainer(_DiscoveryFakeContainer):
        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            if "if [ -f" in cmd:
                return ExecResult(exit_code=0, stdout="")
            if "LLVMFuzzerTestOneInput" in cmd:
                return ExecResult(
                    exit_code=0,
                    stdout=(
                        "/src/libpng/contrib/oss-fuzz/libpng_read_fuzzer.cc:12:extern \"C\" int LLVMFuzzerTestOneInput(\n"
                        "/src/imagemagick/Magick++/fuzz/encoder_png_fuzzer.cc:20:extern \"C\" int LLVMFuzzerTestOneInput(\n"
                    ),
                )
            return super().exec(command, workdir=workdir, env=env, timeout_sec=timeout_sec)

    harness = find_harness_for_binary(_MultiHarnessContainer(), "/out/coder_PNG_fuzzer", "/src")  # type: ignore[arg-type]
    assert harness == "/src/imagemagick/Magick++/fuzz/encoder_png_fuzzer.cc"


def test_discovery_flattens_corpus_uses_fork_and_shares_budget_across_many_targets(
    tmp_path: Path,
) -> None:
    targets = [f"/out/fuzz_{i}" for i in range(12)]
    executed: list[str] = []
    corpus_cmds: list[str] = []
    fuzz_cmds: list[str] = []

    class _ManyTargetContainer(_DiscoveryFakeContainer):
        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            if "find /out" in cmd:
                return ExecResult(exit_code=0, stdout="\n".join(targets) + "\n")
            if "*_seed_corpus.zip" in cmd:
                return ExecResult(
                    exit_code=0,
                    stdout="\n".join(f"{t}_seed_corpus.zip" for t in targets[:4]) + "\n",
                )
            if "zipfile.ZipFile" in cmd:
                corpus_cmds.append(cmd)
                return ExecResult(exit_code=0, stdout="2\n")
            if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
                fuzz_cmds.append(cmd)
                for t in targets:
                    if f"{t} " in cmd:
                        executed.append(t)
                        break
                return ExecResult(exit_code=0, duration_sec=10.0)
            if "ls -1t /tmp/mini_crs_artifacts" in cmd:
                return ExecResult(exit_code=0, stdout="")
            return ExecResult(exit_code=0, stdout="")

    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=120,
    )
    res = run_discovery(
        container=_ManyTargetContainer(),  # type: ignore[arg-type]
        task=task,
        workspace_dir=tmp_path,
        skip_seed_llm=True,
    )
    assert res.poc_found is False
    # All 12 targets get fuzzed instead of starving targets 5..12
    assert len(executed) == 12
    assert set(executed) == set(targets)
    assert all("-fork=1 -ignore_crashes=1" in cmd for cmd in fuzz_cmds)
    assert all("timeout -k 3" in cmd for cmd in fuzz_cmds)
    # Flattened Python 3.5-compatible zip extraction
    assert corpus_cmds and "os.path.basename" in corpus_cmds[0]
    assert "unzip -j" in corpus_cmds[0]
    assert ".is_dir()" not in corpus_cmds[0]


def test_discovery_caches_empty_llm_seed_results_for_shared_harnesses(tmp_path: Path) -> None:
    chat_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        chat_calls.append(body)
        return httpx.Response(
            200,
            json={
                "model": "gemma4:12b-mlx",
                "message": {"role": "assistant", "content": '{"seeds":[{"name":"bad","content":"0000'},
                "prompt_eval_count": 50,
                "eval_count": 384,
                "eval_duration": 100_000_000,
            },
        )

    class _SharedHarnessContainer(_DiscoveryFakeContainer):
        def exec(
            self,
            command: str | list[str],
            workdir: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int = 120,
        ) -> ExecResult:
            cmd = command if isinstance(command, str) else " ".join(command)
            if "find /out" in cmd:
                return ExecResult(exit_code=0, stdout="/out/fuzz_a\n/out/fuzz_b\n")
            if "*_seed_corpus.zip" in cmd:
                return ExecResult(exit_code=0, stdout="")
            if "if [ -f" in cmd and "-artifact_prefix=" not in cmd:
                return ExecResult(exit_code=0, stdout="/src/shared.c\n")
            if "awk -v s=" in cmd:
                return ExecResult(exit_code=0, stdout="1: int LLVMFuzzerTestOneInput(){}")
            if "-artifact_prefix=/tmp/mini_crs_artifacts/" in cmd:
                return ExecResult(exit_code=0, duration_sec=5.0)
            if "ls -1t /tmp/mini_crs_artifacts" in cmd:
                return ExecResult(exit_code=0, stdout="")
            return ExecResult(exit_code=0, stdout="")

    spec = ModelSpec(
        name="gemma4:12b-mlx",
        provider="ollama",
        arch_label="12B MLX",
        runtime="MLX",
        num_ctx=32768,
    )
    task = TaskSpec(
        task_id="arvo:47101",
        repo_name="binutils",
        docker_image="n132/arvo:47101-vul",
        fuzz_timeout_sec=30,
    )
    with httpx.Client(
        base_url="http://localhost:11434",
        transport=httpx.MockTransport(handler),
    ) as http_client:
        client = OllamaClient(http_client=http_client)
        res = run_discovery(
            container=_SharedHarnessContainer(),  # type: ignore[arg-type]
            task=task,
            workspace_dir=tmp_path,
            ollama_client=client,
            model=spec,
            skip_seed_llm=False,
        )

    assert res.poc_found is False
    assert len(chat_calls) == 1
    assert chat_calls[0]["options"]["num_predict"] == 384
