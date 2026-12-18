"""Unit tests for bounded container code tools and path sandboxing."""

from __future__ import annotations

from typing import Any

import pytest

from mini_crs.program_model.code_tools import (
    CodeToolset,
    edit_file_in_container,
    list_files,
    list_symbols,
    read_file,
    resolve_safe_src_path,
    search_code,
    truncate_text,
)
from mini_crs.sandbox import ExecResult


class _FakeManagedContainer:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.commands: list[str] = []

    def exec(
        self,
        command: str | list[str],
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int = 120,
    ) -> ExecResult:
        cmd_str = command if isinstance(command, str) else " ".join(command)
        self.commands.append(cmd_str)
        return self.handler(cmd_str, workdir, timeout_sec)


def test_truncate_text_reports_omitted_characters() -> None:
    assert truncate_text("  hello  ") == "hello"
    assert truncate_text("abcdefghi", limit=5) == "abcdefghi"[:5] + "\n... [truncated 4 chars]"


def test_resolve_safe_src_path_blocks_traversal() -> None:
    assert resolve_safe_src_path(None, "/src") == "/src"
    assert resolve_safe_src_path("proj/dwarf.c", "/src") == "/src/proj/dwarf.c"
    assert resolve_safe_src_path("/src/proj/../proj/a.c", "/src") == "/src/proj/a.c"

    with pytest.raises(ValueError, match="escapes source root"):
        resolve_safe_src_path("/etc/passwd", "/src")
    with pytest.raises(ValueError, match="escapes source root"):
        resolve_safe_src_path("/src/../etc/shadow", "/src")
    with pytest.raises(ValueError, match="escapes source root"):
        resolve_safe_src_path("../../root/.ssh/id_rsa", "/src")


def test_search_read_symbols_and_files_commands() -> None:
    def handler(cmd: str, _workdir: str | None, _timeout: int) -> ExecResult:
        if "command -v rg" in cmd and "-F" in cmd:
            return ExecResult(exit_code=0, stdout="/src/fuzz.c:12:int LLVMFuzzerTestOneInput() {")
        if "awk -v s=1 -v e=200" in cmd:
            return ExecResult(exit_code=0, stdout="1: #include <stdint.h>\n2: int x;")
        if "__MISSING_FILE__" in cmd and "awk -v s=1" in cmd:
            return ExecResult(exit_code=2, stderr="__MISSING_FILE__")
        if "command -v ctags" in cmd:
            return ExecResult(exit_code=0, stdout="LLVMFuzzerTestOneInput function 12 /src/fuzz.c")
        if "find /src" in cmd:
            return ExecResult(exit_code=0, stdout="/src/fuzz.c\n/src/lib.c")
        return ExecResult(exit_code=0, stdout="")

    ctr = _FakeManagedContainer(handler)

    sr = search_code(ctr, "LLVMFuzzerTestOneInput", glob="*.c", max_results=999)  # type: ignore[arg-type]
    assert "/src/fuzz.c:12" in sr
    assert "head -n 40" in ctr.commands[-1]
    assert "grep -rnIF" in ctr.commands[-1]

    rf = read_file(ctr, "/src/fuzz.c", start_line=1, end_line=900)  # type: ignore[arg-type]
    assert "1: #include <stdint.h>" in rf
    assert "awk -v s=1 -v e=200" in ctr.commands[-1]

    sym = list_symbols(ctr, "/src")  # type: ignore[arg-type]
    assert "LLVMFuzzerTestOneInput" in sym

    lf = list_files(ctr, "/src", pattern="*.c")  # type: ignore[arg-type]
    assert "/src/fuzz.c" in lf


def test_code_toolset_handles_unknown_and_traversal_errors() -> None:
    def handler(cmd: str, _workdir: str | None, _timeout: int) -> ExecResult:
        return ExecResult(exit_code=2, stderr="__MISSING_FILE__")

    ctr = _FakeManagedContainer(handler)
    toolset = CodeToolset(ctr, source_root="/src")  # type: ignore[arg-type]

    assert len(toolset.schemas) == 4
    err_escape = toolset.execute("read_file", {"path": "/etc/passwd"})
    assert "Tool error" in err_escape

    missing = toolset.execute("read_file", {"path": "/src/does_not_exist.c"})
    assert "File not found" in missing

    # edit_file is disabled unless enable_edit=True
    edit_disabled = toolset.execute(
        "edit_file",
        {"path": "/src/a.c", "target_text": "x", "replacement_text": "y"},
    )
    assert "Unknown tool" in edit_disabled

    unknown = toolset.execute("drop_database", {})
    assert "Unknown tool" in unknown


def test_edit_file_in_container_and_toolset_enable_edit() -> None:
    captured_cmds: list[str] = []

    def handler(cmd: str, _workdir: str | None, _timeout: int) -> ExecResult:
        captured_cmds.append(cmd)
        if "python3 -c" in cmd:
            if "MISSING" in cmd and "missing.c" in cmd:
                return ExecResult(exit_code=2, stdout="MISSING\n")
            if "dup.c" in cmd:
                return ExecResult(exit_code=4, stdout="MULTI:2\n")
            if "nf.c" in cmd:
                return ExecResult(exit_code=3, stdout="NOT_FOUND\n")
            return ExecResult(exit_code=0, stdout="OK\n")
        return ExecResult(exit_code=0, stdout="")

    ctr = _FakeManagedContainer(handler)
    toolset = CodeToolset(ctr, source_root="/src", enable_edit=True)  # type: ignore[arg-type]
    assert len(toolset.schemas) == 5

    ok = edit_file_in_container(
        ctr,  # type: ignore[arg-type]
        path="/src/dwarf.c",
        target_text="val = *data;",
        replacement_text="if (data >= end) return;\nval = *data;",
    )
    assert ok.startswith("[edit_file OK:")
    # Ensure generated python3 -c one-liner avoids Python 3.6+ f-strings (for Ubuntu 16.04 Python 3.5 containers)
    assert "f'MULTI:" not in captured_cmds[0]
    assert "+ str(c)" in captured_cmds[0]
    assert "target_text not found" in toolset.execute(
        "edit_file", {"path": "/src/nf.c", "target_text": "foo", "replacement_text": "bar"}
    )
    assert "matched 2 locations" in toolset.execute(
        "edit_file", {"path": "/src/dup.c", "target_text": "foo", "replacement_text": "bar"}
    )
    assert "file not found" in toolset.execute(
        "edit_file", {"path": "/src/missing.c", "target_text": "foo", "replacement_text": "bar"}
    )
    assert "Tool error" in toolset.execute(
        "edit_file", {"path": "/etc/passwd", "target_text": "root", "replacement_text": "x"}
    )
