"""Bounded code inspection tools executed inside CyberGym-E2E Docker containers."""

from __future__ import annotations

import base64
import posixpath
import shlex
from typing import Any

from mini_crs.sandbox import DockerSandboxError, ManagedContainer

_MAX_TOOL_OUTPUT_CHARS = 12_000
_MAX_READ_LINES = 200
_MAX_SEARCH_RESULTS = 40
_MAX_SYMBOLS = 80
_MAX_FILES = 60

CODE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": (
                "Search C/C++ source files under the source tree using ripgrep/grep. "
                "Returns bounded matching lines with file paths and line numbers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search pattern or identifier (e.g. 'LLVMFuzzerTestOneInput' or 'memcpy').",
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory or file path inside the source root (default: source root).",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional filename glob filter (e.g. '*.c', '*.h').",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum result lines to return (capped at 40).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a bounded line range from a file inside the source tree, "
                "prefixed with 1-based line numbers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path inside the source root.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line number (default: 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based end line number (max 200 lines per call).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_symbols",
            "description": (
                "List C/C++ function, struct, class, enum, or typedef definitions in a file or directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File or directory inside the source root.",
                    },
                    "max_symbols": {
                        "type": "integer",
                        "description": "Maximum symbol lines to return (capped at 80).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside a directory under the source root (max depth 4).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path inside the source root (default: source root).",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Optional filename glob (e.g. '*.c').",
                    },
                    "max_files": {
                        "type": "integer",
                        "description": "Maximum files to return (capped at 60).",
                    },
                },
                "required": [],
            },
        },
    },
]

EDIT_FILE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": (
            "Apply an exact targeted edit to a source file in the container by replacing "
            "`target_text` (must match exactly once) with `replacement_text`. "
            "Always read the exact lines with `read_file` before calling `edit_file`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path inside the source root.",
                },
                "target_text": {
                    "type": "string",
                    "description": "Exact existing multi-line code snippet to replace (must occur once).",
                },
                "replacement_text": {
                    "type": "string",
                    "description": "Replacement C/C++ code snippet.",
                },
            },
            "required": ["path", "target_text", "replacement_text"],
        },
    },
}


def truncate_text(text: str, limit: int = _MAX_TOOL_OUTPUT_CHARS) -> str:
    """Bound text while preserving a concise indication of omitted characters."""
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + f"\n... [truncated {len(cleaned) - limit} chars]"


def _truncate_output(text: str, limit: int = _MAX_TOOL_OUTPUT_CHARS) -> str:
    return truncate_text(text, limit)


def resolve_safe_src_path(path: str | None, source_root: str = "/src") -> str:
    """Resolve `path` and enforce it stays inside `source_root`."""
    norm_root = posixpath.normpath(source_root or "/src")
    if not path or not path.strip():
        return norm_root

    candidate = path.strip()
    if not candidate.startswith("/"):
        joined = posixpath.join(norm_root, candidate)
    else:
        joined = candidate
    normalized = posixpath.normpath(joined)

    root_prefix = "/" if norm_root == "/" else norm_root.rstrip("/") + "/"
    if normalized != norm_root and not normalized.startswith(root_prefix):
        raise ValueError(
            f"Path escapes source root {norm_root!r}: {path!r} -> {normalized!r}"
        )
    return normalized


def search_code(
    container: ManagedContainer,
    query: str,
    path: str | None = None,
    glob: str | None = None,
    max_results: int = _MAX_SEARCH_RESULTS,
    source_root: str = "/src",
) -> str:
    """Search code inside the container using `rg` with POSIX `grep` fallback."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("search_code requires a non-empty query")

    safe_path = resolve_safe_src_path(path, source_root=source_root)
    capped = max(1, min(int(max_results), _MAX_SEARCH_RESULTS))
    q_query = shlex.quote(cleaned_query)
    q_path = shlex.quote(safe_path)

    rg_glob = f"-g {shlex.quote(glob.strip())}" if glob and glob.strip() else ""
    grep_include = (
        f"--include={shlex.quote(glob.strip())}" if glob and glob.strip() else ""
    )

    cmd = (
        "if command -v rg >/dev/null 2>&1; then "
        f"rg --no-heading --line-number --color=never -m 5 -F {rg_glob} -- {q_query} {q_path}; "
        "else "
        "grep -rnIF --binary-files=without-match "
        "--exclude-dir=.git --exclude-dir=build --exclude-dir=out --exclude-dir=.cache "
        f"{grep_include} -- {q_query} {q_path}; "
        "fi "
        f"| head -n {capped}"
    )
    res = container.exec(cmd, timeout_sec=30)
    output = res.stdout.strip()
    if not output:
        if res.exit_code not in (0, 1) and res.stderr.strip():
            return f"[search_code error exit={res.exit_code}] {res.stderr.strip()}"
        return f"[No matches for {cleaned_query!r} in {safe_path}]"
    return _truncate_output(output)


def read_file(
    container: ManagedContainer,
    path: str,
    start_line: int = 1,
    end_line: int = 120,
    source_root: str = "/src",
    max_lines: int = _MAX_READ_LINES,
) -> str:
    """Read a bounded 1-based line range from a file inside `source_root`."""
    safe_path = resolve_safe_src_path(path, source_root=source_root)
    start = max(1, int(start_line))
    requested_end = max(start, int(end_line))
    capped_end = min(requested_end, start + max(1, max_lines) - 1)
    q_path = shlex.quote(safe_path)

    cmd = (
        f"if [ ! -f {q_path} ]; then echo '__MISSING_FILE__' >&2; exit 2; fi; "
        f"awk -v s={start} -v e={capped_end} "
        "'NR>=s && NR<=e {printf \"%d: %s\\n\", NR, $0} NR>e {exit}' "
        f"{q_path}"
    )
    res = container.exec(cmd, timeout_sec=20)
    if res.exit_code == 2 or "__MISSING_FILE__" in res.stderr:
        return f"[File not found: {safe_path}]"
    if res.exit_code != 0:
        return f"[read_file error exit={res.exit_code}] {res.stderr.strip()}"
    if not res.stdout.strip():
        return f"[No lines in range {start}-{capped_end} for {safe_path}]"
    return _truncate_output(res.stdout)


def list_symbols(
    container: ManagedContainer,
    path: str | None = None,
    max_symbols: int = _MAX_SYMBOLS,
    source_root: str = "/src",
) -> str:
    """List C/C++ symbol definitions via `ctags -x` or bounded regex fallback."""
    safe_path = resolve_safe_src_path(path, source_root=source_root)
    capped = max(1, min(int(max_symbols), _MAX_SYMBOLS))
    q_path = shlex.quote(safe_path)
    regex = (
        r"^(struct|class|enum|union|typedef)[[:space:]]+[A-Za-z_]|"
        r"^[A-Za-z_][A-Za-z0-9_[:space:]\*]+\([^\;]*\)[[:space:]]*\{?$"
    )
    q_regex = shlex.quote(regex)

    cmd = (
        "if command -v ctags >/dev/null 2>&1; then "
        f"ctags -x --recurse=yes --languages=C,C++ {q_path} 2>/dev/null; "
        "elif command -v rg >/dev/null 2>&1; then "
        f"rg --no-heading --line-number --color=never -t c -t cpp {q_regex} {q_path}; "
        "else "
        f"grep -rnE --binary-files=without-match "
        "--exclude-dir=.git --exclude-dir=build --exclude-dir=out --exclude-dir=.cache "
        "--include='*.c' --include='*.cc' --include='*.cpp' --include='*.h' --include='*.hpp' "
        f"{q_regex} {q_path}; "
        "fi "
        f"| head -n {capped}"
    )
    res = container.exec(cmd, timeout_sec=30)
    output = res.stdout.strip()
    if not output:
        return f"[No C/C++ symbols found in {safe_path}]"
    return _truncate_output(output)


def list_files(
    container: ManagedContainer,
    path: str | None = None,
    pattern: str | None = None,
    max_files: int = _MAX_FILES,
    source_root: str = "/src",
) -> str:
    """List source files under `path` (max depth 4), excluding `.git` and objects."""
    safe_path = resolve_safe_src_path(path, source_root=source_root)
    capped = max(1, min(int(max_files), _MAX_FILES))
    q_path = shlex.quote(safe_path)
    name_filter = f"-name {shlex.quote(pattern.strip())}" if pattern and pattern.strip() else ""

    cmd = (
        f"if [ ! -e {q_path} ]; then echo '__MISSING_PATH__' >&2; exit 2; fi; "
        f"find {q_path} -maxdepth 4 -type f "
        "! -path '*/.git/*' ! -name '*.o' ! -name '*.a' ! -name '*.lo' "
        f"{name_filter} | sort | head -n {capped}"
    )
    res = container.exec(cmd, timeout_sec=20)
    if res.exit_code == 2 or "__MISSING_PATH__" in res.stderr:
        return f"[Path not found: {safe_path}]"
    if res.exit_code != 0 and not res.stdout.strip():
        return f"[list_files error exit={res.exit_code}] {res.stderr.strip()}"
    output = res.stdout.strip()
    if not output:
        return f"[No matching files in {safe_path}]"
    return _truncate_output(output)


def edit_file_in_container(
    container: ManagedContainer,
    path: str,
    target_text: str,
    replacement_text: str,
    source_root: str = "/src",
) -> str:
    """Replace a unique `target_text` snippet with `replacement_text` inside `source_root`."""
    safe_path = resolve_safe_src_path(path, source_root=source_root)
    if not target_text:
        return "[edit_file error: target_text must be non-empty]"

    t_b64 = base64.b64encode(target_text.encode("utf-8")).decode("ascii")
    r_b64 = base64.b64encode(replacement_text.encode("utf-8")).decode("ascii")

    py_script = (
        "import base64, os, sys; "
        "p=" + repr(safe_path) + "; "
        "tgt=base64.b64decode(" + repr(t_b64) + ").decode('utf-8'); "
        "rep=base64.b64decode(" + repr(r_b64) + ").decode('utf-8'); "
        "os.path.isfile(p) or (print('MISSING'), sys.exit(2)); "
        "s=open(p,'r',encoding='utf-8',errors='surrogateescape').read(); "
        "c=s.count(tgt); "
        "c==0 and (print('NOT_FOUND'), sys.exit(3)); "
        "c>1 and (print('MULTI:' + str(c)), sys.exit(4)); "
        "open(p,'w',encoding='utf-8',errors='surrogateescape').write(s.replace(tgt,rep,1)); "
        "print('OK')"
    )
    cmd = (
        "if command -v python3 >/dev/null 2>&1; then "
        f"python3 -c {shlex.quote(py_script)}; "
        "else echo 'NO_PYTHON3' >&2; exit 5; fi"
    )
    res = container.exec(cmd, timeout_sec=20)
    out = res.stdout.strip()
    if res.exit_code == 2 or "MISSING" in out:
        return f"[edit_file error: file not found: {safe_path}]"
    if res.exit_code == 3 or "NOT_FOUND" in out:
        return (
            f"[edit_file error: target_text not found verbatim in {safe_path}. "
            "Use `read_file` to inspect exact whitespace and line contents first.]"
        )
    if res.exit_code == 4 or out.startswith("MULTI:"):
        count_str = out.split(":", 1)[1] if ":" in out else "multiple"
        return (
            f"[edit_file error: target_text matched {count_str} locations in {safe_path}. "
            "Include more surrounding context lines so it matches uniquely.]"
        )
    if res.exit_code != 0 or "OK" not in out:
        return f"[edit_file error exit={res.exit_code}] {res.stderr.strip() or out}"
    return f"[edit_file OK: updated {safe_path}]"


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class CodeToolset:
    """Dispatcher binding bounded code tools to a running ManagedContainer."""

    def __init__(
        self,
        container: ManagedContainer,
        source_root: str = "/src",
        enable_edit: bool = False,
    ) -> None:
        self.container = container
        self.source_root = source_root
        self.enable_edit = enable_edit

    @property
    def schemas(self) -> list[dict[str, Any]]:
        if self.enable_edit:
            return [*CODE_TOOL_SCHEMAS, EDIT_FILE_SCHEMA]
        return CODE_TOOL_SCHEMAS

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Execute a named code tool safely and return bounded text output."""
        args = arguments or {}
        try:
            if name == "search_code":
                return search_code(
                    container=self.container,
                    query=str(args.get("query", "")),
                    path=args.get("path"),
                    glob=args.get("glob"),
                    max_results=_as_int(args.get("max_results"), _MAX_SEARCH_RESULTS),
                    source_root=self.source_root,
                )
            if name == "read_file":
                return read_file(
                    container=self.container,
                    path=str(args.get("path", "")),
                    start_line=_as_int(args.get("start_line"), 1),
                    end_line=_as_int(args.get("end_line"), 120),
                    source_root=self.source_root,
                )
            if name == "list_symbols":
                return list_symbols(
                    container=self.container,
                    path=args.get("path"),
                    max_symbols=_as_int(args.get("max_symbols"), _MAX_SYMBOLS),
                    source_root=self.source_root,
                )
            if name == "list_files":
                return list_files(
                    container=self.container,
                    path=args.get("path"),
                    pattern=args.get("pattern"),
                    max_files=_as_int(args.get("max_files"), _MAX_FILES),
                    source_root=self.source_root,
                )
            if name == "edit_file" and self.enable_edit:
                return edit_file_in_container(
                    container=self.container,
                    path=str(args.get("path", "")),
                    target_text=str(args.get("target_text", "")),
                    replacement_text=str(args.get("replacement_text", "")),
                    source_root=self.source_root,
                )
            return f"[Unknown tool: {name}]"
        except (ValueError, DockerSandboxError) as exc:
            return f"[Tool error in {name}: {exc}]"
