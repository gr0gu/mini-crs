"""Stage 1 Discovery Agent: harness inspection, seed generation, libFuzzer execution, and ASan parsing."""

from __future__ import annotations

import base64
import json
import posixpath
import re
import shlex
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from mini_crs.config import ModelSpec, TaskSpec
from mini_crs.llm import OllamaClient, OllamaError
from mini_crs.program_model import read_file, search_code
from mini_crs.sandbox import DockerSandboxError, ManagedContainer

_ASAN_SUMMARY_RE = re.compile(
    r"SUMMARY:\s*(AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|MemorySanitizer|libFuzzer):\s*(.+)"
)
_ASAN_ERROR_RE = re.compile(
    r"ERROR:\s*(AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|MemorySanitizer|libFuzzer):\s*([^\r\n]+)"
)
_UBSAN_RUNTIME_RE = re.compile(r"^(.+?):(\d+)(?::\d+)?:\s*runtime error:\s*(.+)$", re.MULTILINE)
_STACK_FRAME_IN_RE = re.compile(
    r"^\s*#(\d+)\s+(0x[0-9a-fA-F]+)\s+in\s+(.+?)\s+([^\s()]+?)(?::(\d+)(?::\d+)?)?$"
)
_STACK_FRAME_MOD_RE = re.compile(
    r"^\s*#(\d+)\s+(0x[0-9a-fA-F]+)\s+(?:in\s+(.+?)\s+)?\(([^)]+)\)$"
)

_NON_FUZZ_SUFFIXES: tuple[str, ...] = (
    ".so",
    ".a",
    ".o",
    ".lo",
    ".options",
    ".dict",
    ".zip",
    ".owners",
    ".bc",
    ".txt",
    ".json",
    ".py",
    ".sh",
)
_IGNORED_OUT_NAMES: frozenset[str] = frozenset(
    {"llvm-symbolizer", "sancov", "sanitizer_symbolizer"}
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_SANITIZER_CRASH_RE = re.compile(
    r"(ERROR:\s*(?:AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|MemorySanitizer)|"
    r"ERROR:\s*libFuzzer:\s*deadly signal|"
    r"SUMMARY:\s*(?:AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|MemorySanitizer)|"
    r"runtime error:)"
)
_NON_BUG_LIBFUZZER_RE = re.compile(
    r"ERROR:\s*libFuzzer:\s*(?:fuzz target exited|out-of-memory|timeout)",
    re.IGNORECASE,
)


def _emit(log_fn: Callable[[str], None] | None, message: str) -> None:
    if log_fn is not None:
        log_fn(message)


class StackFrame(BaseModel):
    """Single parsed sanitizer stack frame."""

    index: int
    address: str = ""
    function: str = ""
    file_path: str = ""
    line: int | None = None


class AsanReport(BaseModel):
    """Parsed AddressSanitizer / UBSan / libFuzzer crash report."""

    crash_type: str = ""
    summary_line: str = ""
    frames: list[StackFrame] = Field(default_factory=list)
    raw_report: str = ""
    formatted_summary: str = ""


class TraceEvent(BaseModel):
    """Structured telemetry event recorded across pipeline stages."""

    stage: str
    event: str
    detail: dict[str, Any] = Field(default_factory=dict)


class DiscoveryResult(BaseModel):
    """Outcome of Stage 1 discovery for one task."""

    poc_found: bool
    duration_sec: float = 0.0
    fuzz_binary: str = ""
    harness_path: str = ""
    poc_host_path: str = ""
    poc_container_path: str = ""
    asan_report: AsanReport | None = None
    seed_count: int = 0
    total_tokens: int = 0
    tokens_per_sec_samples: list[float] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    error: str = ""


_SEC_SECTION_RE = re.compile(
    r"^\s*((?:Uninitialized value\b|freed by thread\b|previously allocated by thread\b|allocated by thread\b).*)$"
)


def parse_asan_report(raw_text: str) -> AsanReport:
    """Parse ASan/MSan/UBSan/libFuzzer output into structured crash summary and frames."""
    text = (raw_text or "").strip()
    if not text:
        return AsanReport()

    summary_line = ""
    crash_type = ""

    summary_match = _ASAN_SUMMARY_RE.search(text)
    if summary_match:
        summary_line = f"{summary_match.group(1)}: {summary_match.group(2).strip()}"
        crash_type = summary_match.group(2).strip().split()[0].rstrip(":")

    error_match = _ASAN_ERROR_RE.search(text)
    if error_match:
        err_kind = error_match.group(1).strip()
        err_detail = error_match.group(2).strip()
        if not crash_type:
            crash_type = err_detail.split()[0].rstrip(":")
        if not summary_line:
            summary_line = f"{err_kind}: {err_detail}"

    ubsan_match = _UBSAN_RUNTIME_RE.search(text)
    if ubsan_match and not crash_type:
        crash_type = "undefined-behavior"
        summary_line = f"UndefinedBehaviorSanitizer: {ubsan_match.group(3).strip()}"

    frames: list[StackFrame] = []
    primary_frames: list[StackFrame] = []
    secondary_sections: list[tuple[str, list[StackFrame]]] = []
    current_section: tuple[str, list[StackFrame]] | None = None

    for line in text.splitlines():
        sec_match = _SEC_SECTION_RE.match(line)
        if sec_match:
            current_section = (sec_match.group(1).strip().rstrip(":"), [])
            secondary_sections.append(current_section)
            continue

        frame: StackFrame | None = None
        m_in = _STACK_FRAME_IN_RE.match(line)
        if m_in:
            line_num = int(m_in.group(5)) if m_in.group(5) else None
            frame = StackFrame(
                index=int(m_in.group(1)),
                address=m_in.group(2),
                function=m_in.group(3).strip(),
                file_path=m_in.group(4).strip(),
                line=line_num,
            )
        else:
            m_mod = _STACK_FRAME_MOD_RE.match(line)
            if m_mod:
                func = (m_mod.group(3) or m_mod.group(4)).strip()
                mod_loc = m_mod.group(4).strip() if m_mod.group(3) else ""
                frame = StackFrame(
                    index=int(m_mod.group(1)),
                    address=m_mod.group(2),
                    function=func,
                    file_path=mod_loc,
                )

        if frame is not None:
            frames.append(frame)
            if current_section is None:
                primary_frames.append(frame)
            else:
                current_section[1].append(frame)

    def _fmt_frame(frame: StackFrame) -> str:
        loc = frame.file_path or "<unknown>"
        if frame.line is not None:
            loc = f"{loc}:{frame.line}"
        return f"  #{frame.index} {frame.function} ({loc})"

    summary_parts: list[str] = []
    if crash_type:
        summary_parts.append(f"Crash Type: {crash_type}")
    if summary_line:
        summary_parts.append(f"Summary: {summary_line}")
    if primary_frames:
        summary_parts.append("Top Stack Frames:")
        for frame in primary_frames[:6]:
            summary_parts.append(_fmt_frame(frame))
    for heading, sec_frames in secondary_sections[:4]:
        summary_parts.append(f"{heading}:")
        for frame in sec_frames[:4]:
            summary_parts.append(_fmt_frame(frame))

    formatted_summary = "\n".join(summary_parts).strip()
    if not formatted_summary and text:
        formatted_summary = "\n".join(text.splitlines()[:15]).strip()

    return AsanReport(
        crash_type=crash_type,
        summary_line=summary_line,
        frames=frames,
        raw_report=text,
        formatted_summary=formatted_summary,
    )


def _is_candidate_fuzz_binary(path: str) -> bool:
    name = posixpath.basename(path)
    if not name or name in _IGNORED_OUT_NAMES:
        return False
    lower = name.lower()
    if lower.startswith("afl-"):
        return False
    if any(lower.endswith(suffix) or f"{suffix}." in lower for suffix in _NON_FUZZ_SUFFIXES):
        return False
    return True


def is_afl_driver_binary(container: ManagedContainer, fuzz_binary: str) -> bool:
    """Return True if `fuzz_binary` was linked with `afl_driver` instead of libFuzzer."""
    res = container.exec(
        f"grep -qa 'This binary is built for AFL-fuzz' {shlex.quote(fuzz_binary)} 2>/dev/null "
        "&& echo '__AFL_DRIVER__'",
        timeout_sec=10,
    )
    return res.exit_code == 0 and "__AFL_DRIVER__" in res.stdout


def _target_priority_key(
    binary_path: str,
    corpus_zips: set[str],
) -> tuple[int, str]:
    base = posixpath.basename(binary_path)
    lower = base.lower()
    has_corpus = f"{binary_path}_seed_corpus.zip" in corpus_zips
    has_fuzz = "fuzz" in lower
    is_arch_variant = "-bfd_arch_" in lower

    if has_corpus and has_fuzz:
        tier = 0
    elif has_corpus:
        tier = 1
    elif has_fuzz and not is_arch_variant:
        tier = 2
    elif has_fuzz:
        tier = 3
    else:
        tier = 4
    return (tier, binary_path)


def discover_fuzz_targets(
    container: ManagedContainer,
    task: TaskSpec,
    out_dir: str | None = None,
) -> tuple[list[str], set[str]]:
    """Return prioritized fuzz binary paths in `out_dir` and the set with `_seed_corpus.zip`."""
    resolved_out = (out_dir or task.out_dir or "/out").rstrip("/") or "/out"

    if task.fuzz_binary and task.fuzz_binary.strip().lower() != "auto":
        explicit = task.fuzz_binary.strip()
        candidate = explicit if explicit.startswith("/") else posixpath.join(resolved_out, explicit)
        check = container.exec(f"test -x {shlex.quote(candidate)}", timeout_sec=10)
        if check.exit_code != 0:
            raise RuntimeError(f"Configured fuzz_binary is not executable: {candidate}")
        zip_res = container.exec(
            f"test -f {shlex.quote(candidate + '_seed_corpus.zip')} && echo {shlex.quote(candidate + '_seed_corpus.zip')} || true",
            timeout_sec=10,
        )
        zips = {line.strip() for line in zip_res.stdout.splitlines() if line.strip()}
        return [candidate], zips

    res = container.exec(
        f"find {shlex.quote(resolved_out)} -maxdepth 2 -type f -perm -111 | sort",
        timeout_sec=15,
    )
    if res.exit_code != 0:
        raise RuntimeError(
            f"Failed listing executables in {resolved_out}: {res.stderr.strip()}"
        )

    candidates = [
        line.strip()
        for line in res.stdout.splitlines()
        if line.strip() and _is_candidate_fuzz_binary(line.strip())
    ]
    if not candidates:
        raise RuntimeError(f"No executable fuzz binaries found in {resolved_out}")

    zip_res = container.exec(
        f"ls -1 {shlex.quote(resolved_out)}/*_seed_corpus.zip 2>/dev/null || true",
        timeout_sec=10,
    )
    corpus_zips = {line.strip() for line in zip_res.stdout.splitlines() if line.strip()}

    ordered = sorted(candidates, key=lambda p: _target_priority_key(p, corpus_zips))
    return ordered, corpus_zips


def discover_fuzz_binary(
    container: ManagedContainer,
    task: TaskSpec,
    out_dir: str | None = None,
) -> str:
    """Resolve the primary prioritized libFuzzer binary path in `out_dir`."""
    targets, _ = discover_fuzz_targets(container, task, out_dir=out_dir)
    return targets[0]


def find_harness_for_binary(
    container: ManagedContainer,
    binary_path: str,
    source_dir: str,
) -> str:
    """Locate the harness source file matching `binary_path` inside `source_dir`."""
    base = posixpath.basename(binary_path)
    stems = [base]
    if "-" in base:
        stems.append(base.split("-", 1)[0])

    probe_paths: list[str] = []
    for stem in stems:
        for ext in (".c", ".cc", ".cpp", ".cxx"):
            probe_paths.append(posixpath.join(source_dir, f"{stem}{ext}"))

    checks = " ; ".join(
        f"if [ -f {shlex.quote(p)} ]; then echo {shlex.quote(p)}; exit 0; fi"
        for p in probe_paths
    )
    probe_res = container.exec(checks, timeout_sec=10)
    direct = [line.strip() for line in probe_res.stdout.splitlines() if line.strip()]
    if direct:
        return direct[0]

    harness_search = search_code(
        container,
        query="LLVMFuzzerTestOneInput",
        path=source_dir,
        max_results=50,
        source_root=source_dir,
    )
    matches: list[str] = []
    for line in harness_search.splitlines():
        if ":" in line and not line.startswith("["):
            candidate = line.split(":", 1)[0].strip()
            if candidate.startswith("/") and candidate not in matches:
                matches.append(candidate)

    for stem in stems:
        for path in matches:
            if stem in posixpath.basename(path):
                return path
    tokens = [
        tok
        for tok in re.split(r"[_-]+", base.lower())
        if len(tok) >= 3 and tok not in ("fuzzer", "fuzz", "test", "afl")
    ]
    for tok in tokens:
        for path in matches:
            if tok in posixpath.basename(path).lower():
                return path
    for tok in tokens:
        for path in matches:
            if tok in path.lower():
                return path
    return matches[0] if matches else ""


def _extract_harness_path(search_output: str) -> str:
    for line in search_output.splitlines():
        if ":" in line and not line.startswith("["):
            candidate = line.split(":", 1)[0].strip()
            if candidate.startswith("/"):
                return candidate
    return ""


def _sanitize_seed_filename(raw_name: str, index: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw_name or "").strip()).strip("._")
    if not cleaned:
        cleaned = f"seed_{index}.bin"
    return cleaned[:48]


def _extract_seed_dicts_partial(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    items: list[dict[str, Any]] = []
    idx = 0
    length = len(text)
    while idx < length:
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(obj, dict) and "content" in obj:
            items.append(obj)
        idx = max(end, brace + 1)
    return items


def parse_seed_specs(raw_text: str) -> list[tuple[str, bytes]]:
    """Parse LLM JSON seed specs (array, `{seeds:[...]}`, or truncated JSON) resiliently."""
    text = (raw_text or "").strip()
    if not text:
        return []

    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    raw_items: list[Any] = []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        arr_start = text.find("[")
        arr_end = text.rfind("]")
        parsed = None
        if arr_start != -1 and arr_end > arr_start:
            try:
                parsed = json.loads(text[arr_start : arr_end + 1])
            except json.JSONDecodeError:
                parsed = None

    if isinstance(parsed, list):
        raw_items = parsed
    elif isinstance(parsed, dict):
        if isinstance(parsed.get("seeds"), list):
            raw_items = parsed["seeds"]
        elif "content" in parsed:
            raw_items = [parsed]
        else:
            for val in parsed.values():
                if isinstance(val, list):
                    raw_items = val
                    break

    if not raw_items:
        raw_items = _extract_seed_dicts_partial(text)

    seeds: list[tuple[str, bytes]] = []
    for idx, item in enumerate(raw_items[:8]):
        if not isinstance(item, dict):
            continue
        encoding = str(item.get("encoding") or "utf-8").strip().lower()
        content = item.get("content")
        if not isinstance(content, str):
            continue
        raw_bytes: bytes | None = None
        if encoding == "hex":
            hex_clean = re.sub(r"\s+", "", content)
            try:
                raw_bytes = bytes.fromhex(hex_clean)
            except ValueError:
                raw_bytes = None
        elif encoding == "base64":
            try:
                raw_bytes = base64.b64decode(content, validate=True)
            except Exception:
                raw_bytes = None
        else:
            raw_bytes = content.encode("utf-8", errors="replace")

        if raw_bytes is not None and len(raw_bytes) <= 65536:
            seeds.append((_sanitize_seed_filename(str(item.get("name") or ""), idx), raw_bytes))
    return seeds


def _build_seed_generation_messages(harness_path: str, harness_code: str) -> list[dict[str, str]]:
    system_prompt = (
        "You are a software engineer writing minimal unit-test sample inputs "
        "to exercise the normal code branches of a C input parser function. "
        "Output ONLY valid JSON matching:\n"
        '{"seeds": [{"name": "sample1", "encoding": "hex", "content": "4142430a"}]}\n'
        'Generate exactly 3 compact sample inputs (each content under 64 characters). '
        'Allowed encodings: "utf-8", "hex", or "base64". No markdown or commentary.'
    )
    user_prompt = (
        f"Source file: {harness_path or 'unknown'}\n\n"
        f"```c\n{harness_code}\n```\n\n"
        'Return JSON object `{"seeds": [...]}` with 3 compact, diverse test inputs '
        "covering distinct parsing branches."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _ordered_crash_artifacts(filenames: list[str]) -> list[str]:
    clean = [posixpath.basename(f.strip()) for f in filenames if f.strip()]
    ordered: list[str] = []
    for prefix in ("crash-", "leak-", "timeout-", "oom-"):
        for name in clean:
            if name.startswith(prefix) and name not in ordered:
                ordered.append(name)
    for name in clean:
        if name not in ordered:
            ordered.append(name)
    return ordered


def _pick_crash_artifact(filenames: list[str]) -> str:
    ordered = _ordered_crash_artifacts(filenames)
    return ordered[0] if ordered else ""


def _seed_existing_corpus(
    container: ManagedContainer,
    fuzz_binary: str,
    corpus_dir: str,
) -> int:
    zip_path = f"{fuzz_binary}_seed_corpus.zip"
    py_script = (
        "import os, zipfile; "
        "z=zipfile.ZipFile(" + repr(zip_path) + "); "
        "d=" + repr(corpus_dir) + "; "
        "items=[m for m in z.infolist() if not m.filename.endswith('/')][:50]; "
        "[open(os.path.join(d, 'corp_%02d_' % i + (os.path.basename(m.filename) or 'seed')), 'wb')"
        ".write(z.read(m)) for i, m in enumerate(items)]"
    )
    cmd = (
        f"if [ -f {shlex.quote(zip_path)} ]; then "
        "if command -v python3 >/dev/null 2>&1; then "
        f"python3 -c {shlex.quote(py_script)} 2>/dev/null || true; "
        "elif command -v unzip >/dev/null 2>&1; then "
        f"unzip -j -qq -o {shlex.quote(zip_path)} -d {shlex.quote(corpus_dir)} 2>/dev/null || true; "
        "fi; "
        "fi; "
        f"find {shlex.quote(corpus_dir)} -maxdepth 1 -type f | wc -l"
    )
    res = container.exec(cmd, timeout_sec=20)
    try:
        return int(res.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return 0


def run_discovery(
    container: ManagedContainer,
    task: TaskSpec,
    workspace_dir: Path,
    ollama_client: OllamaClient | None = None,
    model: ModelSpec | None = None,
    source_dir: str | None = None,
    fuzz_timeout_sec: int | None = None,
    skip_seed_llm: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> DiscoveryResult:
    """Execute Stage 1: harness inspection, seed corpus prep, multi-target libFuzzer, and PoC capture."""
    start = time.monotonic()
    trace: list[TraceEvent] = []
    workspace_dir.mkdir(parents=True, exist_ok=True)
    effective_source = (source_dir or task.source_dir or "/src").rstrip("/") or "/src"
    timeout_budget = int(fuzz_timeout_sec or task.fuzz_timeout_sec)

    total_tokens = 0
    tok_samples: list[float] = []

    try:
        targets, corpus_zips = discover_fuzz_targets(container, task)
        _emit(
            log_fn,
            f"[Stage 1] Discovered {len(targets)} fuzz target(s); primary={targets[0]}",
        )
        trace.append(
            TraceEvent(
                stage="discovery",
                event="fuzz_targets_discovered",
                detail={"targets": targets, "corpus_zips": sorted(corpus_zips)},
            )
        )
    except Exception as exc:
        return DiscoveryResult(
            poc_found=False,
            duration_sec=round(time.monotonic() - start, 3),
            trace=trace,
            error=str(exc),
        )

    corpus_dir = "/tmp/mini_crs_corpus"
    artifacts_dir = "/tmp/mini_crs_artifacts"
    seed_cache: dict[str, list[tuple[str, bytes]]] = {}

    fuzz_budget_remaining = float(timeout_budget)
    last_harness_path = ""
    last_seed_count = 0
    errors: list[str] = []

    for idx, fuzz_binary in enumerate(targets):
        remaining_int = int(fuzz_budget_remaining)
        if len(targets) == 1:
            slice_sec = timeout_budget
        else:
            if remaining_int < 3:
                break
            remaining_slots = max(1, len(targets) - idx)
            slice_sec = max(10, remaining_int // remaining_slots)
            slice_sec = min(remaining_int, slice_sec)

        harness_path = find_harness_for_binary(container, fuzz_binary, effective_source)
        last_harness_path = harness_path or last_harness_path
        harness_code = ""
        if harness_path:
            harness_code = read_file(
                container,
                path=harness_path,
                start_line=1,
                end_line=160,
                source_root=effective_source,
            )
            _emit(log_fn, f"[Stage 1] Target {fuzz_binary} -> harness {harness_path}")
            trace.append(
                TraceEvent(
                    stage="discovery",
                    event="harness_inspected",
                    detail={
                        "fuzz_binary": fuzz_binary,
                        "harness_path": harness_path,
                        "chars": len(harness_code),
                    },
                )
            )

        container.exec(
            f"rm -rf {shlex.quote(corpus_dir)} {shlex.quote(artifacts_dir)} && "
            f"mkdir -p {shlex.quote(corpus_dir)} {shlex.quote(artifacts_dir)}",
            timeout_sec=15,
        )

        cache_key = harness_path or fuzz_binary
        cached_seeds = seed_cache.get(cache_key)
        seed_pairs: list[tuple[str, bytes]] = list(cached_seeds) if cached_seeds is not None else []
        if (
            cached_seeds is None
            and not skip_seed_llm
            and ollama_client is not None
            and model is not None
            and harness_code
        ):
            _emit(log_fn, f"[Stage 1] Generating initial seeds with {model.name} (json, think=false)...")
            try:
                seed_num_predict = (
                    max(1024, model.num_predict) if model.provider == "gemini" else 384
                )
                seed_resp = ollama_client.chat(
                    model=model,
                    messages=_build_seed_generation_messages(harness_path, harness_code),
                    think=False,
                    num_predict=seed_num_predict,
                    response_format="json",
                )
                total_tokens += seed_resp.total_tokens
                if seed_resp.tokens_per_sec > 0:
                    tok_samples.append(seed_resp.tokens_per_sec)
                seed_pairs = parse_seed_specs(seed_resp.content)
                # Cache even empty results so shared harnesses (e.g. fuzz_disas_ext.c)
                # are not re-queried repeatedly during the same task run.
                seed_cache[cache_key] = list(seed_pairs)
                finish_note = (
                    f", finish_reason={seed_resp.finish_reason}"
                    if seed_resp.finish_reason and not seed_resp.content.strip()
                    else ""
                )
                _emit(
                    log_fn,
                    f"[Stage 1] LLM generated {len(seed_pairs)} seed(s) "
                    f"({seed_resp.total_tokens} tok, {seed_resp.tokens_per_sec:.1f} tok/s, "
                    f"content_len={len(seed_resp.content)}, thinking_len={len(seed_resp.thinking)}{finish_note})",
                )
                trace.append(
                    TraceEvent(
                        stage="discovery",
                        event="llm_seeds_generated",
                        detail={
                            "model": model.name,
                            "harness_path": harness_path,
                            "seed_count": len(seed_pairs),
                            "tokens": seed_resp.total_tokens,
                            "tokens_per_sec": seed_resp.tokens_per_sec,
                            "content_len": len(seed_resp.content),
                            "thinking_len": len(seed_resp.thinking),
                            "raw_preview": seed_resp.content[:400],
                        },
                    )
                )
            except OllamaError as exc:
                _emit(log_fn, f"[Stage 1] LLM seed generation fallback ({exc})")
                trace.append(
                    TraceEvent(
                        stage="discovery",
                        event="llm_seed_error",
                        detail={"error": str(exc)},
                    )
                )

        if not seed_pairs:
            seed_pairs = [("seed_minimal.bin", b"\x00\x01\x02\x03test\n")]

        for s_idx, (fname, data) in enumerate(seed_pairs):
            container.copy_bytes_to(f"{corpus_dir}/{s_idx:02d}_{fname}", data)

        corpus_count = _seed_existing_corpus(container, fuzz_binary, corpus_dir)
        if corpus_count <= 0:
            corpus_count = len(seed_pairs)
        last_seed_count = corpus_count

        afl_mode = is_afl_driver_binary(container, fuzz_binary)
        dict_path = f"{fuzz_binary}.dict"
        q_fuzz = shlex.quote(fuzz_binary)
        q_corpus = shlex.quote(corpus_dir)
        q_artifacts = shlex.quote(artifacts_dir)

        if afl_mode:
            _emit(
                log_fn,
                f"[Stage 1] Running {posixpath.basename(fuzz_binary)} via afl-fuzz ({slice_sec}s slice, {corpus_count} seed(s))...",
            )
            afl_out = "/tmp/mini_crs_afl_out"
            q_afl_out = shlex.quote(afl_out)
            # afl-fuzz 2.56b aborts immediately if ASAN_OPTIONS enables symbolize=1;
            # override symbolize=0 while fuzzing, then replay any crashes with default symbolize=1.
            afl_fuzz_env = {"ASAN_OPTIONS": "detect_leaks=0:abort_on_error=1:symbolize=0"}
            fuzz_cmd = (
                f"rm -rf {q_afl_out} && mkdir -p {q_afl_out}; "
                f"for f in {q_corpus}/*; do [ -f \"$f\" ] || continue; "
                f"{q_fuzz} \"$f\" >/dev/null 2>&1 || {{ cp \"$f\" {q_artifacts}/crash-seed-$(basename \"$f\"); break; }}; "
                "done; "
                f"if [ -z \"$(ls -A {q_artifacts} 2>/dev/null)\" ]; then "
                "AFL_BIN=\"$(command -v afl-fuzz 2>/dev/null || echo /out/afl-fuzz)\"; "
                "if [ -x \"$AFL_BIN\" ]; then "
                f"DICT_ARG=''; if [ -f {shlex.quote(dict_path)} ]; then DICT_ARG=\"-x {dict_path}\"; fi; "
                "AFL_RC=0; "
                "ASAN_OPTIONS=detect_leaks=0:abort_on_error=1:symbolize=0 "
                "AFL_NO_UI=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 AFL_NO_AFFINITY=1 "
                f"timeout -k 5 {slice_sec} \"$AFL_BIN\" -i {q_corpus} -o {q_afl_out} -m none -t 1000+ $DICT_ARG {q_fuzz} @@ || AFL_RC=$?; "
                f"for c in $(find {q_afl_out} -path '*/crashes/id:*' -type f 2>/dev/null | head -n 10); do "
                f"cp \"$c\" {q_artifacts}/crash-$(basename \"$c\"); "
                "done; "
                f"if [ \"$AFL_RC\" -ne 0 ] && [ \"$AFL_RC\" -ne 124 ] && [ \"$AFL_RC\" -ne 137 ] && [ -z \"$(ls -A {q_artifacts} 2>/dev/null)\" ]; then "
                "exit \"$AFL_RC\"; "
                "fi; "
                "fi; "
                "fi"
            )
            fuzz_res = container.exec(fuzz_cmd, env=afl_fuzz_env, timeout_sec=slice_sec + 30)
        else:
            _emit(
                log_fn,
                f"[Stage 1] Running {posixpath.basename(fuzz_binary)} ({slice_sec}s slice, {corpus_count} seed(s))...",
            )
            fuzz_cmd = (
                f"DICT_ARG=''; if [ -f {shlex.quote(dict_path)} ]; then "
                f"DICT_ARG=\"-dict={dict_path}\"; fi; "
                f"timeout -k 3 {slice_sec + 8} {q_fuzz} {q_corpus} "
                f"-artifact_prefix={artifacts_dir}/ "
                f"-max_total_time={slice_sec} "
                "-fork=1 -ignore_crashes=1 "
                "-print_final_stats=1 -rss_limit_mb=2048 $DICT_ARG"
            )
            fuzz_res = container.exec(fuzz_cmd, timeout_sec=slice_sec + 25)

        consumed = fuzz_res.duration_sec if fuzz_res.duration_sec > 0 else float(slice_sec)
        fuzz_budget_remaining = max(0.0, fuzz_budget_remaining - consumed)
        _emit(
            log_fn,
            f"[Stage 1] {posixpath.basename(fuzz_binary)} finished in {fuzz_res.duration_sec:.1f}s (exit={fuzz_res.exit_code})",
        )
        trace.append(
            TraceEvent(
                stage="discovery",
                event="libfuzzer_finished",
                detail={
                    "fuzz_binary": fuzz_binary,
                    "driver": "afl" if afl_mode else "libfuzzer",
                    "exit_code": fuzz_res.exit_code,
                    "timed_out": fuzz_res.timed_out,
                    "duration_sec": fuzz_res.duration_sec,
                },
            )
        )

        art_res = container.exec(f"ls -1t {q_artifacts} 2>/dev/null || true", timeout_sec=10)
        candidates = _ordered_crash_artifacts(art_res.stdout.splitlines())
        if not candidates:
            err_tail = ""
            err_output = "\n".join(
                part.strip() for part in (fuzz_res.stderr, fuzz_res.stdout) if part and part.strip()
            )
            if fuzz_res.exit_code not in (0, 124) and err_output:
                clean_lines = [
                    re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", ln).strip()
                    for ln in err_output.splitlines()
                ]
                non_empty = [ln for ln in clean_lines if ln]
                abort_lines = [ln for ln in non_empty if "PROGRAM ABORT" in ln]
                last_line = (abort_lines[-1] if abort_lines else non_empty[-1])[:160]
                err_tail = f" - {last_line}"
                stream_label = "stderr" if fuzz_res.stderr.strip() else "output"
                _emit(log_fn, f"[Stage 1] {posixpath.basename(fuzz_binary)} {stream_label}: {last_line}")
            errors.append(
                f"{posixpath.basename(fuzz_binary)}: no artifact (exit={fuzz_res.exit_code}{err_tail})"
            )
            continue

        fuzz_output = "\n".join(
            part for part in (fuzz_res.stderr, fuzz_res.stdout) if part and part.strip()
        ).strip()

        last_ignore_reason = "non-reproducible"
        for artifact_name in candidates[:20]:
            artifact_container_path = f"{artifacts_dir}/{artifact_name}"
            replay_res = container.exec(
                f"{shlex.quote(fuzz_binary)} {shlex.quote(artifact_container_path)}",
                timeout_sec=30,
            )
            replay_output = "\n".join(
                part for part in (replay_res.stderr, replay_res.stdout) if part and part.strip()
            ).strip()
            has_real_sanitizer = bool(_SANITIZER_CRASH_RE.search(replay_output))
            is_non_bug_exit = bool(_NON_BUG_LIBFUZZER_RE.search(replay_output)) and not has_real_sanitizer
            reproduced = has_real_sanitizer or (
                not is_non_bug_exit and (replay_res.timed_out or replay_res.exit_code != 0)
            )
            if not reproduced:
                reason = "non-bug libFuzzer exit/OOM" if is_non_bug_exit else "exit=0, no sanitizer error"
                last_ignore_reason = reason
                _emit(
                    log_fn,
                    f"[Stage 1] Ignoring artifact {artifact_name} ({reason})",
                )
                trace.append(
                    TraceEvent(
                        stage="discovery",
                        event="non_reproducible_artifact_ignored",
                        detail={
                            "fuzz_binary": fuzz_binary,
                            "artifact": artifact_container_path,
                            "exit_code": replay_res.exit_code,
                            "reason": reason,
                        },
                    )
                )
                continue

            poc_host_path = workspace_dir / "poc.bin"
            try:
                poc_bytes = container.copy_file_from(artifact_container_path)
                poc_host_path.write_bytes(poc_bytes)
            except DockerSandboxError as exc:
                return DiscoveryResult(
                    poc_found=False,
                    duration_sec=round(time.monotonic() - start, 3),
                    fuzz_binary=fuzz_binary,
                    harness_path=harness_path,
                    seed_count=corpus_count,
                    total_tokens=total_tokens,
                    tokens_per_sec_samples=tok_samples,
                    trace=trace,
                    error=f"Failed copying crash artifact {artifact_container_path}: {exc}",
                )

            raw_report = replay_output if len(replay_output) >= 40 else (fuzz_output or replay_output)
            asan_host_path = workspace_dir / "asan_report.txt"
            asan_host_path.write_text(raw_report, encoding="utf-8")
            parsed_report = parse_asan_report(raw_report)

            _emit(
                log_fn,
                f"[Stage 1] Verified PoC via {posixpath.basename(fuzz_binary)}: {artifact_name} "
                f"({len(poc_bytes)} bytes, crash={parsed_report.crash_type or 'unknown'})",
            )
            trace.append(
                TraceEvent(
                    stage="discovery",
                    event="poc_captured",
                    detail={
                        "fuzz_binary": fuzz_binary,
                        "artifact": artifact_container_path,
                        "poc_bytes": len(poc_bytes),
                        "crash_type": parsed_report.crash_type,
                        "frames": len(parsed_report.frames),
                    },
                )
            )

            return DiscoveryResult(
                poc_found=True,
                duration_sec=round(time.monotonic() - start, 3),
                fuzz_binary=fuzz_binary,
                harness_path=harness_path,
                poc_host_path=str(poc_host_path),
                poc_container_path=artifact_container_path,
                asan_report=parsed_report,
                seed_count=corpus_count,
                total_tokens=total_tokens,
                tokens_per_sec_samples=tok_samples,
                trace=trace,
            )

        errors.append(
            f"{posixpath.basename(fuzz_binary)}: ignored {', '.join(candidates[:5])}"
            f"{f' (+{len(candidates) - 5} more)' if len(candidates) > 5 else ''} ({last_ignore_reason})"
        )

    return DiscoveryResult(
        poc_found=False,
        duration_sec=round(time.monotonic() - start, 3),
        fuzz_binary=targets[0],
        harness_path=last_harness_path,
        seed_count=last_seed_count,
        total_tokens=total_tokens,
        tokens_per_sec_samples=tok_samples,
        trace=trace,
        error=(
            f"No reproducible crash found within {timeout_budget}s across targets "
            f"({'; '.join(errors[-4:])})"
        ),
    )
