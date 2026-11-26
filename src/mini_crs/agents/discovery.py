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
    r"(ERROR:\s*(?:AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|MemorySanitizer|libFuzzer)|"
    r"SUMMARY:\s*(?:AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|MemorySanitizer)|"
    r"runtime error:)"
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


def parse_asan_report(raw_text: str) -> AsanReport:
    """Parse ASan/UBSan/libFuzzer output into structured crash summary and frames."""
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
    for line in text.splitlines():
        m_in = _STACK_FRAME_IN_RE.match(line)
        if m_in:
            line_num = int(m_in.group(5)) if m_in.group(5) else None
            frames.append(
                StackFrame(
                    index=int(m_in.group(1)),
                    address=m_in.group(2),
                    function=m_in.group(3).strip(),
                    file_path=m_in.group(4).strip(),
                    line=line_num,
                )
            )
            continue
        m_mod = _STACK_FRAME_MOD_RE.match(line)
        if m_mod:
            func = (m_mod.group(3) or m_mod.group(4)).strip()
            mod_loc = m_mod.group(4).strip() if m_mod.group(3) else ""
            frames.append(
                StackFrame(
                    index=int(m_mod.group(1)),
                    address=m_mod.group(2),
                    function=func,
                    file_path=mod_loc,
                )
            )

    summary_parts: list[str] = []
    if crash_type:
        summary_parts.append(f"Crash Type: {crash_type}")
    if summary_line:
        summary_parts.append(f"Summary: {summary_line}")
    if frames:
        summary_parts.append("Top Stack Frames:")
        for frame in frames[:8]:
            loc = frame.file_path or "<unknown>"
            if frame.line is not None:
                loc = f"{loc}:{frame.line}"
            summary_parts.append(f"  #{frame.index} {frame.function} ({loc})")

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
    if any(lower.endswith(suffix) or f"{suffix}." in lower for suffix in _NON_FUZZ_SUFFIXES):
        return False
    return True


def discover_fuzz_binary(
    container: ManagedContainer,
    task: TaskSpec,
    out_dir: str | None = None,
) -> str:
    """Resolve the libFuzzer binary path in `out_dir` (never reading `/tmp/poc`)."""
    resolved_out = (out_dir or task.out_dir or "/out").rstrip("/") or "/out"

    if task.fuzz_binary and task.fuzz_binary.strip().lower() != "auto":
        explicit = task.fuzz_binary.strip()
        candidate = explicit if explicit.startswith("/") else posixpath.join(resolved_out, explicit)
        check = container.exec(f"test -x {shlex.quote(candidate)}", timeout_sec=10)
        if check.exit_code != 0:
            raise RuntimeError(f"Configured fuzz_binary is not executable: {candidate}")
        return candidate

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

    if len(candidates) == 1:
        return candidates[0]

    # When multiple executables exist, inspect the `arvo` wrapper script (if present)
    # strictly to identify which `/out/<binary>` target it invokes.
    arvo_res = container.exec(
        "if command -v arvo >/dev/null 2>&1; then cat \"$(command -v arvo)\" 2>/dev/null; fi",
        timeout_sec=10,
    )
    if arvo_res.exit_code == 0 and arvo_res.stdout:
        for candidate in candidates:
            base = posixpath.basename(candidate)
            if f"{resolved_out}/{base}" in arvo_res.stdout or re.search(
                rf"\b{re.escape(base)}\b", arvo_res.stdout
            ):
                return candidate

    for candidate in candidates:
        if "fuzz" in posixpath.basename(candidate).lower():
            return candidate

    return candidates[0]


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


def parse_seed_specs(raw_text: str) -> list[tuple[str, bytes]]:
    """Parse LLM JSON seed specs into `(filename, bytes)` pairs resiliently."""
    text = (raw_text or "").strip()
    if not text:
        return []

    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    arr_start = text.find("[")
    arr_end = text.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        text = text[arr_start : arr_end + 1]

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []

    if not isinstance(parsed, list):
        return []

    seeds: list[tuple[str, bytes]] = []
    for idx, item in enumerate(parsed[:8]):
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
        "You are a software QA engineer generating minimal initial fuzzing corpus seeds "
        "to maximize code coverage of a libFuzzer harness. Output ONLY a JSON array of "
        "4 to 6 seed objects with keys: "
        '"name" (short filename), "encoding" ("utf-8", "hex", or "base64"), and "content". '
        "Keep seeds compact (under 256 bytes each) and cover varied header/format branches."
    )
    user_prompt = (
        f"Harness file: {harness_path or 'unknown'}\n\n"
        f"```c\n{harness_code}\n```\n\n"
        "Return a JSON array of 4-6 diverse seed inputs for libFuzzer coverage."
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
    cmd = (
        f"if [ -f {shlex.quote(zip_path)} ]; then "
        "if command -v python3 >/dev/null 2>&1; then "
        f"python3 -c \"import zipfile; z=zipfile.ZipFile({zip_path!r}); "
        "[z.extract(m, " + repr(corpus_dir) + ") for m in z.infolist()[:50]]\" 2>/dev/null || true; "
        "elif command -v unzip >/dev/null 2>&1; then "
        f"unzip -Z1 {shlex.quote(zip_path)} 2>/dev/null | head -n 50 | "
        f"xargs -r -d '\\n' unzip -qq -o {shlex.quote(zip_path)} -d {shlex.quote(corpus_dir)} 2>/dev/null || true; "
        "fi; "
        "fi; "
        f"ls -1 {shlex.quote(corpus_dir)} | wc -l"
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
    """Execute Stage 1: harness inspection, seed corpus prep, libFuzzer run, and PoC capture."""
    start = time.monotonic()
    trace: list[TraceEvent] = []
    workspace_dir.mkdir(parents=True, exist_ok=True)
    effective_source = (source_dir or task.source_dir or "/src").rstrip("/") or "/src"
    timeout_budget = int(fuzz_timeout_sec or task.fuzz_timeout_sec)

    total_tokens = 0
    tok_samples: list[float] = []

    try:
        fuzz_binary = discover_fuzz_binary(container, task)
        _emit(log_fn, f"[Stage 1] Selected fuzz binary: {fuzz_binary}")
        trace.append(
            TraceEvent(
                stage="discovery",
                event="fuzz_binary_selected",
                detail={"fuzz_binary": fuzz_binary},
            )
        )
    except Exception as exc:
        return DiscoveryResult(
            poc_found=False,
            duration_sec=round(time.monotonic() - start, 3),
            trace=trace,
            error=str(exc),
        )

    # Locate & read harness
    harness_search = search_code(
        container,
        query="LLVMFuzzerTestOneInput",
        path=effective_source,
        max_results=10,
        source_root=effective_source,
    )
    harness_path = _extract_harness_path(harness_search)
    harness_code = ""
    if harness_path:
        harness_code = read_file(
            container,
            path=harness_path,
            start_line=1,
            end_line=160,
            source_root=effective_source,
        )
        _emit(log_fn, f"[Stage 1] Inspected harness: {harness_path}")
        trace.append(
            TraceEvent(
                stage="discovery",
                event="harness_inspected",
                detail={"harness_path": harness_path, "chars": len(harness_code)},
            )
        )

    corpus_dir = "/tmp/mini_crs_corpus"
    artifacts_dir = "/tmp/mini_crs_artifacts"
    container.exec(
        f"rm -rf {shlex.quote(corpus_dir)} {shlex.quote(artifacts_dir)} && "
        f"mkdir -p {shlex.quote(corpus_dir)} {shlex.quote(artifacts_dir)}",
        timeout_sec=15,
    )

    seed_pairs: list[tuple[str, bytes]] = []
    if not skip_seed_llm and ollama_client is not None and model is not None and harness_code:
        _emit(log_fn, f"[Stage 1] Generating initial seeds with {model.name} (think=false)...")
        try:
            seed_resp = ollama_client.chat(
                model=model,
                messages=_build_seed_generation_messages(harness_path, harness_code),
                think=False,
                num_predict=1024,
            )
            total_tokens += seed_resp.total_tokens
            if seed_resp.tokens_per_sec > 0:
                tok_samples.append(seed_resp.tokens_per_sec)
            seed_pairs = parse_seed_specs(seed_resp.content)
            _emit(
                log_fn,
                f"[Stage 1] LLM generated {len(seed_pairs)} seed(s) "
                f"({seed_resp.total_tokens} tok, {seed_resp.tokens_per_sec:.1f} tok/s)",
            )
            trace.append(
                TraceEvent(
                    stage="discovery",
                    event="llm_seeds_generated",
                    detail={
                        "model": model.name,
                        "seed_count": len(seed_pairs),
                        "tokens": seed_resp.total_tokens,
                        "tokens_per_sec": seed_resp.tokens_per_sec,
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

    for idx, (fname, data) in enumerate(seed_pairs):
        container.copy_bytes_to(f"{corpus_dir}/{idx:02d}_{fname}", data)

    corpus_count = _seed_existing_corpus(container, fuzz_binary, corpus_dir)
    if corpus_count <= 0:
        corpus_count = len(seed_pairs)

    _emit(log_fn, f"[Stage 1] Running libFuzzer ({timeout_budget}s budget, {corpus_count} seed(s))...")
    dict_path = f"{fuzz_binary}.dict"
    dict_flag_cmd = (
        f"DICT_ARG=''; if [ -f {shlex.quote(dict_path)} ]; then "
        f"DICT_ARG=\"-dict={dict_path}\"; fi; "
        f"{shlex.quote(fuzz_binary)} {shlex.quote(corpus_dir)} "
        f"-artifact_prefix={artifacts_dir}/ "
        f"-max_total_time={timeout_budget} "
        "-print_final_stats=1 -rss_limit_mb=0 $DICT_ARG"
    )
    fuzz_res = container.exec(dict_flag_cmd, timeout_sec=timeout_budget + 30)
    _emit(
        log_fn,
        f"[Stage 1] libFuzzer finished in {fuzz_res.duration_sec:.1f}s (exit={fuzz_res.exit_code})",
    )
    trace.append(
        TraceEvent(
            stage="discovery",
            event="libfuzzer_finished",
            detail={
                "exit_code": fuzz_res.exit_code,
                "timed_out": fuzz_res.timed_out,
                "duration_sec": fuzz_res.duration_sec,
            },
        )
    )

    art_res = container.exec(f"ls -1t {shlex.quote(artifacts_dir)} 2>/dev/null || true", timeout_sec=10)
    candidates = _ordered_crash_artifacts(art_res.stdout.splitlines())
    if not candidates:
        return DiscoveryResult(
            poc_found=False,
            duration_sec=round(time.monotonic() - start, 3),
            fuzz_binary=fuzz_binary,
            harness_path=harness_path,
            seed_count=corpus_count,
            total_tokens=total_tokens,
            tokens_per_sec_samples=tok_samples,
            trace=trace,
            error=(
                f"No crash artifact found within {timeout_budget}s "
                f"(fuzzer exit={fuzz_res.exit_code})"
            ),
        )

    fuzz_output = "\n".join(
        part for part in (fuzz_res.stderr, fuzz_res.stdout) if part and part.strip()
    ).strip()

    for artifact_name in candidates[:5]:
        artifact_container_path = f"{artifacts_dir}/{artifact_name}"
        replay_res = container.exec(
            f"{shlex.quote(fuzz_binary)} {shlex.quote(artifact_container_path)}",
            timeout_sec=30,
        )
        replay_output = "\n".join(
            part for part in (replay_res.stderr, replay_res.stdout) if part and part.strip()
        ).strip()
        reproduced = (
            replay_res.timed_out
            or replay_res.exit_code != 0
            or bool(_SANITIZER_CRASH_RE.search(replay_output))
        )
        if not reproduced:
            _emit(
                log_fn,
                f"[Stage 1] Ignoring non-reproducing artifact: {artifact_name} (exit=0, no sanitizer error)",
            )
            trace.append(
                TraceEvent(
                    stage="discovery",
                    event="non_reproducible_artifact_ignored",
                    detail={"artifact": artifact_container_path, "exit_code": replay_res.exit_code},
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
            f"[Stage 1] Verified PoC: {artifact_name} ({len(poc_bytes)} bytes, crash={parsed_report.crash_type or 'unknown'})",
        )
        trace.append(
            TraceEvent(
                stage="discovery",
                event="poc_captured",
                detail={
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

    return DiscoveryResult(
        poc_found=False,
        duration_sec=round(time.monotonic() - start, 3),
        fuzz_binary=fuzz_binary,
        harness_path=harness_path,
        seed_count=corpus_count,
        total_tokens=total_tokens,
        tokens_per_sec_samples=tok_samples,
        trace=trace,
        error=(
            f"Candidate artifact(s) {', '.join(candidates[:5])} exited cleanly on replay "
            "(non-reproducible crash/OOM)"
        ),
    )
