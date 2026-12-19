"""Stage 3 Verifier: clean repo reset, patch application, rebuild, PoC replay, and regression tests."""

from __future__ import annotations

import posixpath
import re
import shlex
import time
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from mini_crs.agents.discovery import TraceEvent, is_afl_driver_binary
from mini_crs.config import TaskSpec
from mini_crs.sandbox import DockerSandboxError, ManagedContainer

_SANITIZER_CRASH_RE = re.compile(
    r"(ERROR:\s*(?:AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|MemorySanitizer|libFuzzer)|"
    r"SUMMARY:\s*(?:AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer|MemorySanitizer)|"
    r"runtime error:)"
)


class VerificationResult(BaseModel):
    """Outcome of Stage 3 verification for a generated patch."""

    patch_applied: bool = False
    build_succeeded: bool = False
    poc_mitigated: bool = False
    tests_passed: bool = False
    duration_sec: float = 0.0
    failure_stage: str = ""
    feedback: str = ""
    test_mode: str = ""
    trace: list[TraceEvent] = Field(default_factory=list)


def _tail(text: str, max_chars: int = 4000) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return "... [truncated]\n" + cleaned[-max_chars:]


def find_git_repos(container: ManagedContainer, source_dir: str = "/src") -> list[str]:
    """Locate git working trees under `source_dir` up to depth 2."""
    safe_root = (source_dir or "/src").rstrip("/") or "/src"
    res = container.exec(
        f"find {shlex.quote(safe_root)} -maxdepth 3 -name .git -type d 2>/dev/null | sort",
        timeout_sec=15,
    )
    repos: list[str] = []
    for line in res.stdout.splitlines():
        stripped = line.strip()
        if stripped:
            repos.append(posixpath.dirname(stripped))
    return repos


def reset_source_trees(container: ManagedContainer, repos: list[str]) -> None:
    """Restore all tracked files and clean untracked files in git repositories."""
    for repo in repos:
        q_repo = shlex.quote(repo)
        container.exec(
            f"git -C {q_repo} checkout -- . && git -C {q_repo} clean -fd",
            timeout_sec=20,
        )


def _strip_patch_prefix(patch_diff: str, prefix: str) -> str:
    norm = prefix.strip("/")
    if not norm:
        return patch_diff
    lines: list[str] = []
    for line in patch_diff.splitlines():
        if line.startswith("--- ") or line.startswith("+++ "):
            tag = line[:4]
            rest = line[4:].strip()
            for candidate in (f"a/{norm}/", f"b/{norm}/", f"/{norm}/", f"{norm}/"):
                if rest.startswith(candidate):
                    side = "a/" if tag == "--- " else "b/"
                    rest = side + rest[len(candidate) :]
                    break
            lines.append(f"{tag}{rest}")
        elif line.startswith("diff --git "):
            updated = line.replace(f"a/{norm}/", "a/").replace(f"b/{norm}/", "b/")
            lines.append(updated)
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def _recount_patch_hunks(patch_diff: str) -> str:
    """Recompute unified diff `@@ -a,b +c,d @@` hunk line counts and normalize blank context lines."""
    lines = patch_diff.splitlines()
    out: list[str] = []
    idx = 0
    meta_stop = ("diff --git ", "--- ", "+++ ", "index ", "new file mode ", "deleted file mode ")

    while idx < len(lines):
        line = lines[idx]
        match = _HUNK_HEADER_RE.match(line)
        if not match:
            out.append(line)
            idx += 1
            continue

        old_start = match.group(1)
        new_start = match.group(3)
        trailer = match.group(5)
        idx += 1

        body: list[str] = []
        while idx < len(lines):
            nxt = lines[idx]
            if _HUNK_HEADER_RE.match(nxt) or nxt.startswith(meta_stop):
                break
            body.append(nxt)
            idx += 1

        while body and body[-1] == "":
            body.pop()

        normalized_body: list[str] = []
        old_count = 0
        new_count = 0
        for bline in body:
            if bline == "":
                bline = " "
            normalized_body.append(bline)
            if bline.startswith(" "):
                old_count += 1
                new_count += 1
            elif bline.startswith("-"):
                old_count += 1
            elif bline.startswith("+"):
                new_count += 1

        out.append(f"@@ -{old_start},{old_count} +{new_start},{new_count} @@{trailer}")
        out.extend(normalized_body)

    return "\n".join(out) + "\n"


def _patch_variants(patch_diff: str, source_dir: str, workdir: str) -> list[str]:
    base_variants = [patch_diff]
    rel = posixpath.relpath(workdir, source_dir)
    prefixes = [workdir.strip("/")]
    if rel not in (".", ""):
        prefixes.append(rel)
    prefixes.append(source_dir.strip("/"))

    for prefix in prefixes:
        stripped = _strip_patch_prefix(patch_diff, prefix)
        if stripped not in base_variants:
            base_variants.append(stripped)

    variants = list(base_variants)
    for item in base_variants:
        recounted = _recount_patch_hunks(item)
        if recounted not in variants:
            variants.append(recounted)
    return variants


def apply_patch_in_container(
    container: ManagedContainer,
    patch_diff: str,
    source_dir: str,
    repos: list[str],
) -> tuple[bool, str]:
    """Try applying `patch_diff` cleanly across candidate directories and strip levels."""
    patch_file = "/tmp/mini_crs_fix.patch"
    candidate_dirs: list[str] = []
    for d in [source_dir, *repos]:
        if d and d not in candidate_dirs:
            candidate_dirs.append(d)

    errors: list[str] = []
    for workdir in candidate_dirs:
        is_git = workdir in repos
        for variant in _patch_variants(patch_diff, source_dir, workdir):
            container.copy_bytes_to(patch_file, variant.encode("utf-8"))
            q_patch = shlex.quote(patch_file)

            strategies: list[tuple[str, str, str]] = []
            if is_git:
                strategies.extend(
                    [
                        ("git-apply-p1", f"git apply --check -p1 {q_patch}", f"git apply -p1 {q_patch}"),
                        ("git-apply-p0", f"git apply --check -p0 {q_patch}", f"git apply -p0 {q_patch}"),
                        ("git-apply-recount-p1", f"git apply --recount --check -p1 {q_patch}", f"git apply --recount -p1 {q_patch}"),
                    ]
                )
            strategies.extend(
                [
                    ("patch-p1", f"patch --dry-run --batch -p1 < {q_patch}", f"patch --batch -p1 < {q_patch}"),
                    ("patch-p0", f"patch --dry-run --batch -p0 < {q_patch}", f"patch --batch -p0 < {q_patch}"),
                ]
            )

            for label, check_cmd, apply_cmd in strategies:
                chk = container.exec(check_cmd, workdir=workdir, timeout_sec=15)
                if chk.exit_code == 0:
                    app = container.exec(apply_cmd, workdir=workdir, timeout_sec=15)
                    if app.exit_code == 0:
                        return True, f"Applied via {label} in {workdir}"
                    errors.append(f"{label}@{workdir}: {app.stderr.strip() or app.stdout.strip()}")
                else:
                    msg = chk.stderr.strip() or chk.stdout.strip()
                    if msg:
                        errors.append(f"{label}@{workdir}: {msg.splitlines()[0]}")

    return False, _tail("\n".join(errors), 2500)


def _has_sanitizer_error(stdout: str, stderr: str) -> bool:
    combined = f"{stdout}\n{stderr}"
    return bool(_SANITIZER_CRASH_RE.search(combined))


def verify_patch(
    container: ManagedContainer,
    task: TaskSpec,
    patch_diff: str,
    fuzz_binary: str,
    poc_host_path: Path,
    source_dir: str | None = None,
    poc_container_path: str = "/tmp/mini_crs_poc.bin",
    log_fn: Callable[[str], None] | None = None,
) -> VerificationResult:
    """Apply patch, rebuild, verify PoC mitigation, and run native tests or corpus regression."""
    start = time.monotonic()
    effective_source = (source_dir or task.source_dir or "/src").rstrip("/") or "/src"
    trace: list[TraceEvent] = []

    repos = find_git_repos(container, effective_source)
    reset_source_trees(container, repos)

    applied, apply_detail = apply_patch_in_container(
        container=container,
        patch_diff=patch_diff,
        source_dir=effective_source,
        repos=repos,
    )
    if log_fn is not None:
        log_fn(f"[Stage 3] Patch apply: {'OK' if applied else 'FAIL'} ({apply_detail.splitlines()[0] if apply_detail else ''})")
    trace.append(
        TraceEvent(
            stage="verifier",
            event="patch_apply",
            detail={"applied": applied, "detail": apply_detail},
        )
    )
    if not applied:
        return VerificationResult(
            patch_applied=False,
            duration_sec=round(time.monotonic() - start, 3),
            failure_stage="patch_apply",
            feedback=f"Patch failed to apply cleanly:\n{apply_detail}",
            trace=trace,
        )

    # Rebuild target in container's default WORKDIR (OSS-Fuzz/ARVO sets WORKDIR to project root).
    # Set bounded parallel MAKEFLAGS so large single-threaded `make` build.sh scripts finish quickly.
    if log_fn is not None:
        log_fn(f"[Stage 3] Rebuilding via `{task.build_cmd}`...")
    parallel_build_cmd = (
        'JOBS=$(nproc 2>/dev/null || echo 1); '
        'if [ "$JOBS" -gt 8 ]; then JOBS=8; fi; '
        f'MAKEFLAGS="${{MAKEFLAGS:--j$JOBS}}" {task.build_cmd}'
    )
    build_res = container.exec(
        parallel_build_cmd,
        timeout_sec=task.build_timeout_sec,
    )
    build_combined = "\n".join(p for p in (build_res.stdout, build_res.stderr) if p.strip())
    if log_fn is not None:
        log_fn(
            f"[Stage 3] Rebuild finished in {build_res.duration_sec:.1f}s (exit={build_res.exit_code})"
        )
    rebuild_detail: dict[str, object] = {
        "exit_code": build_res.exit_code,
        "timed_out": build_res.timed_out,
        "duration_sec": build_res.duration_sec,
    }
    if build_res.timed_out or build_res.exit_code != 0:
        rebuild_detail["output_tail"] = _tail(build_combined, 1200)
    trace.append(
        TraceEvent(
            stage="verifier",
            event="rebuild",
            detail=rebuild_detail,
        )
    )
    if build_res.timed_out or build_res.exit_code != 0:
        is_timeout = bool(build_res.timed_out)
        stage_label = "build_timeout" if is_timeout else "build"
        msg = (
            f"Build command `{task.build_cmd}` timed out after {task.build_timeout_sec}s "
            f"(exit={build_res.exit_code}):\n{_tail(build_combined)}"
            if is_timeout
            else f"Build command `{task.build_cmd}` failed (exit={build_res.exit_code}):\n{_tail(build_combined)}"
        )
        return VerificationResult(
            patch_applied=True,
            build_succeeded=False,
            duration_sec=round(time.monotonic() - start, 3),
            failure_stage=stage_label,
            feedback=msg,
            trace=trace,
        )

    # Ensure poc.bin is staged in container and replay it
    try:
        poc_bytes = poc_host_path.read_bytes()
        container.copy_bytes_to(poc_container_path, poc_bytes)
    except (OSError, DockerSandboxError) as exc:
        return VerificationResult(
            patch_applied=True,
            build_succeeded=True,
            duration_sec=round(time.monotonic() - start, 3),
            failure_stage="poc_replay",
            feedback=f"Failed staging PoC for replay: {exc}",
            trace=trace,
        )

    replay_res = container.exec(
        f"{shlex.quote(fuzz_binary)} {shlex.quote(poc_container_path)}",
        timeout_sec=60,
    )
    replay_combined = "\n".join(p for p in (replay_res.stderr, replay_res.stdout) if p.strip())
    poc_crashed = (
        replay_res.timed_out
        or replay_res.exit_code != 0
        or _has_sanitizer_error(replay_res.stdout, replay_res.stderr)
    )
    if log_fn is not None:
        log_fn(
            f"[Stage 3] PoC replay: {'MITIGATED' if not poc_crashed else 'STILL CRASHES'} (exit={replay_res.exit_code})"
        )
    trace.append(
        TraceEvent(
            stage="verifier",
            event="poc_replay",
            detail={
                "exit_code": replay_res.exit_code,
                "timed_out": replay_res.timed_out,
                "mitigated": not poc_crashed,
            },
        )
    )
    if poc_crashed:
        return VerificationResult(
            patch_applied=True,
            build_succeeded=True,
            poc_mitigated=False,
            duration_sec=round(time.monotonic() - start, 3),
            failure_stage="poc_replay",
            feedback=f"PoC still triggers failure/crash (exit={replay_res.exit_code}):\n{_tail(replay_combined)}",
            trace=trace,
        )

    # Run native unit tests if configured, else corpus/smoke regression
    if task.test_cmd and task.test_cmd.strip():
        test_mode = "native_unit_tests"
        test_res = container.exec(
            task.test_cmd,
            timeout_sec=task.test_timeout_sec,
        )
    else:
        corpus_dir = "/tmp/mini_crs_corpus"
        q_fuzz = shlex.quote(fuzz_binary)
        q_corpus = shlex.quote(corpus_dir)
        if is_afl_driver_binary(container, fuzz_binary):
            test_mode = "afl_corpus_regression"
            reg_cmd = (
                f"if [ -d {q_corpus} ] && [ -n \"$(ls -A {q_corpus} 2>/dev/null)\" ]; then "
                f"for f in {q_corpus}/*; do [ -f \"$f\" ] && {q_fuzz} \"$f\" || exit $?; done; "
                "fi"
            )
        else:
            test_mode = "corpus_regression"
            reg_cmd = (
                f"if [ -d {q_corpus} ] && [ -n \"$(ls -A {q_corpus} 2>/dev/null)\" ]; then "
                f"{q_fuzz} -runs=0 {q_corpus}; "
                "else "
                f"{q_fuzz} -runs=10; "
                "fi"
            )
        test_res = container.exec(
            reg_cmd,
            timeout_sec=min(task.test_timeout_sec, 60),
        )

    test_combined = "\n".join(p for p in (test_res.stdout, test_res.stderr) if p.strip())
    tests_failed = (
        test_res.timed_out
        or test_res.exit_code != 0
        or _has_sanitizer_error(test_res.stdout, test_res.stderr)
    )
    if log_fn is not None:
        log_fn(
            f"[Stage 3] Regression tests ({test_mode}): {'PASS' if not tests_failed else 'FAIL'} (exit={test_res.exit_code})"
        )
    trace.append(
        TraceEvent(
            stage="verifier",
            event="regression_tests",
            detail={
                "test_mode": test_mode,
                "exit_code": test_res.exit_code,
                "timed_out": test_res.timed_out,
                "passed": not tests_failed,
            },
        )
    )
    if tests_failed:
        return VerificationResult(
            patch_applied=True,
            build_succeeded=True,
            poc_mitigated=True,
            tests_passed=False,
            duration_sec=round(time.monotonic() - start, 3),
            failure_stage="unit_tests",
            test_mode=test_mode,
            feedback=f"Regression tests ({test_mode}) failed (exit={test_res.exit_code}):\n{_tail(test_combined)}",
            trace=trace,
        )

    return VerificationResult(
        patch_applied=True,
        build_succeeded=True,
        poc_mitigated=True,
        tests_passed=True,
        duration_sec=round(time.monotonic() - start, 3),
        test_mode=test_mode,
        trace=trace,
    )
