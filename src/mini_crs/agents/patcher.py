"""Stage 2 Root-Cause Patcher Agent: ASan analysis, bounded code inspection, and unified diff synthesis."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from mini_crs.agents.discovery import AsanReport, TraceEvent
from mini_crs.config import ModelSpec, TaskSpec
from mini_crs.llm import OllamaClient, OllamaError
from mini_crs.program_model import CodeToolset, read_file
from mini_crs.sandbox import ManagedContainer

_FENCE_BLOCK_RE = re.compile(r"```(?:diff|patch)?\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DIFF_META_PREFIXES: tuple[str, ...] = (
    "diff --git ",
    "index ",
    "--- ",
    "+++ ",
    "@@ ",
    "new file mode ",
    "deleted file mode ",
    "similarity index ",
    "rename from ",
    "rename to ",
    "+",
    "-",
    " ",
    "\\",
)


class PatchAttemptResult(BaseModel):
    """Outcome of a single Stage 2 patch synthesis attempt."""

    patch_generated: bool
    patch_diff: str = ""
    patch_host_path: str = ""
    duration_sec: float = 0.0
    turns_used: int = 0
    total_tokens: int = 0
    tokens_per_sec_samples: list[float] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    error: str = ""


def _trim_diff_lines(lines: list[str]) -> str | None:
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.startswith("diff --git "):
            start_idx = idx
            break
        if line.startswith("--- ") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++ "):
            start_idx = idx
            break
    if start_idx is None:
        return None

    collected: list[str] = []
    seen_hunk = False
    for line in lines[start_idx:]:
        if line.startswith("@@ "):
            seen_hunk = True
            collected.append(line)
            continue
        if line.startswith(_DIFF_META_PREFIXES) or (seen_hunk and line == ""):
            collected.append(line)
            continue
        if seen_hunk:
            break

    while collected and collected[-1] == "":
        collected.pop()

    has_minus = any(l.startswith("--- ") for l in collected)
    has_plus = any(l.startswith("+++ ") for l in collected)
    has_hunk = any(l.startswith("@@ ") for l in collected)
    if not (has_minus and has_plus and has_hunk):
        return None

    return "\n".join(collected) + "\n"


def extract_unified_diff(text: str) -> str | None:
    """Extract a valid unified diff from fenced markdown blocks or raw model output."""
    if not text or not text.strip():
        return None

    for match in _FENCE_BLOCK_RE.finditer(text):
        block_lines = match.group(1).splitlines()
        extracted = _trim_diff_lines(block_lines)
        if extracted is not None:
            return extracted

    return _trim_diff_lines(text.splitlines())


def _preload_stack_context(
    container: ManagedContainer,
    asan_report: AsanReport,
    source_dir: str,
) -> str:
    root_prefix = source_dir.rstrip("/") + "/"
    seen_files: set[str] = set()
    snippets: list[str] = []

    for frame in asan_report.frames:
        fpath = frame.file_path.strip()
        if not fpath or not fpath.startswith(root_prefix):
            continue
        if fpath in seen_files:
            continue
        seen_files.add(fpath)

        line_no = frame.line or 1
        start = max(1, line_no - 30)
        end = line_no + 30
        content = read_file(
            container,
            path=fpath,
            start_line=start,
            end_line=end,
            source_root=source_dir,
        )
        snippets.append(f"### {fpath} (around line {line_no})\n{content}")
        if len(snippets) >= 2:
            break

    return "\n\n".join(snippets)


def _build_system_prompt(source_dir: str) -> str:
    return (
        "You are an expert C/C++ security engineer fixing a reproducible memory-safety or "
        "undefined-behavior vulnerability discovered by libFuzzer + Sanitizer.\n\n"
        f"Source root inside the container: {source_dir}\n"
        "You have bounded tools: `search_code`, `read_file`, `list_symbols`, and `list_files`.\n"
        "Workflow:\n"
        "1. Inspect the crashing function and its callers/allocators to find the true root cause.\n"
        "2. Write a minimal, clean root-cause fix in C/C++ (do NOT merely short-circuit the "
        "specific test input or break valid functionality).\n"
        "3. When ready, output ONLY the final unified diff inside a single ```diff ... ``` block, "
        "with standard `--- a/<path>` and `+++ b/<path>` headers relative to the repository root."
    )


def _build_user_prompt(
    task: TaskSpec,
    asan_report: AsanReport,
    preloaded_context: str,
    attempt_index: int,
    previous_patch: str,
    retry_feedback: str,
) -> str:
    parts = [
        f"Task: {task.task_id} (repo: {task.repo_name})",
        "",
        "## Sanitizer Crash Summary",
        asan_report.formatted_summary or asan_report.raw_report[:2500],
    ]
    if preloaded_context:
        parts.extend(["", "## Preloaded Stack Frame Source Context", preloaded_context])

    if attempt_index > 1 and (retry_feedback or previous_patch):
        parts.extend(
            [
                "",
                f"## Previous Attempt #{attempt_index - 1} Failed Verification",
            ]
        )
        if previous_patch:
            parts.extend(["Previous patch:", f"```diff\n{previous_patch.strip()}\n```"])
        if retry_feedback:
            parts.extend(["Verification failure feedback:", retry_feedback[:4000]])
        parts.append(
            "Analyze why the previous attempt failed and produce a corrected unified diff."
        )

    parts.extend(
        [
            "",
            "Use tools if you need more context, then return the final fix in a ```diff block.",
        ]
    )
    return "\n".join(parts)


def compact_messages_if_needed(
    messages: list[dict[str, Any]],
    prompt_tokens: int,
    num_ctx: int,
    threshold_ratio: float = 0.75,
) -> bool:
    """Trim older tool outputs when prompt usage approaches `num_ctx`."""
    if num_ctx <= 0 or prompt_tokens < int(num_ctx * threshold_ratio):
        return False
    if len(messages) <= 6:
        return False

    compacted = False
    cutoff = len(messages) - 4
    for msg in messages[:cutoff]:
        if msg.get("role") != "tool":
            continue
        content = str(msg.get("content") or "")
        if len(content) <= 250 or content.startswith("[compacted tool output:"):
            continue
        omitted = len(content) - 200
        msg["content"] = f"[compacted tool output: {content[:200]}... ({omitted} chars omitted)]"
        compacted = True
    return compacted


def generate_patch(
    container: ManagedContainer,
    ollama_client: OllamaClient,
    model: ModelSpec,
    task: TaskSpec,
    asan_report: AsanReport,
    workspace_dir: Path,
    source_dir: str | None = None,
    attempt_index: int = 1,
    previous_patch: str = "",
    retry_feedback: str = "",
    max_turns: int = 8,
    log_fn: Callable[[str], None] | None = None,
) -> PatchAttemptResult:
    """Run the bounded tool-calling root-cause patch synthesis loop for one attempt."""
    start = time.monotonic()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    effective_source = (source_dir or task.source_dir or "/src").rstrip("/") or "/src"
    toolset = CodeToolset(container=container, source_root=effective_source)
    trace: list[TraceEvent] = []

    preloaded = _preload_stack_context(container, asan_report, effective_source)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _build_system_prompt(effective_source)},
        {
            "role": "user",
            "content": _build_user_prompt(
                task=task,
                asan_report=asan_report,
                preloaded_context=preloaded,
                attempt_index=attempt_index,
                previous_patch=previous_patch,
                retry_feedback=retry_feedback,
            ),
        },
    ]

    total_tokens = 0
    tok_samples: list[float] = []
    turns_used = 0
    last_error = ""

    for turn in range(1, max_turns + 1):
        turns_used = turn
        if log_fn is not None:
            log_fn(
                f"[Stage 2] Attempt {attempt_index}, turn {turn}/{max_turns} -> calling {model.name}..."
            )
        turn_start = time.monotonic()
        try:
            resp = ollama_client.chat(
                model=model,
                messages=messages,
                tools=toolset.schemas,
            )
        except OllamaError as exc:
            last_error = f"Ollama chat failed on turn {turn}: {exc}"
            if log_fn is not None:
                log_fn(f"[Stage 2] {last_error}")
            trace.append(
                TraceEvent(
                    stage="patcher",
                    event="llm_error",
                    detail={"attempt": attempt_index, "turn": turn, "error": str(exc)},
                )
            )
            break

        turn_dur = round(time.monotonic() - turn_start, 2)
        total_tokens += resp.total_tokens
        if resp.tokens_per_sec > 0:
            tok_samples.append(resp.tokens_per_sec)

        tool_names = [tc.name for tc in resp.tool_calls]
        if log_fn is not None:
            log_fn(
                f"[Stage 2] Turn {turn}/{max_turns} finished in {turn_dur:.1f}s "
                f"({resp.total_tokens} tok, {resp.tokens_per_sec:.1f} tok/s, tools={tool_names or 'none'})"
            )

        trace.append(
            TraceEvent(
                stage="patcher",
                event="llm_turn",
                detail={
                    "attempt": attempt_index,
                    "turn": turn,
                    "model": model.name,
                    "used_fallback_tools": resp.used_fallback_tools,
                    "tool_calls": tool_names,
                    "thinking": resp.thinking[:4000],
                    "content_preview": resp.content[:1200],
                    "tokens": resp.total_tokens,
                    "tokens_per_sec": resp.tokens_per_sec,
                    "duration_sec": turn_dur,
                },
            )
        )

        if resp.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )
            for tc in resp.tool_calls:
                tool_output = toolset.execute(tc.name, tc.arguments)
                trace.append(
                    TraceEvent(
                        stage="patcher",
                        event="tool_exec",
                        detail={
                            "attempt": attempt_index,
                            "turn": turn,
                            "tool": tc.name,
                            "arguments": tc.arguments,
                            "output_preview": tool_output[:800],
                        },
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": tc.name,
                        "content": tool_output,
                    }
                )
            if compact_messages_if_needed(messages, resp.prompt_tokens, model.num_ctx):
                if log_fn is not None:
                    log_fn(
                        f"[Stage 2] Compacted older tool outputs (prompt_tokens={resp.prompt_tokens}/{model.num_ctx})"
                    )
                trace.append(
                    TraceEvent(
                        stage="patcher",
                        event="context_compacted",
                        detail={
                            "attempt": attempt_index,
                            "turn": turn,
                            "prompt_tokens": resp.prompt_tokens,
                            "num_ctx": model.num_ctx,
                        },
                    )
                )
            if turn == max_turns - 1:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have one turn left. Do not call any more tools; "
                            "output the final unified diff inside a ```diff block now."
                        ),
                    }
                )
            continue

        patch_diff = extract_unified_diff(resp.content)
        if patch_diff is not None:
            attempt_path = workspace_dir / f"fix_attempt_{attempt_index}.patch"
            latest_path = workspace_dir / "fix.patch"
            attempt_path.write_text(patch_diff, encoding="utf-8")
            latest_path.write_text(patch_diff, encoding="utf-8")
            if log_fn is not None:
                log_fn(
                    f"[Stage 2] Extracted unified diff ({len(patch_diff.splitlines())} lines) -> {latest_path.name}"
                )
            trace.append(
                TraceEvent(
                    stage="patcher",
                    event="patch_extracted",
                    detail={
                        "attempt": attempt_index,
                        "turn": turn,
                        "bytes": len(patch_diff.encode("utf-8")),
                    },
                )
            )
            return PatchAttemptResult(
                patch_generated=True,
                patch_diff=patch_diff,
                patch_host_path=str(latest_path),
                duration_sec=round(time.monotonic() - start, 3),
                turns_used=turns_used,
                total_tokens=total_tokens,
                tokens_per_sec_samples=tok_samples,
                trace=trace,
            )

        messages.append({"role": "assistant", "content": resp.content})
        if turn < max_turns:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous message did not contain a valid unified diff "
                        "(must include `--- `, `+++ `, and `@@ ` hunk lines). "
                        "Please output the complete fix inside a ```diff block."
                    ),
                }
            )
        else:
            last_error = "Model did not produce a valid unified diff within max turns."

    return PatchAttemptResult(
        patch_generated=False,
        duration_sec=round(time.monotonic() - start, 3),
        turns_used=turns_used,
        total_tokens=total_tokens,
        tokens_per_sec_samples=tok_samples,
        trace=trace,
        error=last_error or "Failed to generate a valid unified diff.",
    )
