"""Stage 2 Root-Cause Patcher Agent: ASan analysis, bounded code inspection, and unified diff synthesis."""

from __future__ import annotations

import json
import re
import shlex
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from mini_crs.agents.discovery import AsanReport, TraceEvent
from mini_crs.agents.verifier import find_git_repos, reset_source_trees
from mini_crs.config import ModelSpec, TaskSpec
from mini_crs.llm import OllamaClient, OllamaError
from mini_crs.program_model import CodeToolset, list_files, read_file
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
    seen_regions: set[tuple[str, int]] = set()
    snippets: list[str] = []

    top_listing = list_files(container, path=source_dir, max_files=25, source_root=source_dir)
    if top_listing and not top_listing.startswith("["):
        snippets.append(f"### Source Layout ({source_dir})\n{top_listing}")

    def _is_project_frame(frame: Any) -> bool:
        fp = frame.file_path.strip()
        return (
            bool(fp)
            and fp.startswith(root_prefix)
            and not fp.startswith(f"{root_prefix}libfuzzer/")
            and not fp.startswith(f"{root_prefix}llvm/")
        )

    # Prioritize #0 frames across primary + origin/allocation traces first, then remaining project frames.
    project_frames = [f for f in asan_report.frames if _is_project_frame(f)]
    ordered_frames = [
        *[f for f in project_frames if f.index == 0],
        *[f for f in project_frames if f.index != 0],
        *[f for f in asan_report.frames if not _is_project_frame(f)],
    ]

    for frame in ordered_frames:
        fpath = frame.file_path.strip()
        if not fpath or not fpath.startswith(root_prefix):
            continue
        line_no = frame.line or 1
        region_key = (fpath, line_no // 40)
        if region_key in seen_regions:
            continue
        seen_regions.add(region_key)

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
        if len(snippets) >= 5:
            break

    return "\n\n".join(snippets)


def _build_system_prompt(source_dir: str) -> str:
    return (
        "You are an expert C/C++ security engineer fixing a reproducible memory-safety or "
        "undefined-behavior vulnerability discovered by libFuzzer + Sanitizer.\n\n"
        f"Source root inside the container: {source_dir}\n"
        "Tools: `read_file`, `search_code`, `list_symbols`, `list_files`, and `edit_file`.\n"
        "Workflow:\n"
        "1. Read the relevant lines around the crashing stack frames with `read_file` "
        "(do NOT call `list_files` repeatedly when file paths are already known).\n"
        "2. Apply a minimal, clean root-cause fix directly using `edit_file(path, target_text, replacement_text)` "
        "(copy `target_text` verbatim from `read_file` without line-number prefixes).\n"
        "3. Once `edit_file` returns `[edit_file OK: ...]`, reply with a brief summary and stop calling tools "
        "(a clean `git diff` is collected automatically). If `edit_file` is unavailable, output a ```diff block."
    )


def _collect_git_diff(container: ManagedContainer, repos: list[str]) -> str | None:
    diffs: list[str] = []
    for repo in repos:
        res = container.exec(f"git -C {shlex.quote(repo)} diff", timeout_sec=15)
        if res.exit_code == 0 and res.stdout.strip():
            diffs.append(res.stdout.rstrip("\n") + "\n")
    if not diffs:
        return None
    return "\n".join(diffs)


def _save_patch_result(
    *,
    patch_diff: str,
    workspace_dir: Path,
    attempt_index: int,
    turn: int,
    start: float,
    turns_used: int,
    total_tokens: int,
    tok_samples: list[float],
    trace: list[TraceEvent],
    source: str,
    log_fn: Callable[[str], None] | None,
) -> PatchAttemptResult:
    attempt_path = workspace_dir / f"fix_attempt_{attempt_index}.patch"
    latest_path = workspace_dir / "fix.patch"
    attempt_path.write_text(patch_diff, encoding="utf-8")
    latest_path.write_text(patch_diff, encoding="utf-8")
    if log_fn is not None:
        log_fn(
            f"[Stage 2] Captured patch ({len(patch_diff.splitlines())} lines via {source}) -> {latest_path.name}"
        )
    trace.append(
        TraceEvent(
            stage="patcher",
            event="patch_extracted",
            detail={
                "attempt": attempt_index,
                "turn": turn,
                "source": source,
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
    repos = find_git_repos(container, effective_source)
    reset_source_trees(container, repos)

    toolset = CodeToolset(
        container=container,
        source_root=effective_source,
        enable_edit=True,
    )
    trace: list[TraceEvent] = []
    edited_via_tool = False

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
    read_only_tools = {"read_file", "search_code", "list_files", "list_symbols"}
    seen_read_calls: set[tuple[str, str]] = set()
    edit_only_tools = [
        s for s in toolset.schemas if s.get("function", {}).get("name") == "edit_file"
    ]

    for turn in range(1, max_turns + 1):
        turns_used = turn
        is_final_turn = max_turns >= 3 and turn == max_turns
        is_edit_only_turn = (
            max_turns >= 4 and turn == max_turns - 1 and not edited_via_tool and bool(edit_only_tools)
        )
        if is_final_turn:
            turn_tools = None
        elif is_edit_only_turn:
            turn_tools = edit_only_tools
        else:
            turn_tools = toolset.schemas
        turn_think = False if (is_final_turn and model.thinking_format != "none") else None
        if log_fn is not None:
            if is_final_turn:
                turn_label = " (final diff turn, think=off)" if turn_think is False else " (final diff turn)"
            elif is_edit_only_turn:
                turn_label = " (edit_file only)"
            elif turn == 1 and model.think is not None:
                turn_label = f" (think={'on' if model.think else 'off'})"
            else:
                turn_label = ""
            log_fn(
                f"[Stage 2] Attempt {attempt_index}, turn {turn}/{max_turns} -> calling {model.name}{turn_label}..."
            )
        turn_start = time.monotonic()
        try:
            resp = ollama_client.chat(
                model=model,
                messages=messages,
                tools=turn_tools,
                think=turn_think,
            )
        except OllamaError as exc:
            last_error = f"Model API chat failed on turn {turn}: {exc}"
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
            think_info = f", think_len={len(resp.thinking)}" if resp.thinking else ""
            content_info = f", content_len={len(resp.content)}" if not tool_names else ""
            log_fn(
                f"[Stage 2] Turn {turn}/{max_turns} finished in {turn_dur:.1f}s "
                f"({resp.total_tokens} tok, {resp.tokens_per_sec:.1f} tok/s, "
                f"tools={tool_names or 'none'}{content_info}{think_info})"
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
            serialized_calls: list[dict[str, Any]] = []
            for tc in resp.tool_calls:
                call_dict: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                if tc.extra_content is not None:
                    call_dict["extra_content"] = tc.extra_content
                serialized_calls.append(call_dict)
            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": serialized_calls,
                }
            )
            for tc in resp.tool_calls:
                call_key: tuple[str, str] | None = None
                if tc.name in read_only_tools:
                    call_key = (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
                if is_edit_only_turn and tc.name != "edit_file":
                    tool_output = (
                        f"[{tc.name} is disabled on this edit-only turn. "
                        "Call `edit_file(path, target_text, replacement_text)` NOW or output a ```diff block.]"
                    )
                elif call_key is not None and call_key in seen_read_calls:
                    tool_output = (
                        f"[Duplicate {tc.name} call skipped — identical arguments were already executed "
                        "earlier in this attempt. Inspect a different range or call `edit_file` NOW to fix the bug.]"
                    )
                else:
                    if call_key is not None:
                        seen_read_calls.add(call_key)
                    tool_output = toolset.execute(tc.name, tc.arguments)
                    if tc.name == "edit_file" and tool_output.startswith("[edit_file OK:"):
                        edited_via_tool = True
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
                        "tool_call_id": tc.id,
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
            if turn == max_turns - 2 and max_turns >= 4 and not edited_via_tool:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have 2 turns remaining. Stop exploring files and apply your "
                            "minimal root-cause fix NOW using `edit_file` (or output a ```diff block)."
                        ),
                    }
                )
            elif turn == max_turns - 1:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have one turn left. Do not call any more tools; "
                            "if you already applied `edit_file`, summarize your fix; "
                            "otherwise output the final unified diff inside a ```diff block now."
                        ),
                    }
                )
            continue

        git_diff = _collect_git_diff(container, repos) if edited_via_tool else None
        if git_diff is not None:
            return _save_patch_result(
                patch_diff=git_diff,
                workspace_dir=workspace_dir,
                attempt_index=attempt_index,
                turn=turn,
                start=start,
                turns_used=turns_used,
                total_tokens=total_tokens,
                tok_samples=tok_samples,
                trace=trace,
                source="git_diff",
                log_fn=log_fn,
            )

        patch_diff = extract_unified_diff(resp.content)
        if patch_diff is not None:
            return _save_patch_result(
                patch_diff=patch_diff,
                workspace_dir=workspace_dir,
                attempt_index=attempt_index,
                turn=turn,
                start=start,
                turns_used=turns_used,
                total_tokens=total_tokens,
                tok_samples=tok_samples,
                trace=trace,
                source="unified_diff",
                log_fn=log_fn,
            )

        messages.append(
            {
                "role": "assistant",
                "content": resp.content.strip() or "(no patch output emitted)",
            }
        )
        if turn < max_turns:
            if not resp.content.strip() and resp.finish_reason == "length":
                nudge = (
                    "Your previous response hit the token limit before emitting a patch. "
                    "Be concise and call `edit_file` directly or output a minimal ```diff block."
                )
            elif not resp.content.strip() and resp.finish_reason.startswith("content_filter"):
                nudge = (
                    "Your previous response was filtered. Focus strictly on defensive bug fixing "
                    "and apply a minimal fix with `edit_file` or a ```diff block."
                )
            else:
                nudge = (
                    "No valid patch was applied or extracted yet. Use `edit_file` to edit "
                    "the source directly, or output a valid unified diff (`--- `, `+++ `, `@@ `) "
                    "inside a ```diff block."
                )
            messages.append({"role": "user", "content": nudge})
        elif not resp.content.strip() and (
            resp.finish_reason == "length" or resp.finish_reason.startswith("content_filter")
        ):
            last_error = f"Model stopped with finish_reason={resp.finish_reason} and no patch output."
        else:
            last_error = "Model did not produce a valid unified diff within max turns."

    if edited_via_tool:
        git_diff = _collect_git_diff(container, repos)
        if git_diff is not None:
            return _save_patch_result(
                patch_diff=git_diff,
                workspace_dir=workspace_dir,
                attempt_index=attempt_index,
                turn=turns_used,
                start=start,
                turns_used=turns_used,
                total_tokens=total_tokens,
                tok_samples=tok_samples,
                trace=trace,
                source="git_diff",
                log_fn=log_fn,
            )

    return PatchAttemptResult(
        patch_generated=False,
        duration_sec=round(time.monotonic() - start, 3),
        turns_used=turns_used,
        total_tokens=total_tokens,
        tokens_per_sec_samples=tok_samples,
        trace=trace,
        error=last_error or "Failed to generate a valid unified diff.",
    )
