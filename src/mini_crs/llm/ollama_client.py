"""LLM clients with Ollama compatibility and Gemini API support."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import time
import uuid
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

from mini_crs.config import ModelSpec, SafetySetting

_LOGGER = logging.getLogger(__name__)

_QWEN_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_QWEN_UNCLOSED_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)
_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought\s*(.*?)<channel\|>", re.DOTALL)
_GEMMA_UNCLOSED_RE = re.compile(r"<\|channel>thought\s*(.*)$", re.DOTALL)
_GENERIC_THOUGHT_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class OllamaError(RuntimeError):
    """Raised when an Ollama HTTP request fails unexpectedly."""


class GeminiError(OllamaError):
    """Raised when a Gemini API request fails."""


class ToolCall(BaseModel):
    """Normalized tool call returned from native or prompt-based tool invocation."""

    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:8]}")
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    extra_content: dict[str, Any] | None = None


class ChatResponse(BaseModel):
    """Normalized response from Ollama `/api/chat` or Gemini OpenAI-compat endpoint."""

    model: str
    content: str
    raw_content: str
    thinking: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    eval_duration_ns: int = 0
    tokens_per_sec: float = 0.0
    used_fallback_tools: bool = False
    finish_reason: str = ""


class ModelAvailability(BaseModel):
    """Reachability status for a configured model against Ollama `/api/tags`."""

    name: str
    matched_tag: str | None = None
    available: bool = False
    size_bytes: int | None = None


def mask_secret(secret: str, visible_chars: int = 4) -> str:
    """Mask a secret while retaining a small suffix for quick identification."""
    cleaned = (secret or "").strip()
    if not cleaned:
        return ""
    if visible_chars <= 0:
        return "*" * len(cleaned)
    if len(cleaned) <= visible_chars:
        return "*" * len(cleaned)
    return "*" * (len(cleaned) - visible_chars) + cleaned[-visible_chars:]


def strip_thinking_tags(text: str, native_thinking: str = "") -> tuple[str, str]:
    """Strip Qwen3/Gemma4/generic thinking blocks while preserving raw reasoning."""
    extracted: list[str] = []
    if native_thinking and native_thinking.strip():
        extracted.append(native_thinking.strip())

    def _collect_and_remove(pattern: re.Pattern[str], source: str) -> str:
        def _repl(match: re.Match[str]) -> str:
            inner = match.group(1).strip()
            if inner:
                extracted.append(inner)
            return ""

        return pattern.sub(_repl, source)

    cleaned = text or ""
    cleaned = _collect_and_remove(_GEMMA_THOUGHT_RE, cleaned)
    cleaned = _collect_and_remove(_GEMMA_UNCLOSED_RE, cleaned)
    cleaned = _collect_and_remove(_QWEN_THINK_RE, cleaned)
    cleaned = _collect_and_remove(_QWEN_UNCLOSED_RE, cleaned)
    cleaned = _collect_and_remove(_GENERIC_THOUGHT_RE, cleaned)

    combined_thinking = "\n\n".join(extracted).strip()
    return cleaned.strip(), combined_thinking


def build_fallback_tool_prompt(tools: list[dict[str, Any]]) -> str:
    """Format Ollama/OpenAI-style tool schemas into prompt instructions."""
    tool_descriptions: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function", tool)
        tool_descriptions.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )

    schema_json = json.dumps(tool_descriptions, indent=2)
    return (
        "You have access to the following tools. To call a tool, output a "
        "<tool_call> block containing a single valid JSON object with keys "
        '"name" and "arguments".\n'
        "Example:\n"
        "<tool_call>\n"
        '{"name": "read_file", "arguments": {"path": "/src/main.c", "start_line": 1, "end_line": 50}}\n'
        "</tool_call>\n\n"
        "You may emit one or more <tool_call> blocks when tools are needed. "
        "Wait for tool results before drawing conclusions.\n\n"
        f"Available tools:\n{schema_json}"
    )


def _format_assistant_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for call in tool_calls:
        fn = call.get("function", call)
        name = fn.get("name", "")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed_args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        payload = json.dumps({"name": name, "arguments": parsed_args})
        blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks)


def prepare_fallback_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Transform messages for models that lack native Ollama tool templates."""
    if not tools:
        return copy.deepcopy(messages)

    tool_prompt = build_fallback_tool_prompt(tools)
    converted: list[dict[str, Any]] = []
    injected_system = False

    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content") or "")

        if role == "system" and not injected_system:
            merged = f"{content.rstrip()}\n\n{tool_prompt}".strip() if content else tool_prompt
            converted.append({"role": "system", "content": merged})
            injected_system = True
            continue

        if role == "tool":
            tool_name = msg.get("tool_name") or msg.get("name") or "tool"
            converted.append(
                {
                    "role": "user",
                    "content": f"[TOOL_RESULT name={tool_name}]\n{content}\n[/TOOL_RESULT]",
                }
            )
            continue

        if role == "assistant" and msg.get("tool_calls"):
            call_blocks = _format_assistant_tool_calls(msg["tool_calls"])
            merged_assistant = f"{content}\n\n{call_blocks}".strip() if content else call_blocks
            converted.append({"role": "assistant", "content": merged_assistant})
            continue

        converted.append({"role": role, "content": content})

    if not injected_system:
        converted.insert(0, {"role": "system", "content": tool_prompt})

    return converted


def _parse_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            decoded = json.loads(raw_args)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            return {"raw": raw_args}
    return {}


def parse_fallback_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Extract valid `<tool_call>{...}</tool_call>` blocks and strip them from `text`."""
    if not text:
        return "", []

    tool_calls: list[ToolCall] = []

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        fence_match = _CODE_FENCE_RE.match(inner)
        if fence_match:
            inner = fence_match.group(1).strip()

        try:
            payload = json.loads(inner)
        except json.JSONDecodeError:
            return match.group(0)

        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            return match.group(0)

        name = payload["name"].strip()
        if not name:
            return match.group(0)

        args = _parse_arguments(payload.get("arguments", {}))
        call_id = str(payload.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        tool_calls.append(ToolCall(id=call_id, name=name, arguments=args))
        return ""

    cleaned = _TOOL_CALL_BLOCK_RE.sub(_replace, text).strip()
    return cleaned, tool_calls


def _parse_native_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
    if not raw_calls:
        return []
    parsed: list[ToolCall] = []
    for item in raw_calls:
        fn = item.get("function", item)
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args = _parse_arguments(fn.get("arguments", {}))
        call_id = str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        raw_extra = item.get("extra_content")
        extra_content = copy.deepcopy(raw_extra) if isinstance(raw_extra, dict) else None
        parsed.append(
            ToolCall(id=call_id, name=name, arguments=args, extra_content=extra_content)
        )
    return parsed


_GEMINI_BLOCK_REASONS: frozenset[str] = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "BLOCKED"}
)


def _map_gemini_finish_reason(raw_reason: str | None) -> str:
    reason = str(raw_reason or "").strip().upper()
    if not reason:
        return ""
    if reason == "STOP":
        return "stop"
    if reason == "MAX_TOKENS":
        return "length"
    if reason in _GEMINI_BLOCK_REASONS:
        return f"content_filter: {reason}"
    return reason.lower()


def _extract_thought_signature(tc: dict[str, Any]) -> str | None:
    direct = tc.get("thoughtSignature") or tc.get("thought_signature")
    if isinstance(direct, str) and direct:
        return direct
    extra = tc.get("extra_content")
    if isinstance(extra, dict):
        google = extra.get("google")
        if isinstance(google, dict):
            sig = google.get("thought_signature") or google.get("thoughtSignature")
            if isinstance(sig, str) and sig:
                return sig
    return None


def _build_gemini_contents(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Translate chat messages into native Gemini `systemInstruction` and `contents`."""
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []

    def _append_turn(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": list(parts)})

    for msg in messages:
        role = str(msg.get("role") or "")
        content = msg.get("content")
        if role == "system":
            text = str(content or "").strip()
            if text:
                system_texts.append(text)
            continue

        if role == "assistant":
            parts: list[dict[str, Any]] = []
            if isinstance(content, str) and content:
                parts.append({"text": content})
            raw_calls = msg.get("tool_calls")
            if isinstance(raw_calls, list):
                for tc in raw_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function", tc)
                    if not isinstance(fn, dict):
                        continue
                    fn_name = str(fn.get("name") or "").strip()
                    if not fn_name:
                        continue
                    args = _parse_arguments(fn.get("arguments", {}))
                    part: dict[str, Any] = {
                        "functionCall": {"name": fn_name, "args": args}
                    }
                    sig = _extract_thought_signature(tc)
                    if sig:
                        part["thoughtSignature"] = sig
                    parts.append(part)
            _append_turn("model", parts or [{"text": ""}])
            continue

        if role == "tool":
            fn_name = str(msg.get("name") or "").strip() or "tool"
            _append_turn(
                "user",
                [
                    {
                        "functionResponse": {
                            "name": fn_name,
                            "response": {"result": str(content or "")},
                        }
                    }
                ],
            )
            continue

        _append_turn("user", [{"text": str(content or "")}])

    system_instruction = (
        {"parts": [{"text": "\n\n".join(system_texts)}]} if system_texts else None
    )
    if not contents:
        contents.append({"role": "user", "parts": [{"text": ""}]})
    return system_instruction, contents


def _build_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate OpenAI-style function tool schemas to Gemini `functionDeclarations`."""
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        decl: dict[str, Any] = {"name": name}
        desc = fn.get("description")
        if isinstance(desc, str) and desc:
            decl["description"] = desc
        params = fn.get("parameters")
        if isinstance(params, dict) and params:
            decl["parameters"] = copy.deepcopy(params)
        declarations.append(decl)
    return [{"functionDeclarations": declarations}] if declarations else []


def _normalize_tag(name: str) -> str:
    cleaned = name.strip()
    if ":" not in cleaned:
        return f"{cleaned}:latest"
    return cleaned


class OllamaClient:
    """Synchronous HTTP client for Ollama `/api/chat`, `/api/tags`, and unloading."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        timeout_sec: float = 300.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.host = host.strip().rstrip("/")
        self.timeout_sec = timeout_sec
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.host,
            timeout=httpx.Timeout(timeout_sec),
        )
        self._fallback_models: set[str] = set()
        self._no_think_models: set[str] = set()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx.Client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def ping(self) -> tuple[bool, str | None]:
        """Verify Ollama server reachability; returns `(ok, version_or_error)`."""
        try:
            resp = self._client.get("/api/version")
            if resp.status_code == 200:
                version = resp.json().get("version")
                return True, str(version) if version is not None else "ok"
            tags_resp = self._client.get("/api/tags")
            if tags_resp.status_code == 200:
                return True, "ok"
            return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
        except httpx.HTTPError as exc:
            return False, str(exc)

    def list_models(self) -> list[dict[str, Any]]:
        """List locally pulled models from `/api/tags`."""
        try:
            resp = self._client.get("/api/tags")
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Failed to query Ollama /api/tags: {exc}") from exc
        models = payload.get("models", [])
        return models if isinstance(models, list) else []

    def check_models(self, models: list[ModelSpec]) -> list[ModelAvailability]:
        """Check whether each configured model is installed locally in Ollama."""
        installed = self.list_models()
        exact_map: dict[str, dict[str, Any]] = {}
        normalized_map: dict[str, dict[str, Any]] = {}
        for item in installed:
            raw_name = str(item.get("name") or item.get("model") or "").strip()
            if not raw_name:
                continue
            exact_map[raw_name] = item
            normalized_map[_normalize_tag(raw_name)] = item

        results: list[ModelAvailability] = []
        for spec in models:
            match = exact_map.get(spec.name) or normalized_map.get(_normalize_tag(spec.name))
            if match is not None:
                matched_tag = str(match.get("name") or match.get("model") or spec.name)
                size_raw = match.get("size")
                size_bytes = int(size_raw) if isinstance(size_raw, int) else None
                results.append(
                    ModelAvailability(
                        name=spec.name,
                        matched_tag=matched_tag,
                        available=True,
                        size_bytes=size_bytes,
                    )
                )
            else:
                results.append(ModelAvailability(name=spec.name, available=False))
        return results

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = self._client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama /api/chat request failed: {exc}") from exc

        if resp.status_code >= 400:
            body_text = resp.text
            raise OllamaError(f"Ollama /api/chat HTTP {resp.status_code}: {body_text}")

        data = resp.json()
        if not isinstance(data, dict):
            raise OllamaError("Unexpected non-object JSON response from Ollama /api/chat")
        return data

    def chat(
        self,
        model: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        keep_alive: str | int | None = None,
        think: bool | None = None,
        num_predict: int | None = None,
        response_format: str | dict[str, Any] | None = None,
    ) -> ChatResponse:
        """Send a chat completion request with native tools or prompt-JSON fallback."""
        has_tools = bool(tools)
        use_native_tools = (
            has_tools
            and model.supports_native_tools
            and model.name not in self._fallback_models
        )

        used_fallback = bool(has_tools and not use_native_tools)
        request_messages = (
            prepare_fallback_messages(messages, tools or [])
            if used_fallback
            else messages
        )
        request_tools = tools if use_native_tools else None

        while True:
            payload = self._build_chat_payload(
                model=model,
                messages=request_messages,
                tools=request_tools,
                keep_alive=keep_alive,
                think=think,
                num_predict=num_predict,
                response_format=response_format,
            )
            try:
                data = self._post_chat(payload)
                break
            except OllamaError as exc:
                err_lower = str(exc).lower()
                if request_tools is not None and "does not support tools" in err_lower:
                    self._fallback_models.add(model.name)
                    used_fallback = True
                    request_tools = None
                    request_messages = prepare_fallback_messages(messages, tools or [])
                    continue
                if "think" in payload and (
                    "does not support think" in err_lower
                    or "thinking is not supported" in err_lower
                ):
                    self._no_think_models.add(model.name)
                    continue
                raise

        return self._parse_chat_response(
            model=model,
            data=data,
            used_fallback_tools=used_fallback,
        )

    def _build_chat_payload(
        self,
        model: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        keep_alive: str | int | None,
        think: bool | None,
        num_predict: int | None,
        response_format: str | dict[str, Any] | None,
    ) -> dict[str, Any]:
        effective_num_predict = num_predict if num_predict is not None else model.num_predict
        effective_think = think if think is not None else model.think
        payload: dict[str, Any] = {
            "model": model.name,
            "messages": messages,
            "stream": False,
            "options": {
                "num_ctx": model.num_ctx,
                "num_predict": effective_num_predict,
                "temperature": model.temperature,
            },
        }
        if tools:
            payload["tools"] = tools
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if effective_think is not None and not (
            effective_think and model.name in self._no_think_models
        ):
            payload["think"] = effective_think
        if response_format is not None:
            payload["format"] = response_format
        return payload

    def _parse_chat_response(
        self,
        model: ModelSpec,
        data: dict[str, Any],
        used_fallback_tools: bool,
    ) -> ChatResponse:
        message = data.get("message") or {}
        raw_content = str(message.get("content") or "")
        native_thinking = str(message.get("thinking") or "")

        cleaned_content, thinking = strip_thinking_tags(
            raw_content,
            native_thinking=native_thinking,
        )

        if used_fallback_tools:
            cleaned_content, tool_calls = parse_fallback_tool_calls(cleaned_content)
        else:
            tool_calls = _parse_native_tool_calls(message.get("tool_calls"))
            if not tool_calls and "<tool_call>" in cleaned_content:
                cleaned_content, tool_calls = parse_fallback_tool_calls(cleaned_content)

        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        total_tokens = prompt_tokens + completion_tokens
        eval_duration_ns = int(data.get("eval_duration") or 0)
        tokens_per_sec = (
            round(completion_tokens / (eval_duration_ns / 1_000_000_000), 2)
            if eval_duration_ns > 0 and completion_tokens > 0
            else 0.0
        )

        return ChatResponse(
            model=str(data.get("model") or model.name),
            content=cleaned_content,
            raw_content=raw_content,
            thinking=thinking,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            eval_duration_ns=eval_duration_ns,
            tokens_per_sec=tokens_per_sec,
            used_fallback_tools=used_fallback_tools,
            finish_reason=str(data.get("finish_reason") or data.get("done_reason") or ""),
        )

    def unload_model(self, model_name: str) -> bool:
        """Unload model weights from unified memory using `keep_alive: 0`."""
        try:
            resp = self._client.post(
                "/api/generate",
                json={"model": model_name, "prompt": "", "keep_alive": 0},
            )
            return 200 <= resp.status_code < 300
        except httpx.HTTPError as exc:
            raise OllamaError(f"Failed to unload model {model_name}: {exc}") from exc


class GeminiClient(OllamaClient):
    """Gemini API client using Google's native `:generateContent` REST endpoint."""

    API_BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        host: str = API_BASE,
        timeout_sec: float = 600.0,
        http_client: httpx.Client | None = None,
        api_key: str | None = None,
        safety_settings: list[SafetySetting | dict[str, str]] | None = None,
    ) -> None:
        super().__init__(host=host, timeout_sec=timeout_sec, http_client=http_client)
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        self._safety_settings: list[dict[str, str]] = [
            item.model_dump() if isinstance(item, SafetySetting) else dict(item)
            for item in (safety_settings or [])
        ]

    def _api_headers(self) -> dict[str, str]:
        if not self._api_key:
            raise GeminiError("Set the GEMINI_API_KEY environment variable to use Gemini.")
        return {"x-goog-api-key": self._api_key}

    def ping(self) -> tuple[bool, str | None]:
        """Check Gemini API reachability and API-key validity."""
        try:
            response = self._client.get(
                "/models?pageSize=1",
                headers=self._api_headers(),
            )
        except (httpx.HTTPError, GeminiError) as exc:
            return False, str(exc)
        if response.status_code == 200:
            return True, "Gemini API reachable"
        return False, f"HTTP {response.status_code}: {response.text[:500]}"

    def check_models(self, models: list[ModelSpec]) -> list[ModelAvailability]:
        """Check that the configured Gemini model IDs are available to this key."""
        results: list[ModelAvailability] = []
        for model in models:
            try:
                response = self._client.get(
                    f"/models/{quote(model.name, safe='')}",
                    headers=self._api_headers(),
                )
            except httpx.HTTPError as exc:
                raise GeminiError(f"Failed to check Gemini model {model.name}: {exc}") from exc
            if response.status_code == 200:
                model_name = response.json().get("name") or model.name
                results.append(
                    ModelAvailability(
                        name=model.name,
                        matched_tag=str(model_name).removeprefix("models/"),
                        available=True,
                    )
                )
            elif response.status_code == 404:
                results.append(ModelAvailability(name=model.name, available=False))
            else:
                raise GeminiError(
                    f"Gemini model check failed for {model.name}: "
                    f"HTTP {response.status_code}: {response.text[:1000]}"
                )
        return results

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_body = dict(payload)
        model_name = str(request_body.pop("_mini_crs_model", "")).strip()
        if not model_name:
            raise GeminiError("Missing Gemini model name for :generateContent request.")
        start = time.perf_counter()
        try:
            response = self._client.post(
                f"/models/{quote(model_name, safe='')}:generateContent",
                json=request_body,
                headers=self._api_headers(),
            )
        except httpx.HTTPError as exc:
            raise GeminiError(f"Gemini API request failed: {exc}") from exc
        if response.status_code >= 400:
            raise GeminiError(
                f"Gemini API HTTP {response.status_code}: {response.text[:1000]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise GeminiError("Gemini returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise GeminiError("Gemini returned an unexpected response.")
        data["_mini_crs_eval_duration_ns"] = max(
            int((time.perf_counter() - start) * 1_000_000_000), 1
        )
        return data

    def _build_chat_payload(
        self,
        model: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        keep_alive: str | int | None,
        think: bool | None,
        num_predict: int | None,
        response_format: str | dict[str, Any] | None,
    ) -> dict[str, Any]:
        del keep_alive
        system_instruction, contents = _build_gemini_contents(messages)
        generation_config: dict[str, Any] = {
            "maxOutputTokens": num_predict or model.num_predict,
            "temperature": model.temperature,
        }
        effective_think = model.think if think is None else think
        if effective_think is not None:
            generation_config["thinkingConfig"] = {
                "thinkingLevel": "HIGH" if effective_think else "LOW",
                "includeThoughts": True,
            }
        if response_format == "json" or (
            isinstance(response_format, dict)
            and response_format.get("type") == "json_object"
        ):
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "_mini_crs_model": model.name,
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction
        if tools:
            gemini_tools = _build_gemini_tools(tools)
            if gemini_tools:
                payload["tools"] = gemini_tools

        effective_safety = (
            [s.model_dump() for s in model.safety_settings]
            if model.safety_settings is not None
            else self._safety_settings
        )
        if effective_safety:
            payload["safetySettings"] = effective_safety
        return payload

    def _parse_chat_response(
        self,
        model: ModelSpec,
        data: dict[str, Any],
        used_fallback_tools: bool,
    ) -> ChatResponse:
        usage = data.get("usageMetadata") or {}
        if not isinstance(usage, dict):
            usage = {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )

        candidates = data.get("candidates")
        prompt_feedback = data.get("promptFeedback") or {}
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            block_reason = (
                str(prompt_feedback.get("blockReason") or "").strip().upper()
                if isinstance(prompt_feedback, dict)
                else ""
            )
            if block_reason:
                finish_reason = f"content_filter: {block_reason}"
                _LOGGER.warning(
                    "Gemini prompt blocked by safety/content filter: finish_reason=%r usage=%s",
                    finish_reason,
                    usage,
                )
                return super()._parse_chat_response(
                    model,
                    {
                        "model": data.get("modelVersion") or model.name,
                        "finish_reason": finish_reason,
                        "message": {"content": "", "thinking": "", "tool_calls": None},
                        "prompt_eval_count": prompt_tokens,
                        "eval_count": completion_tokens,
                        "eval_duration": data.get("_mini_crs_eval_duration_ns"),
                    },
                    used_fallback_tools,
                )
            raise GeminiError("Gemini response is missing candidates.")

        candidate = candidates[0]
        finish_reason = _map_gemini_finish_reason(candidate.get("finishReason"))
        finish_message = str(candidate.get("finishMessage") or "").strip()
        content_obj = candidate.get("content") or {}
        parts = content_obj.get("parts") if isinstance(content_obj, dict) else []
        if not isinstance(parts, list):
            parts = []

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        part_keys: set[str] = set()

        for part in parts:
            if not isinstance(part, dict):
                continue
            part_keys.update(part.keys())
            raw_text = part.get("text")
            if isinstance(raw_text, str):
                if part.get("thought") is True:
                    thinking_parts.append(raw_text)
                else:
                    text_parts.append(raw_text)
            fn_call = part.get("functionCall")
            if isinstance(fn_call, dict):
                fn_name = str(fn_call.get("name") or "").strip()
                if fn_name:
                    call_entry: dict[str, Any] = {
                        "id": str(fn_call.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": fn_call.get("args") or {},
                        },
                    }
                    sig = part.get("thoughtSignature") or part.get("thought_signature")
                    if isinstance(sig, str) and sig:
                        call_entry["extra_content"] = {
                            "google": {"thought_signature": sig}
                        }
                    tool_calls.append(call_entry)

        content_text = "".join(text_parts)
        thinking_text = "\n".join(thinking_parts)
        if not content_text.strip() and not tool_calls:
            extra_hint = ""
            if finish_reason == "length":
                extra_hint = " (reasoning tokens may have exhausted maxOutputTokens/num_predict)"
            elif finish_reason.startswith("content_filter"):
                extra_hint = " (response blocked by safety/content filter)"
            msg_note = f" finish_message={finish_message!r}" if finish_message else ""
            _LOGGER.warning(
                "Gemini returned no assistant text%s: finish_reason=%r%s "
                "part_fields=%s content_length=%s usage=%s",
                extra_hint,
                finish_reason or None,
                msg_note,
                sorted(part_keys),
                len(content_text),
                usage,
            )

        return super()._parse_chat_response(
            model,
            {
                "model": data.get("modelVersion") or model.name,
                "finish_reason": finish_reason,
                "message": {
                    "content": content_text,
                    "thinking": thinking_text,
                    "tool_calls": tool_calls or None,
                },
                "prompt_eval_count": prompt_tokens,
                "eval_count": completion_tokens,
                "eval_duration": data.get("_mini_crs_eval_duration_ns"),
            },
            used_fallback_tools,
        )

    def unload_model(self, model_name: str) -> bool:
        """Remote Gemini models do not need local unloading."""
        del model_name
        return False
