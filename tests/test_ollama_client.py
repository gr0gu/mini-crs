"""Unit tests for OllamaClient native tools, fallback JSON tools, thinking tags, and telemetry."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from mini_crs.config import ModelSpec
from mini_crs.llm.ollama_client import (
    GeminiClient,
    OllamaClient,
    mask_secret,
    parse_fallback_tool_calls,
    prepare_fallback_messages,
    strip_thinking_tags,
)

SAMPLE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file range",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    }
]


def _gemma_spec() -> ModelSpec:
    return ModelSpec(
        name="gemma4:26b-mlx",
        arch_label="26B-A4B MLX",
        runtime="MLX",
        num_ctx=32768,
        supports_native_tools=True,
        thinking_format="gemma4",
        temperature=0.2,
    )


def _xploiter_spec() -> ModelSpec:
    return ModelSpec(
        name="xploiter/the-xploiter",
        arch_label="9.2GB Security",
        runtime="GGUF",
        num_ctx=16384,
        supports_native_tools=False,
        thinking_format="none",
        temperature=0.2,
    )


def test_mask_secret_preserves_only_suffix() -> None:
    assert mask_secret("") == ""
    assert mask_secret("abcd") == "****"
    assert mask_secret("my-api-key", visible_chars=4) == "******-key"
    assert mask_secret("secret", visible_chars=0) == "******"


def test_strip_thinking_tags_qwen_gemma_and_native() -> None:
    qwen_raw = "<think>Check bounds before memcpy.\nLine 42 looks bad.</think>\n--- a/a.c\n+++ b/a.c\n"
    cleaned, thought = strip_thinking_tags(qwen_raw)
    assert cleaned == "--- a/a.c\n+++ b/a.c"
    assert "Line 42 looks bad." in thought

    qwen_unclosed = "Prefix\n<think>Trailing reasoning never closed"
    cleaned_u, thought_u = strip_thinking_tags(qwen_unclosed)
    assert cleaned_u == "Prefix"
    assert "Trailing reasoning never closed" in thought_u

    gemma_raw = "<|channel>thought\nInspecting stack frame\n<channel|>\nFinal diff here"
    cleaned_g, thought_g = strip_thinking_tags(gemma_raw, native_thinking="Native thought")
    assert cleaned_g == "Final diff here"
    assert "Native thought" in thought_g
    assert "Inspecting stack frame" in thought_g

    gemma_unclosed = "<|channel>thought\nPartial trace"
    cleaned_gu, thought_gu = strip_thinking_tags(gemma_unclosed)
    assert cleaned_gu == ""
    assert thought_gu == "Partial trace"


def test_parse_fallback_tool_calls_single_multiple_fenced_and_malformed() -> None:
    text = (
        "Let me inspect two files.\n"
        "<tool_call>\n"
        "```json\n"
        '{"name": "read_file", "arguments": {"path": "/src/a.c", "start_line": 1, "end_line": 20}}\n'
        "```\n"
        "</tool_call>\n"
        "<tool_call>{\"name\": \"search_code\", \"arguments\": \"{\\\"query\\\": \\\"strcpy\\\"}\"}</tool_call>\n"
        "<tool_call>{bad json}</tool_call>\n"
        "Done."
    )
    cleaned, calls = parse_fallback_tool_calls(text)
    assert len(calls) == 2
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "/src/a.c", "start_line": 1, "end_line": 20}
    assert calls[1].name == "search_code"
    assert calls[1].arguments == {"query": "strcpy"}
    # Malformed block is preserved rather than crashing
    assert "<tool_call>{bad json}</tool_call>" in cleaned
    assert "Done." in cleaned


def test_prepare_fallback_messages_converts_tool_history() -> None:
    msgs = [
        {"role": "system", "content": "You are a security engineer."},
        {"role": "user", "content": "Find the bug."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "/src/x.c"}}}
            ],
        },
        {"role": "tool", "name": "read_file", "content": "1: int main() {}"},
    ]
    converted = prepare_fallback_messages(msgs, SAMPLE_TOOLS)
    assert converted[0]["role"] == "system"
    assert "Available tools:" in converted[0]["content"]
    assert converted[2]["role"] == "assistant"
    assert "<tool_call>" in converted[2]["content"]
    assert converted[3]["role"] == "user"
    assert "[TOOL_RESULT name=read_file]" in converted[3]["content"]


def test_native_tool_chat_and_tok_per_sec() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "model": "gemma4:26b-mlx",
                "message": {
                    "role": "assistant",
                    "content": "<|channel>thought\nLet's read the file\n<channel|>",
                    "thinking": "Native summary",
                    "tool_calls": [
                        {
                            "id": "tc_1",
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "/src/fuzz.c", "start_line": 1, "end_line": 50},
                            },
                        }
                    ],
                },
                "prompt_eval_count": 200,
                "eval_count": 100,
                "eval_duration": 2_000_000_000,
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        client = OllamaClient(http_client=http_client)
        resp = client.chat(
            model=_gemma_spec(),
            messages=[{"role": "user", "content": "Inspect fuzz target"}],
            tools=SAMPLE_TOOLS,
            think=False,
            num_predict=512,
            response_format="json",
        )

    assert len(captured) == 1
    assert captured[0]["options"]["num_ctx"] == 32768
    assert captured[0]["options"]["num_predict"] == 512
    assert captured[0]["think"] is False
    assert captured[0]["format"] == "json"
    assert captured[0]["tools"] == SAMPLE_TOOLS
    assert resp.used_fallback_tools is False
    assert resp.tool_calls[0].name == "read_file"
    assert resp.total_tokens == 300
    assert resp.tokens_per_sec == 50.0
    assert "Native summary" in resp.thinking
    assert "Let's read the file" in resp.thinking
    assert resp.content == ""


def test_xploiter_uses_prompt_json_fallback() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "model": "xploiter/the-xploiter",
                "message": {
                    "role": "assistant",
                    "content": (
                        "Checking source.\n"
                        '<tool_call>{"name": "read_file", "arguments": {"path": "/src/vuln.c"}}</tool_call>'
                    ),
                },
                "prompt_eval_count": 120,
                "eval_count": 40,
                "eval_duration": 1_000_000_000,
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        client = OllamaClient(http_client=http_client)
        resp = client.chat(
            model=_xploiter_spec(),
            messages=[{"role": "user", "content": "Analyze crash"}],
            tools=SAMPLE_TOOLS,
        )

    assert "tools" not in captured[0]
    assert "think" not in captured[0]
    assert captured[0]["options"]["num_ctx"] == 16384
    assert captured[0]["options"]["num_predict"] == 4096
    assert captured[0]["messages"][0]["role"] == "system"
    assert resp.used_fallback_tools is True
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file"
    assert resp.content == "Checking source."


def test_runtime_auto_fallback_on_does_not_support_tools_and_caching() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if "tools" in body:
            return httpx.Response(
                400,
                json={"error": "registry.ollama.ai/library/custom:latest does not support tools"},
            )
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {
                    "role": "assistant",
                    "content": '<tool_call>{"name": "read_file", "arguments": {"path": "/src/x.c"}}</tool_call>',
                },
                "prompt_eval_count": 50,
                "eval_count": 25,
                "eval_duration": 500_000_000,
            },
        )

    spec = _gemma_spec().model_copy(update={"name": "custom-model:latest"})
    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        client = OllamaClient(http_client=http_client)
        resp1 = client.chat(spec, [{"role": "user", "content": "Hi"}], tools=SAMPLE_TOOLS)
        resp2 = client.chat(spec, [{"role": "user", "content": "Again"}], tools=SAMPLE_TOOLS)

    # First call: 1 failed native attempt + 1 fallback retry = 2 requests
    # Second call: cached fallback directly = 1 request (total 3)
    assert len(calls) == 3
    assert "tools" in calls[0]
    assert "tools" not in calls[1]
    assert "tools" not in calls[2]
    assert resp1.used_fallback_tools is True
    assert resp2.used_fallback_tools is True
    assert resp2.tool_calls[0].name == "read_file"


def test_check_models_and_unload_model() -> None:
    seen_requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8")) if request.content else None
        seen_requests.append((request.method, request.url.path, payload))
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "gemma4:12b-mlx", "size": 7_700_000_000},
                        {"name": "xploiter/the-xploiter:latest", "size": 9_200_000_000},
                    ]
                },
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        client = OllamaClient(http_client=http_client)
        avail = client.check_models(
            [
                _gemma_spec().model_copy(update={"name": "gemma4:12b-mlx"}),
                _xploiter_spec(),
                _gemma_spec().model_copy(update={"name": "qwen3:30b"}),
            ]
        )
        assert [a.available for a in avail] == [True, True, False]
        assert avail[1].matched_tag == "xploiter/the-xploiter:latest"

        unloaded = client.unload_model("gemma4:12b-mlx")
        assert unloaded is True

    assert seen_requests[-1] == (
        "POST",
        "/api/generate",
        {"model": "gemma4:12b-mlx", "prompt": "", "keep_alive": 0},
    )


def test_gemini_api_auth_function_call_and_high_thinking() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.method == "GET":
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"models": []})
            return httpx.Response(200, json={"name": "models/gemini-4-helium"})
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-4-helium",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Inspect the source first.", "thought": True},
                                {
                                    "functionCall": {
                                        "id": "call_1",
                                        "name": "read_file",
                                        "args": {"path": "/src/vuln.c"},
                                    }
                                },
                            ],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 40,
                    "candidatesTokenCount": 8,
                    "thoughtsTokenCount": 4,
                },
            },
        )

    spec = ModelSpec(
        name="gemini-4-helium",
        provider="gemini",
        arch_label="Gemini 4 Helium",
        runtime="API",
        num_ctx=32768,
        num_predict=512,
        thinking_format="gemini4",
        think=True,
    )
    safety = [
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"}
    ]
    transport = httpx.MockTransport(handler)
    with httpx.Client(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        transport=transport,
    ) as http_client:
        client = GeminiClient(
            api_key="test-key",
            http_client=http_client,
            safety_settings=safety,
        )
        assert client.ping() == (True, "Gemini API reachable")
        availability = client.check_models([spec])
        response = client.chat(
            spec,
            [
                {"role": "system", "content": "Use the code tools."},
                {"role": "user", "content": "Inspect the vulnerability."},
            ],
            tools=SAMPLE_TOOLS,
        )
        client.chat(
            spec,
            [{"role": "user", "content": "Return JSON."}],
            think=False,
            response_format="json",
        )

    assert availability[0].available is True
    assert availability[0].matched_tag == "gemini-4-helium"
    assert captured[0].headers["x-goog-api-key"] == "test-key"
    chat_request = captured[-2]
    assert chat_request.url.path.endswith("/models/gemini-4-helium:generateContent")
    assert chat_request.headers["x-goog-api-key"] == "test-key"
    payload = json.loads(chat_request.content.decode("utf-8"))
    assert "_mini_crs_model" not in payload
    assert payload["systemInstruction"] == {"parts": [{"text": "Use the code tools."}]}
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "Inspect the vulnerability."}]}
    ]
    assert payload["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "HIGH",
        "includeThoughts": True,
    }
    assert payload["generationConfig"]["maxOutputTokens"] == 512
    assert payload["safetySettings"] == safety
    assert payload["tools"][0]["functionDeclarations"][0]["name"] == "read_file"
    assert response.tool_calls[0].name == "read_file"
    assert response.tool_calls[0].arguments == {"path": "/src/vuln.c"}
    assert response.thinking == "Inspect the source first."
    assert response.total_tokens == 52
    low_effort_payload = json.loads(captured[-1].content.decode("utf-8"))
    assert low_effort_payload["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "LOW"
    assert low_effort_payload["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_api_fails_explicitly_without_key(monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = GeminiClient()

    ok, detail = client.ping()

    assert ok is False
    assert detail is not None
    assert "GEMINI_API_KEY" in detail


def test_gemini_empty_response_logs_metadata(caplog: Any) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-4-helium",
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {"role": "model", "parts": []},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 0,
                    "thoughtsTokenCount": 1024,
                },
            },
        )

    spec = ModelSpec(
        name="gemini-4-helium",
        provider="gemini",
        arch_label="Gemini 4 Helium",
        runtime="API",
        num_ctx=32768,
    )
    with httpx.Client(
        base_url=GeminiClient.API_BASE,
        transport=httpx.MockTransport(handler),
    ) as http_client:
        client = GeminiClient(api_key="test-key", http_client=http_client)
        caplog.set_level(logging.WARNING, logger="mini_crs.llm.ollama_client")
        resp = client.chat(spec, [{"role": "user", "content": "do-not-log-this-prompt"}])

    assert resp.finish_reason == "length"
    assert resp.completion_tokens == 1024
    assert "finish_reason='length'" in caplog.text
    assert "reasoning tokens may have exhausted maxOutputTokens" in caplog.text
    assert "do-not-log-this-prompt" not in caplog.text


def test_gemini_multiturn_tool_replay_preserves_thought_signature_and_groups_responses() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if len(captured_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "modelVersion": "gemini-4-helium",
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "id": "call_sig_1",
                                            "name": "read_file",
                                            "args": {"path": "/src/vuln.c"},
                                        },
                                        "thoughtSignature": "sig_abc123",
                                    }
                                ],
                            },
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-4-helium",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"role": "model", "parts": [{"text": "Done."}]},
                    }
                ],
                "usageMetadata": {"promptTokenCount": 45, "candidatesTokenCount": 5},
            },
        )

    spec = ModelSpec(
        name="gemini-4-helium",
        provider="gemini",
        arch_label="Gemini 4 Helium",
        runtime="API",
        num_ctx=32768,
        num_predict=4096,
        thinking_format="gemini4",
        think=True,
    )
    with httpx.Client(
        base_url=GeminiClient.API_BASE,
        transport=httpx.MockTransport(handler),
    ) as http_client:
        client = GeminiClient(api_key="test-key", http_client=http_client)
        first = client.chat(
            spec,
            [{"role": "user", "content": "Inspect /src/vuln.c"}],
            tools=SAMPLE_TOOLS,
        )
        tc = first.tool_calls[0]
        assert tc.extra_content == {"google": {"thought_signature": "sig_abc123"}}
        second = client.chat(
            spec,
            [
                {"role": "user", "content": "Inspect /src/vuln.c"},
                {
                    "role": "assistant",
                    "content": first.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                            "extra_content": tc.extra_content,
                        }
                    ],
                },
                {"role": "tool", "name": tc.name, "content": "1: int main() {}"},
                {"role": "tool", "name": "search_code", "content": "no match"},
            ],
            tools=SAMPLE_TOOLS,
        )

    assert second.finish_reason == "stop"
    replayed = captured_payloads[1]["contents"]
    assert replayed[1]["role"] == "model"
    assert replayed[1]["parts"][0]["functionCall"] == {
        "name": "read_file",
        "args": {"path": "/src/vuln.c"},
    }
    assert replayed[1]["parts"][0]["thoughtSignature"] == "sig_abc123"
    # Consecutive tool messages are grouped into one user turn
    assert replayed[2]["role"] == "user"
    assert len(replayed[2]["parts"]) == 2
    assert replayed[2]["parts"][0]["functionResponse"]["name"] == "read_file"
    assert replayed[2]["parts"][1]["functionResponse"]["name"] == "search_code"


def test_gemini_safety_and_prompt_block_set_content_filter_reason(caplog: Any) -> None:
    responses = iter(
        [
            {
                "modelVersion": "gemini-4-helium",
                "candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 0},
            },
            {
                "promptFeedback": {"blockReason": "SAFETY"},
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 0},
            },
        ]
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(responses))

    spec = ModelSpec(
        name="gemini-4-helium",
        provider="gemini",
        arch_label="Gemini 4 Helium",
        runtime="API",
        num_ctx=32768,
    )
    with httpx.Client(
        base_url=GeminiClient.API_BASE,
        transport=httpx.MockTransport(handler),
    ) as http_client:
        client = GeminiClient(api_key="test-key", http_client=http_client)
        caplog.set_level(logging.WARNING, logger="mini_crs.llm.ollama_client")
        r1 = client.chat(spec, [{"role": "user", "content": "hello"}])
        r2 = client.chat(spec, [{"role": "user", "content": "hello"}])

    assert r1.finish_reason == "content_filter: SAFETY"
    assert r2.finish_reason == "content_filter: SAFETY"
    assert "safety/content filter" in caplog.text
    assert "prompt blocked by safety/content filter" in caplog.text


def test_runtime_auto_fallback_on_does_not_support_thinking_and_caching() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if "think" in body:
            return httpx.Response(
                400,
                json={"error": "model does not support thinking"},
            )
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": "No-think ok"},
                "prompt_eval_count": 20,
                "eval_count": 10,
                "eval_duration": 250_000_000,
            },
        )

    spec = _xploiter_spec().model_copy(update={"name": "no-think-model:latest", "think": True})
    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://localhost:11434", transport=transport) as http_client:
        client = OllamaClient(http_client=http_client)
        resp1 = client.chat(spec, [{"role": "user", "content": "Hi"}])
        resp2 = client.chat(spec, [{"role": "user", "content": "Again"}])

    assert len(calls) == 3
    assert calls[0]["think"] is True
    assert "think" not in calls[1]
    assert "think" not in calls[2]
    assert resp1.content == "No-think ok"
    assert resp2.content == "No-think ok"
