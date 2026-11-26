"""LLM client abstractions for Mini-CRS."""

from mini_crs.llm.ollama_client import (
    ChatResponse,
    ModelAvailability,
    OllamaClient,
    OllamaError,
    ToolCall,
    build_fallback_tool_prompt,
    parse_fallback_tool_calls,
    prepare_fallback_messages,
    strip_thinking_tags,
)

__all__ = [
    "ChatResponse",
    "ModelAvailability",
    "OllamaClient",
    "OllamaError",
    "ToolCall",
    "build_fallback_tool_prompt",
    "parse_fallback_tool_calls",
    "prepare_fallback_messages",
    "strip_thinking_tags",
]
