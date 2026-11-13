import json
import os
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class LlmReply:
    content: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    usage: Usage | None


DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_API_KEY = "ollama"
DEFAULT_MODEL = "qwen3.5:2b"
READ_TIMEOUT_SECONDS = 120  # local 2B models exceed httpx's 5s default on first load


async def chat(
    messages: list[dict],
    tools: list[dict],
    transport: httpx.AsyncBaseTransport | None = None,
) -> LlmReply:
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)
    api_key = os.environ.get("LLM_API_KEY", DEFAULT_API_KEY)
    model = os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    payload = {"model": model, "messages": messages}
    if tools:
        payload["tools"] = tools
    async with httpx.AsyncClient(transport=transport, timeout=READ_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
        )
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    message = choice["message"]
    tool_calls = [
        ToolCall(
            id=raw["id"],
            name=raw["function"]["name"],
            arguments=json.loads(raw["function"]["arguments"]),
        )
        for raw in message.get("tool_calls") or []
    ]
    usage_raw = body.get("usage")
    usage = Usage(
        prompt_tokens=usage_raw["prompt_tokens"],
        completion_tokens=usage_raw["completion_tokens"],
    ) if usage_raw else None
    return LlmReply(
        content=message.get("content"),
        tool_calls=tool_calls,
        finish_reason=choice.get("finish_reason"),
        usage=usage,
    )
