import json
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


async def chat(
    messages: list[dict],
    tools: list[dict],
    transport: httpx.AsyncBaseTransport | None = None,
) -> LlmReply:
    payload = {"model": "qwen3.5:2b", "messages": messages}
    if tools:
        payload["tools"] = tools
    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.post("http://localhost:11434/v1/chat/completions", json=payload)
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
