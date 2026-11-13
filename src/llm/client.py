import json
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class LlmReply:
    content: str | None
    tool_calls: list[ToolCall]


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
    choice = response.json()["choices"][0]
    message = choice["message"]
    tool_calls = [
        ToolCall(
            id=raw["id"],
            name=raw["function"]["name"],
            arguments=json.loads(raw["function"]["arguments"]),
        )
        for raw in message.get("tool_calls") or []
    ]
    return LlmReply(content=message.get("content"), tool_calls=tool_calls)
