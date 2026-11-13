import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from llm import LlmReply, ToolCall

Chat = Callable[[list[dict], list[dict]], Awaitable[LlmReply]]


@dataclass(frozen=True)
class Tool:
    name: str
    schema: dict
    run: Callable[..., Awaitable[object]]


@dataclass(frozen=True)
class Answered:
    content: str | None
    steps: int


async def run_agent(question: str, tools: list[Tool], chat: Chat) -> Answered:
    registry = {tool.name: tool for tool in tools}
    schemas = [tool.schema for tool in tools]
    messages: list[dict] = [{"role": "user", "content": question}]
    steps = 0
    while True:
        reply = await chat(messages, schemas)
        steps += 1
        if not reply.tool_calls:
            return Answered(content=reply.content, steps=steps)
        messages.append(_assistant_message(reply))
        for tool_call in reply.tool_calls:
            result = await registry[tool_call.name].run(**tool_call.arguments)
            messages.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result)}
            )


def _assistant_message(reply: LlmReply) -> dict:
    return {
        "role": "assistant",
        "content": reply.content,
        "tool_calls": [_wire_tool_call(tool_call) for tool_call in reply.tool_calls],
    }


def _wire_tool_call(tool_call: ToolCall) -> dict:
    return {
        "id": tool_call.id,
        "type": "function",
        "function": {"name": tool_call.name, "arguments": json.dumps(tool_call.arguments)},
    }
