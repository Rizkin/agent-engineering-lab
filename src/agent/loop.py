import asyncio
import inspect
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


async def run_agent(
    question: str, tools: list[Tool], chat: Chat, *, tool_timeout: float = 30.0
) -> Answered:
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
            content = await _execute(registry, tool_call, tool_timeout)
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": content})


async def _execute(registry: dict[str, Tool], tool_call: ToolCall, tool_timeout: float) -> str:
    tool = registry.get(tool_call.name)
    if tool is None:
        return _error(f"unknown tool: {tool_call.name}")
    try:
        inspect.signature(tool.run).bind(**tool_call.arguments)
    except TypeError:
        return _error(f"invalid arguments for {tool.name}")
    try:
        async with asyncio.timeout(tool_timeout):
            return json.dumps(await tool.run(**tool_call.arguments))
    except TimeoutError:
        return _error(f"{tool.name} timed out after {tool_timeout}s")
    except Exception as exc:
        return _error(f"{tool.name} failed: {exc}")


def _error(message: str) -> str:
    return json.dumps({"error": message})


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
