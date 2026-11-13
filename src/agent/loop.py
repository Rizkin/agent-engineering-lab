import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from llm import LlmReply, ToolCall

Chat = Callable[[list[dict], list[dict]], Awaitable[LlmReply]]


class RetryableToolError(Exception):
    pass


Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class Tool:
    name: str
    schema: dict
    run: Callable[..., Awaitable[object]]


@dataclass(frozen=True)
class Answered:
    content: str | None
    steps: int


@dataclass(frozen=True)
class StepLimitReached:
    steps: int


RunResult = Answered | StepLimitReached


async def run_agent(
    question: str,
    tools: list[Tool],
    chat: Chat,
    *,
    max_steps: int = 10,
    tool_timeout: float = 30.0,
    max_attempts: int = 3,
    max_concurrency: int = 4,
    backoff_base: float = 0.5,
    sleep: Sleep = asyncio.sleep,
) -> RunResult:
    registry = {tool.name: tool for tool in tools}
    schemas = [tool.schema for tool in tools]
    messages: list[dict] = [{"role": "user", "content": question}]
    retry = _Retry(tool_timeout, max_attempts, backoff_base, sleep, asyncio.Semaphore(max_concurrency))
    for steps in range(1, max_steps + 1):
        reply = await chat(messages, schemas)
        if not reply.tool_calls:
            return Answered(content=reply.content, steps=steps)
        messages.append(_assistant_message(reply))
        contents = await asyncio.gather(
            *(_execute(registry, tool_call, retry) for tool_call in reply.tool_calls)
        )
        for tool_call, content in zip(reply.tool_calls, contents):
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": content})
    return StepLimitReached(steps=max_steps)


@dataclass(frozen=True)
class _Retry:
    tool_timeout: float
    max_attempts: int
    backoff_base: float
    sleep: Sleep
    slots: asyncio.Semaphore


async def _execute(registry: dict[str, Tool], tool_call: ToolCall, retry: _Retry) -> str:
    tool = registry.get(tool_call.name)
    if tool is None:
        return _error(f"unknown tool: {tool_call.name}")
    try:
        inspect.signature(tool.run).bind(**tool_call.arguments)
    except TypeError:
        return _error(f"invalid arguments for {tool.name}")
    for attempt in range(retry.max_attempts):
        try:
            async with retry.slots, asyncio.timeout(retry.tool_timeout):
                return json.dumps(await tool.run(**tool_call.arguments))
        except TimeoutError:
            return _error(f"{tool.name} timed out after {retry.tool_timeout}s")
        except RetryableToolError as exc:
            if attempt == retry.max_attempts - 1:
                return _error(f"{tool.name} failed: {exc}")
            await retry.sleep(retry.backoff_base * 2**attempt)
        except Exception as exc:
            return _error(f"{tool.name} failed: {exc}")
    raise AssertionError("max_attempts must be at least 1")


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
