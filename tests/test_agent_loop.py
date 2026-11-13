import asyncio
import json

import pytest

from agent import Answered, RetryableToolError, StepLimitReached, Tool, run_agent
from llm import LlmReply, ToolCall


def answer(text: str) -> LlmReply:
    return LlmReply(content=text, tool_calls=[], finish_reason="stop", usage=None)


def call(*calls: ToolCall) -> LlmReply:
    return LlmReply(content=None, tool_calls=list(calls), finish_reason="tool_calls", usage=None)


class ScriptedChat:
    def __init__(self, *replies: LlmReply):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    async def __call__(self, messages, tools):
        self.seen.append([dict(message) for message in messages])
        return self.replies.pop(0)


def echo_tool(name: str = "echo") -> Tool:
    async def run(text: str):
        return {"echo": text}

    schema = {"type": "function", "function": {"name": name, "parameters": {}}}
    return Tool(name=name, schema=schema, run=run)


async def test_returns_final_content_when_model_calls_no_tools():
    chat = ScriptedChat(answer("42"))

    result = await run_agent("what is 6*7?", [], chat)

    assert result == Answered(content="42", steps=1)


async def test_feeds_tool_result_back_as_tool_message_then_answers():
    chat = ScriptedChat(
        call(ToolCall(id="c1", name="echo", arguments={"text": "hi"})),
        answer("done"),
    )

    result = await run_agent("say hi", [echo_tool()], chat)

    assert result == Answered(content="done", steps=2)
    second_request = chat.seen[1]
    assert second_request[-1] == {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"echo": "hi"})}
    assert second_request[-2]["tool_calls"][0]["id"] == "c1"


def tool_message_for(chat: ScriptedChat, call_id: str) -> dict:
    return next(m for m in chat.seen[1] if m.get("tool_call_id") == call_id)


async def test_unknown_tool_name_becomes_error_message_and_loop_continues():
    chat = ScriptedChat(call(ToolCall(id="c1", name="nope", arguments={})), answer("recovered"))

    result = await run_agent("q", [echo_tool()], chat)

    assert result == Answered(content="recovered", steps=2)
    assert json.loads(tool_message_for(chat, "c1")["content"]) == {"error": "unknown tool: nope"}


async def test_malformed_arguments_become_error_message_and_loop_continues():
    chat = ScriptedChat(
        call(ToolCall(id="c1", name="echo", arguments={"wrong": 1})), answer("recovered")
    )

    result = await run_agent("q", [echo_tool()], chat)

    assert result == Answered(content="recovered", steps=2)
    assert json.loads(tool_message_for(chat, "c1")["content"]) == {"error": "invalid arguments for echo"}


async def test_timed_out_tool_is_cancelled_and_model_sees_timeout_error():
    cancelled = asyncio.Event()

    async def hang():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    slow = Tool(name="slow", schema={}, run=hang)
    chat = ScriptedChat(call(ToolCall(id="c1", name="slow", arguments={})), answer("gave up"))

    result = await run_agent("q", [slow], chat, tool_timeout=0.01)

    assert result == Answered(content="gave up", steps=2)
    assert cancelled.is_set()
    assert json.loads(tool_message_for(chat, "c1")["content"]) == {"error": "slow timed out after 0.01s"}


class FlakyTool:
    def __init__(self, failures: int, error: Exception):
        self.failures = failures
        self.error = error
        self.attempts = 0

    async def run(self):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise self.error
        return {"ok": True}

    def as_tool(self) -> Tool:
        return Tool(name="flaky", schema={}, run=self.run)


class RecordedSleep:
    def __init__(self):
        self.delays: list[float] = []

    async def __call__(self, delay: float):
        self.delays.append(delay)


async def test_retryable_failure_is_retried_with_exponential_backoff():
    flaky = FlakyTool(failures=2, error=RetryableToolError("busy"))
    sleep = RecordedSleep()
    chat = ScriptedChat(call(ToolCall(id="c1", name="flaky", arguments={})), answer("done"))

    await run_agent("q", [flaky.as_tool()], chat, sleep=sleep, backoff_base=0.5)

    assert json.loads(tool_message_for(chat, "c1")["content"]) == {"ok": True}
    assert sleep.delays == [0.5, 1.0]


async def test_retries_stop_after_max_attempts_and_model_sees_the_error():
    flaky = FlakyTool(failures=99, error=RetryableToolError("busy"))
    sleep = RecordedSleep()
    chat = ScriptedChat(call(ToolCall(id="c1", name="flaky", arguments={})), answer("done"))

    await run_agent("q", [flaky.as_tool()], chat, sleep=sleep, backoff_base=1.0, max_attempts=4)

    assert json.loads(tool_message_for(chat, "c1")["content"]) == {"error": "flaky failed: busy"}
    assert sleep.delays == [1.0, 2.0, 4.0]


async def test_non_retryable_failure_is_not_retried():
    flaky = FlakyTool(failures=99, error=ValueError("bad input"))
    sleep = RecordedSleep()
    chat = ScriptedChat(call(ToolCall(id="c1", name="flaky", arguments={})), answer("done"))

    await run_agent("q", [flaky.as_tool()], chat, sleep=sleep)

    assert json.loads(tool_message_for(chat, "c1")["content"]) == {"error": "flaky failed: bad input"}
    assert sleep.delays == []


class ConcurrencyProbe:
    def __init__(self):
        self.in_flight = 0
        self.peak = 0

    async def run(self, n: int):
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        return {"n": n}

    def as_tool(self) -> Tool:
        return Tool(name="probe", schema={}, run=self.run)


def probe_calls(count: int) -> LlmReply:
    return call(*(ToolCall(id=f"c{n}", name="probe", arguments={"n": n}) for n in range(count)))


async def test_parallel_tool_calls_never_exceed_concurrency_limit():
    probe = ConcurrencyProbe()
    chat = ScriptedChat(probe_calls(6), answer("done"))

    await run_agent("q", [probe.as_tool()], chat, max_concurrency=2)

    assert probe.peak == 2


async def test_parallel_tool_results_keep_call_order():
    probe = ConcurrencyProbe()
    chat = ScriptedChat(probe_calls(3), answer("done"))

    await run_agent("q", [probe.as_tool()], chat, max_concurrency=3)

    tool_messages = [m for m in chat.seen[1] if m["role"] == "tool"]
    assert [(m["tool_call_id"], json.loads(m["content"])) for m in tool_messages] == [
        ("c0", {"n": 0}),
        ("c1", {"n": 1}),
        ("c2", {"n": 2}),
    ]


async def test_stops_with_step_limit_result_when_model_keeps_calling_tools():
    chat = ScriptedChat(*(call(ToolCall(id=f"c{n}", name="echo", arguments={"text": "x"})) for n in range(5)))

    result = await run_agent("q", [echo_tool()], chat, max_steps=3)

    assert result == StepLimitReached(steps=3)
    assert len(chat.seen) == 3


async def test_answer_on_the_last_allowed_step_is_still_an_answer():
    chat = ScriptedChat(call(ToolCall(id="c1", name="echo", arguments={"text": "x"})), answer("just in time"))

    result = await run_agent("q", [echo_tool()], chat, max_steps=2)

    assert result == Answered(content="just in time", steps=2)


async def test_tool_exception_becomes_error_message_and_loop_continues():
    async def boom(**_):
        raise ValueError("disk on fire")

    broken = Tool(name="broken", schema={}, run=boom)
    chat = ScriptedChat(call(ToolCall(id="c1", name="broken", arguments={})), answer("recovered"))

    result = await run_agent("q", [broken], chat)

    assert result == Answered(content="recovered", steps=2)
    assert json.loads(tool_message_for(chat, "c1")["content"]) == {"error": "broken failed: disk on fire"}


@pytest.mark.parametrize(
    "option", [{"max_steps": 0}, {"max_attempts": 0}, {"max_concurrency": 0}, {"tool_timeout": 0}]
)
async def test_invalid_limits_are_rejected_up_front(option):
    with pytest.raises(ValueError):
        await run_agent("q", [], ScriptedChat(answer("x")), **option)


async def test_duplicate_tool_names_are_rejected():
    with pytest.raises(ValueError, match="echo"):
        await run_agent("q", [echo_tool(), echo_tool()], ScriptedChat(answer("x")))


async def test_cancelled_error_raised_by_a_tool_becomes_an_error_message():
    async def cancels():
        raise asyncio.CancelledError

    survivor_cancelled = asyncio.Event()

    async def long():
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            survivor_cancelled.set()
            raise
        return {"ok": True}

    tools = [Tool("cancels", {}, cancels), Tool("long", {}, long)]
    chat = ScriptedChat(
        call(ToolCall(id="c1", name="cancels", arguments={}), ToolCall(id="c2", name="long", arguments={})),
        answer("recovered"),
    )

    result = await run_agent("q", tools, chat)

    assert result == Answered(content="recovered", steps=2)
    assert "cancels was cancelled" in json.loads(tool_message_for(chat, "c1")["content"])["error"]
    assert json.loads(tool_message_for(chat, "c2")["content"]) == {"ok": True}
    assert not survivor_cancelled.is_set()


async def test_external_cancellation_propagates_and_cancels_in_flight_tools():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    chat = ScriptedChat(call(ToolCall(id="c1", name="hang", arguments={})), answer("x"))
    task = asyncio.create_task(run_agent("q", [Tool("hang", {}, hang)], chat))
    await started.wait()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()
