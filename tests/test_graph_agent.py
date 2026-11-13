import asyncio
import json

import pytest

from agent import Answered, StepLimitReached, Tool
from graph_agent import build_graph_agent
from llm import LlmReply, ToolCall


class ScriptedChat:
    def __init__(self, *replies: LlmReply):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    async def __call__(self, messages, tools):
        self.seen.append([dict(message) for message in messages])
        return self.replies.pop(0)


def answer(text: str) -> LlmReply:
    return LlmReply(content=text, tool_calls=[], finish_reason="stop", usage=None)


def call(*calls: ToolCall) -> LlmReply:
    return LlmReply(content=None, tool_calls=list(calls), finish_reason="tool_calls", usage=None)


def echo_tool() -> Tool:
    async def run(text: str):
        return {"echo": text}

    schema = {"type": "function", "function": {"name": "echo", "parameters": {}}}
    return Tool(name="echo", schema=schema, run=run)


async def test_same_thread_remembers_prior_turn_and_other_thread_does_not():
    chat = ScriptedChat(answer("Ada"), answer("you said Ada"), answer("who?"))
    agent = build_graph_agent([], chat)

    first = await agent.ask("my name is Ada", thread_id="t1")
    await agent.ask("what did I say?", thread_id="t1")
    await agent.ask("what did I say?", thread_id="t2")

    assert first == Answered(content="Ada", steps=1)
    assert chat.seen[1] == [
        {"role": "user", "content": "my name is Ada"},
        {"role": "assistant", "content": "Ada"},
        {"role": "user", "content": "what did I say?"},
    ]
    assert chat.seen[2] == [{"role": "user", "content": "what did I say?"}]


async def test_tool_call_runs_tool_and_feeds_result_back_then_answers():
    chat = ScriptedChat(
        call(ToolCall(id="c1", name="echo", arguments={"text": "hi"})),
        answer("done"),
    )
    agent = build_graph_agent([echo_tool()], chat)

    result = await agent.ask("say hi", thread_id="t")

    assert result == Answered(content="done", steps=2)
    assert chat.seen[1][-2]["tool_calls"][0]["id"] == "c1"
    assert chat.seen[1][-1] == {"role": "tool", "tool_call_id": "c1", "content": '{"echo": "hi"}'}


async def test_step_limit_stops_a_looping_model_and_thread_stays_usable():
    looping = call(ToolCall(id="c1", name="echo", arguments={"text": "again"}))
    chat = ScriptedChat(looping, looping, answer("fine"))
    agent = build_graph_agent([echo_tool()], chat, max_steps=2)

    limited = await agent.ask("loop", thread_id="t")
    after = await agent.ask("next", thread_id="t")

    assert limited == StepLimitReached(steps=2)
    assert len(chat.seen) == 3
    assert after == Answered(content="fine", steps=1)
    requested = [c["id"] for m in chat.seen[2] for c in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in chat.seen[2] if m["role"] == "tool"]
    assert requested == answered


async def test_unknown_tool_and_bad_arguments_become_error_tool_messages():
    chat = ScriptedChat(
        call(
            ToolCall(id="c1", name="nope", arguments={}),
            ToolCall(id="c2", name="echo", arguments={"wrong": 1}),
        ),
        answer("recovered"),
    )
    agent = build_graph_agent([echo_tool()], chat)

    result = await agent.ask("q", thread_id="t")

    assert result == Answered(content="recovered", steps=2)
    tool_messages = {m["tool_call_id"]: json.loads(m["content"]) for m in chat.seen[1] if m["role"] == "tool"}
    assert tool_messages == {
        "c1": {"error": "unknown tool: nope"},
        "c2": {"error": "invalid arguments for echo"},
    }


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

    await build_graph_agent([probe.as_tool()], chat, max_concurrency=2).ask("q", thread_id="t")

    assert probe.peak == 2


async def test_parallel_tool_results_keep_call_order():
    probe = ConcurrencyProbe()
    chat = ScriptedChat(probe_calls(3), answer("done"))

    await build_graph_agent([probe.as_tool()], chat, max_concurrency=3).ask("q", thread_id="t")

    tool_messages = [m for m in chat.seen[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c0", "c1", "c2"]


def test_rejects_max_concurrency_below_one():
    with pytest.raises(ValueError):
        build_graph_agent([], ScriptedChat(), max_concurrency=0)


def test_duplicate_tool_names_are_rejected_up_front():
    with pytest.raises(ValueError, match=r"duplicate tool names: \['echo'\]"):
        build_graph_agent([echo_tool(), echo_tool()], ScriptedChat())


async def test_cancelled_ask_leaves_thread_usable_with_every_tool_call_answered():
    started = asyncio.Event()

    async def hang(text: str):
        started.set()
        await asyncio.sleep(60)

    hanging = Tool(name="echo", schema={}, run=hang)
    chat = ScriptedChat(
        call(ToolCall(id="c1", name="echo", arguments={"text": "x"})),
        answer("recovered"),
    )
    agent = build_graph_agent([hanging], chat)

    task = asyncio.create_task(agent.ask("go", thread_id="t"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = await agent.ask("again", thread_id="t")

    assert result == Answered(content="recovered", steps=1)
    requested = [c["id"] for m in chat.seen[1] for c in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in chat.seen[1] if m["role"] == "tool"]
    assert requested == answered


async def test_cancelled_turn_reusing_an_earlier_call_id_still_gets_its_calls_answered():
    started = asyncio.Event()
    runs = 0

    async def echo_then_hang(text: str):
        nonlocal runs
        runs += 1
        if runs == 2:
            started.set()
            await asyncio.sleep(60)
        return {"echo": text}

    tool = Tool(name="echo", schema={}, run=echo_then_hang)
    same_call = call(ToolCall(id="call_0", name="echo", arguments={"text": "x"}))
    chat = ScriptedChat(same_call, answer("one"), same_call, answer("three"))
    agent = build_graph_agent([tool], chat)

    await agent.ask("first", thread_id="t")
    task = asyncio.create_task(agent.ask("second", thread_id="t"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await agent.ask("third", thread_id="t")

    last = chat.seen[-1]
    index = max(i for i, m in enumerate(last) if m.get("tool_calls"))
    assert [m["tool_call_id"] for m in last[index + 1 :] if m["role"] == "tool"] == ["call_0"]
