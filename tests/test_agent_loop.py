import json

from agent import Answered, Tool, run_agent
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
