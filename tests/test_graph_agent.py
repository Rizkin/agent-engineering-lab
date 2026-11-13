from agent import Answered
from graph_agent import build_graph_agent
from llm import LlmReply


class ScriptedChat:
    def __init__(self, *replies: LlmReply):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    async def __call__(self, messages, tools):
        self.seen.append([dict(message) for message in messages])
        return self.replies.pop(0)


def answer(text: str) -> LlmReply:
    return LlmReply(content=text, tool_calls=[], finish_reason="stop", usage=None)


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
