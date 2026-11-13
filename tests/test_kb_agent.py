import json

from agent import Answered, run_agent
from conftest import fake_query_embed
from graph_agent import build_graph_agent
from kb import kb_tools
from llm import LlmReply, ToolCall


class Script:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    async def __call__(self, messages, tools):
        self.seen.append(([dict(m) for m in messages], list(tools)))
        return self.replies.pop(0)


def citation_instruction_reaches_model(chat) -> bool:
    _, tools = chat.seen[0]
    return any("Cite the article name" in t["function"]["description"] for t in tools)


def search_then_cite_script():
    return Script(
        LlmReply(
            content=None,
            tool_calls=[ToolCall(id="c1", name="search_kb", arguments={"query": "How do I reset my password?"})],
            finish_reason="tool_calls",
            usage=None,
        ),
        LlmReply(
            content="Use the sign-in page link; see the password-reset article.",
            tool_calls=[],
            finish_reason="stop",
            usage=None,
        ),
    )


def tool_results(chat) -> list:
    messages, _ = chat.seen[1]
    [tool_message] = [m for m in messages if m["role"] == "tool"]
    return json.loads(tool_message["content"])


async def test_run_agent_passes_cited_kb_results_to_the_model(fixture_kb):
    chat = search_then_cite_script()

    result = await run_agent("I forgot my password", kb_tools(fixture_kb, fake_query_embed), chat)

    assert result == Answered(
        content="Use the sign-in page link; see the password-reset article.", steps=2
    )
    assert tool_results(chat)[0]["article"] == "password-reset"
    assert citation_instruction_reaches_model(chat)


async def test_graph_agent_passes_cited_kb_results_to_the_model(fixture_kb):
    chat = search_then_cite_script()
    agent = build_graph_agent(kb_tools(fixture_kb, fake_query_embed), chat)

    result = await agent.ask("I forgot my password", thread_id="kb-1")

    assert result == Answered(
        content="Use the sign-in page link; see the password-reset article.", steps=2
    )
    assert tool_results(chat)[0]["article"] == "password-reset"
    assert citation_instruction_reaches_model(chat)
