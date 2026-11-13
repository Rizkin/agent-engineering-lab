import asyncio
import json
import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent import (
    Answered,
    RunResult,
    StepLimitReached,
    Tool,
    assistant_message,
    check_unique_tool_names,
    execute_tool_call,
)
from agent.loop import Chat
from llm import ToolCall


# Only plain types here: the checkpointer serializes state, and dataclasses trigger msgpack warnings.
class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    steps: int
    limit_reached: bool


@dataclass(frozen=True)
class GraphAgent:
    _graph: CompiledStateGraph

    async def ask(self, question: str, *, thread_id: str) -> RunResult:
        config = {"configurable": {"thread_id": thread_id}}
        saved = await self._graph.aget_state(config)
        repairs = _error_replies_for_unanswered(saved.values.get("messages", []))
        state = await self._graph.ainvoke(
            {
                "messages": repairs + [{"role": "user", "content": question}],
                "steps": 0,
                "limit_reached": False,
            },
            config,
        )
        if state["limit_reached"]:
            return StepLimitReached(steps=state["steps"])
        return Answered(content=state["messages"][-1]["content"], steps=state["steps"])


def build_graph_agent(
    tools: list[Tool],
    chat: Chat,
    *,
    max_steps: int = 10,
    max_concurrency: int = 4,
    checkpointer: BaseCheckpointSaver | None = None,
) -> GraphAgent:
    if min(max_steps, max_concurrency) < 1:
        raise ValueError("max_steps and max_concurrency must be at least 1")
    check_unique_tool_names(tools)
    schemas = [tool.schema for tool in tools]

    async def model(state: AgentState) -> dict:
        reply = await chat(state["messages"], schemas)
        steps = state["steps"] + 1
        if reply.tool_calls and steps >= max_steps:
            # Dropping the unanswered tool-call message keeps the thread valid for the next turn.
            return {"steps": steps, "limit_reached": True}
        if reply.tool_calls:
            return {"messages": [assistant_message(reply)], "steps": steps}
        return {"messages": [{"role": "assistant", "content": reply.content}], "steps": steps}

    async def run_tools(state: AgentState) -> dict:
        calls = [_parse_tool_call(wire) for wire in state["messages"][-1]["tool_calls"]]
        slots = asyncio.Semaphore(max_concurrency)
        contents = await asyncio.gather(*(execute_tool_call(tools, call, slots=slots) for call in calls))
        return {
            "messages": [
                {"role": "tool", "tool_call_id": call.id, "content": content}
                for call, content in zip(calls, contents)
            ]
        }

    def route(state: AgentState) -> str:
        return "tools" if state["messages"][-1].get("tool_calls") else END

    builder = StateGraph(AgentState)
    builder.add_node("model", model)
    builder.add_node("tools", run_tools)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route)
    builder.add_edge("tools", "model")
    return GraphAgent(builder.compile(checkpointer=checkpointer or InMemorySaver()))


def _error_replies_for_unanswered(messages: list[dict]) -> list[dict]:
    last = max((i for i, m in enumerate(messages) if m.get("tool_calls")), default=None)
    if last is None:
        return []
    answered = {m["tool_call_id"] for m in messages[last + 1 :] if m["role"] == "tool"}
    return [
        {
            "role": "tool",
            "tool_call_id": wire["id"],
            "content": json.dumps({"error": "tool call was interrupted before it finished"}),
        }
        for wire in messages[last]["tool_calls"]
        if wire["id"] not in answered
    ]


def _parse_tool_call(wire: dict) -> ToolCall:
    function = wire["function"]
    return ToolCall(id=wire["id"], name=function["name"], arguments=json.loads(function["arguments"]))
