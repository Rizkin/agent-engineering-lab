import asyncio
import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agent import Answered, RunResult, Tool, assistant_message, execute_tool_call
from agent.loop import Chat
from llm import ToolCall


class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    pending: list[ToolCall]
    steps: int
    result: RunResult | None


@dataclass(frozen=True)
class GraphAgent:
    _graph: object

    async def ask(self, question: str, *, thread_id: str) -> RunResult:
        state = await self._graph.ainvoke(
            {
                "messages": [{"role": "user", "content": question}],
                "pending": [],
                "steps": 0,
                "result": None,
            },
            {"configurable": {"thread_id": thread_id}},
        )
        return state["result"]


def build_graph_agent(
    tools: list[Tool], chat: Chat, *, checkpointer: BaseCheckpointSaver | None = None
) -> GraphAgent:
    schemas = [tool.schema for tool in tools]

    async def model(state: AgentState) -> dict:
        reply = await chat(state["messages"], schemas)
        steps = state["steps"] + 1
        if reply.tool_calls:
            return {
                "messages": [assistant_message(reply)],
                "pending": reply.tool_calls,
                "steps": steps,
            }
        return {
            "messages": [{"role": "assistant", "content": reply.content}],
            "pending": [],
            "steps": steps,
            "result": Answered(content=reply.content, steps=steps),
        }

    async def run_tools(state: AgentState) -> dict:
        contents = await asyncio.gather(*(execute_tool_call(tools, c) for c in state["pending"]))
        return {
            "messages": [
                {"role": "tool", "tool_call_id": c.id, "content": content}
                for c, content in zip(state["pending"], contents)
            ],
            "pending": [],
        }

    builder = StateGraph(AgentState)
    builder.add_node("model", model)
    builder.add_node("tools", run_tools)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", lambda s: "tools" if s["pending"] else END)
    builder.add_edge("tools", "model")
    return GraphAgent(builder.compile(checkpointer=checkpointer or InMemorySaver()))
