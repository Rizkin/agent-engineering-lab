import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agent import Answered, RunResult, Tool
from agent.loop import Chat


class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    steps: int
    result: RunResult | None


@dataclass(frozen=True)
class GraphAgent:
    _graph: object

    async def ask(self, question: str, *, thread_id: str) -> RunResult:
        state = await self._graph.ainvoke(
            {"messages": [{"role": "user", "content": question}], "steps": 0, "result": None},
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
        return {
            "messages": [{"role": "assistant", "content": reply.content}],
            "steps": steps,
            "result": Answered(content=reply.content, steps=steps),
        }

    builder = StateGraph(AgentState)
    builder.add_node("model", model)
    builder.add_edge(START, "model")
    builder.add_edge("model", END)
    return GraphAgent(builder.compile(checkpointer=checkpointer or InMemorySaver()))
