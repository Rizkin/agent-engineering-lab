# ADR 0003: LangGraph agent alongside the hand-written loop

Date: 2026-11-13

## Decision

`build_graph_agent(tools, chat, max_steps=..., checkpointer=...)` in
`src/graph_agent/` runs the same support-desk agent as `run_agent` (ADR 0002) on
LangGraph. It is an addition; `run_agent` is unchanged.

- State is a `TypedDict` (`messages`, `steps`, `limit_reached`) holding only
  plain types. `messages` stay OpenAI wire-format dicts, appended with a
  reducer, so the injected `chat(messages, tools)` is unchanged and no
  LangChain message or model classes are used.
- Two nodes: `model` (calls `chat`) and `tools`. A conditional edge routes to
  `tools` while the last message carries `tool_calls`, else ends.
- Memory is a checkpointer (`InMemorySaver` by default) keyed by `thread_id`.
  `GraphAgent.ask(question, thread_id=...)` sends only the new user message plus
  `steps=0`; the thread supplies history. A different thread sees none of it.
- `steps` counts model calls per `ask`, not per thread. Reaching `max_steps`
  with tool calls still pending yields `StepLimitReached`. Unlike S-02's
  `run_agent`, which executes the pending tool calls before returning
  `StepLimitReached`, the graph drops them unexecuted and does not store the
  tool-call message, so the thread stays valid for the next turn.
- The `tools` node reuses S-02 `Tool` objects and calls the newly exported
  `agent.execute_tool_call` (unknown tool, bad arguments, timeout, retry,
  exceptions all become `tool` messages exactly as in S-02) and
  `agent.assistant_message`.

## Why LangGraph vs the loop

| | Hand-written loop | LangGraph |
|---|---|---|
| Control flow | one `for` loop, readable in a minute | declared nodes and edges; flow is data |
| Memory | caller owns `messages` | checkpointer + thread id built in |
| Persistence/resume | none | free with a durable checkpointer (not used here) |
| Concurrency, retries | explicit and tested | still ours, via `execute_tool_call` |
| Dependencies | stdlib | langgraph and its tree |
| Debuggability | plain stack traces | framework frames; state must be serializable |

The loop is better for a single linear agent. The graph pays off once there
are branches, human-in-the-loop interrupts, or resumable threads.

## Consequences

- Checkpointed state is serialized; storing dataclasses in state emits msgpack
  warnings, hence plain dicts and a boolean instead of `RunResult`.
- `InMemorySaver` loses threads on restart; durable checkpointers are out of scope.
- Tool calls in one reply are gathered concurrently, bounded by a semaphore
  (`max_concurrency`) created on each execution of the tools node, i.e. once
  per run step. The bound is not shared across steps or threads: two concurrent
  asks on different threads each get their own.
- A cancelled `ask` can leave an assistant `tool_calls` message without results
  in the checkpoint; the next `ask` on that thread first appends error tool
  messages for the call ids of the last `tool_calls` message that lack replies
  after it. Call ids reused by earlier turns are ignored.
- Two agent implementations must be kept behaviourally aligned; shared
  behaviour lives in `agent.loop` helpers rather than copies.
