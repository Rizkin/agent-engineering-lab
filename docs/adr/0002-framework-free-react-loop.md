# ADR 0002: Framework-free async ReAct loop over a read-only SQLite CRM

Date: 2026-11-13

## Decision

`run_agent(question, tools, chat)` in `src/agent/` is a hand-written asyncio loop
using only the standard library. `chat` is injected (production passes
`llm.chat`), so `src/llm/` stays the only module that calls a model. The loop
returns `Answered | StepLimitReached`; hitting `max_steps` is a distinct result,
never an exception or a fake answer.

Tool calls in one model reply run concurrently under a per-run semaphore. Each
attempt gets its own timeout and is cancelled on expiry. Only
`RetryableToolError` is retried, with exponential backoff and an injectable
`sleep`. Unknown tools, bad arguments and tool exceptions become `tool`
messages so the model can react. A `CancelledError` raised inside a tool
becomes an error message; cancelling `run_agent` itself still propagates and
cancels in-flight tools. Non-positive limits and duplicate tool names raise
`ValueError` before any model call.

CRM tools read a deterministic seeded SQLite file through
a `Path.as_uri()` URI with `?mode=ro` plus `PRAGMA query_only = ON`; writes,
including through ATTACHed databases, raise `OperationalError`. Lookups run in
`asyncio.to_thread` with a short sqlite busy timeout so a locked database
cannot stall the event loop or sibling tools. Rows, including injection-style ticket bodies, are
returned only as tool content and never interpreted as instructions.

## Why

- Concurrency, cancellation and failure handling are the hard core; a
  framework would hide exactly the behaviour being learned and tested.
- Injecting `chat` and `sleep` makes every test deterministic and instant.
- A read-only connection enforces "tools cannot mutate customer data" in the
  database, not in prompt text.

## Consequences

- Timeouts are not retried; a hung tool is reported to the model once.
- A tool that itself raises `TimeoutError` is reported as a timeout.
- Backoff has no jitter; acceptable for a single local agent.
