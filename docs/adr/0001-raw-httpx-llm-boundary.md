# ADR 0001: Raw httpx + hand-written JSON at the LLM boundary

Date: 2026-11-13

## Decision

Talk to the OpenAI-compatible `/chat/completions` endpoint with `httpx.AsyncClient`
and hand-written request/response JSON. All LLM access lives in `src/llm/`;
no OpenAI SDK.

## Why

- The spike exists to see the wire format (tools, tool_calls, usage) unfiltered;
  the SDK hides exactly what a 2B local model tends to get wrong.
- One dependency (httpx) and one seam (httpx.MockTransport) keep tests
  deterministic and CI free of fake-SDK plumbing.
- A single `src/llm/` boundary means every later task (agents, retries,
  streaming) changes one module instead of every call site.
