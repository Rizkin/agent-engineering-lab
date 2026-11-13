# Glossary

- **ReAct**: loop where the model alternates reasoning with tool calls until it answers.
- **Tool call**: a model request to run a named tool with JSON arguments; its result returns as a `tool` message.
- **Step**: one model request/response; `max_steps` bounds them.
- **Retryable error**: `RetryableToolError`, the only failure retried, with exponential backoff.
- **Seam**: a boundary where behaviour can be swapped or observed in tests (`chat`, `sleep`, tools).
