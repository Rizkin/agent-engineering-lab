# S-01 result note

qwen3.5:2b on local Ollama, one tool (get_customer), one question, 7 live runs on 2026-11-13.

- Cold start (first request after the model was unloaded or idle): 9.7, 9.9 and 10.8 s to first reply; the 9.9 s run had the model confirmed unloaded. The earlier probe's 15 s did not reproduce.
- Warm: first reply (model picks the tool) 2.8-4.3 s over 4 runs; second reply (answer from the tool result, always warm) 2.1-3.5 s over 7 runs.
- Tokens: first call 286 prompt, 82-124 completion; second call 357 prompt, 59-97 completion.
- Tool calling: 7 of 7 runs emitted one valid get_customer call with the right id, and the answer stated the right plan and seats.
- Failure mode: httpx's default 5 s read timeout dropped the first cold request; the llm module now sets a 120 s read timeout.
- Wrong: nothing on this task; the answer sometimes adds the customer name, which was not asked for.
- Completion counts differ by up to 42 tokens between identical runs, so latency is noisy; read the ranges, not a mean.
- Not tested: multiple tools, multi-step calls, unknown ids through the model, concurrency.
