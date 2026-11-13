"""Live round trip against local Ollama. Never run in CI or tests.

Requires a local OpenAI-compatible server, e.g.: `ollama serve` with
`ollama pull qwen3.5:2b`. Then: `uv run python scripts/tool_call_spike.py`
"""

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402

from crm import GET_CUSTOMER_TOOL, get_customer  # noqa: E402
from llm import chat  # noqa: E402


async def main() -> None:
    tools = [GET_CUSTOMER_TOOL]
    messages = [{"role": "user", "content": "Which plan is customer CUST-002 on, and how many seats?"}]

    start = time.perf_counter()
    first = await chat(messages, tools)
    first_latency = time.perf_counter() - start

    print(f"first reply: finish_reason={first.finish_reason} latency={first_latency:.2f}s")
    if first.usage:
        print(f"usage: prompt={first.usage.prompt_tokens} completion={first.usage.completion_tokens}")

    if not first.tool_calls:
        print(f"model did not call a tool; content: {first.content!r}")
        return

    for tool_call in first.tool_calls:
        print(f"tool call: {tool_call.name}({tool_call.arguments})")
        result = get_customer(tool_call.arguments["customer_id"])
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.name,
                            "arguments": json.dumps(tool_call.arguments),
                        },
                    }
                ],
            }
        )
        messages.append(
            {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result)}
        )

    start = time.perf_counter()
    second = await chat(messages, tools)
    second_latency = time.perf_counter() - start

    print(f"final answer ({second_latency:.2f}s): {second.content}")
    if second.usage:
        print(
            f"usage: prompt={second.usage.prompt_tokens} "
            f"completion={second.usage.completion_tokens}"
        )


if __name__ == "__main__":
    asyncio.run(main())
