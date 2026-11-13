"""Live ReAct run against local Ollama over the seeded fake CRM. Never run in CI or tests.

Requires a local OpenAI-compatible server, e.g.: `ollama serve` with
`ollama pull qwen3.5:2b`. Then: `uv run python scripts/tool_call_spike.py`
"""

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent import Answered, run_agent  # noqa: E402
from crm import build_seed, crm_tools  # noqa: E402
from llm import chat  # noqa: E402


async def main() -> None:
    question = "Which plan is customer CUST-002 on, and how many seats?"
    with tempfile.TemporaryDirectory() as directory:
        db_path = Path(directory) / "crm.db"
        build_seed(db_path)
        result = await run_agent(question, crm_tools(db_path), chat)

    match result:
        case Answered(content=content, steps=steps):
            print(f"answer after {steps} steps: {content}")
        case _:
            print(f"step limit reached after {result.steps} steps")


if __name__ == "__main__":
    asyncio.run(main())
