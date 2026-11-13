"""Live LangGraph run against local Ollama over the seeded fake CRM. Never run in CI or tests.

Requires a local OpenAI-compatible server, e.g.: `ollama serve` with
`ollama pull qwen3.5:2b`. Then: `uv run python scripts/graph_agent_spike.py`
"""

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crm import build_seed, crm_tools  # noqa: E402
from graph_agent import build_graph_agent  # noqa: E402
from llm import chat  # noqa: E402


async def main() -> None:
    questions = [
        "Which plan is customer CUST-002 on, and how many seats?",
        "And what was the customer id I just asked about?",
    ]
    with tempfile.TemporaryDirectory() as directory:
        db_path = Path(directory) / "crm.db"
        build_seed(db_path)
        agent = build_graph_agent(crm_tools(db_path), chat)
        for question in questions:
            print(f"> {question}")
            print(await agent.ask(question, thread_id="proof"))


if __name__ == "__main__":
    asyncio.run(main())
