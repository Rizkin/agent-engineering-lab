import os

import httpx

from .client import DEFAULT_API_KEY, DEFAULT_BASE_URL, READ_TIMEOUT_SECONDS

DEFAULT_EMBED_MODEL = "nomic-embed-text"


async def embed(
    texts: list[str],
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[list[float]]:
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)
    api_key = os.environ.get("LLM_API_KEY", DEFAULT_API_KEY)
    model = os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL)
    async with httpx.AsyncClient(transport=transport, timeout=READ_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{base_url}/embeddings",
            json={"model": model, "input": texts},
            headers={"Authorization": f"Bearer {api_key}"},
        )
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]
