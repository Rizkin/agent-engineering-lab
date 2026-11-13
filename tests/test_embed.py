import json

import httpx
import pytest

from llm import embed


def embeddings_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}, {"embedding": [0.5, 0.6]}]},
    )


async def test_embed_posts_inputs_and_parses_embeddings_in_order():
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return embeddings_response()

    vectors = await embed(["one", "two", "three"], transport=httpx.MockTransport(handler))

    assert vectors == [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    body = json.loads(seen_requests[0].content)
    assert body["input"] == ["one", "two", "three"]


async def test_embed_posts_to_embeddings_endpoint():
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return embeddings_response()

    await embed(["one"], transport=httpx.MockTransport(handler))

    assert str(seen_requests[0].url).endswith("/embeddings")


async def test_embed_requests_default_embed_model():
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return embeddings_response()

    await embed(["one"], transport=httpx.MockTransport(handler))

    assert json.loads(seen_requests[0].content)["model"] == "nomic-embed-text"


async def test_embed_uses_embed_model_from_env(monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "fake-embed-model")
    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return embeddings_response()

    await embed(["one"], transport=httpx.MockTransport(handler))

    assert json.loads(seen_requests[0].content)["model"] == "fake-embed-model"


async def test_embed_raises_http_status_error_on_non_2xx():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model not found"})

    with pytest.raises(httpx.HTTPStatusError):
        await embed(["one"], transport=httpx.MockTransport(handler))
