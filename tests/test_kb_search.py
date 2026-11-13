import json
from functools import partial

import httpx

from conftest import fake_query_embed

from kb import kb_tools
from llm import embed


async def test_search_kb_returns_chunks_with_article_citations(fixture_kb):
    [search_kb] = kb_tools(fixture_kb, fake_query_embed)

    results = await search_kb.run(query="How do I reset my password?")

    assert len(results) == 3
    assert set(results[0]) == {"article", "chunk", "score"}
    assert results[0]["article"] == "password-reset"


# Literal vectors at the fixture dimension (64), independent of the offline embedder.
LITERAL_QUERY_VECTOR = [0.0, -1.0] + [0.0] * 62
LITERAL_OTHER_VECTOR = [0.5, 0.25, -0.25, -0.5] * 16


async def test_search_kb_with_real_embed_over_mock_transport_returns_cited_hit(fixture_kb):
    sent_texts: list[str] = []

    def mock_embeddings_handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        sent_texts.extend(texts)
        vectors = [LITERAL_QUERY_VECTOR if "password" in t else LITERAL_OTHER_VECTOR for t in texts]
        return httpx.Response(200, json={"data": [{"embedding": v} for v in vectors]})

    embed_fn = partial(embed, transport=httpx.MockTransport(mock_embeddings_handler))
    [search_kb] = kb_tools(fixture_kb, embed_fn)

    results = await search_kb.run(query="How do I reset my password?")

    assert sent_texts == ["search_query: How do I reset my password?"]
    assert results[0]["article"] == "password-reset"
