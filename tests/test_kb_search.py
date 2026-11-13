import json
from functools import partial

import httpx

from conftest import FIXTURES, fake_query_embed

from kb import kb_tools
from llm import embed


async def test_search_kb_returns_chunks_with_article_citations(fixture_kb):
    [search_kb] = kb_tools(fixture_kb, fake_query_embed)

    results = await search_kb.run(query="How do I reset my password?")

    assert len(results) == 3
    assert set(results[0]) == {"article", "chunk", "score"}
    assert results[0]["article"] == "password-reset"
    committed_articles = {c["article"] for c in json.loads((FIXTURES / "kb_chunks.json").read_text())}
    assert {result["article"] for result in results} <= committed_articles


# Independent literal vectors at the fixture dimension (64), deliberately not
# derived from the offline embedder: this test walks the real llm.embed boundary.
MOCK_QUERY_VECTOR = [1.0, -1.0] * 32
MOCK_OTHER_VECTOR = [0.5, 0.25, -0.25, -0.5] * 16


def mock_embeddings_handler(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    vectors = [MOCK_QUERY_VECTOR if "password" in t else MOCK_OTHER_VECTOR for t in texts]
    return httpx.Response(200, json={"data": [{"embedding": v} for v in vectors]})


async def test_search_kb_with_real_embed_over_mock_transport_returns_cited_hit(fixture_kb):
    embed_fn = partial(embed, transport=httpx.MockTransport(mock_embeddings_handler))
    [search_kb] = kb_tools(fixture_kb, embed_fn)

    results = await search_kb.run(query="How do I reset my password?")

    committed_articles = {c["article"] for c in json.loads((FIXTURES / "kb_chunks.json").read_text())}
    assert {result["article"] for result in results} & committed_articles
