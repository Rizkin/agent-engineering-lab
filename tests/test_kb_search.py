import json

from conftest import FIXTURES, fake_query_embed

from kb import kb_tools


async def test_search_kb_returns_chunks_with_article_citations(fixture_kb):
    [search_kb] = kb_tools(fixture_kb, fake_query_embed)

    results = await search_kb.run(query="How do I reset my password?")

    assert len(results) == 3
    assert set(results[0]) == {"article", "chunk", "score"}
    assert results[0]["article"] == "password-reset"
    committed_articles = {c["article"] for c in json.loads((FIXTURES / "kb_chunks.json").read_text())}
    assert {result["article"] for result in results} <= committed_articles
