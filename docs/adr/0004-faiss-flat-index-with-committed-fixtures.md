# ADR 0004: FAISS flat index over committed fixture vectors

Date: 2026-11-13

## Decision

`search_kb` (`src/kb/kb.py`) searches a FAISS `IndexFlatIP` over
L2-normalised chunk vectors, so inner product equals cosine similarity. The
vectors and chunks are precomputed by `scripts/build_kb_fixtures.py` and
committed as `tests/fixtures/`, so tests build the index with `build_kb` and
CI needs no Ollama.

## Why

- The KB is a handful of paragraphs; exhaustive flat search is exact and
  instant — an ANN index (HNSW, IVF) buys nothing at this size and adds
  training/tuning parameters.
- Committing vectors rather than embedding at test time keeps the citation
  tests deterministic: no embedder endpoint, no network, no model drift
  between runs. `fake_query_embed` in `tests/conftest.py` walks the same
  boundary for query-side tests; both it and the fixture script import the
  one offline embedder (`kb.offline_embed.offline_embed`) so query and
  chunk sides cannot drift apart.
- `build_kb` takes `(vectors, chunks)`, so the index is built from fixtures in
  tests and from real embeddings in production through one function.

## Consequences

- Fixtures must be regenerated via `scripts/build_kb_fixtures.py` (always the
  offline embedder) whenever `src/kb/articles/` changes; the refreshed files
  are committed. Real nomic-embed-text vectors are never committed: they sit
  in a different vector space and dimension than the offline embedder, so
  mixing them breaks ranking and search. Real embeddings are exercised only
  in manual proof runs against the live endpoint (and at the `llm.embed`
  boundary in tests via `httpx.MockTransport`).
- Committed vectors must match the embedder dimension and use the same
  `search_document: ` chunk prefix the runtime expects, and queries must keep
  the matching `search_query: ` prefix (`kb.QUERY_PREFIX`); a mismatch degrades
  ranking silently.
- Flat search is O(n) per query; revisited only if the KB grows past a few
  thousand chunks.
