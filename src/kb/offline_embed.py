"""Deterministic offline embedder for the committed KB fixtures.

A bag-of-words stand-in for nomic-embed-text: every token (ignoring the
prefix words) is hashed to one fixture dimension with a sign, so the
fixtures in ``tests/fixtures/`` are reproducible without Ollama or a
network. Lives in the package — not the tests — because both
``scripts/build_kb_fixtures.py`` and the query-side test embedder walk the
same boundary and must never drift apart.
"""

import re
import zlib

import numpy as np

DIM = 64
PREFIX_WORDS = {"search", "document", "query"}


def offline_embed(texts: list[str]) -> np.ndarray:
    rows = np.zeros((len(texts), DIM))
    for i, text in enumerate(texts):
        for token in re.findall(r"[a-z0-9']+", text.lower()):
            if token in PREFIX_WORDS:
                continue
            digest = zlib.crc32(token.encode())
            rows[i, digest % DIM] += 1 if digest >> 16 & 1 else -1
    return rows
