"""Deterministic offline embedder for the committed KB fixtures.

See docs/adr/0004-faiss-flat-index-with-committed-fixtures.md.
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
