import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from kb import Chunk, build_kb

FIXTURES = Path(__file__).parent / "fixtures"
DIM = 64
PREFIX_WORDS = {"search", "document", "query"}


def fake_query_embed(texts: list[str]) -> list[list[float]]:
    rows = np.zeros((len(texts), DIM))
    for i, text in enumerate(texts):
        for token in re.findall(r"[a-z0-9']+", text.lower()):
            if token in PREFIX_WORDS:
                continue
            digest = zlib.crc32(token.encode())
            rows[i, digest % DIM] += 1 if digest >> 16 & 1 else -1
    return rows.tolist()


@pytest.fixture
def fixture_kb():
    vectors = np.load(FIXTURES / "kb_vectors.npy")
    chunks = [
        Chunk(article=c["article"], text=c["text"])
        for c in json.loads((FIXTURES / "kb_chunks.json").read_text())
    ]
    return build_kb(vectors, chunks)
