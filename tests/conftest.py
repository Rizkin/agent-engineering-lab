import json
from pathlib import Path

import numpy as np
import pytest

from kb import Chunk, build_kb
from kb.offline_embed import offline_embed

FIXTURES = Path(__file__).parent / "fixtures"


async def fake_query_embed(texts: list[str]) -> list[list[float]]:
    return offline_embed(texts).tolist()


@pytest.fixture
def fixture_kb():
    vectors = np.load(FIXTURES / "kb_vectors.npy")
    chunks = [
        Chunk(article=c["article"], text=c["text"])
        for c in json.loads((FIXTURES / "kb_chunks.json").read_text())
    ]
    return build_kb(vectors, chunks)
