import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from agent import Tool

QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "
TOP_K = 3
DEFAULT_ARTICLES_DIR = Path(__file__).parent / "articles"


@dataclass(frozen=True)
class Chunk:
    article: str
    text: str


def load_chunks(articles_dir: str | Path = DEFAULT_ARTICLES_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(Path(articles_dir).glob("*.md")):
        chunks.extend(
            Chunk(article=path.stem, text=paragraph.strip())
            for paragraph in re.split(r"\n\s*\n", path.read_text())
            if paragraph.strip()
        )
    return chunks


@dataclass(frozen=True)
class Kb:
    index: faiss.Index
    chunks: list[Chunk]


def build_kb(vectors: np.ndarray, chunks: list[Chunk]) -> Kb:
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return Kb(index=index, chunks=chunks)


def kb_tools(kb: Kb, embed_fn: Callable[[list[str]], Awaitable[list[list[float]]]]) -> list[Tool]:
    async def search_kb(query: str) -> list[dict]:
        query_vectors = np.asarray(await embed_fn([QUERY_PREFIX + query]), dtype=np.float32)
        faiss.normalize_L2(query_vectors)
        scores, ids = kb.index.search(query_vectors, TOP_K)
        return [
            {"article": kb.chunks[i].article, "chunk": kb.chunks[i].text, "score": float(score)}
            for score, i in zip(scores[0], ids[0])
            if i != -1
        ]

    return [
        Tool(
            "search_kb",
            {
                "type": "function",
                "function": {
                    "name": "search_kb",
                    "description": "Search the support knowledge base for help articles. Cite the article name of every chunk used in the answer.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            search_kb,
        )
    ]
