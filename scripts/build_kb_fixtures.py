"""Build tests/fixtures/kb_vectors.npy and kb_chunks.json for Ollama-free CI.

Default embeds chunks with a deterministic offline bag-of-words embedder so the
committed fixtures are reproducible anywhere. Pass --real to embed with the real
nomic-embed-text endpoint (requires Ollama running); then commit the refreshed
fixtures so the citation tests stay green in CI.
"""

import argparse
import asyncio
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from kb import load_chunks

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
DOCUMENT_PREFIX = "search_document: "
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


async def real_embed(texts: list[str]) -> np.ndarray:
    from llm import embed

    return np.array(await embed(texts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="embed with the real llm.embed endpoint")
    args = parser.parse_args()

    chunks = load_chunks()
    texts = [DOCUMENT_PREFIX + chunk.text for chunk in chunks]
    vectors = asyncio.run(real_embed(texts)) if args.real else offline_embed(texts)
    vectors = np.asarray(vectors, dtype=np.float32)

    FIXTURES_DIR.mkdir(exist_ok=True)
    np.save(FIXTURES_DIR / "kb_vectors.npy", vectors)
    (FIXTURES_DIR / "kb_chunks.json").write_text(
        json.dumps([{"article": c.article, "text": c.text} for c in chunks], indent=2) + "\n"
    )
    print(f"wrote {len(chunks)} chunks x {vectors.shape[1]} dims to {FIXTURES_DIR}")


if __name__ == "__main__":
    main()
