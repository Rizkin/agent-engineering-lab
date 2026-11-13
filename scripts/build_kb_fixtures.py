"""Build tests/fixtures/kb_vectors.npy and kb_chunks.json for Ollama-free CI.

See docs/adr/0004-faiss-flat-index-with-committed-fixtures.md.
"""

import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from kb import DOCUMENT_PREFIX, load_chunks
from kb.offline_embed import DIM, offline_embed

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def main() -> None:
    chunks = load_chunks()
    texts = [DOCUMENT_PREFIX + chunk.text for chunk in chunks]
    vectors = np.asarray(offline_embed(texts), dtype=np.float32)

    FIXTURES_DIR.mkdir(exist_ok=True)
    np.save(FIXTURES_DIR / "kb_vectors.npy", vectors)
    (FIXTURES_DIR / "kb_chunks.json").write_text(
        json.dumps([{"article": c.article, "text": c.text} for c in chunks], indent=2) + "\n"
    )
    print(f"wrote {len(chunks)} chunks x {DIM} dims to {FIXTURES_DIR}")


if __name__ == "__main__":
    main()
