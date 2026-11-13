from kb import Chunk, load_chunks


def test_load_chunks_splits_articles_into_paragraph_chunks_by_file_stem(tmp_path):
    (tmp_path / "greeting.md").write_text("Hello there.\n\nSecond paragraph\nspans lines.\n")
    (tmp_path / "other.md").write_text("Other body.")

    chunks = load_chunks(tmp_path)

    assert chunks == [
        Chunk(article="greeting", text="Hello there."),
        Chunk(article="greeting", text="Second paragraph\nspans lines."),
        Chunk(article="other", text="Other body."),
    ]
