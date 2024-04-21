from src.chunker import ChunkOpts, chunk_text


def test_chunker_respects_sections():
    text = (
        "# section one\n\n"
        + ". ".join(f"this is sentence number {i}" for i in range(40))
        + ".\n\n"
        + "# section two\n\n"
        + ". ".join(f"another sentence number {i}" for i in range(30))
        + "."
    )
    pages = [(1, len(text))]
    chunks = chunk_text("d1", "doc", text, pages, ChunkOpts(target_tokens=80, overlap_tokens=10, min_chunk_tokens=20))
    assert len(chunks) >= 2
    sections = {c.location.section for c in chunks}
    assert "section one" in sections


def test_chunker_attaches_pages():
    text = "first page text. " * 50 + "\n\n" + "second page text. " * 50
    pages = [(1, 100), (2, len(text))]
    chunks = chunk_text("d1", "doc", text, pages, ChunkOpts(target_tokens=40, overlap_tokens=5, min_chunk_tokens=10))
    pages_set = {c.location.page_start for c in chunks}
    assert pages_set <= {1, 2}
