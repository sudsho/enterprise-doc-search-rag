from pathlib import Path

from src.chunker import ChunkOpts
from src.ingest import discover_docs, ingest_path


def test_discover_docs_filters_extensions(tmp_path):
    (tmp_path / "a.md").write_text("# a\n\nbody.")
    (tmp_path / "b.txt").write_text("ignored")
    (tmp_path / "c.docx").write_text("dummy")  # parser will fail; that's OK
    found = discover_docs(tmp_path)
    suffixes = {p.suffix for p in found}
    assert ".md" in suffixes
    assert ".txt" not in suffixes


def test_ingest_path_md(tmp_path):
    (tmp_path / "p.md").write_text("# section\n\n" + ". ".join(f"sentence {i}" for i in range(40)) + ".")
    chunks = ingest_path(tmp_path, ChunkOpts(target_tokens=80, overlap_tokens=10, min_chunk_tokens=20))
    assert len(chunks) >= 1
