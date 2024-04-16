"""ingest pipeline: walk a folder, parse, chunk, embed, persist."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .chunker import ChunkOpts, chunk_text
from .logging_setup import setup_logging
from .parsers import parse_any
from .schema import Chunk
from .settings import load_config
from .utils import hash_id

log = logging.getLogger(__name__)


SUPPORTED = {".pdf", ".docx", ".md", ".markdown"}


def discover_docs(src: Path) -> list[Path]:
    if src.is_file():
        return [src]
    return sorted(p for p in src.rglob("*") if p.suffix.lower() in SUPPORTED)


def ingest_path(src: Path, opts: ChunkOpts) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in discover_docs(src):
        log.info("parsing %s", path)
        try:
            doc = parse_any(path)
        except Exception as e:
            log.warning("skip %s: %s", path, e)
            continue
        doc_id = hash_id(str(path), doc.title)
        chunks.extend(
            chunk_text(doc_id, doc.title, doc.text, doc.pages, opts)
        )
    return chunks


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    opts = ChunkOpts(
        target_tokens=cfg.ingest.chunking["target_tokens"],
        overlap_tokens=cfg.ingest.chunking["overlap_tokens"],
        min_chunk_tokens=cfg.ingest.chunking["min_chunk_tokens"],
        respect_sections=cfg.ingest.chunking.get("respect_sections", True),
    )
    chunks = ingest_path(args.src, opts)
    args.out.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out / "chunks.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")
    log.info("wrote %d chunks to %s", len(chunks), out_jsonl)
    return 0


if __name__ == "__main__":
    sys.exit(main())
