"""build chroma + bm25 indexes from a folder of policy docs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunker import ChunkOpts  # noqa: E402
from src.embed import make_embedder  # noqa: E402
from src.ingest import ingest_path  # noqa: E402
from src.settings import load_config  # noqa: E402
from src.store import BM25Store, ChromaStore  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = p.parse_args()

    cfg = load_config(args.config)
    opts = ChunkOpts(
        target_tokens=cfg.ingest.chunking["target_tokens"],
        overlap_tokens=cfg.ingest.chunking["overlap_tokens"],
        min_chunk_tokens=cfg.ingest.chunking["min_chunk_tokens"],
        respect_sections=cfg.ingest.chunking.get("respect_sections", True),
    )
    chunks = ingest_path(args.src, opts)
    print(f"chunked into {len(chunks)} pieces")

    embedder = make_embedder(cfg.embed.provider, cfg.embed.model, cfg.embed.batch_size)
    embeddings = embedder.embed([c.text for c in chunks])

    dense = ChromaStore(cfg.store.chroma.persist_dir, cfg.store.chroma.collection)
    dense.upsert(chunks, embeddings)

    bm25 = BM25Store()
    bm25.fit(chunks)
    bm25.save(Path(cfg.store.bm25["path"]))

    print("done.")


if __name__ == "__main__":
    main()
