"""vector + bm25 store. chroma is default; bm25 is rank_bm25."""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Iterable

import numpy as np

from .schema import Chunk, Hit, SourceLocation

log = logging.getLogger(__name__)


class ChromaStore:
    def __init__(self, persist_dir: str, collection: str = "policies"):
        import chromadb

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "doc_id": c.location.doc_id,
                "title": c.location.title,
                "section": c.location.section or "",
                "page_start": c.location.page_start or 0,
                "page_end": c.location.page_end or 0,
                "char_start": c.location.char_start or 0,
                "char_end": c.location.char_end or 0,
            }
            for c in chunks
        ]
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

    def query(self, query_embedding: np.ndarray, top_k: int = 10) -> list[Hit]:
        res = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        out: list[Hit] = []
        for i, cid in enumerate(res["ids"][0]):
            doc = res["documents"][0][i]
            m = res["metadatas"][0][i]
            dist = res["distances"][0][i]
            loc = SourceLocation(
                doc_id=m["doc_id"],
                title=m["title"],
                section=m.get("section") or None,
                page_start=m.get("page_start") or None,
                page_end=m.get("page_end") or None,
                char_start=m.get("char_start") or None,
                char_end=m.get("char_end") or None,
            )
            out.append(
                Hit(
                    chunk=Chunk(chunk_id=cid, text=doc, location=loc),
                    score=1.0 - float(dist),
                    source_score_dense=1.0 - float(dist),
                    rank_dense=i + 1,
                )
            )
        return out


class BM25Store:
    """in-memory BM25 over chunk texts. persisted to disk via pickle."""

    def __init__(self):
        from rank_bm25 import BM25Okapi  # noqa: F401

        self._BM25Okapi = BM25Okapi
        self._bm25 = None
        self._chunks: list[Chunk] = []

    def fit(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        tokenized = [c.text.lower().split() for c in chunks]
        self._bm25 = self._BM25Okapi(tokenized)

    def query(self, q: str, top_k: int = 10) -> list[Hit]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(q.lower().split())
        order = np.argsort(-scores)[:top_k]
        out: list[Hit] = []
        for rank, i in enumerate(order, start=1):
            ch = self._chunks[int(i)]
            out.append(
                Hit(
                    chunk=ch,
                    score=float(scores[int(i)]),
                    source_score_bm25=float(scores[int(i)]),
                    rank_bm25=rank,
                )
            )
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"chunks": [c.model_dump() for c in self._chunks]}, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Store":
        with path.open("rb") as f:
            blob = pickle.load(f)
        s = cls()
        chunks = [Chunk(**d) for d in blob["chunks"]]
        s.fit(chunks)
        return s
