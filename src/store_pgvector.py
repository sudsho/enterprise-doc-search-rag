"""optional pgvector backend. requires postgres with pgvector extension."""
from __future__ import annotations

import logging

import numpy as np

from .schema import Chunk, Hit, SourceLocation

log = logging.getLogger(__name__)


CREATE_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS {table} ("
    "chunk_id TEXT PRIMARY KEY, doc_id TEXT, title TEXT, section TEXT, "
    "page_start INT, page_end INT, char_start INT, char_end INT, "
    "text TEXT, embedding vector({dim})"
    ")"
)

CREATE_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS {table}_emb_idx ON {table} "
    "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
)

UPSERT_SQL = (
    "INSERT INTO {table} "
    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
    "ON CONFLICT (chunk_id) DO UPDATE "
    "SET text = EXCLUDED.text, embedding = EXCLUDED.embedding"
)

QUERY_SQL = (
    "SELECT chunk_id, doc_id, title, section, "
    "page_start, page_end, char_start, char_end, text, "
    "1 - (embedding <=> %s::vector) AS score "
    "FROM {table} ORDER BY embedding <=> %s::vector LIMIT %s"
)


class PgvectorStore:
    def __init__(self, dsn: str, table: str = "policy_chunks", dim: int = 1536):
        try:
            import psycopg
        except ImportError as e:  # pragma: no cover - optional dep
            raise RuntimeError(
                "pgvector backend needs psycopg. install with: pip install psycopg[binary]"
            ) from e
        self._psycopg = psycopg
        self.dsn = dsn
        self.table = table
        self.dim = dim
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._psycopg.connect(self.dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(CREATE_TABLE_SQL.format(table=self.table, dim=self.dim))
                cur.execute(CREATE_INDEX_SQL.format(table=self.table))

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        rows = []
        for c, emb in zip(chunks, embeddings):
            rows.append(
                (
                    c.chunk_id,
                    c.location.doc_id,
                    c.location.title,
                    c.location.section,
                    c.location.page_start,
                    c.location.page_end,
                    c.location.char_start,
                    c.location.char_end,
                    c.text,
                    emb.tolist(),
                )
            )
        sql = UPSERT_SQL.format(table=self.table)
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.executemany(sql, rows)
            conn.commit()

    def query(self, query_embedding: np.ndarray, top_k: int = 10) -> list[Hit]:
        sql = QUERY_SQL.format(table=self.table)
        v = query_embedding.tolist()
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (v, v, top_k))
                rows = cur.fetchall()
        out: list[Hit] = []
        for rank, r in enumerate(rows, start=1):
            cid, doc_id, title, section, ps, pe, cs, ce, text, score = r
            loc = SourceLocation(
                doc_id=doc_id,
                title=title,
                section=section,
                page_start=ps,
                page_end=pe,
                char_start=cs,
                char_end=ce,
            )
            out.append(
                Hit(
                    chunk=Chunk(chunk_id=cid, text=text, location=loc),
                    score=float(score),
                    source_score_dense=float(score),
                    rank_dense=rank,
                )
            )
        return out
