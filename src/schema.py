"""shared dataclasses / pydantic models for documents, chunks, hits."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SourceLocation(BaseModel):
    """where in the source doc a chunk lives."""

    doc_id: str
    title: str
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None


class Chunk(BaseModel):
    chunk_id: str
    text: str
    location: SourceLocation
    metadata: dict[str, Any] = Field(default_factory=dict)


class Hit(BaseModel):
    chunk: Chunk
    score: float
    source_score_dense: float | None = None
    source_score_bm25: float | None = None
    rank_dense: int | None = None
    rank_bm25: int | None = None


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str | None = None
    page: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    quote: str | None = None


class AnswerWithCitations(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    used_chunks: list[str] = Field(default_factory=list)
    refusal: bool = False


class AskRequest(BaseModel):
    question: str
    top_k: int | None = None
    filters: dict[str, Any] | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refusal: bool = False
    latency_ms: int | None = None
