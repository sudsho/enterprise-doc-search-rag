"""hybrid retrieval w/ reciprocal rank fusion."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .schema import Hit

log = logging.getLogger(__name__)


@dataclass
class RetrieverConfig:
    top_k_dense: int = 10
    top_k_bm25: int = 10
    rrf_k: int = 60
    final_k: int = 6


def reciprocal_rank_fusion(
    rankings: list[list[Hit]], k: int = 60
) -> list[Hit]:
    """merge multiple ranked lists by sum of 1/(k + rank)."""
    bucket: dict[str, dict] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            cid = hit.chunk.chunk_id
            entry = bucket.setdefault(
                cid, {"hit": hit, "score": 0.0}
            )
            entry["score"] += 1.0 / (k + rank)
            # keep richest hit (with both dense+bm25 fields when possible)
            if hit.source_score_dense and not entry["hit"].source_score_dense:
                entry["hit"].source_score_dense = hit.source_score_dense
                entry["hit"].rank_dense = hit.rank_dense
            if hit.source_score_bm25 and not entry["hit"].source_score_bm25:
                entry["hit"].source_score_bm25 = hit.source_score_bm25
                entry["hit"].rank_bm25 = hit.rank_bm25
    fused = []
    for cid, entry in bucket.items():
        h = entry["hit"]
        h.score = float(entry["score"])
        fused.append(h)
    # break ties on dense rank when available
    fused.sort(key=lambda h: (h.score, -(h.rank_dense or 999)), reverse=True)
    return fused


class HybridRetriever:
    def __init__(self, dense_store, bm25_store, embedder, cfg: RetrieverConfig):
        self.dense = dense_store
        self.bm25 = bm25_store
        self.embedder = embedder
        self.cfg = cfg

    def retrieve(self, question: str) -> list[Hit]:
        q_emb = self.embedder.embed([question])[0]
        dense_hits = self.dense.query(q_emb, top_k=self.cfg.top_k_dense)
        bm25_hits = self.bm25.query(question, top_k=self.cfg.top_k_bm25) if self.bm25 else []
        if not bm25_hits and not dense_hits:
            return []
        if not bm25_hits:
            fused = dense_hits
        elif not dense_hits:
            fused = bm25_hits
        else:
            fused = reciprocal_rank_fusion([dense_hits, bm25_hits], k=self.cfg.rrf_k)
        return fused[: self.cfg.final_k]
