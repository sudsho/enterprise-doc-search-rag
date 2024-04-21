"""high-level glue: build retriever from config, answer questions."""
from __future__ import annotations

import logging
from pathlib import Path

from .embed import make_embedder
from .generate import answer_with_citations
from .llm import make_llm
from .retrieve import HybridRetriever, RetrieverConfig
from .schema import AnswerWithCitations, Chunk
from .settings import AppConfig, load_config
from .store import BM25Store, ChromaStore

log = logging.getLogger(__name__)


def build_pipeline(cfg: AppConfig | None = None, llm_override=None):
    cfg = cfg or load_config()
    embedder = make_embedder(cfg.embed.provider, cfg.embed.model, cfg.embed.batch_size)
    dense = ChromaStore(cfg.store.chroma.persist_dir, cfg.store.chroma.collection)
    bm25_path = Path(cfg.store.bm25.get("path", "data/index/bm25.pkl"))
    bm25 = BM25Store.load(bm25_path) if bm25_path.exists() else None
    retriever = HybridRetriever(
        dense,
        bm25,
        embedder,
        RetrieverConfig(
            top_k_dense=cfg.retrieve.top_k_dense,
            top_k_bm25=cfg.retrieve.top_k_bm25,
            rrf_k=cfg.retrieve.rrf_k,
            final_k=cfg.retrieve.final_k,
        ),
    )
    llm = llm_override or make_llm(
        cfg.generate.provider,
        cfg.generate.model,
        cfg.generate.temperature,
        cfg.generate.max_tokens,
    )
    return retriever, llm, cfg


def ask(
    question: str,
    cfg: AppConfig | None = None,
    llm_override=None,
    top_k_override: int | None = None,
) -> AnswerWithCitations:
    retriever, llm, cfg = build_pipeline(cfg, llm_override)
    if top_k_override is not None:
        retriever.cfg.final_k = top_k_override
    hits = retriever.retrieve(question)
    return answer_with_citations(
        question, hits, llm, refuse_when_no_context=cfg.generate.refuse_when_no_context
    )
