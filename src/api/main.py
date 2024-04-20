"""FastAPI app exposing /ask, /ingest, /eval endpoints."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ..eval import aggregate, evaluate_row, EvalRow
from ..logging_setup import setup_logging
from ..pipeline import ask as pipeline_ask, build_pipeline
from ..schema import AskRequest, AskResponse, Citation
from ..settings import load_config

log = logging.getLogger(__name__)

setup_logging()
app = FastAPI(title="enterprise-doc-search-rag", version="0.1.0")

cfg = load_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.api.cors_allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestRequest(BaseModel):
    src: str
    out: str | None = None


class IngestResponse(BaseModel):
    chunks: int
    out_dir: str


class EvalRequest(BaseModel):
    dataset: str


class EvalResponse(BaseModel):
    rows: list[dict[str, Any]]
    aggregate: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    t0 = time.time()
    try:
        ans = pipeline_ask(req.question)
    except Exception as e:
        log.exception("ask failed")
        raise HTTPException(status_code=500, detail=str(e))
    return AskResponse(
        answer=ans.answer,
        citations=ans.citations,
        refusal=ans.refusal,
        latency_ms=int((time.time() - t0) * 1000),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(req: IngestRequest) -> IngestResponse:
    from ..ingest import ingest_path
    from ..chunker import ChunkOpts

    src = Path(req.src)
    out = Path(req.out or cfg.ingest.output_dir)
    opts = ChunkOpts(
        target_tokens=cfg.ingest.chunking["target_tokens"],
        overlap_tokens=cfg.ingest.chunking["overlap_tokens"],
        min_chunk_tokens=cfg.ingest.chunking["min_chunk_tokens"],
        respect_sections=cfg.ingest.chunking.get("respect_sections", True),
    )
    chunks = ingest_path(src, opts)
    out.mkdir(parents=True, exist_ok=True)
    return IngestResponse(chunks=len(chunks), out_dir=str(out))


@app.post("/eval", response_model=EvalResponse)
def eval_endpoint(req: EvalRequest) -> EvalResponse:
    import json

    retriever, llm, _ = build_pipeline()
    rows: list[dict[str, Any]] = []
    with open(req.dataset) as f:
        for line in f:
            row = json.loads(line)
            hits = retriever.retrieve(row["question"])
            from ..generate import answer_with_citations

            ans = answer_with_citations(row["question"], hits, llm)
            er = EvalRow(
                question=row["question"],
                expected_answer=row.get("expected_answer"),
                expected_citations=row.get("expected_citations"),
                answer=ans,
                hits=hits,
            )
            rows.append(evaluate_row(er))
    return EvalResponse(rows=rows, aggregate=aggregate(rows))
