"""end-to-end offline smoke test for enterprise-doc-search-rag.

Runs the whole RAG pipeline on a CPU box with NO API keys and NO downloads:

  1. ingest + chunk the bundled synthetic policy docs
  2. embed with the deterministic local hashing embedder and build the
     ChromaDB dense index + the rank_bm25 sparse index
  3. ask a policy question -> hybrid (BM25 + dense, fused with RRF) retrieval
     -> a cited extractive answer from the local generator
  4. run the RAGAS-style eval harness (faithfulness / answer relevance /
     context precision / citation recall) over the bundled eval sets using
     the local scorer

Embeddings use the hashing backend and generation uses the local extractive
generator (see EDSR_EMBED_BACKEND / EDSR_LLM_BACKEND), so the output is
reproducible. Provide OPENAI_API_KEY (and unset the env overrides) to exercise
the OpenAI embedding + gpt-4 generation path instead.

Run:  python scripts/smoke.py   (or: make smoke)
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

# offline-by-default: set before importing src.*
os.environ.setdefault("EDSR_EMBED_BACKEND", "local")
os.environ.setdefault("EDSR_LLM_BACKEND", "local")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunker import ChunkOpts  # noqa: E402
from src.embed import make_embedder  # noqa: E402
from src.generate import answer_with_citations  # noqa: E402
from src.ingest import ingest_path  # noqa: E402
from src.eval import EvalRow, aggregate, evaluate_row, load_dataset  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402
from src.settings import load_config  # noqa: E402
from src.store import BM25Store, ChromaStore  # noqa: E402

RULE = "=" * 70


def _hr(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


def build_index(cfg):
    _hr("1 + 2. INGEST bundled policies and BUILD hybrid index (offline)")
    opts = ChunkOpts(
        target_tokens=cfg.ingest.chunking["target_tokens"],
        overlap_tokens=cfg.ingest.chunking["overlap_tokens"],
        min_chunk_tokens=cfg.ingest.chunking["min_chunk_tokens"],
        respect_sections=cfg.ingest.chunking.get("respect_sections", True),
    )
    src = ROOT / cfg.ingest.source_dir
    chunks = ingest_path(src, opts)
    docs = sorted({c.location.title for c in chunks})
    print(f"  parsed {len(docs)} policy docs -> {len(chunks)} chunks")
    for d in docs:
        n = sum(1 for c in chunks if c.location.title == d)
        print(f"    {d:<32} {n:>2} chunks")

    embedder = make_embedder(cfg.embed.provider, cfg.embed.model, cfg.embed.batch_size)
    print(f"  embedder: {type(embedder).__name__} (dim={embedder.dim})")
    embeddings = embedder.embed([c.text for c in chunks])

    dense = ChromaStore(cfg.store.chroma.persist_dir, cfg.store.chroma.collection)
    dense.upsert(chunks, embeddings)
    bm25 = BM25Store()
    bm25.fit(chunks)
    bm25.save(Path(cfg.store.bm25["path"]))
    print(f"  dense store: ChromaDB ({dense.collection.count()} vecs)  "
          f"sparse store: BM25 ({len(chunks)} docs)")
    return len(chunks)


def ask(cfg, question: str):
    _hr("3. ASK a policy question -> hybrid retrieval -> cited answer")
    retriever, llm, _ = build_pipeline(cfg)
    print(f"  generator: {type(llm).__name__}")
    print(f"  question : {question}\n")
    hits = retriever.retrieve(question)
    ans = answer_with_citations(question, hits, llm)
    print("  answer:")
    for line in ans.answer.splitlines() or [""]:
        print(f"    {line}")
    print("\n  citations:")
    for c in ans.citations:
        pg = f"p{c.page}" if c.page else "p?"
        print(f"    - [{c.chunk_id}] {c.title} {pg} section={c.section!r}")
    fused = sorted({h.chunk.location.title for h in hits})
    print(f"\n  retrieved {len(hits)} chunks (RRF-fused) from: {fused}")
    return ans


def run_eval(cfg, datasets: list[Path]):
    _hr("4. RAGAS-style EVAL with the local scorer")
    retriever, llm, _ = build_pipeline(cfg)
    all_rows: list[dict] = []
    for ds in datasets:
        rows = load_dataset(ds)
        scored: list[dict] = []
        for r in rows:
            hits = retriever.retrieve(r["question"])
            ans = answer_with_citations(r["question"], hits, llm)
            er = EvalRow(
                question=r["question"],
                expected_answer=r.get("expected_answer"),
                expected_citations=r.get("expected_citations"),
                answer=ans,
                hits=hits,
            )
            scored.append(evaluate_row(er))
        agg = aggregate(scored)
        all_rows.extend(scored)
        pretty = "  ".join(f"{k}={v:.2f}" for k, v in agg.items())
        print(f"  {ds.name:<28} rows={len(rows):>2}  {pretty}")
    overall = aggregate(all_rows)
    print(f"  {'OVERALL':<28} rows={len(all_rows):>2}  "
          + "  ".join(f"{k}={v:.2f}" for k, v in overall.items()))
    return overall


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="edsr_smoke_"))
    try:
        cfg = load_config(
            ROOT / "configs/default.yaml",
            overrides={
                "embed": {"provider": "local"},
                "generate": {"provider": "local"},
                "store": {
                    "chroma": {"persist_dir": str(tmp / "chroma")},
                    "bm25": {"path": str(tmp / "bm25.pkl")},
                },
            },
        )
        print("enterprise-doc-search-rag :: offline smoke")
        print(f"  index dir (temp): {tmp}")
        build_index(cfg)
        ask(cfg, "How many days of probation before an employee can request remote work?")
        run_eval(
            cfg,
            [
                ROOT / "evals/policy_qa_basic.jsonl",
                ROOT / "evals/policy_qa_security.jsonl",
                ROOT / "evals/policy_qa_negative.jsonl",
            ],
        )
        _hr("SMOKE OK - ran fully offline (no API keys, no downloads)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
