"""RAG eval harness. faithfulness, answer relevance, context precision.

deliberately small re-implementation. ragas is fine but we want a no-network path
so CI can run tests with the StubLLM.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schema import AnswerWithCitations, Hit

log = logging.getLogger(__name__)


@dataclass
class EvalRow:
    question: str
    expected_answer: str | None
    expected_citations: list[str] | None  # doc_ids or chunk_ids
    answer: AnswerWithCitations
    hits: list[Hit]


def _tokenize(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def faithfulness(answer: AnswerWithCitations, hits: list[Hit]) -> float:
    """fraction of answer tokens that appear in cited chunks."""
    if answer.refusal:
        return 1.0
    if not answer.citations:
        return 0.0
    cited_ids = {c.chunk_id for c in answer.citations}
    cited_text = " ".join(h.chunk.text for h in hits if h.chunk.chunk_id in cited_ids)
    a = _tokenize(answer.answer)
    b = _tokenize(cited_text)
    if not a:
        return 0.0
    return len(a & b) / max(1, len(a))


def answer_relevance(answer: AnswerWithCitations, question: str) -> float:
    if answer.refusal:
        return 0.0
    a = _tokenize(answer.answer)
    q = _tokenize(question)
    if not q:
        return 0.0
    return len(a & q) / max(1, len(q))


def context_precision(hits: list[Hit], expected_citations: list[str] | None) -> float:
    if not hits or not expected_citations:
        return 0.0
    expected = set(expected_citations)
    # eval sets name documents by their human id (the file stem == location.title);
    # also accept a raw doc_id / chunk_id so either style of expectation matches.
    correct = sum(
        1
        for h in hits
        if h.chunk.location.doc_id in expected
        or h.chunk.chunk_id in expected
        or h.chunk.location.title in expected
    )
    return correct / len(hits)




def citation_recall(answer: AnswerWithCitations, expected_citations: list[str] | None) -> float:
    if not expected_citations:
        return 0.0
    present = (
        {c.doc_id for c in answer.citations}
        | {c.chunk_id for c in answer.citations}
        | {c.title for c in answer.citations}
    )
    matched = sum(1 for e in expected_citations if e in present)
    return matched / len(expected_citations)


def evaluate_row(row: EvalRow) -> dict:
    return {
        "question": row.question,
        "faithfulness": faithfulness(row.answer, row.hits),
        "answer_relevance": answer_relevance(row.answer, row.question),
        "context_precision": context_precision(row.hits, row.expected_citations),
        "refusal": row.answer.refusal,
        "n_citations": len(row.answer.citations),
        "citation_recall": citation_recall(row.answer, row.expected_citations),
    }


def aggregate(per_row: list[dict]) -> dict:
    if not per_row:
        return {}
    candidate = ["faithfulness", "answer_relevance", "context_precision", "citation_recall"]
    # only average metrics that every row actually reported
    keys = [k for k in candidate if all(k in r for r in per_row)]
    return {k: sum(r[k] for r in per_row) / len(per_row) for k in keys}


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("evals/results.json"))
    args = p.parse_args(argv)
    rows = load_dataset(args.dataset)
    log.info("loaded %d eval rows", len(rows))
    # leaving full pipeline wiring to the orchestrator script - see scripts/run_eval.py
    return 0


if __name__ == "__main__":
    main()
