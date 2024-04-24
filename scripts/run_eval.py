"""end-to-end eval driver. retrieves, generates, scores."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# allow running from repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval import EvalRow, aggregate, evaluate_row, load_dataset  # noqa: E402
from src.generate import answer_with_citations  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("evals/results.json"))
    args = p.parse_args()

    retriever, llm, _ = build_pipeline()
    rows = load_dataset(args.dataset)
    results = []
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
        results.append(evaluate_row(er))
    summary = {"per_row": results, "aggregate": aggregate(results)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["aggregate"], indent=2))


if __name__ == "__main__":
    main()
