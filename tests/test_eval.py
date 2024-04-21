from src.eval import faithfulness, answer_relevance, context_precision, aggregate
from src.schema import AnswerWithCitations, Chunk, Citation, Hit, SourceLocation


def _hit(cid, text):
    loc = SourceLocation(doc_id="docA", title="t", page_start=1)
    return Hit(chunk=Chunk(chunk_id=cid, text=text, location=loc), score=1.0)


def test_faithfulness_rewards_overlap_with_cited_chunks():
    hits = [_hit("c1", "remote employees must be available 10:00 to 16:00")]
    cite = Citation(chunk_id="c1", doc_id="docA", title="t", page=1, quote="...")
    ans = AnswerWithCitations(
        answer="remote employees must be available 10:00 to 16:00 [#c1].",
        citations=[cite],
        used_chunks=["c1"],
    )
    assert faithfulness(ans, hits) > 0.7


def test_faithfulness_zero_when_no_citations():
    hits = [_hit("c1", "x")]
    ans = AnswerWithCitations(answer="ungrounded claim", citations=[], used_chunks=[])
    assert faithfulness(ans, hits) == 0.0


def test_answer_relevance():
    ans = AnswerWithCitations(answer="vacation policy is twenty days", citations=[])
    assert answer_relevance(ans, "what is the vacation policy") > 0


def test_context_precision_uses_doc_id():
    hits = [_hit("c1", "x"), _hit("c2", "y")]
    assert context_precision(hits, ["docA"]) == 1.0
    assert context_precision(hits, ["docB"]) == 0.0


def test_aggregate_means():
    rows = [
        {"faithfulness": 1.0, "answer_relevance": 0.5, "context_precision": 0.0},
        {"faithfulness": 0.5, "answer_relevance": 0.5, "context_precision": 1.0},
    ]
    out = aggregate(rows)
    assert out["faithfulness"] == 0.75
