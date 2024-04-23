from src.eval import citation_recall
from src.schema import AnswerWithCitations, Citation


def test_citation_recall_full_match():
    cites = [Citation(chunk_id="c1", doc_id="docA", title="t")]
    ans = AnswerWithCitations(answer="x", citations=cites)
    assert citation_recall(ans, ["docA"]) == 1.0


def test_citation_recall_partial():
    cites = [Citation(chunk_id="c1", doc_id="docA", title="t")]
    ans = AnswerWithCitations(answer="x", citations=cites)
    assert citation_recall(ans, ["docA", "docB"]) == 0.5


def test_citation_recall_empty():
    ans = AnswerWithCitations(answer="x", citations=[])
    assert citation_recall(ans, ["docA"]) == 0.0
    assert citation_recall(ans, []) == 0.0
