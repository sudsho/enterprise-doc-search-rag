from src.generate import answer_with_citations, parse_citations, is_refusal
from src.llm import StubLLM
from src.schema import Chunk, Hit, SourceLocation


def _hit(cid, text="lorem ipsum dolor sit"):
    loc = SourceLocation(doc_id="d", title="t", page_start=1, char_start=0, char_end=len(text))
    return Hit(chunk=Chunk(chunk_id=cid, text=text, location=loc), score=1.0)


def test_parse_citations_extracts_known_only():
    hits = [_hit("aaaaaaaaaaaa1"), _hit("bbbbbbbbbbbb2")]
    answer = "claim one [#aaaaaaaaaaaa1] and claim two [#zzzzzzzzzzzz9]."
    cites, used = parse_citations(answer, hits)
    assert [c.chunk_id for c in cites] == ["aaaaaaaaaaaa1"]
    assert used == ["aaaaaaaaaaaa1"]


def test_is_refusal():
    assert is_refusal("I could not find this in the provided policies.")
    assert not is_refusal("the policy says X.")


def test_answer_with_stub_llm():
    hits = [_hit("c000001")]
    ans = answer_with_citations("what is X?", hits, StubLLM())
    assert "[#c000001]" in ans.answer
    assert ans.citations and ans.citations[0].chunk_id == "c000001"
