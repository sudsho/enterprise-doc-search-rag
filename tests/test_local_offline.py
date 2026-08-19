"""tests for the offline (no-key) path: local extractive generator + fallbacks."""
from src.embed import LocalHashEmbedder
from src.generate import answer_with_citations
from src.llm import LocalExtractiveLLM, make_llm
from src.embed import make_embedder
from src.prompts import render_user
from src.schema import Chunk, Hit, SourceLocation


def _hit(cid, text, title="HR-001"):
    loc = SourceLocation(doc_id="d", title=title, section="s", page_start=1,
                         char_start=0, char_end=len(text))
    return Hit(chunk=Chunk(chunk_id=cid, text=text, location=loc), score=1.0)


def test_local_extractive_answer_is_cited():
    hits = [
        _hit("aaaaaaaaaaaa11", "Employees may request remote work after a probation of 90 days."),
        _hit("bbbbbbbbbbbb22", "Reimbursement claims must be filed within thirty days of travel."),
    ]
    ans = answer_with_citations("How many days of probation before remote work?", hits,
                                LocalExtractiveLLM())
    # picked the probation sentence and cited its chunk
    assert "[#aaaaaaaaaaaa11]" in ans.answer
    assert "90 days" in ans.answer
    assert ans.citations and ans.citations[0].chunk_id == "aaaaaaaaaaaa11"
    assert not ans.refusal


def test_local_extractive_refuses_when_no_overlap():
    hits = [_hit("cccccccccccc33", "Reimbursement claims must be filed within thirty days.")]
    llm = LocalExtractiveLLM()
    # question shares no content words with the excerpt
    out = llm.complete("sys", render_user("space exploration budget rockets?", hits))
    assert out == "I could not find this in the provided policies."


def test_make_llm_falls_back_to_local_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("EDSR_LLM_BACKEND", raising=False)
    llm = make_llm("openai", "gpt-4-turbo-preview")
    assert isinstance(llm, LocalExtractiveLLM)


def test_make_embedder_falls_back_to_local_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("EDSR_EMBED_BACKEND", raising=False)
    emb = make_embedder("openai", "text-embedding-3-small")
    assert isinstance(emb, LocalHashEmbedder)
